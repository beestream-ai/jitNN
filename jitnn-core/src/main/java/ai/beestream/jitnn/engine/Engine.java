/*
 * Copyright (c) 2026 Beestream Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package ai.beestream.jitnn.engine;

import java.util.List;
import java.util.function.Supplier;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.JitnnException;
import ai.beestream.jitnn.Tensor;

/**
 * The runtime's internals: recording, sync points and the executors. Not part of the API: use
 * {@link ai.beestream.jitnn.JitnnRuntime}, which delegates here.
 */
public final class Engine {

    private static final ThreadLocal<Backend> BACKEND = ThreadLocal.withInitial(Engine::defaultBackend);

    private Engine() {
    }

    private static Backend defaultBackend() {
        String p = JitnnConfig.current().get(JitnnConfig.BACKEND);
        if (p != null) {
            return checked(Backend.valueOf(p.trim().toUpperCase(java.util.Locale.ROOT)));
        }
        return DefaultBackend.VALUE;
    }

    /**
     * The backend when {@code -Djitnn.backend} is not set, chosen once: {@code tornado} when TornadoVM
     * lists a GPU (or {@code -Djitnn.device} picks a device), else the host, {@code cpu} with the Vector
     * API and {@code reference} without, with one message that says what is missing for a GPU.
     */
    private static final class DefaultBackend {
        static final Backend VALUE = choose();

        private static Backend choose() {
            Backend host = VECTOR_API ? Backend.CPU : Backend.REFERENCE;
            if (!Runtimes.tornadoVm()) {
                return host; // no TornadoVM on the class path: the host, as before
            }
            Runtimes.setup();
            java.util.Map<Runtimes.Gpu, Runtimes.Status> statuses = Runtimes.current();
            if (Devices.requested()) {
                return Backend.TORNADO;
            }
            String why = null;
            if (Runtimes.noneUsable(statuses)) {
                why = Runtimes.missing(statuses);
                if (why.isEmpty()) {
                    why = "no TornadoVM backend runs on this OS";
                }
            } else if (!Devices.accelerator()) {
                why = "TornadoVM lists no GPU (" + Devices.listed().size() + " host CPU devices)";
                String missing = Runtimes.missing(statuses);
                why += missing.isEmpty() ? "" : "; " + missing;
            }
            if (why != null) {
                System.err.println(Runtimes.hostMessage(why, VECTOR_API));
                return host;
            }
            String partial = Runtimes.partial(statuses);
            if (!partial.isEmpty()) {
                System.err.println("[jitnn] " + partial); // a GPU runs, but another one could with what is missing
            }
            return Backend.TORNADO;
        }
    }

    /** True when the JVM resolved the Vector API module the CPU backend's kernels use. */
    private static final boolean VECTOR_API = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();

    private static Backend checked(Backend b) {
        if (b == Backend.CPU && !VECTOR_API) {
            throw new IllegalStateException("the CPU backend needs the Vector API: run the JVM with --add-modules jdk.incubator.vector");
        }
        if (b == Backend.TORNADO && Runtimes.tornadoVm()) {
            Runtimes.setup();
            if (Runtimes.noneUsable(Runtimes.current()) && JitnnConfig.current().get(JitnnConfig.TORNADO_BACKENDS).equals("auto")) {
                String missing = Runtimes.missing(Runtimes.current());
                throw new IllegalStateException("the tornado backend needs a GPU runtime" + (missing.isEmpty() ? "" : ": " + missing)
                        + " (-Djitnn.tornado.backends=all tries every TornadoVM driver)");
            }
        }
        return b;
    }

    /** The TornadoVM device of a spec: a backend's name ({@code cuda}, {@code cuda:1}) or {@code <driver>:<device>}. */
    public static uk.ac.manchester.tornado.api.common.TornadoDevice tornadoDevice(String spec) {
        return Devices.tornadoDevice(spec);
    }

    /**
     * What jitNN finds on this machine: the GPU runtimes, the devices TornadoVM lists and the backend
     * and device plans run on (starts TornadoVM).
     */
    public static String report() {
        return Runtimes.report(backend(), Devices.requested() || backend() == Backend.TORNADO ? Devices.plansDevice() : null, Devices.listed(), VECTOR_API);
    }

    /** This thread's backend. */
    public static Backend backend() {
        return BACKEND.get();
    }

    /**
     * Whether a kernel needing {@code bytes} of local memory per work-group fits the device plans run
     * on (Metal allows 32 KB, CUDA 48 KB); true when the device does not report a size.
     */
    public static boolean localMemoryFits(long bytes) {
        long available = Devices.localMemory();
        return available <= 0 || bytes <= available;
    }

    /** True when this thread's plans run through TornadoVM on a CUDA device. */
    public static boolean onCuda() {
        return backend() == Backend.TORNADO && Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA;
    }

    /** True when this thread's plans run through TornadoVM on HIP (AMD GPUs). */
    public static boolean onHip() {
        return backend() == Backend.TORNADO && Devices.backend().name().equals("HIP");
    }

    /** True when this thread's plans run through TornadoVM on a Metal device. */
    public static boolean onMetal() {
        return backend() == Backend.TORNADO && Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.METAL;
    }

    /** Switches this thread's backend, first running anything recorded on the old one. */
    public static void setBackend(Backend backend) {
        checked(backend);
        sync();
        BACKEND.set(backend);
    }

    /** Runs {@code body} on {@code backend} and restores the previous backend. */
    public static <T> T with(Backend backend, Supplier<T> body) {
        Backend previous = backend();
        setBackend(backend);
        try {
            T result = body.get();
            sync();
            return result;
        } finally {
            BACKEND.set(previous);
        }
    }

    /**
     * Runs {@code body} with this thread's plans on device {@code spec} ("driver:device", as
     * {@code -Djitnn.device}), then restores the previous device. Tensors belong to the device
     * they were computed on: do not share them between threads on different devices (move data
     * through the host, as {@link ai.beestream.jitnn.dist.HostCollective} does).
     */
    public static <T> T onDevice(String spec, Supplier<T> body) {
        String previous = Devices.current();
        Devices.set(spec);
        try {
            T result = body.get();
            sync();
            return result;
        } finally {
            Devices.set(previous);
        }
    }

    /** Set while {@link #capture} records: operators are kept, never run, on every backend. */
    private static final ThreadLocal<Boolean> CAPTURING = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /** Records a node: executes it now on REFERENCE, defers it to the next sync on TORNADO and CPU. */
    public static void record(Node node) {
        if (backend() == Backend.REFERENCE && !CAPTURING.get()) {
            ReferenceExecutor.run(node);
        } else {
            Trace.record(node);
        }
    }

    /**
     * Computes {@code t} on the host when it is the output of the last recorded operator and that
     * operator draws uniform random values from a seed ({@code Tensor.uniform(long, ...)}): the
     * operator leaves the trace, so no device plan is compiled for it. Returns true when it did.
     * Initial weights use this: the host's uniform stream equals the device's bit for bit (normal
     * draws are left to the device, whose transcendentals are FP32).
     */
    public static boolean generateOnHost(Tensor t) {
        java.util.List<Node> pending = Trace.pending();
        if (pending.isEmpty()) {
            return false;
        }
        Node last = pending.get(pending.size() - 1);
        if (last.inputs.length != 0 || last.outputs.length != 1 || last.outputs[0].storage() != t.storage() || !last.op.name().equals("philox")
                || last.iattr[3] != 0 || !Trace.removeLast(last)) {
            return false;
        }
        ReferenceExecutor.run(last);
        return true;
    }

    /**
     * Marks the end of a training step (optimisers' and modules' {@code zeroGrad} call it): a flush
     * by {@link #flushIfLong} then runs whole steps, the operators recorded up to here.
     */
    public static void markStep() {
        if (!CAPTURING.get()) {
            Trace.markStep();
        }
    }

    /**
     * Runs operators this thread has recorded when more than {@code jitnn.trace.flushOperators}
     * wait, or their outputs take more than {@code jitnn.trace.flushBytes}, and an earlier backward
     * pass waits too (a loop that reads a value every step keeps its backward pass and optimiser
     * step in one plan). Called after each backward pass. With a step mark ({@link #markStep}) it
     * runs the operators up to the mark, whole steps, so each flush replays one plan and the
     * gradients never cross plans; without one, everything, once four times over a limit. Fetches
     * the one-element results it runs (losses, metrics), which a later run of the same plan would
     * otherwise reuse the buffers of, and the results the operators left waiting read. Does nothing
     * while capturing or on the reference backend, which runs each operator as it is recorded.
     */
    public static void flushIfLong() {
        if (Trace.backwardRecorded() < 2 || CAPTURING.get()) {
            return;
        }
        JitnnConfig c = JitnnConfig.current();
        long operators = c.get(JitnnConfig.TRACE_FLUSH_OPERATORS);
        long bytes = c.get(JitnnConfig.TRACE_FLUSH_BYTES);
        int mark = Trace.stepMark();
        boolean steps = mark > 0 && mark < Trace.size();
        long factor = steps ? 1 : 4;
        boolean many = operators > 0 && Trace.size() > operators * factor;
        boolean large = bytes > 0 && Trace.bytes() > bytes * factor;
        if (!(many || large)) {
            return;
        }
        if (!steps) {
            sync(scalars(Trace.pending(), null));
            return;
        }
        java.util.Set<Storage> later = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        int sinceMark = Trace.steps()[1];
        List<Node> pending = Trace.drain();
        List<Node> prefix = pending.subList(0, mark);
        List<Node> rest = pending.subList(mark, pending.size());
        for (Node n : rest) {
            for (Tensor t : n.inputs) {
                later.add(t.storage());
            }
        }
        // The operators after the mark are held back until the run is over: a value the run needs on the
        // host is fetched by ensureHost, which runs whatever is pending first.
        try {
            run(prefix, scalars(prefix, later));
        } finally {
            Trace.restore(rest, sinceMark, sinceMark, -1);
        }
    }

    /** The one-element non-persistent outputs of {@code nodes}, and those in {@code alsoWanted}. */
    private static Tensor[] scalars(List<Node> nodes, java.util.Set<Storage> alsoWanted) {
        List<Tensor> out = new java.util.ArrayList<>();
        java.util.Set<Storage> seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Node n : nodes) {
            for (Tensor t : n.outputs) {
                Storage s = t.storage();
                if (!s.persistent && (s.numel == 1 || alsoWanted != null && alsoWanted.contains(s)) && seen.add(s)) {
                    out.add(t);
                }
            }
        }
        return out.toArray(new Tensor[0]);
    }

    /** Runs everything recorded on this thread, fetching {@code wanted} to the host. */
    public static void sync(Tensor... wanted) {
        if (CAPTURING.get()) {
            throw new IllegalStateException("the code being captured reads a tensor, which would run the operators being captured");
        }
        run(Trace.drain(), wanted);
        for (Tensor t : wanted) {
            ensureHost(t.storage());
        }
    }

    private static void run(List<Node> nodes, Tensor[] wanted) {
        if (nodes.isEmpty()) {
            return;
        }
        java.util.Set<Storage> used = Storage.enter(nodes);
        try {
            if (backend() == Backend.CPU) {
                CpuExecutor.run(nodes, wanted);
            } else {
                TornadoExecutor.run(nodes, wanted);
            }
        } catch (RuntimeException e) {
            throw JitnnException.wrap("running " + nodes.size() + " operators on " + (backend() == Backend.CPU ? "the CPU backend" : Devices.name()), e);
        } finally {
            Storage.exit(used);
        }
        // the run finished without error: this thread computed these outputs (Storage.isSyncedHere)
        Thread self = Thread.currentThread();
        for (Node n : nodes) {
            for (Tensor o : n.outputs) {
                o.storage().syncedBy = self;
            }
        }
    }

    /**
     * Computes {@code t} and fetches it to the host, as {@link #sync}, but runs only the recorded
     * operators it depends on: the others stay recorded. Run here, their outputs would stay in this
     * plan's buffers, which the next execution of the same plan reuses before they are read.
     * Everything runs when an operator writes a storage the trace already used, as the order matters then.
     */
    public static void syncApart(Tensor t) {
        List<Node> nodes = new java.util.ArrayList<>(Trace.pending());
        java.util.Set<Storage> seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Node n : nodes) {
            for (Tensor in : n.inputs) {
                seen.add(in.storage());
            }
            for (Tensor o : n.outputs) {
                if (o.storage().isPersistent() || !seen.add(o.storage())) {
                    sync(t);
                    return;
                }
            }
        }
        java.util.Set<Storage> needed = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        needed.add(t.storage());
        java.util.ArrayDeque<Node> run = new java.util.ArrayDeque<>();
        java.util.ArrayDeque<Node> rest = new java.util.ArrayDeque<>();
        java.util.Set<Storage> readLater = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        List<Tensor> wanted = new java.util.ArrayList<>(List.of(t));
        int[] steps = Trace.steps();
        int mark = steps[2] < 0 ? -1 : 0;
        for (int i = nodes.size() - 1; i >= 0; i--) {
            Node n = nodes.get(i);
            boolean runs = false;
            for (Tensor o : n.outputs) {
                runs |= needed.contains(o.storage());
            }
            (runs ? run : rest).addFirst(n);
            if (!runs && i < steps[2]) {
                mark++;
            }
            for (Tensor in : n.inputs) {
                (runs ? needed : readLater).add(in.storage());
            }
            if (runs) {
                for (Tensor o : n.outputs) {
                    if (readLater.contains(o.storage())) {
                        wanted.add(o);
                    }
                }
            }
        }
        if (rest.isEmpty() || CAPTURING.get()) {
            sync(t);
            return;
        }
        Trace.drain();
        run.forEach(Trace::record);
        try {
            sync(wanted.toArray(new Tensor[0]));
        } finally {
            // the backward passes and the step mark still count, or a long loop would never be flushed
            Trace.restore(new java.util.ArrayList<>(rest), steps[0], steps[1], mark);
        }
    }

    /**
     * Runs {@code body} and returns the operators it recorded on this thread without running them
     * (anything recorded before is run first), on either backend. For tools that inspect, replay
     * or export a model's operators, such as the kernel benchmark and the ONNX export; the returned
     * operators' outputs are never computed, and reading a tensor inside {@code body} is an error.
     */
    public static List<Node> capture(Runnable body) {
        sync();
        CAPTURING.set(Boolean.TRUE);
        try {
            body.run();
            return Trace.drain();
        } finally {
            CAPTURING.set(Boolean.FALSE);
            Trace.drain();
        }
    }

    /**
     * The CPU backend's counters so far, per operator name: {@code [calls, nanoseconds, calls that
     * ran the reference implementation, calls that ran on the host's OpenCL device]}; the times only
     * with {@code -Djitnn.cpu.stats=true}, which also prints the table at exit.
     */
    public static java.util.Map<String, long[]> cpuStats() {
        return CpuExecutor.stats();
    }

    /** The device plans run on unless a thread picks another ({@link Devices#plansDevice}). */
    public static String device() {
        return Devices.plansDevice();
    }

    /**
     * The OpenCL device on the host CPU ({@code <driver>:<device>}) where the CPU backend runs the
     * operators it has no kernel for, or null when there is none (no TornadoVM runtime, no OpenCL CPU
     * driver, {@code -Djitnn.cpu.opencl=off}); those operators then run their reference.
     */
    public static String cpuOpenClDevice() {
        return Devices.hostOpenCl();
    }

    /**
     * The CPU backend's operators by time since the last call (as printed at exit with
     * {@code jitnn.cpu.stats}), then starts counting again; empty when nothing ran.
     */
    public static String cpuReport() {
        return CpuExecutor.drainReport();
    }

    /** Number of operators recorded and not yet run on this thread. */
    public static int pending() {
        return Trace.size();
    }

    static void ensureHost(Storage s) {
        if (s.dropped) {
            throw new IllegalStateException("tensor data is gone: the tensor was released (Tensor.release or close)");
        }
        if (s.stale) {
            throw new IllegalStateException("tensor data is gone: its buffer was reused, by a later execution of the same trace or by a later "
                    + "tensor of the same trace once nothing needed it; pass the tensor to the sync that runs it (JitnnRuntime.sync(t), t.item()) or read it before "
                    + "the next step");
        }
        if (s.hostValid) {
            return;
        }
        if (Trace.size() > 0) {
            sync();
            if (s.hostValid) {
                return;
            }
        }
        PlanRunner.fetch(s);
    }

    /**
     * Plans compiled, replayed and reused for released storages on this JVM so far, and the replays
     * that skipped the rewrite (a trace remembered, {@code jitnn.plan.memo}):
     * {@code [compiles, replays, reuses, remembered]}.
     */
    public static long[] planStats() {
        return TornadoExecutor.isLoaded() ? Telemetry.stats() : new long[4];
    }

    /**
     * Starts recording a timeline of plan executions for {@link #stopTrace}. Needs
     * {@code -Djitnn.profile=true} (TornadoVM's profiler gives each kernel's device time) and, on
     * CUDA, {@code -Djitnn.cudaGraph=false} (a CUDA graph reports one time for all its kernels).
     */
    public static void startTrace() {
        if (!JitnnConfig.current().get(JitnnConfig.PROFILE)) {
            throw new IllegalStateException("a timeline needs -Djitnn.profile=true (and -Djitnn.cudaGraph=false on CUDA)");
        }
        Telemetry.traceStart();
        tracing = true;
    }

    private static volatile boolean tracing;

    static {
        // TornadoVM's cuDNN provider reads this property when it picks algorithms
        if (JitnnConfig.current().get(JitnnConfig.DETERMINISTIC)) {
            System.setProperty("tornado.cudnn.deterministic", "true");
        }
    }

    /**
     * Run-to-run reproducible results ({@code -Djitnn.deterministic=true}), as PyTorch's
     * {@code use_deterministic_algorithms}: jitNN's own kernels are deterministic already (no
     * atomics; split reductions sum in a fixed order); this also stops autotuning from measuring
     * (choices follow the rules or the saved decisions, never the timings of this run) and asks
     * cuDNN for deterministic algorithms only. Same device, same library versions, same inputs:
     * the same bits.
     */
    public static void setDeterministic(boolean on) {
        JitnnConfig.change(JitnnConfig.DETERMINISTIC, on);
        System.setProperty("tornado.cudnn.deterministic", Boolean.toString(on));
    }

    /** Whether deterministic kernels were asked for ({@link #setDeterministic}). */
    public static boolean deterministic() {
        return JitnnConfig.current().get(JitnnConfig.DETERMINISTIC);
    }

    /**
     * Stops recording and writes the timeline as Chrome trace events (JSON), for Perfetto
     * (ui.perfetto.dev) or chrome://tracing. Thread "host": every plan execution, from the call to
     * its end (the first one compiles); thread "device": every kernel's device time, in launch order,
     * laid back to back from the start of its execution (TornadoVM reports durations only); thread
     * "ranges": the spans opened with {@link #traceRange}.
     */
    public static void stopTrace(java.nio.file.Path file) throws java.io.IOException {
        tracing = false;
        List<String> events = new java.util.ArrayList<>(Telemetry.traceStop());
        events.add(0, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"ranges\"}}");
        events.add(1, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"host: plan executions\"}}");
        events.add(2, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"device: kernels\"}}");
        events.add(3, "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"args\":{\"name\":\"jitNN\"}}");
        java.nio.file.Files.writeString(file, "{\"traceEvents\":[\n" + String.join(",\n", events) + "\n],\"displayTimeUnit\":\"ms\"}\n");
    }

    /**
     * A named span on the timeline (thread "ranges"), for example one training step, while
     * recording; nothing otherwise. Close it (try-with-resources) where the span ends.
     */
    public static AutoCloseable traceRange(String name) {
        if (!tracing) {
            return () -> {
            };
        }
        long start = System.nanoTime();
        return () -> Telemetry.traceEvent(String.format(java.util.Locale.ROOT, "{\"name\":\"%s\",\"cat\":\"range\",\"ph\":\"X\",\"ts\":%.3f,\"dur\":%.3f,\"pid\":1,\"tid\":0}",
                name.replace("\"", "'"), (start - Telemetry.traceOrigin()) / 1e3, (System.nanoTime() - start) / 1e3));
    }

    /**
     * Device memory for intermediates (activations, gradients and other temporaries, after buffer
     * reuse) of the last plan that ran, in bytes; 0 on the reference backend.
     */
    public static long lastIntermediateBytes() {
        return TornadoExecutor.isLoaded() ? Telemetry.lastIntermediateBytes() : 0;
    }

    /**
     * With {@code -Djitnn.profile=true}: {@code [device kernel ns, TornadoVM total ns]} of the
     * last plan execution, from TornadoVM's profiler. Zeros otherwise.
     */
    public static long[] lastProfile() {
        return TornadoExecutor.isLoaded() ? Telemetry.lastProfile() : new long[2];
    }

    /**
     * With -Djitnn.profile=true: device time per operator task ("op#k", k-th task of the operator)
     * as [launches, nanoseconds], accumulated since the last call (which resets it).
     */
    public static java.util.Map<String, long[]> kernelBreakdown() {
        return Telemetry.kernelBreakdown();
    }

    /**
     * Makes room for at least {@code plans} more compiled plans in the plan cache (per concurrency
     * slot), beyond {@code jitnn.plan.cache}: for callers that cycle through many shapes, as shape
     * buckets do, so their plans are not evicted and compiled again.
     */
    public static void reservePlans(int plans) {
        PlanCache.RESERVED.addAndGet(Math.max(0, plans));
    }

    /**
     * Cumulative nanoseconds spent in jitNN's executor outside TornadoVM ({@code [0]}, tracing
     * excluded) and inside {@code TornadoExecutionPlan.execute()} ({@code [1]}).
     */
    public static long[] timeSplit() {
        return TornadoExecutor.isLoaded() ? Telemetry.timeSplit() : new long[2];
    }

    private static volatile java.io.PrintStream kernelSink = initialKernelSink();

    private static java.io.PrintStream initialKernelSink() {
        String p = JitnnConfig.current().get(JitnnConfig.PRINT_KERNELS).trim();
        if (p.isEmpty() || p.equals("false")) {
            return null;
        }
        if (p.equals("true")) {
            return System.out;
        }
        try {
            return new java.io.PrintStream(new java.io.FileOutputStream(p, true), true);
        } catch (java.io.FileNotFoundException e) {
            throw new IllegalArgumentException("jitnn.printKernels: cannot write " + p, e);
        }
    }

    /**
     * Prints every plan compiled from now on to {@code out} (null stops): the plan's operators with
     * their shapes and task counts, then the CUDA, OpenCL or Metal source TornadoVM generates for
     * each kernel, on the plan's first run. Plans already compiled are not printed again; call
     * {@link #reset()} first to recompile them. {@code -Djitnn.printKernels=true} (standard output)
     * or {@code =<file>} turns it on at start-up.
     *
     * <p>While a plan is compiled, standard output is redirected to collect TornadoVM's dump;
     * other threads' output in that window goes into the dump.
     */
    public static void printKernels(java.io.PrintStream out) {
        kernelSink = out;
    }

    static java.io.PrintStream kernelSink() {
        return kernelSink;
    }

    /**
     * Totals over every plan execution so far: {@code [executions, kernel launches, library calls,
     * bytes]}, the bytes being what the operators read and write at least (each input and output
     * tensor once: a lower bound on device-memory traffic that fusion lowers). Differences between
     * two calls give a step's counts.
     */
    public static long[] trafficStats() {
        return TornadoExecutor.isLoaded() ? Telemetry.trafficStats() : new long[4];
    }

    /**
     * Host-device traffic of this JVM's plans so far: [fetches to the host, elements fetched,
     * re-uploads of persistent storages written by another plan, elements re-uploaded, input
     * copies, elements copied, outputs copied to the host within a plan's execution, their elements].
     */
    public static long[] transferStats() {
        return TornadoExecutor.isLoaded() ? Telemetry.transferStats() : new long[8];
    }

    /** Closes every cached compiled plan, first saving persistent storages to the host. */
    public static void reset() {
        sync();
        if (TornadoExecutor.isLoaded()) {
            PlanCache.closeAll();
        }
    }
}
