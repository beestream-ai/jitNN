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
 */package ai.beestream.jitnn.engine;

import static ai.beestream.jitnn.engine.TornadoExecutor.*;
import static ai.beestream.jitnn.engine.PlanMemo.*;
import static ai.beestream.jitnn.engine.Telemetry.*;
import static ai.beestream.jitnn.engine.PlanCompiler.*;
import static ai.beestream.jitnn.engine.PlanCache.*;
import static ai.beestream.jitnn.engine.PlanRecovery.*;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.Tensor;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.exceptions.TornadoExecutionPlanException;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * Runs a compiled plan: binds the trace's storages to the plan's buffers, stages inputs, executes
 * with the executor's lock released, and fetches outputs on demand.
 */
final class PlanRunner {

    private PlanRunner() {
    }

    /** Waits (releasing {@link #LOCK}) until no other thread's plan is writing {@code s}. Called with LOCK held. */
    static void awaitWritten(Storage s, CompiledTrace self) {
        while (s.writer != null && s.writer != self) {
            WRITTEN.awaitUninterruptibly();
        }
    }

    static final Object PRINT_LOCK = new Object();

    /** The first run of a plan with kernel printing on: collects TornadoVM's source dump from standard output. */
    static TornadoExecutionResult executePrinting(CompiledTrace ct) {
        java.io.PrintStream sink = Engine.kernelSink();
        synchronized (PRINT_LOCK) {
            java.io.PrintStream stdout = System.out;
            java.io.ByteArrayOutputStream dump = new java.io.ByteArrayOutputStream();
            System.setOut(new java.io.PrintStream(dump, true));
            TornadoExecutionResult result;
            try {
                result = ct.plan.execute();
            } finally {
                System.setOut(stdout);
                ct.plan.withoutPrintKernel();
                String header = ct.printHeader;
                ct.printHeader = null;
                if (sink != null) {
                    sink.print(header);
                    sink.print(dump.toString());
                    sink.println("// ==== end of plan " + ct.name);
                    sink.flush();
                }
            }
            return result;
        }
    }

    /** The plan this thread executed last (Autotune times it again). */
    static final ThreadLocal<java.lang.ref.WeakReference<CompiledTrace>> LAST = new ThreadLocal<>();

    /**
     * Runs the plan this thread executed last {@code runs} more times, as it is (no recording, no
     * lookup), and returns the median seconds per execution: the device time of its kernels plus
     * the plan's launch. For Autotune, on its measurement plans.
     */
    static double timeLast(int runs) {
        java.lang.ref.WeakReference<CompiledTrace> ref = LAST.get();
        CompiledTrace ct = ref == null ? null : ref.get();
        if (ct == null || ct.closed) {
            throw new IllegalStateException("no plan to time: this thread's last plan was closed");
        }
        // marked as running, so no other thread closes it meanwhile
        LOCK.lock();
        try {
            ct.busy = true;
        } finally {
            LOCK.unlock();
        }
        double[] t = new double[runs];
        try {
            for (int r = -2; r < runs; r++) {
                long t0 = System.nanoTime();
                ct.plan.execute();
                if (r >= 0) {
                    t[r] = (System.nanoTime() - t0) / 1e9;
                }
            }
        } finally {
            LOCK.lock();
            try {
                ct.busy = false;
                WRITTEN.signalAll();
            } finally {
                LOCK.unlock();
            }
        }
        java.util.Arrays.sort(t);
        return t[runs / 2];
    }

    /**
     * A host copy into a plan's input buffer, made while the lock is released; without segments,
     * the upload of the plan's buffer {@code bytes} (a slot index) once the copies before it are made.
     * With {@code upload}, straight to the device instead, except on the first execution, in which the
     * plan uploads its buffer itself.
     */
    private record Copy(MemorySegment from, MemorySegment to, long bytes, CudaUpload.Target upload, Object array) {
        Copy(MemorySegment from, MemorySegment to, long bytes) {
            this(from, to, bytes, null, null);
        }

        void run(CompiledTrace ct) {
            if (upload != null && ct.executions > 0) {
                if (!upload.upload(from, bytes)) {
                    stage(from, to, bytes);
                    ct.plan.transferToDevice(array);
                }
            } else if (from == null) {
                ct.plan.transferToDevice(ct.arrays[(int) bytes]);
            } else {
                stage(from, to, bytes);
            }
        }
    }

    static void execute(CompiledTrace ct, List<Storage> slots) {
        ct.starting = true;
        try {
            executeStarted(ct, slots);
        } finally {
            ct.starting = false;
            WRITTEN.signalAll();
        }
    }

    private static void executeStarted(CompiledTrace ct, List<Storage> slots) {
        LAST.set(new java.lang.ref.WeakReference<>(ct));
        List<Copy> copies = new java.util.ArrayList<>();
        // persistent storages another thread's plan is writing are read or written only after it
        for (int i = 0; i < slots.size(); i++) {
            if (ct.kinds[i] == CompiledTrace.PERSISTENT) {
                awaitWritten(slots.get(i), ct);
            }
        }
        // Inputs first: an input may be an intermediate of this plan's previous execution, which
        // must be fetched before its slot is rebound below (unless the plan carries it on the device).
        for (int i = 0; i < slots.size(); i++) {
            if (ct.kinds[i] == CompiledTrace.INPUT) {
                Storage s = slots.get(i);
                int from = CARRY ? previousOutput(ct, s) : -1;
                boolean carried = ct.carry != null && ct.carry[i] >= 0;
                if (carried && from == ct.carry[i]) {
                    // the end of the previous execution copied it into this input's device buffer
                    continue;
                }
                if (from >= 0 && ct.carry == null) {
                    if (ct.seenCarry == null) {
                        ct.seenCarry = new int[slots.size()];
                        Arrays.fill(ct.seenCarry, -1);
                    }
                    ct.seenCarry[i] = from;
                }
                Engine.ensureHost(s);
                transfers[4]++;
                transfers[5] += s.numel;
                TornadoNativeArray to = (TornadoNativeArray) ct.arrays[i];
                CudaUpload.Target upload = ct.uploads == null ? null : ct.uploads[i];
                // copied into the plan's buffer once the lock is released, just before the plan runs
                if (s.array == null && s.heap != null) {
                    // a shared Java array (Tensor.wrap): one copy, straight into the plan's buffer
                    MemorySegment heap = s.heap instanceof float[] f ? MemorySegment.ofArray(f) : MemorySegment.ofArray((int[]) s.heap);
                    copies.add(new Copy(heap, to.getSegment(), (long) s.numel * 4, upload, to));
                } else if (s.array != to || upload != null) {
                    TornadoNativeArray own = (TornadoNativeArray) s.array;
                    copies.add(new Copy(own.getSegment(), to.getSegment(), Math.min(own.getNumBytesOfSegment(), to.getNumBytesOfSegment()), upload, to));
                }
                if (carried && ct.executions > 0) {
                    // a carried input is uploaded on the first execution only: another value is sent
                    // now, once it has been copied into the plan's buffer (transferToDevice copies at once)
                    copies.add(new Copy(null, null, i));
                }
            }
        }
        // A fetch from this plan (another thread reading an output) finishes before the slots are
        // rebound: a fetched output is then host-valid and detached below, before this execution
        // reuses its buffer. The lock is held from here until the plan is marked busy.
        // Weights are brought up to date last, so that no other plan changes them in between.
        boolean captures = ct.executions == 0 && ct.cudaGraph;
        while (true) {
            if (!refresh(ct, slots) || !SharedWeights.refresh(ct, slots)) {
                continue;
            }
            if (!ct.busy && !(captures && PlanCache.closingFirst())) {
                break;
            }
            WRITTEN.awaitUninterruptibly();
        }
        for (int i = 0; i < slots.size(); i++) {
            if (ct.kinds[i] != CompiledTrace.INTERMEDIATE) {
                continue;
            }
            Storage s = slots.get(i);
            Storage previous = ct.bound[i];
            if (previous != null && previous != s) {
                if (previous.dropped) {
                    // released by the user: nothing to keep
                } else if (previous.hostValid) {
                    if (previous.array == ct.arrays[i]) {
                        // Keep the host copy the user may still read: detach it from the plan's array,
                        // into a pooled array that returns when the tensor is released or collected.
                        TornadoNativeArray own = HostPool.take(previous.dtype, previous.numel);
                        copy((TornadoNativeArray) previous.array, own);
                        previous.array = own;
                        previous.lease = HostPool.lease(previous, own);
                    }
                    // else detached when its execution ended (an output copied by the execution)
                } else {
                    previous.stale = true;
                }
                previous.boundTrace = null;
            }
            s.array = (TornadoNativeArray) ct.arrays[i];
            ct.bound[i] = s;
        }
        long t0 = System.nanoTime();
        boolean writes = false;
        for (boolean w : ct.written) {
            writes |= w;
        }
        long[] readVersions = null;
        if (ct.printHeader != null) {
            for (Copy c : copies) {
                c.run(ct);
            }
            ct.last = executePrinting(ct);
        } else {
            // The persistent storages this plan writes are marked: other threads wait for them
            // (awaitWritten) instead of for the lock, which is released while TornadoVM runs the plan,
            // so plans on other devices (data-parallel ranks, whose collectives wait for each
            // other) run at the same time.
            ct.busy = true;
            if (captures) {
                PlanCache.captureBegins();
            }
            if (writes) {
                for (int i = 0; i < slots.size(); i++) {
                    if (ct.written[i]) {
                        slots.get(i).writer = ct;
                    }
                }
            }
            // versions of the persistent storages this plan only reads: another thread's plan may
            // write one while the lock is released, and then this plan's copy is not the newest
            readVersions = new long[slots.size()];
            for (int i = 0; i < slots.size(); i++) {
                if (ct.kinds[i] == CompiledTrace.PERSISTENT && !ct.written[i]) {
                    readVersions[i] = slots.get(i).version;
                }
            }
            int holds = LOCK.getHoldCount();
            for (int h = 0; h < holds; h++) {
                LOCK.unlock();
            }
            try {
                for (Copy c : copies) {
                    c.run(ct);
                }
                ct.last = RunningPlans.execute(ct, ct.plan::execute);
            } finally {
                for (int h = 0; h < holds; h++) {
                    LOCK.lock();
                }
                ct.busy = false;
                if (captures) {
                    PlanCache.captureEnded();
                }
                if (writes) {
                    for (int i = 0; i < slots.size(); i++) {
                        if (slots.get(i).writer == ct) {
                            slots.get(i).writer = null;
                        }
                    }
                }
                // threads waiting for a plan to finish: writers, fetch() and closeAll()
                WRITTEN.signalAll();
            }
        }
        executeNanos += System.nanoTime() - t0;
        if (VERBOSE && ct.executions == 0) {
            String split = "";
            if (PROFILE) {
                // TornadoVM's per-task compile times: the compiler (Java to CUDA C, OpenCL C, MSL) and the driver (to binary)
                String log = ct.last.getProfilerResult().getProfileLog();
                // Java to kernel source: Graal's time on older TornadoVM, the TC compiler's on newer ones
                double front = (sumField(log, "TASK_COMPILE_GRAAL_TIME") + sumField(log, "TASK_COMPILE_TC_TIME")) / 1e6;
                split = String.format(" (compiler %.1f ms, driver %.1f ms)", front, sumField(log, "TASK_COMPILE_DRIVER_TIME") / 1e6);
            }
            System.err.printf("[jitnn] first execution of %s (kernel compilation): %.1f ms%s%n", ct.name, (System.nanoTime() - t0) / 1e6, split);
        }
        if (ct.executions == 0 && !ct.libraries.isEmpty()) {
            Native.proven(ct.libraries);
        }
        ct.executions++;
        TRAFFIC[0]++;
        TRAFFIC[1] += ct.kernels;
        TRAFFIC[2] += ct.libraryCalls;
        TRAFFIC[3] += ct.tensorBytes;
        if (PROFILE) {
            Telemetry.LAST.get()[0] = ct.last.getProfilerResult().getDeviceKernelTime();
            Telemetry.LAST.get()[1] = ct.last.getProfilerResult().getTotalTime();
            accumulate(ct, ct.last.getProfilerResult().getProfileLog());
            if (TRACE != null) {
                traceExecution(ct, ct.last.getProfilerResult().getProfileLog(), t0, System.nanoTime());
            }
        }
        for (int i = 0; i < slots.size(); i++) {
            Storage s = slots.get(i);
            if (ct.kinds[i] == CompiledTrace.PERSISTENT) {
                if (ct.written[i]) {
                    s.validOn.clear();
                    SharedWeights.changed(s);
                    s.hostValid = false;
                    s.validOn.add(ct);
                } else if (readVersions == null || s.version == readVersions[i]) {
                    s.validOn.add(ct);
                }
            } else if (ct.kinds[i] == CompiledTrace.INTERMEDIATE) {
                s.boundTrace = ct;
                s.boundExec = ct.executions;
                // copied to the host by the execution itself (PlanCompiler: requested outputs)
                s.hostValid = ct.toHost != null && ct.toHost[i];
                if (s.hostValid) {
                    transfers[6]++;
                    transfers[7] += s.numel;
                    // Detached now, under the lock, before the output is returned: readers take its host
                    // array without the lock (Tensor.toFloatArray), and another thread's replay of this plan
                    // writes the plan's array during its execution, with the lock released.
                    TornadoNativeArray own = HostPool.take(s.dtype, s.numel);
                    copy((TornadoNativeArray) ct.arrays[i], own);
                    s.array = own;
                    s.lease = HostPool.lease(s, own);
                }
                // A recycled buffer holds a later tensor's data now.
                s.stale = ct.recyclable != null && ct.recyclable[i];
            }
        }
    }

    /**
     * Brings the plan's own copies of weights up to date (on its first run, their host arrays, which it
     * uploads itself). False when the lock was released to wait, so that something may have changed:
     * call it again.
     */
    private static boolean refresh(CompiledTrace ct, List<Storage> slots) {
        for (int i = 0; i < slots.size(); i++) {
            Storage s = slots.get(i);
            if (ct.kinds[i] != CompiledTrace.PERSISTENT || SharedWeights.shared(ct, i)) {
                continue;
            }
            if (s.writer != null) {
                awaitWritten(s, ct);
                return false;
            }
            if (s.validOn.contains(ct)) {
                continue;
            }
            if (!s.hostValid) {
                fetch(s);
                return false;
            }
            if (ct.executions > 0) {
                transfers[2]++;
                transfers[3] += s.numel;
                ct.plan.transferToDevice(s.array);
                s.validOn.add(ct);
            }
        }
        return true;
    }

    static CompiledTrace idleCopy(Storage s) {
        for (CompiledTrace c : s.validOn) {
            if (!c.busy) {
                return c;
            }
        }
        return null;
    }

    /** Test hook: runs in {@link #fetch} without the lock, just before the copy to the host; null in use. */
    static volatile Runnable FETCH_HOOK;

    /**
     * Brings the newest device contents of {@code s} to its host array. The copy runs without the
     * lock, with the plan it reads from marked busy (not run, closed or evicted meanwhile), so ranks
     * on other devices are not held up by it; if a plan wrote {@code s} meanwhile, it is fetched
     * again.
     */
    static void fetch(Storage s) {
        LOCK.lock();
        try {
            while (true) {
                awaitWritten(s, null);
                if (s.hostValid) {
                    return;
                }
                CompiledTrace ct;
                if (s.persistent) {
                    if (s.validOn.isEmpty()) {
                        throw new IllegalStateException("persistent storage " + s.id + " has no valid copy");
                    }
                    // a plan another thread is running is not read from: wait until one of the copies is idle
                    ct = idleCopy(s);
                } else {
                    ct = s.boundTrace;
                    if (ct == null || s.stale || ct.bound[indexOf(ct, s)] != s || s.boundExec != ct.executions) {
                        throw new IllegalStateException("tensor data was reused by a later execution of the same trace; "
                                + "copy what you need (toFloatArray) before the next step");
                    }
                    if (ct.busy) {
                        ct = null;
                    }
                }
                if (ct == null) {
                    WRITTEN.awaitUninterruptibly();
                    continue;
                }
                transfers[0]++;
                transfers[1] += s.numel;
                long version = s.version;
                TornadoNativeArray to = s.array;
                ct.busy = true;
                int holds = LOCK.getHoldCount();
                for (int h = 0; h < holds; h++) {
                    LOCK.unlock();
                }
                try {
                    Runnable hook = FETCH_HOOK;
                    if (hook != null) {
                        hook.run();
                    }
                    ct.last.transferToHost(to);
                } finally {
                    for (int h = 0; h < holds; h++) {
                        LOCK.lock();
                    }
                    ct.busy = false;
                    WRITTEN.signalAll();
                }
                if (s.version == version && s.writer == null && s.array == to && !s.hostValid) {
                    s.hostValid = true;
                    if (!s.persistent && to == ct.arrays[indexOf(ct, s)]) {
                        // Detached under the lock, as an output copied by its execution (execute): readers
                        // take the host array without the lock, and another thread's replay of this plan
                        // writes the plan's array (its execution, or its own fetch) with the lock released.
                        TornadoNativeArray own = HostPool.take(s.dtype, s.numel);
                        copy(to, own);
                        s.array = own;
                        s.lease = HostPool.lease(s, own);
                    }
                    return;
                }
                if (s.hostValid) {
                    return;
                }
            }
        } finally {
            LOCK.unlock();
        }
    }

    /**
     * The intermediate slot of {@code ct} that holds {@code s} from the plan's previous execution
     * (its buffer still has the value on the device), or -1.
     */
    static int previousOutput(CompiledTrace ct, Storage s) {
        if (s.boundTrace != ct || s.stale || s.boundExec != ct.executions) {
            return -1;
        }
        for (int j = 0; j < ct.bound.length; j++) {
            if (ct.bound[j] == s && ct.kinds[j] == CompiledTrace.INTERMEDIATE && (ct.recyclable == null || !ct.recyclable[j])) {
                return j;
            }
        }
        return -1;
    }

    static int indexOf(CompiledTrace ct, Storage s) {
        for (int i = 0; i < ct.bound.length; i++) {
            if (ct.bound[i] == s) {
                return i;
            }
        }
        return 0;
    }

    /** Inputs from this size are copied into a plan's buffer by several threads. */
    static final long PARALLEL_COPY_BYTES = JitnnConfig.current().get(JitnnConfig.PARALLEL_COPY_BYTES);
    /** The end of an upload smaller than this is copied by one thread. */
    private static final long MIN_PARALLEL_CHUNK = 1L << 20;
    static final int COPY_THREADS = Math.min(8, Runtime.getRuntime().availableProcessors());

    /**
     * Copies an input into a plan's buffer. One thread copied ResNet-50's [128, 3, 224, 224] FP32
     * image (77 MB) in 6.3 ms, 8% of the call; large inputs are split across the common pool, which
     * took as long as one thread at 1 MiB and 60% of its time at 2 MiB (128-core Arm server).
     */
    static void stage(MemorySegment from, MemorySegment to, long bytes) {
        if (bytes < PARALLEL_COPY_BYTES || COPY_THREADS < 2) {
            MemorySegment.copy(from, 0, to, 0, bytes);
            return;
        }
        copyParallel(from, to, bytes);
    }

    /** Copies {@code bytes} with up to {@link #COPY_THREADS} threads, whatever {@link #PARALLEL_COPY_BYTES} is. */
    static void copyParallel(MemorySegment from, MemorySegment to, long bytes) {
        if (bytes < MIN_PARALLEL_CHUNK || COPY_THREADS < 2) {
            MemorySegment.copy(from, 0, to, 0, bytes);
            return;
        }
        long chunk = ((bytes + COPY_THREADS - 1) / COPY_THREADS + 63) & ~63L;
        java.util.stream.IntStream.range(0, COPY_THREADS).parallel().forEach(c -> {
            long start = c * chunk;
            long end = Math.min(bytes, start + chunk);
            if (start < end) {
                MemorySegment.copy(from, start, to, start, end - start);
            }
        });
    }

    static void copy(TornadoNativeArray from, TornadoNativeArray to) {
        if (from == to) {
            return;
        }
        MemorySegment.copy(from.getSegment(), 0, to.getSegment(), 0, Math.min(from.getNumBytesOfSegment(), to.getNumBytesOfSegment()));
    }
}
