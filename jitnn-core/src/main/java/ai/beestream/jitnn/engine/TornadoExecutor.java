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

import static ai.beestream.jitnn.engine.PlanMemo.*;
import static ai.beestream.jitnn.engine.Telemetry.*;
import static ai.beestream.jitnn.engine.PlanCompiler.*;
import static ai.beestream.jitnn.engine.PlanCache.*;
import static ai.beestream.jitnn.engine.PlanRecovery.*;
import static ai.beestream.jitnn.engine.PlanRunner.*;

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
 * Compiles a trace into one TornadoVM task graph and runs it.
 *
 * <p>Storages in a trace fall into three kinds. <b>Persistent</b> storages (parameters, optimiser
 * state) are uploaded once and stay on the device; they move between compiled traces only when
 * another trace needs them. <b>Inputs</b> are host data created since the last execution; each
 * execution copies them into the plan's own input arrays and uploads them. <b>Intermediates</b>
 * are produced on the device and fetched only when someone reads them.
 *
 * <p>Compiled plans are cached by the trace's structure (operators, attributes, shapes and which
 * persistent storages it uses), so the second and later training steps replay a plan instead of
 * compiling one. A plan whose persistent storages were all released (their model was closed) is
 * reused by a trace of the same structure over other persistent storages, such as the same model
 * loaded again: their contents are copied into the plan's buffers and uploaded, and nothing is
 * compiled.
 *
 * <p>This class runs a trace from end to end; the parts live in package-private classes:
 * {@link TraceLayout} (slots, kinds, buffer reuse, cache key), {@link PlanMemo} (the replay fast
 * path), {@link PlanCache} (cached plans, reuse, eviction, closing), {@link PlanCompiler} (task
 * graphs), {@link PlanRunner} (binding, staging, execution, fetching), {@link PlanRecovery}
 * (failed plans) and {@link Telemetry} (counters, profiles, timeline).
 */
final class TornadoExecutor {


    static final int CACHE_SIZE = JitnnConfig.current().get(JitnnConfig.PLAN_CACHE);
    /**
     * Small plans kept apart from CACHE_SIZE ({@code jitnn.plan.cache.small}), and the bytes of buffers up to which a plan is small.
     * Not final so that tests can lower them (read and changed under {@code Storage.LOCK}).
     */
    static int CACHE_SMALL = JitnnConfig.current().get(JitnnConfig.PLAN_CACHE_SMALL);
    static long CACHE_SMALL_BYTES = JitnnConfig.current().get(JitnnConfig.PLAN_CACHE_SMALL_BYTES);
    static final boolean VERBOSE = JitnnConfig.current().get(JitnnConfig.VERBOSE);
    /** Host inputs at least this large that are read again become persistent device storage. */
    static final long PROMOTE_BYTES = JitnnConfig.current().get(JitnnConfig.PROMOTE_INPUT_BYTES);
    /** Prints the cache key of every compiled plan (to find what makes a trace recompile). */
    static final boolean DEBUG_KEYS = JitnnConfig.current().get(JitnnConfig.DEBUG_KEYS);
    static final boolean PROFILE = JitnnConfig.current().get(JitnnConfig.PROFILE);
    /**
     * Tasks per TornadoVM task graph before the trace is split into a chain of graphs, when
     * {@code jitnn.graph.maxTasks} is set or CUDA graphs are off ({@link PlanCompiler#maxTasks}). A
     * graph's high-level bytecode buffer is 8 KiB and a task takes 15 + 5 bytes per argument (jitNN
     * kernels take up to 19), next to the transfer declarations: 40 tasks stays inside it.
     */
    static final int MAX_TASKS = JitnnConfig.current().get(JitnnConfig.GRAPH_MAX_TASKS);
    /** Whether {@code jitnn.graph.maxTasks} was set; if not, CUDA graphs are longer ({@link PlanCompiler#maxTasks}). */
    static final boolean MAX_TASKS_SET = JitnnConfig.current().isSet(JitnnConfig.GRAPH_MAX_TASKS);
    /** Reuse dead intermediates' buffers within a compiled trace (default on). */
    static final boolean REUSE = JitnnConfig.current().get(JitnnConfig.REUSE_BUFFERS);
    /**
     * Reuse only buffers of exactly an intermediate's size ({@code -Djitnn.reuseBuffers.exact}): {@code auto}
     * (the default) on Metal with MLX, {@code true} always, {@code false} never.
     */
    static final String EXACT_REUSE = JitnnConfig.current().get(JitnnConfig.REUSE_BUFFERS_EXACT);
    /** On CUDA, capture each plan as a CUDA graph and replay it (default on). */
    static final boolean CUDA_GRAPH = JitnnConfig.current().get(JitnnConfig.CUDA_GRAPH);
    /** Inputs from this size are uploaded by {@link CudaUpload} on CUDA; 0: none. */
    static final long OVERLAP_UPLOAD_BYTES = JitnnConfig.current().get(JitnnConfig.OVERLAP_UPLOAD_BYTES);
    /**
     * Ask TornadoVM to share kernels across array sizes (default on): a new batch or sequence size
     * then reuses the kernels compiled for earlier sizes instead of compiling every one again.
     */
    static final boolean DYNAMIC_SHAPES = JitnnConfig.current().get(JitnnConfig.DYNAMIC_SHAPES);
    /**
     * Keep values a plan hands to its own next execution on the device (default on): an input that
     * is an output of the plan's previous execution (a gradient accumulated over steps) is copied
     * across on the device at the end of each execution, instead of being fetched to the host and
     * uploaded again. The plan is compiled once more when such an input is first seen.
     */
    static final boolean CARRY = JitnnConfig.current().get(JitnnConfig.PLAN_CARRY);
    /** Requested outputs are copied to the host within the plan's execution (PlanCompiler; default on). */
    static final boolean RESULTS_IN_PLAN = JitnnConfig.current().get(JitnnConfig.PLAN_RESULTS);
    static volatile boolean loaded;

    private TornadoExecutor() {
    }

    static boolean isLoaded() {
        return loaded;
    }

    /**
     * The executor's lock: plan cache, storage bookkeeping and counters. It is released while
     * TornadoVM runs a plan, so threads in different slots, or on different devices, run their plans
     * at the same time. A plan that writes persistent storages marks them ({@link Storage#writer})
     * first; other threads wait on {@link #WRITTEN} before touching a marked storage.
     */
    static final java.util.concurrent.locks.ReentrantLock LOCK = Storage.LOCK;
    static final java.util.concurrent.locks.Condition WRITTEN = Storage.WRITTEN;

    /**
     * Concurrent executions ({@code -Djitnn.concurrency}, default 1): threads are spread over this
     * many slots, each with its own compiled plans and device buffers ({@link SharedWeights}: but one copy of the weights), so up
     * to this many threads run plans on the device at once. Threads of the same slot and device take
     * turns; threads on different devices (data-parallel ranks) do not wait for each other.
     */
    static final int SLOTS = Math.max(1, JitnnConfig.current().get(JitnnConfig.CONCURRENCY));
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.locks.ReentrantLock> SLOT_LOCKS = new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.atomic.AtomicInteger NEXT_SLOT = new java.util.concurrent.atomic.AtomicInteger();
    static final ThreadLocal<Integer> SLOT = ThreadLocal.withInitial(() -> NEXT_SLOT.getAndIncrement() % SLOTS);

    static void run(List<Node> recorded, Tensor[] wanted) {
        int slot = SLOT.get();
        java.util.concurrent.locks.ReentrantLock slotLock = SLOT_LOCKS.computeIfAbsent(Devices.key() + "#" + slot, k -> new java.util.concurrent.locks.ReentrantLock());
        slotLock.lock();
        try {
            LOCK.lock();
            try {
                runLocked(recorded, wanted, slot);
            } finally {
                // the signature's storages are not kept past the trace (weights of a closed model, inputs)
                Signed sg = MEMO ? SIGNED.get() : null;
                if (sg != null) {
                    Arrays.fill(sg.locals, null);
                }
                SharedWeights.traceDone();
                LOCK.unlock();
            }
        } finally {
            slotLock.unlock();
        }
        if (Autotune.enabled()) {
            // choices met in this plan's compile are measured now, with no lock held
            Autotune.tunePending();
        }
    }

    /**
     * {@link PlanCompiler#compile} without holding the lock, so ranks on other devices (and other
     * slots) record, bind and fetch meanwhile: building the task graphs (TornadoVM sketches every
     * task) is the longest host work of a first run. The only shared state compiling changes, the
     * host arrays of the persistent storages it binds, is allocated first, under the lock; this
     * thread's slot lock keeps the plan's slot to itself.
     */
    static CompiledTrace compileUnlocked(String k, TraceLayout layout, int[] carry) {
        for (int i = 0; i < layout.slots().size(); i++) {
            if (layout.kinds()[i] == CompiledTrace.PERSISTENT) {
                layout.slots().get(i).allocate();
            }
        }
        while (true) {
            // a plan that carries values replaces one that may own the weights and is closed next: it takes copies of its own
            SharedWeights.Claim claim = carry == null ? SharedWeights.claim(layout) : null;
            CompiledTrace ct = null;
            boolean usable = true;
            int holds = LOCK.getHoldCount();
            for (int h = 0; h < holds; h++) {
                LOCK.unlock();
            }
            try {
                ct = compile(k, layout, carry, claim == null ? null : claim.from);
            } finally {
                for (int h = 0; h < holds; h++) {
                    LOCK.lock();
                }
                if (claim != null) {
                    usable = SharedWeights.compiled(claim, ct);
                }
            }
            if (usable) {
                return ct;
            }
            // a plan whose weights it was to read was closed meanwhile
            closeQuietly(ct);
        }
    }

    static void runLocked(List<Node> recorded, Tensor[] wanted, int slot) {
        long start = System.nanoTime();
        long before = executeNanos;
        loaded = true;
        String slotTag = SLOTS > 1 ? "S" + slot + "|" : "";
        String nativeTag = Native.keyTag();
        String global = null;
        int hash = 0;
        Signed sg = MEMO ? SIGNED.get() : null;
        if (MEMO && signature(sg, recorded, wanted)) {
            global = Devices.key() + '|' + slotTag + nativeTag + Autotune.keyTag();
            hash = memoHash(sg);
            if (replay(sg, hash, global, recorded, wanted)) {
                hostNanos += System.nanoTime() - start - (executeNanos - before);
                return;
            }
        }
        List<Node> nodes = TracePass.applyAll(recorded, wanted);
        String prefix = Devices.key() + '|' + slotTag + nativeTag + Autotune.keyTag();
        TraceLayout layout = TraceLayout.of(nodes, wanted, prefix);
        List<Storage> slots = layout.slots();
        boolean[] written = layout.written();
        String structure = layout.structure();
        String k = structure + "|P" + layout.ids();
        CompiledTrace ct = CACHE.get(k);
        // remembered only once the rewrite has given the same plan twice: the first calls of a model
        // fold weights (batch norm, channels-last copies) that later calls take from the caches
        boolean stable = ct != null;
        if (ct == null && (ct = reuse(structure, slots, layout.kinds())) != null) {
            CACHE.remove(ct.key);
            ct.key = k;
            CACHE.put(k, ct);
            reuses++;
        } else if (ct == null) {
            if (DEBUG_KEYS) {
                System.err.println("[jitnn] key " + k);
            }
            ct = compileUnlocked(k, layout, null);
            ct.structure = structure;
            BY_STRUCTURE.computeIfAbsent(structure, x -> new ArrayList<>()).add(ct);
            CACHE.put(k, ct);
            compiles++;
        } else {
            replays++;
        }
        CompiledTrace replaced = null;
        if (ct.seenCarry != null && ct.carry == null) {
            // inputs of this plan were outputs of its previous execution (gradients accumulated over
            // steps): compile it once more to copy them across on the device; the old plan, which
            // still holds them, is closed once the new one has read them
            replaced = ct;
            stable = false;
            // still holds the carried values: not evicted while the lock is released to compile
            replaced.busy = true;
            try {
                ct = compileUnlocked(k, layout, replaced.seenCarry.clone());
            } finally {
                replaced.busy = false;
                WRITTEN.signalAll();
            }
            if (VERBOSE) {
                System.err.printf("[jitnn] %s replaces %s: %d input(s) carried on the device from the previous execution%n", ct.name, replaced.name,
                        Arrays.stream(ct.carry).filter(j -> j >= 0).count());
            }
            ct.structure = structure;
            BY_STRUCTURE.computeIfAbsent(structure, x -> new ArrayList<>()).add(ct);
            CACHE.put(k, ct);
            compiles++;
        }
        ct.lastUsed = ++executionsTotal;
        Telemetry.LAST.get()[2] = ct.intermediateBytes;
        evictIdle(ct);
        CompiledTrace ran = executeRecovering(ct, layout, slotTag, nativeTag, replaced);
        if (ran != ct) {
            stable = false;
            ct = ran;
        }
        for (Node n : nodes) {
            n.executed = true;
        }
        for (Node n : recorded) {
            n.executed = true;
        }
        for (int i = 0; i < slots.size(); i++) {
            if (written[i]) {
                slots.get(i).version++;
            }
        }
        for (Tensor t : wanted) {
            Storage s = t.storage();
            if (!s.hostValid && layout.slotOf().containsKey(s)) {
                fetch(s);
            }
        }
        if (global != null && stable) {
            remember(sg, hash, global, k, ct, slots, written, recorded.size());
        }
        hostNanos += System.nanoTime() - start - (executeNanos - before);
    }

    static int add(List<Storage> slots, Storage s) {
        slots.add(s);
        return slots.size() - 1;
    }
}
