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

import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;

/** One trace structure compiled into a TornadoVM execution plan, replayed on every cache hit. */
final class CompiledTrace {

    static final int PERSISTENT = 0;
    static final int INPUT = 1;
    static final int INTERMEDIATE = 2;

    String key;
    /** The key without the identities of the persistent storages (see TornadoExecutor's plan reuse). */
    String structure;
    boolean closed;
    /** Being run by a thread that released the executor's lock: not closed, evicted or reused meanwhile. */
    volatile boolean busy;
    /** Picked by a thread that is preparing or running it, perhaps waiting with the lock released: not closed or evicted meanwhile. */
    boolean starting;
    /** {@link PlanCache#close} has released it ({@link #closed} alone: only taken out of the indexes). */
    boolean released;
    /** Per slot, the plan whose device copy of a weight this plan reads (null: its own); null when there is none ({@link SharedWeights}). */
    CompiledTrace[] sharedFrom;
    /** The plans that read this plan's device copies of weights: closed before it. */
    final java.util.List<CompiledTrace> readers = new java.util.ArrayList<>();
    /** Compilations in progress of plans that will read this plan's device copies. */
    int holds;
    /** The task graph that holds each device copy other plans may read (by array). */
    java.util.Map<Object, uk.ac.manchester.tornado.api.ImmutableTaskGraph> graphOf = java.util.Map.of();
    /** The vendor libraries its library tasks call (none for a plan of jitNN kernels only). */
    java.util.Set<String> libraries = java.util.Set.of();
    /** Kernel tasks, library-call tasks, and the bytes its operators read and write at least ({@link TornadoExecutor#tensorBytes}). */
    int kernels;
    int libraryCalls;
    long tensorBytes;
    /** The autotuned choices its operators asked for (closed once they are measured). */
    java.util.Set<String> choices = java.util.Set.of();
    final String name;
    final int[] kinds;
    final Object[] arrays;
    final boolean[] written;
    /** Per slot, the storage the slot is currently bound to (persistent: fixed). */
    final Storage[] bound;
    final int tasks;
    /** TornadoVM task graphs the plan is cut into (each its own CUDA graph launch). */
    int graphs;

    /** Per slot: an intermediate whose buffer is reused inside the trace (stale after execution). */
    boolean[] recyclable;
    long intermediateBytes;
    /** Bytes of the plan's buffers: its intermediates, its inputs and its copies of persistent storages. */
    long heldBytes;
    /** The arrays some task of the plan reads or writes (identity): only these have device copies. */
    java.util.Set<Object> deviceArrays;
    /** TornadoExecutor's execution count at this plan's latest execution (idle eviction). */
    long lastUsed;
    /**
     * Per input slot, the intermediate slot whose value the plan copies into it on the device at the
     * end of each execution, for the next one to read (-1: the input comes from the host); null when
     * the plan was compiled without carried values.
     */
    int[] carry;
    /** Per input slot, the intermediate slot of the previous execution it was seen to read (-1: none); null when none was seen. */
    int[] seenCarry;
    /**
     * Per slot: an intermediate the plan copies to its host array at the end of every execution (requested
     * when it was compiled), so it is host-valid once the plan has run; null when there is none.
     */
    boolean[] toHost;
    /** Per input slot, how {@link CudaUpload} uploads it after the first execution (null: the plan does); null when there is none. */
    CudaUpload.Target[] uploads;

    /** "graph.task" keys of the profiler log and the operator each task belongs to (profiling only). */
    java.util.Map<String, String> taskLabels;
    java.util.Map<String, long[]> profileTotals = new java.util.HashMap<>();
    /** Per task id: [launches, device ns] in the profiler log so far (for the timeline). */
    java.util.Map<String, long[]> taskTotals = new java.util.HashMap<>();

    /** With kernel printing on: the operator listing printed before the kernels on the first run. */
    String printHeader;

    TornadoExecutionPlan plan;
    TornadoExecutionResult last;
    long executions;
    long compileNanos;

    CompiledTrace(String key, String name, int[] kinds, Object[] arrays, boolean[] written, Storage[] bound, int tasks) {
        this.key = key;
        this.name = name;
        this.kinds = kinds;
        this.arrays = arrays;
        this.written = written;
        this.bound = bound;
        this.tasks = tasks;
    }
}
