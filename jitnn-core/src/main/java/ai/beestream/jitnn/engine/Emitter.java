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

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.Tensor;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * What an operator sees while its device tasks are added to a task graph: the arrays bound to
 * its tensors, constant metadata arrays, and helpers for launch grids.
 */
public final class Emitter {

    /** Adds one task to the graph under the given task id. */
    @FunctionalInterface
    public interface TaskAdder {
        /** Adds the task to {@code graph} as {@code taskId}. */
        void add(TaskGraph graph, String taskId);
    }

    /** Work-group size for 1-D kernels and group reductions. Kernels assume this value. */
    public static final int LOCAL = 256;

    /**
     * One task of the plan. {@code join} pairs a task that starts work on a stream of its own
     * ({@code joinKind} 1, such as NCCL's started all-reduce) with the task that joins it back
     * ({@code joinKind} 2); null for ordinary tasks.
     */
    record Spec(String id, WorkerGrid grid, TaskAdder adder, int node, String join, int joinKind) {

        Spec(String id, WorkerGrid grid, TaskAdder adder, int node) {
            this(id, grid, adder, node, null, 0);
        }
    }

    /** Per join key, the task that joins the side work back (see {@link #libraryForked}). */
    final java.util.Map<String, TaskAdder> joins = new java.util.HashMap<>();

    private String graphName;
    private int node = -1;
    private Node current;
    /** The autotuned choices ({@link Autotune#choose}) this plan's operators asked for. */
    final java.util.Set<String> choices = new java.util.TreeSet<>();
    /** Per node, the arrays its tasks use (identity), in order of first use. */
    final List<List<Object>> uses = new ArrayList<>();

    /** The node whose tasks are being emitted, or null. */
    public Node node() {
        return current;
    }

    /** Starts recording the tasks and arrays of the next node. */
    void beginNode(Node n) {
        current = n;
        node++;
        uses.add(new ArrayList<>());
    }

    private <T> T use(T array) {
        if (node >= 0) {
            List<Object> u = uses.get(node);
            for (Object o : u) {
                if (o == array) {
                    return array;
                }
            }
            u.add(array);
        }
        return array;
    }
    private final Map<Storage, Object> arrays;
    final List<Spec> tasks = new ArrayList<>();
    final List<Object> constants = new ArrayList<>();
    final List<Object> scratch = new ArrayList<>();
    private final Map<String, IntArray> constantCache = new java.util.HashMap<>();

    private final java.util.Set<Storage> unread;

    Emitter(String graphName, IdentityHashMap<Storage, Object> arrays, java.util.Set<Storage> unread) {
        this.graphName = graphName;
        this.arrays = arrays;
        this.unread = unread;
    }

    /**
     * True when nothing reads {@code t} after this plan: an internal output (no user code holds it)
     * that no later operator of the trace consumes and that was not requested. An operator may then
     * leave it unwritten.
     */
    public boolean unread(Tensor t) {
        return unread.contains(t.storage());
    }

    /** The device array of FP32 tensor {@code t}, to pass to a kernel. */
    public FloatArray f32(Tensor t) {
        return use((FloatArray) arrays.get(t.storage()));
    }

    /** The device array of INT32 tensor {@code t}. */
    public IntArray i32(Tensor t) {
        return use((IntArray) arrays.get(t.storage()));
    }

    /** The device array of FP16 tensor {@code t}. */
    public uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray f16(Tensor t) {
        return use((uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray) arrays.get(t.storage()));
    }

    /** Q8_0 tensors: GGUF's 34-byte blocks of 32 values. */
    public uk.ac.manchester.tornado.api.types.arrays.ByteArray q8(Tensor t) {
        return use((uk.ac.manchester.tornado.api.types.arrays.ByteArray) arrays.get(t.storage()));
    }

    /** GGUF block-quantised tensors: their raw blocks. */
    public uk.ac.manchester.tornado.api.types.arrays.ByteArray blocks(Tensor t) {
        return use((uk.ac.manchester.tornado.api.types.arrays.ByteArray) arrays.get(t.storage()));
    }

    /** FP8 tensors: one byte per value. */
    public uk.ac.manchester.tornado.api.types.arrays.ByteArray fp8(Tensor t) {
        return use((uk.ac.manchester.tornado.api.types.arrays.ByteArray) arrays.get(t.storage()));
    }

    /** bfloat16 tensors are stored as their raw 16-bit patterns. */
    public uk.ac.manchester.tornado.api.types.arrays.ShortArray bf16(Tensor t) {
        return use((uk.ac.manchester.tornado.api.types.arrays.ShortArray) arrays.get(t.storage()));
    }

    /** A constant int array uploaded once with the graph (shape and stride metadata). */
    public IntArray constant(int... values) {
        String key = java.util.Arrays.toString(values);
        return use(constantCache.computeIfAbsent(key, k -> {
            IntArray a = IntArray.fromArray(values.length == 0 ? new int[] { 0 } : values);
            constants.add(a);
            return a;
        }));
    }

    private final Map<String, FloatArray> constantF32Cache = new java.util.HashMap<>();

    /** A constant float array uploaded once with the graph. */
    public FloatArray constantF32(float... values) {
        String key = java.util.Arrays.toString(values);
        return use(constantF32Cache.computeIfAbsent(key, k -> {
            FloatArray a = FloatArray.fromArray(values.length == 0 ? new float[] { 0 } : values);
            constants.add(a);
            return a;
        }));
    }

    private FloatArray dummy;

    /** A one-element array for optional array arguments that a kernel does not read. */
    public FloatArray dummyF32() {
        if (dummy == null) {
            dummy = new FloatArray(1);
            constants.add(dummy);
        }
        return use(dummy);
    }

    /** A device work buffer owned by the compiled plan (partial results between two passes). */
    public FloatArray scratch(int numel) {
        FloatArray a = new FloatArray(Math.max(numel, 1));
        scratch.add(a);
        return use(a);
    }

    private final java.util.Map<String, Object> shared = new java.util.HashMap<>();

    /**
     * A work buffer of exactly {@code numel} elements shared by every task of the plan that asks for
     * the same role and size: tasks run in order, so a buffer one operator fills and reads is free for
     * the next (the layout copies around library calls, which would otherwise take a buffer each).
     */
    public FloatArray sharedScratch(String role, int numel) {
        return use((FloatArray) shared.computeIfAbsent(role + ":f32:" + numel, k -> {
            FloatArray a = new FloatArray(Math.max(numel, 1));
            scratch.add(a);
            return a;
        }));
    }

    /** {@link #sharedScratch} for FP16 buffers. */
    public uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray sharedScratchF16(String role, int numel) {
        return use((uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray) shared.computeIfAbsent(role + ":f16:" + numel, k -> {
            var a = new uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray(Math.max(numel, 1));
            scratch.add(a);
            return a;
        }));
    }

    /** An FP16 device work buffer owned by the compiled plan. */
    public uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray scratchF16(int numel) {
        var a = new uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray(Math.max(numel, 1));
        scratch.add(a);
        return use(a);
    }

    /** An INT32 device work buffer owned by the compiled plan. */
    public uk.ac.manchester.tornado.api.types.arrays.IntArray scratchI32(int numel) {
        uk.ac.manchester.tornado.api.types.arrays.IntArray a = new uk.ac.manchester.tornado.api.types.arrays.IntArray(Math.max(numel, 1));
        scratch.add(a);
        return use(a);
    }

    /** True when the plan runs on Metal (simdgroup matrix kernels are available). */
    public boolean isMetal() {
        return Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.METAL;
    }

    /** Threads a work-group may have on the device the plan runs on. */
    public int maxGroupThreads() {
        return Devices.maxGroupThreads();
    }

    /** True when the plan runs on CUDA. */
    public boolean isCuda() {
        return Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA;
    }

    /** True when the plan runs on HIP (by name: TornadoVM before 8.2.0 has no HIP constant). */
    public boolean isHip() {
        return Devices.backend().name().equals("HIP");
    }

    /**
     * True when the plan runs on HIP and TornadoVM's matrix fragments use the device's matrix cores
     * (WMMA, AMD RDNA3 and RDNA4) in groups of 32 lanes.
     */
    public boolean hipMatrixFragments() {
        return isHip() && Devices.matrixFragments();
    }

    /** {@link #hipMatrixFragments} for the device operators recorded now will run on; false on other backends. */
    public static boolean matrixFragments() {
        return Engine.backend() == ai.beestream.jitnn.Backend.TORNADO && Devices.backend().name().equals("HIP") && Devices.matrixFragments();
    }

    /** A new {@code KernelContext}, the first argument of every kernel. */
    public KernelContext context() {
        return new KernelContext();
    }

    /**
     * Adds a kernel task launched over {@code grid}; {@code adder} adds it to the graph, with arrays from
     * this emitter's accessors.
     */
    public void task(WorkerGrid grid, TaskAdder adder) {
        tasks.add(new Spec("t" + tasks.size(), grid, adder, node));
    }

    /**
     * Copies {@code src} into {@code dst} on the device (a value the plan carries to its next
     * execution), as a node of its own after the last node emitted: the split into task graphs may
     * put each copy in a graph of its own. {@link #node()} stays the last operator's node.
     */
    void carry(FloatArray src, FloatArray dst, int n) {
        node++;
        uses.add(new ArrayList<>());
        use(src);
        use(dst);
        task(grid1D(n), (g, id) -> g.task(id, ai.beestream.jitnn.kernels.ElementwiseKernels::copy, context(), src, dst, n));
    }

    /** The vendor-library functions this plan's library tasks call ("cudnn.conv", see {@link Native}). */
    final java.util.Set<String> libraries = new java.util.TreeSet<>();

    /**
     * Adds a TornadoVM library task (a cuBLAS, cuDNN, ... or MLX call, through
     * {@code TaskGraph.libraryTask}): it has no launch grid, and runs on the same device and
     * stream as the kernels around it. Its arrays must come from this emitter's accessors.
     */
    public void library(Native.Lib lib, String function, TaskAdder adder) {
        libraries.add(Native.feature(lib, function));
        Native.emitted(lib);
        tasks.add(new Spec("t" + tasks.size(), null, adder, node));
    }

    /**
     * A library task that starts work on a stream of its own, joined back by the task
     * {@link #libraryJoin} adds with the same {@code key}. A plan captured into CUDA graphs captures
     * each task graph on its own, and a capture may not end with the side stream still forked: when the
     * two tasks land in different task graphs, {@code join} (the same task as the joining one) is added
     * at the end of the forking task's graph instead, and the later joining task is left out.
     */
    public void libraryForked(Native.Lib lib, String function, TaskAdder adder, String key, TaskAdder join) {
        libraries.add(Native.feature(lib, function));
        Native.emitted(lib);
        joins.put(key, join);
        tasks.add(new Spec("t" + tasks.size(), null, adder, node, key, 1));
    }

    /** The task that joins the side work {@link #libraryForked} started with {@code key}. */
    public void libraryJoin(Native.Lib lib, String function, TaskAdder adder, String key) {
        libraries.add(Native.feature(lib, function));
        Native.emitted(lib);
        tasks.add(new Spec("t" + tasks.size(), null, adder, node, key, 2));
    }

    /** A 1-D grid of at least {@code n} threads, in groups of {@link #LOCAL}. */
    public static WorkerGrid grid1D(int n) {
        return groups(ceilDiv(Math.max(n, 1), LOCAL));
    }

    /** {@code groups} work-groups of {@link #LOCAL} threads each. */
    public static WorkerGrid groups(int groups) {
        WorkerGrid g = new WorkerGrid1D(Math.max(groups, 1) * LOCAL);
        g.setLocalWork(LOCAL, 1, 1);
        return g;
    }

    /** A 2-D grid covering {@code x * y} threads in tiles of {@code tile * tile}. */
    public static WorkerGrid grid2D(int x, int y, int tile) {
        WorkerGrid g = new WorkerGrid2D(ceilDiv(Math.max(x, 1), tile) * tile, ceilDiv(Math.max(y, 1), tile) * tile);
        g.setLocalWork(tile, tile, 1);
        return g;
    }

    /** {@code groups} work-groups of {@code local} threads. */
    public static WorkerGrid blocks1D(int groups, int local) {
        WorkerGrid g = new WorkerGrid1D(Math.max(groups, 1) * local);
        g.setLocalWork(local, 1, 1);
        return g;
    }

    /** {@code gx * gy} work-groups of {@code lx * ly} threads. */
    public static WorkerGrid blocks2D(int gx, int gy, int lx, int ly) {
        WorkerGrid g = new WorkerGrid2D(Math.max(gx, 1) * lx, Math.max(gy, 1) * ly);
        g.setLocalWork(lx, ly, 1);
        return g;
    }

    /** {@code gx * gy * gz} work-groups of {@code lx} threads. */
    public static WorkerGrid blocks3D(int gx, int gy, int gz, int lx) {
        WorkerGrid g = new uk.ac.manchester.tornado.api.WorkerGrid3D(Math.max(gx, 1) * lx, Math.max(gy, 1), Math.max(gz, 1));
        g.setLocalWork(lx, 1, 1);
        return g;
    }

    /** a / b rounded up, for grid sizes. */
    public static int ceilDiv(int a, int b) {
        return (a + b - 1) / b;
    }

    String graphName() {
        return graphName;
    }

    void registerGrid(GridScheduler scheduler, String graph, Spec s) {
        if (s.grid() == null) {
            return;
        }
        scheduler.addWorkerGrid(graph + "." + s.id(), s.grid());
    }
}
