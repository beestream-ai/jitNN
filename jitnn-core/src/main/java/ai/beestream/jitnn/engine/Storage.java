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

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

import ai.beestream.jitnn.DType;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * The memory behind one or more tensors (a tensor and its views share a storage), and where its
 * newest contents live.
 *
 * <p>A <em>persistent</em> storage (parameters, optimiser state) outlives a single execution: its
 * newest contents may be on the host, on the device of one or more compiled traces, or both, and
 * the executor moves it between them on demand. A non-persistent storage is either host data the
 * user created, or the output of exactly one execution of one compiled trace.
 */
public final class Storage {

    /**
     * The lock over storage bookkeeping (valid copies, host state, versions) and the TornadoVM
     * executor's plan cache. It is released while a plan runs; {@link #WRITTEN} wakes the threads
     * waiting for a plan to finish.
     */
    static final java.util.concurrent.locks.ReentrantLock LOCK = new java.util.concurrent.locks.ReentrantLock();
    static final java.util.concurrent.locks.Condition WRITTEN = LOCK.newCondition();

    private static final AtomicLong IDS = new AtomicLong();

    final long id = IDS.incrementAndGet();
    final DType dtype;
    final int numel;
    boolean persistent;
    /** The plan writing this persistent storage on another thread right now (see PlanRunner.execute), or null. */
    CompiledTrace writer;
    /** Executions that read this storage as a host input (see TornadoExecutor's promotion of reused inputs). */
    int inputUses;

    TornadoNativeArray array;

    /**
     * A Java array holding the contents instead of {@link #array} (a float[] or int[] shared by
     * {@code Tensor.wrap}): copied straight into a plan's input buffer, and into a native array only
     * when something else needs one.
     */
    Object heap;
    boolean hostValid;
    /**
     * Created inside autograd's backward pass and not handed to the user as a leaf gradient: no
     * user code can hold it, so its buffer may be reused once the trace no longer needs it.
     */
    boolean internal;

    // Persistent storages: the compiled traces whose device copy is current.
    final Set<CompiledTrace> validOn = Collections.newSetFromMap(new IdentityHashMap<>());

    // Non-persistent outputs: the trace and execution that produced the current device contents.
    CompiledTrace boundTrace;
    long boundExec;
    boolean stale;

    /** Incremented whenever the contents change (host writes, executions that write it); caches derived from it compare it. */
    long version;

    /** A persistent storage whose model was closed: a compiled plan may hand its buffer to another storage. */
    boolean released;
    /** The executor's numbering of the trace being run (see TornadoExecutor's plan memory). */
    int memoStamp;
    int memoLocal;
    /** A persistent storage some compiled plan binds (its array is that plan's buffer). */
    boolean planBound;
    /** A persistent storage's device copy that plans share, per device ({@link SharedWeights}); null when there is none. */
    java.util.Map<String, SharedWeights.Holder> deviceCopies;
    /** A non-persistent storage whose tensor was released ({@link #drop}): its contents are gone. */
    boolean dropped;
    /** The pool's claim on {@link #array} when the executor gave this storage an array of its own. */
    HostPool.Lease lease;
    /**
     * The array belongs to the caller ({@code Tensor.of} over a TornadoVM array): it is never made
     * persistent, so it is copied into the plan's own buffer on every execution, and the engine never
     * writes into it or hands it to a plan.
     */
    boolean borrowed;

    /**
     * Storage for {@code numel} elements of {@code dtype}, allocated when an operator first writes it.
     * Persistent storage (weights, optimiser state) stays on the device between plans.
     */
    public Storage(DType dtype, int numel, boolean persistent) {
        this.dtype = dtype;
        this.numel = numel;
        this.persistent = persistent;
        this.internal = !persistent && INTERNAL.get();
    }

    /** Host storage over {@code array}, one element per array element. */
    public static Storage ofHost(TornadoNativeArray array, DType dtype, boolean persistent) {
        return ofHost(array, dtype, array.getSize(), persistent);
    }

    /** Host storage of {@code numel} elements in {@code array} (block formats hold fewer bytes per element than one). */
    public static Storage ofHost(TornadoNativeArray array, DType dtype, int numel, boolean persistent) {
        Storage s = new Storage(dtype, numel, persistent);
        s.array = array;
        s.hostValid = true;
        return s;
    }

    /** Non-persistent host storage over {@code array}, which stays the caller's (see {@link #borrowed}). */
    public static Storage ofCallerArray(TornadoNativeArray array, DType dtype) {
        Storage s = ofHost(array, dtype, false);
        s.borrowed = true;
        return s;
    }

    /** Host storage over a Java float[] or int[] shared with the caller (see {@link #heap}). */
    public static Storage ofHeap(Object data, DType dtype, int numel) {
        if (!(data instanceof float[] && dtype == DType.F32) && !(data instanceof int[] && dtype == DType.I32)) {
            throw new IllegalArgumentException("a shared host array must be float[] (F32) or int[] (I32)");
        }
        Storage s = new Storage(dtype, numel, false);
        s.heap = data;
        s.hostValid = true;
        return s;
    }

    /** The native array, made from the shared Java array on first use. */
    TornadoNativeArray materialize() {
        if (array == null && heap != null) {
            array = newArray(dtype, numel);
            copyHeap(heap, array, numel);
            heap = null;
        }
        return array;
    }

    /** Copies a shared Java array into a native array of the same type in one bulk copy. */
    static void copyHeap(Object heap, TornadoNativeArray to, int numel) {
        if (heap instanceof float[] f) {
            java.lang.foreign.MemorySegment.copy(f, 0, to.getSegment(), java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, numel);
        } else {
            java.lang.foreign.MemorySegment.copy((int[]) heap, 0, to.getSegment(), java.lang.foreign.ValueLayout.JAVA_INT, 0, numel);
        }
    }

    private static final ThreadLocal<Boolean> INTERNAL = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /** Marks storages created on this thread, until the scope closes, as internal (autograd). */
    public static AutoCloseable internalScope() {
        boolean previous = INTERNAL.get();
        INTERNAL.set(Boolean.TRUE);
        return () -> INTERNAL.set(previous);
    }

    static boolean inInternalScope() {
        return INTERNAL.get();
    }

    /** The user can see this storage (a leaf gradient): never reuse its buffer. */
    public void markVisible() {
        internal = false;
    }

    /** True when the host array holds the current contents (reading it needs no sync). */
    public boolean isHostValid() {
        return hostValid;
    }

    /**
     * The thread whose {@link Engine#sync} ran the operator that wrote this storage and returned without error, or
     * null. Set by that thread after the run; a non-persistent storage is written by one operator only, recorded on
     * one thread, so no other thread sets it.
     */
    volatile Thread syncedBy;

    /**
     * True when the calling thread computed the contents itself: a sync on this thread ran the operator that wrote
     * this non-persistent storage and finished without error. False for host data, for results of other threads
     * (queued, running or finished) and for persistent storage.
     */
    public boolean isSyncedHere() {
        return syncedBy == Thread.currentThread() && !persistent;
    }

    /** The element type. */
    public DType dtype() {
        return dtype;
    }

    /** The number of elements. */
    public int numel() {
        return numel;
    }

    /** Whether the storage stays on the device between plans (weights, optimiser state). */
    public boolean isPersistent() {
        return persistent;
    }

    /** A number unique to this storage. */
    public long id() {
        return id;
    }

    /** Changes whenever the contents do. */
    public long version() {
        return version;
    }

    /** Created by an inference forward pass or by autograd, and not handed to the user: rewrites may fuse it away. */
    public boolean isInternal() {
        return internal;
    }

    /** Its producer was fused into a consumer, so it is never computed; reading it is an error. */
    public void markFused() {
        stale = true;
    }

    /**
     * Marks storage without elements as computed: the operator writing it does not run, and reading
     * it gives no values.
     */
    public void markEmptyComputed() {
        if (numel != 0) {
            throw new IllegalStateException("storage of " + numel + " elements is not empty");
        }
        if (array == null) {
            array = newArray(dtype, 0);
        }
        hostValid = true;
        version++;
    }

    TornadoNativeArray allocate() {
        materialize();
        if (array == null) {
            array = newArray(dtype, numel);
        }
        return array;
    }

    /** A host array that holds {@code numel} values of {@code dtype}. */
    public static TornadoNativeArray newArray(DType dtype, int numel) {
        int n = Math.max(numel, 1);
        return switch (dtype) {
            case F32 -> new FloatArray(n);
            case I32 -> new IntArray(n);
            case F16 -> new uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray(n);
            case BF16 -> new uk.ac.manchester.tornado.api.types.arrays.ShortArray(n);
            case Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q2_K, Q3_K -> new uk.ac.manchester.tornado.api.types.arrays.ByteArray(Math.max(n / dtype.blockValues() * dtype.blockBytes(), 1));
            case FP8_E4M3, FP8_E5M2 -> new uk.ac.manchester.tornado.api.types.arrays.ByteArray(n);
        };
    }

    /** True when {@code a} is the array class that holds {@code dtype}. */
    public static boolean holds(TornadoNativeArray a, DType dtype) {
        return switch (dtype) {
            case F32 -> a instanceof FloatArray;
            case I32 -> a instanceof IntArray;
            case F16 -> a instanceof uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
            case BF16 -> a instanceof uk.ac.manchester.tornado.api.types.arrays.ShortArray;
            case Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q2_K, Q3_K, FP8_E4M3, FP8_E5M2 -> a instanceof uk.ac.manchester.tornado.api.types.arrays.ByteArray;
        };
    }

    /** The host array with current contents, fetching it from a device if needed. */
    public TornadoNativeArray host() {
        Engine.ensureHost(this);
        return materialize();
    }

    private static final java.util.List<java.util.function.Consumer<Storage>> RELEASE_HOOKS = new java.util.concurrent.CopyOnWriteArrayList<>();

    /**
     * Calls {@code hook} when a persistent storage is released, so that weights derived from it
     * (folded, channels-last) are released with it.
     */
    public static void onRelease(java.util.function.Consumer<Storage> hook) {
        RELEASE_HOOKS.add(hook);
    }

    /** Stops calling {@code hook} ({@link #onRelease}): a hook holds what it captures for as long as it is registered. */
    public static void removeOnRelease(java.util.function.Consumer<Storage> hook) {
        RELEASE_HOOKS.remove(hook);
    }

    /**
     * Declares that the storage is no longer used. A persistent storage (its model was closed): a
     * compiled plan that binds it can then be reused for another model of the same structure without
     * compiling again. Any other storage drops its contents ({@link #drop}). Using the storage
     * afterwards is an error.
     */
    public void release() {
        if (persistent) {
            if (released) {
                return;
            }
            // work recorded before the model was closed may still read it
            if (Engine.pending() > 0) {
                Engine.sync();
            }
            released = true;
            for (java.util.function.Consumer<Storage> hook : RELEASE_HOOKS) {
                hook.accept(this);
            }
        } else {
            drop();
        }
    }

    /**
     * Drops the contents of a non-persistent storage whose tensors the user no longer needs
     * ({@code Tensor.release}): an output no longer needs copying out of its plan's buffer when the
     * plan runs again, and an array of its own goes back to the pool. Reading it afterwards is an
     * error. Persistent storages (weights) are released with their model instead: nothing happens.
     */
    public void drop() {
        if (persistent || dropped) {
            return;
        }
        // work recorded before the release may still read it
        if (Engine.pending() > 0) {
            Engine.sync();
        }
        LOCK.lock();
        try {
            if (dropped) {
                return;
            }
            dropped = true;
            hostValid = false;
            heap = null;
            array = null;
            if (lease != null) {
                lease.run();
                lease = null;
            }
        } finally {
            LOCK.unlock();
        }
    }

    /** Runs in progress that read or write this persistent storage ({@link #enter}). */
    private final java.util.concurrent.atomic.AtomicInteger users = new java.util.concurrent.atomic.AtomicInteger();
    /**
     * A thread is overwriting the contents, or waiting for the runs in progress to end so that it can.
     * Set before {@link #users} is read, as a run counts itself before it reads this: one sees the other.
     */
    private volatile boolean overwriting;

    /** Runs the calling thread is in: one inside another does not wait for a thread that waits for the outer one. */
    private static final ThreadLocal<int[]> DEPTH = ThreadLocal.withInitial(() -> new int[1]);

    /**
     * Begins a run of {@code nodes}: until {@link #exit}, {@link #overwrite} does not change the
     * persistent storages they use, whose host arrays the run may read at any time. Waits for the
     * overwrites in progress. Returns those storages.
     */
    static Set<Storage> enter(java.util.List<Node> nodes) {
        Set<Storage> used = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Node n : nodes) {
            for (ai.beestream.jitnn.Tensor t : n.inputs) {
                if (t.storage().persistent) {
                    used.add(t.storage());
                }
            }
            for (ai.beestream.jitnn.Tensor t : n.outputs) {
                if (t.storage().persistent) {
                    used.add(t.storage());
                }
            }
        }
        int[] depth = DEPTH.get();
        for (Storage s : used) {
            s.users.incrementAndGet();
        }
        while (depth[0] == 0 && overwritten(used)) {
            leave(used);
            LOCK.lock();
            try {
                while (overwritten(used)) {
                    WRITTEN.awaitUninterruptibly();
                }
            } finally {
                LOCK.unlock();
            }
            for (Storage s : used) {
                s.users.incrementAndGet();
            }
        }
        depth[0]++;
        return used;
    }

    /** Ends the run that {@link #enter} began. */
    static void exit(Set<Storage> used) {
        DEPTH.get()[0]--;
        leave(used);
    }

    private static boolean overwritten(Set<Storage> used) {
        for (Storage s : used) {
            if (s.overwriting) {
                return true;
            }
        }
        return false;
    }

    private static void leave(Set<Storage> used) {
        boolean awaited = false;
        for (Storage s : used) {
            awaited |= s.users.decrementAndGet() == 0 && s.overwriting;
        }
        if (awaited) {
            LOCK.lock();
            try {
                WRITTEN.signalAll();
            } finally {
                LOCK.unlock();
            }
        }
    }

    /**
     * Overwrites the contents from the host: {@code write} fills the host array. Runs in progress on
     * other threads end first and later ones wait, so each reads either the old contents or the new.
     */
    public void overwrite(java.util.function.Consumer<TornadoNativeArray> write) {
        // operators recorded so far may still read or write it
        Engine.sync();
        boolean alone = DEPTH.get()[0] == 0;
        if (alone) {
            LOCK.lock();
            try {
                while (overwriting) {
                    WRITTEN.awaitUninterruptibly();
                }
                overwriting = true;
                while (users.get() > 0) {
                    WRITTEN.awaitUninterruptibly();
                }
            } finally {
                LOCK.unlock();
            }
        }
        try {
            write.accept(host());
            hostWritten();
        } finally {
            if (alone) {
                LOCK.lock();
                try {
                    overwriting = false;
                    WRITTEN.signalAll();
                } finally {
                    LOCK.unlock();
                }
            }
        }
    }

    /** Marks the host copy as newer than every device copy (after the user wrote it). */
    public void hostWritten() {
        if (stale) {
            throw new IllegalStateException("storage was reused by a later execution");
        }
        LOCK.lock();
        try {
            hostValid = true;
            validOn.clear();
            SharedWeights.changed(this);
            boundTrace = null;
            version++;
        } finally {
            LOCK.unlock();
        }
    }
}
