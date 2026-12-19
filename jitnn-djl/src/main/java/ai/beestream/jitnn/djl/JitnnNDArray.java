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
package ai.beestream.jitnn.djl;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrayAdapter;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.internal.NDArrayEx;
import ai.djl.ndarray.internal.NDFormat;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;

/**
 * A DJL NDArray backed by a lazy jitNN tensor. Operators record jitNN operators and return new
 * arrays; the in-place forms ({@code addi}, {@code set}, ...) swap the array's tensor. Data reaches
 * the host only when it is read ({@code toFloatArray}, {@code toByteBuffer}, {@code getFloat}, ...).
 *
 * <p>The tensor is FP32 for every numeric DJL type; the DJL type is a tag that the results of
 * arithmetic follow (integer division truncates; a floating scalar promotes to FLOAT32) and that host copies are encoded in. Operators
 * jitNN lacks go to the fallback engine ({@code -Djitnn.djl.fallback}) or throw.
 */
public final class JitnnNDArray extends NDArrayAdapter {

    /** The tensor behind this array; null while the array holds {@link #packed} bytes. */
    private Tensor tensor;

    /**
     * 8-bit host data (an image an image translator decoded) packed four values to an INT32 word, or null: the
     * array's tensor is unpacked from it on the device by each plan that reads the array, as an FP32 host array is
     * uploaded by each, so a plan uploads one byte per value instead of four. Created arrays stay host data this way
     * (never a plan's intermediate, see {@link JitnnNDManager#create}); giving the array another tensor clears it.
     */
    private Packed packed;

    /** Bytes of {@link #packed}: words on the host, how many values, sign-extended (INT8) or not. */
    record Packed(Tensor words, int count, boolean signed) {
    }

    /**
     * Host data that {@link JitnnNDManager} uploaded into persistent device storage (a large input such as an
     * image): released when the last open array over that storage closes. A compiled plan binds persistent
     * storages by identity, so without the release every upload (one per predict call) compiled and cached a plan
     * of its own; released, the plan is rebound to the next upload of the same shape.
     */
    static final class Upload {
        final Tensor tensor;
        /** Open arrays over the upload; the creating array counts from the start, and 0 means released. */
        private final java.util.concurrent.atomic.AtomicInteger open = new java.util.concurrent.atomic.AtomicInteger(1);

        Upload(Tensor tensor) {
            this.tensor = tensor;
        }

        /** Counts one more open array, unless the upload was already released. */
        boolean retain() {
            for (int n = open.get(); n > 0; n = open.get()) {
                if (open.compareAndSet(n, n + 1)) {
                    return true;
                }
            }
            return false;
        }

        /** Counts one array fewer; the last one releases the storage. */
        void drop() {
            if (open.decrementAndGet() == 0) {
                tensor.release();
            }
        }
    }

    /**
     * The upload this array's tensor reads (shares its storage), or null. Guarded by this array's monitor, so that
     * closing (from any thread) and handing the array another tensor ({@link #replace}, {@link #intern},
     * {@link #set(java.nio.Buffer)}) take the array's count off the upload exactly once.
     */
    private Upload upload;

    /**
     * The exact values of a FLOAT64, integer or string array created from host data, or null (see
     * {@link HostValues}). Operators whose inputs all have them compute on the host, and reading
     * the array back returns them. Cleared whenever the tensor can change in place.
     */
    private HostValues host;

    /** The sparse format the array was created or converted to; the values are always held dense. */
    private ai.djl.ndarray.types.SparseFormat sparse = ai.djl.ndarray.types.SparseFormat.DENSE;

    JitnnNDArray(JitnnNDManager manager, Tensor tensor, DataType dataType) {
        super(manager, manager.alternative(), dataType == DataType.COMPLEX64 ? complexShape(tensor) : shapeOf(tensor), dataType, UUID.randomUUID().toString());
        this.tensor = tensor;
        manager.attachInternal(uid, this);
    }

    /** Wraps packed bytes as an array of {@code manager} (see {@link #packed}). */
    JitnnNDArray(JitnnNDManager manager, Packed packed, Shape shape, DataType dataType) {
        super(manager, manager.alternative(), shape, dataType, UUID.randomUUID().toString());
        this.packed = packed;
        manager.attachInternal(uid, this);
    }

    /** The jitNN tensor behind this array (FP32); for packed bytes a new unpacking of them, recorded now. */
    public Tensor tensor() {
        Packed p = packed;
        return p != null ? unpack(p.words, p.count, p.signed, dims(shape)) : tensor;
    }

    /** This array's packed bytes, or null. */
    Packed packed() {
        return packed;
    }

    /**
     * An array of the same packed bytes in another shape or type tag (reshape, toType, duplicate), so that it stays
     * host data; null when this array does not hold packed bytes.
     */
    private JitnnNDArray repacked(Shape newShape, DataType type) {
        Packed p = packed;
        return p == null ? null : new JitnnNDArray(jm(), p, newShape, type);
    }

    /** Packed bytes unpacked on the device as FP32 in the shape {@code dims} ({@link PackedBytes#unpack}, one kernel). */
    static Tensor unpack(Tensor words, int count, boolean signed, int[] dims) {
        return PackedBytes.unpack(words, count, signed, dims);
    }

    /** Integer values in [0, 255] (FP32, a multiple of 4) packed on the device for {@link #unpack} ({@link PackedBytes#pack}, one kernel). */
    static Tensor pack(Tensor v) {
        return PackedBytes.pack(v);
    }

    /** The values of packed bytes, decoded on the host. */
    private static float[] unpackOnHost(Packed p) {
        int[] w = p.words.toIntArray();
        float[] v = new float[p.count];
        for (int i = 0; i < v.length; i++) {
            int b = w[i >> 2] >> ((i & 3) * 8);
            v[i] = p.signed ? (byte) b : b & 0xFF;
        }
        return v;
    }

    /** This array's values on the host (a sync point, except for packed bytes, which are decoded on the host). */
    float[] hostValues() {
        Packed p = packed;
        return p != null ? unpackOnHost(p) : tensor().toFloatArray();
    }

    /** Slices, transposes and mask selections of host data up to this many elements run on the host ({@link #onHost}). */
    static final int HOST_OP_MAX = JitnnNDArrayEx.HOST_JOIN_MAX;

    /**
     * Slices and transposes of host data run on the host only when their result has at most this many elements: a
     * row or a few to read. A larger result is likely an operand of device work (a translator's constant anchors
     * sliced into halves), which every plan would then upload once per slice instead of the source once.
     */
    static final int HOST_RESULT_MAX = 1 << 12;

    /**
     * The values of {@code t} when it is plain host data of at most {@link #HOST_OP_MAX} elements (FP32, the whole of
     * a storage whose host copy is current, not persistent, no gradient: the guard of {@link JitnnNDArrayEx#joinOnHost}),
     * or null. With {@code computed}, instead only a tensor this thread computed itself: a sync on this thread ran
     * the plan that wrote it and finished without error ({@code Storage.isSyncedHere}), and nothing is recorded on
     * this thread since; it is read to the host as reading it would. Any other tensor (host data, a result of another
     * thread, of a failed run, persistent storage) gives null, and the caller stays lazy, so this path needs no
     * reasoning about other threads.
     * Small operators on such data (DJL's SSD translator slices, transposes and masks the model's filtered outputs,
     * then reads them row by row) otherwise each run a plan that uploads the whole operand and reads the result back:
     * on the host the result is host data, the same values copied, and reading it needs no transfer.
     */
    static float[] onHost(Tensor t, boolean computed) {
        if (t == null) {
            return null;
        }
        ai.beestream.jitnn.engine.Storage s = t.storage();
        int n = t.numel();
        if (n == 0 || n > HOST_OP_MAX || s.isPersistent() || s.dtype() != DType.F32 || s.numel() != n || t.requiresGrad()) {
            return null;
        }
        if (computed) {
            // only what this thread's own finished sync wrote; nothing pending here, so reading it runs no sync
            if (ai.beestream.jitnn.JitnnRuntime.pending() != 0 || !s.isSyncedHere()) {
                return null;
            }
            uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray a;
            try {
                a = s.host();
            } catch (IllegalStateException gone) {
                // the data is gone (reused by a later execution of the plan, released): the lazy path reports it
                return null;
            }
            try {
                return Arrays.copyOf(((uk.ac.manchester.tornado.api.types.arrays.FloatArray) a).toHeapArray(), n);
            } finally {
                // an output's host array is leased from HostPool until its Storage is collected (as Tensor.fill)
                java.lang.ref.Reference.reachabilityFence(s);
            }
        }
        if (!s.isHostValid()) {
            return null;
        }
        try {
            return Arrays.copyOf(((uk.ac.manchester.tornado.api.types.arrays.FloatArray) s.host()).toHeapArray(), n);
        } finally {
            java.lang.ref.Reference.reachabilityFence(s);
        }
    }

    /** {@code v} (row-major, {@code dims}) with its axes reordered: axis i of the result is axis {@code order[i]}. */
    static float[] permuteOnHost(float[] v, int[] dims, int[] order) {
        int r = dims.length;
        int[] strides = new int[r];
        for (int d = r - 1, st = 1; d >= 0; d--) {
            strides[d] = st;
            st *= dims[d];
        }
        int[] outDims = new int[r];
        int[] inStride = new int[r];
        for (int i = 0; i < r; i++) {
            outDims[i] = dims[order[i]];
            inStride[i] = strides[order[i]];
        }
        float[] out = new float[v.length];
        int[] coord = new int[r];
        int src = 0;
        for (int i = 0; i < out.length; i++) {
            out[i] = v[src];
            for (int d = r - 1; d >= 0; d--) {
                src += inStride[d];
                if (++coord[d] < outDims[d]) {
                    break;
                }
                src -= inStride[d] * outDims[d];
                coord[d] = 0;
            }
        }
        return out;
    }

    /** Row-major positions, in an array of shape {@code dims}, of the elements at {@code kept} along axis {@code ax}. */
    private static int[] selectedPositions(int[] dims, int ax, int[] kept) {
        int outer = 1;
        for (int i = 0; i < ax; i++) {
            outer *= dims[i];
        }
        int inner = 1;
        for (int i = ax + 1; i < dims.length; i++) {
            inner *= dims[i];
        }
        int[] out = new int[outer * kept.length * inner];
        int pos = 0;
        for (int o = 0; o < outer; o++) {
            for (int k : kept) {
                for (int i = 0; i < inner; i++) {
                    out[pos++] = (o * dims[ax] + k) * inner + i;
                }
            }
        }
        return out;
    }

    /** {@code v} (row-major, {@code dims}) at positions {@code kept} along axis {@code ax}. */
    static float[] selectOnHost(float[] v, int[] dims, int ax, int[] kept) {
        int outer = 1;
        for (int i = 0; i < ax; i++) {
            outer *= dims[i];
        }
        int inner = 1;
        for (int i = ax + 1; i < dims.length; i++) {
            inner *= dims[i];
        }
        float[] out = new float[outer * kept.length * inner];
        int pos = 0;
        for (int o = 0; o < outer; o++) {
            for (int k : kept) {
                System.arraycopy(v, (o * dims[ax] + k) * inner, out, pos, inner);
                pos += inner;
            }
        }
        return out;
    }

    /** The exact host values of this array, or null. */
    HostValues host() {
        return host;
    }

    /** Keeps the exact values of an array created from host data (null: none). */
    void keepHost(HostValues values) {
        host = values;
    }

    // ---------------------------------------------------------------- conversions

    static int[] dims(Shape shape) {
        int[] d = new int[shape.dimension()];
        for (int i = 0; i < d.length; i++) {
            d[i] = Math.toIntExact(shape.get(i));
        }
        return d;
    }

    static Shape shapeOf(Tensor t) {
        long[] d = new long[t.rank()];
        for (int i = 0; i < d.length; i++) {
            d[i] = t.dim(i);
        }
        return new Shape(d);
    }

    /**
     * The values of {@code t}, read without a sync when its host copy is already current (arrays
     * created from host data). A sync runs every operator recorded so far, and a later run of the
     * same operators reuses the buffers of results nobody has read yet; reading host data must not
     * trigger that.
     */
    static float[] hostValues(Tensor t) {
        ai.beestream.jitnn.engine.Storage s = t.storage();
        if (s.isHostValid() && !s.isPersistent() && s.dtype() == DType.F32 && s.numel() == t.numel()) {
            uk.ac.manchester.tornado.api.types.arrays.FloatArray a = (uk.ac.manchester.tornado.api.types.arrays.FloatArray) s.host();
            float[] v = new float[t.numel()];
            try {
                for (int i = 0; i < v.length; i++) {
                    v[i] = a.get(i);
                }
            } finally {
                // the host array may be leased from HostPool until its Storage is collected (as Tensor.fill)
                java.lang.ref.Reference.reachabilityFence(s);
            }
            return v;
        }
        return t.toFloatArray();
    }

    /** The values of {@code a}, read without a sync when they are on the host already: packed bytes, or as {@link #hostValues(Tensor)}. */
    static float[] hostValues(JitnnNDArray a) {
        a.requireReal();
        Packed p = a.packed;
        return p != null ? unpackOnHost(p) : hostValues(a.tensor);
    }

    /** A COMPLEX64 array holds (re, im) pairs in a trailing axis of 2 that its shape leaves out. */
    private static Shape complexShape(Tensor t) {
        if (t.rank() == 0 || t.dim(t.rank() - 1) != 2) {
            throw new IllegalArgumentException("a complex array needs a trailing axis of 2, got " + shapeOf(t));
        }
        return shapeOf(t).slice(0, t.rank() - 1);
    }

    JitnnNDManager jm() {
        return (JitnnNDManager) manager;
    }

    JitnnNDArray wrap(Tensor t, DataType type) {
        if (dataType == DataType.STRING) {
            throw new UnsupportedOperationException("jitNN string arrays support creation, reading, equality and shape operations only");
        }
        JitnnNDArray r = jm().wrap(t, type);
        r.join(upload());
        return r;
    }

    /** The upload this array counts as open over, or null. */
    synchronized Upload upload() {
        return upload;
    }

    /** Makes this new array the creator of {@code u} (counted from the start). */
    synchronized void own(Upload u) {
        upload = u;
    }

    /**
     * Counts this array as open over {@code u} if its tensor shares the upload's storage (the same storage object:
     * a view, or a model output that is its input, as ONNX Identity returns).
     */
    void join(Upload u) {
        if (u == null) {
            return;
        }
        synchronized (this) {
            // packed bytes are never an upload's storage
            if (upload == null && packed == null && tensor.storage() == u.tensor.storage() && !isReleased() && u.retain()) {
                upload = u;
            }
        }
    }

    /** Takes this array's count off its upload, once; the last count releases the upload's storage. */
    private void leave() {
        Upload u;
        synchronized (this) {
            u = upload;
            upload = null;
        }
        if (u != null) {
            u.drop();
        }
    }

    /** Makes this array read {@code t}, counted over {@code joined} instead of its current upload if they differ. */
    private void rebind(Tensor t, Upload joined) {
        rebind(t, null, joined);
    }

    /** As {@link #rebind(Tensor, Upload)}, or makes this array hold the packed bytes {@code p} ({@code t} is null then). */
    private void rebind(Tensor t, Packed p, Upload joined) {
        Upload left;
        synchronized (this) {
            tensor = t;
            packed = p;
            maskKept = null;
            left = upload;
            if (left == joined) {
                return;
            }
            upload = null;
            if (joined != null && !isReleased() && t.storage() == joined.tensor.storage() && joined.retain()) {
                upload = joined;
            }
        }
        if (left != null) {
            left.drop();
        }
    }

    @Override
    public void close() {
        super.close();
        leave();
    }

    /** {@code t}, a reshape of this array's tensor, with this array's type and host values. */
    private JitnnNDArray keep(Tensor t) {
        JitnnNDArray r = jm().wrap(t, dataType);
        r.join(upload());
        r.keepHost(host);
        return r;
    }

    /** A result of the same DJL type as this array (integer types truncate). */
    JitnnNDArray same(Tensor t) {
        requireReal();
        return wrap(dataType.isFloating() ? t : t.trunc(), dataType);
    }

    /**
     * A result of this array and scalar {@code n}: an integer array with a floating scalar gives
     * FLOAT32 (as in PyTorch, so {@code uint8.div(255.0)} does not truncate); otherwise this type.
     */
    JitnnNDArray withScalar(Number n, Tensor t) {
        requireReal();
        boolean floatScalar = n instanceof Float || n instanceof Double;
        return floatScalar && !dataType.isFloating() ? wrap(t, DataType.FLOAT32) : same(t);
    }

    JitnnNDArray floating(Tensor t) {
        requireReal();
        return wrap(t, dataType.isFloating() ? dataType : DataType.FLOAT32);
    }

    JitnnNDArray bool(Tensor t) {
        requireReal();
        return wrap(t, DataType.BOOLEAN);
    }

    JitnnNDArray index(Tensor t) {
        return wrap(t.dtype() == DType.I32 ? t.to(DType.F32) : t, DataType.INT64);
    }

    /** The jitNN tensor of any NDArray, copying arrays of other engines. */
    Tensor of(NDArray other) {
        JitnnNDArray o = jm().from(other);
        o.requireReal();
        return o.tensor();
    }

    /**
     * Fails for a COMPLEX64 array: element-wise operators other than add, sub, mul, div and neg
     * would treat its (re, im) pairs as separate numbers.
     */
    private void requireReal() {
        if (dataType == DataType.COMPLEX64) {
            throw new UnsupportedOperationException("jitNN complex arrays support add, sub, mul, div, neg, the Fourier transforms, "
                    + "real, conj, reshape, flatten, transpose and sum; convert with real() for other operators");
        }
    }

    /** The tensor shape for visible dimensions {@code d}: a complex array adds its trailing pair axis. */
    private int[] withPair(int[] d) {
        if (dataType != DataType.COMPLEX64) {
            return d;
        }
        int[] r = Arrays.copyOf(d, d.length + 1);
        r[d.length] = 2;
        return r;
    }

    private static boolean isComplex(NDArray a) {
        return a.getDataType() == DataType.COMPLEX64;
    }

    /** {@code (a, b)} pairs as a complex result. */
    private JitnnNDArray complexOf(Tensor re, Tensor im) {
        return wrap(Tensor.cat(re.rank() - 1, re, im), DataType.COMPLEX64);
    }

    private static Tensor re(Tensor pairs) {
        return pairs.narrow(pairs.rank() - 1, 0, 1);
    }

    private static Tensor im(Tensor pairs) {
        return pairs.narrow(pairs.rank() - 1, 1, 1);
    }

    /** Complex add, sub, mul or div of this array and {@code other}, either of which may be real. */
    private JitnnNDArray complexArith(char op, NDArray other) {
        Tensor x = asComplex();
        Tensor y = jm().from(other).asComplex();
        switch (op) {
            case '+':
                return wrap(x.add(y), DataType.COMPLEX64);
            case '-':
                return wrap(x.sub(y), DataType.COMPLEX64);
            case '*':
                return complexOf(re(x).mul(re(y)).sub(im(x).mul(im(y))), re(x).mul(im(y)).add(im(x).mul(re(y))));
            default:
                Tensor d = re(y).mul(re(y)).add(im(y).mul(im(y)));
                return complexOf(re(x).mul(re(y)).add(im(x).mul(im(y))).div(d), im(x).mul(re(y)).sub(re(x).mul(im(y))).div(d));
        }
    }

    static Tensor scalar(Number n) {
        return Tensor.scalar(n.floatValue());
    }

    /**
     * INT32 indices. Host data (token ids a translator created) is converted on the host: on the device
     * the conversion is a plan of its own, and a caller that reads the indices back (the ONNX session
     * pads them to a bucket) then waits for it and copies them out on every call.
     */
    static Tensor ints(Tensor t) {
        if (t.dtype() == DType.I32) {
            return t;
        }
        // host data that is not persistent: no pending operator can write it (as Tensor.persistent)
        ai.beestream.jitnn.engine.Storage s = t.storage();
        if (s.isHostValid() && !s.isPersistent() && s.dtype() == DType.F32 && s.numel() == t.numel()
                && s.host() instanceof uk.ac.manchester.tornado.api.types.arrays.FloatArray f) {
            int[] v = new int[t.numel()];
            try {
                for (int i = 0; i < v.length; i++) {
                    v[i] = (int) f.get(i);
                }
            } finally {
                // the host array may be leased from HostPool until its Storage is collected (as Tensor.fill)
                java.lang.ref.Reference.reachabilityFence(s);
            }
            return Tensor.of(v, t.shape().dims());
        }
        return t.to(DType.I32);
    }

    /** Kept positions when this array was last used as a 1-D boolean mask (see booleanMask); cleared by in-place updates. */
    int[] maskKept;

    private DataType promote(NDArray other) {
        DataType o = other.getDataType();
        if (dataType.isFloating() && o.isFloating()) {
            // PyTorch's promotion: the wider floating type (float32 op float64 gives float64);
            // float16 with bfloat16 gives float32. Values stay FP32 on the device either way.
            if (dataType == o) {
                return dataType;
            }
            if (dataType.getNumOfBytes() != o.getNumOfBytes()) {
                return dataType.getNumOfBytes() > o.getNumOfBytes() ? dataType : o;
            }
            return DataType.FLOAT32;
        }
        if (dataType.isFloating()) {
            return dataType;
        }
        if (o.isFloating()) {
            return o;
        }
        return HostValues.wider(dataType, o);
    }

    private JitnnNDArray arith(NDArray other, Tensor result) {
        DataType type = promote(other);
        return wrap(type.isFloating() ? result : result.trunc(), type);
    }

    /** Makes this array hold {@code result} (the in-place operators); returns this array. */
    JitnnNDArray replace(JitnnNDArray result) {
        rebind(result.tensor(), result.upload());
        host = result.host;
        dataType = result.dataType;
        shape = result.shape;
        return this;
    }

    /**
     * This array's tensor in persistent storage (it stays on the device and can be updated in
     * place): for optimiser states, running statistics and parameters.
     */
    Tensor makePersistent() {
        Tensor t = tensor();
        if (!t.isPersistent()) {
            tensor = t.requiresGrad() && t.isLeaf() ? Tensor.parameter(t) : Tensor.persistent(t);
            packed = null;
        }
        host = null;
        return tensor;
    }

    private int axis(int a) {
        return a < 0 ? a + shape.dimension() : a;
    }

    // ---------------------------------------------------------------- resource and data

    @Override
    public NDArrayEx getNDArrayInternal() {
        return new JitnnNDArrayEx(this);
    }

    @Override
    public void intern(NDArray replaced) {
        JitnnNDArray r = jm().from(replaced);
        rebind(r.tensor(), r.upload());
        host = r.host;
        dataType = r.dataType;
        shape = r.shape;
        if (replaced != this) {
            replaced.close();
        }
    }

    @Override
    public void set(java.nio.Buffer buffer) {
        long size = shape.size();
        long need = buffer instanceof ByteBuffer ? size * dataType.getNumOfBytes() : size;
        if (buffer.remaining() < need) {
            throw new IllegalArgumentException("The NDArray size is: " + size + ", but buffer size is: " + buffer.remaining());
        }
        JitnnNDArray a = jm().create(buffer, shape, dataType);
        if (packed == null && tensor.isPersistent()) {
            // a parameter or optimiser state: keep the tensor (its gradient, its place in compiled
            // plans) and write the new values into it
            tensor().assign(a.tensor());
            host = null;
        } else {
            rebind(a.tensor, a.packed, a.upload());
            host = a.host;
        }
        a.close();
    }

    private void checkOpen() {
        if (isReleased()) {
            throw new IllegalStateException("Native resource has been release already.");
        }
    }

    @Override
    public void detach() {
        manager.detachInternal(getUid());
        manager = JitnnNDManager.getSystemManager();
    }

    @Override
    public List<NDArray> getResourceNDArrays() {
        return List.of(this);
    }

    @Override
    public ByteBuffer toByteBuffer(boolean tryDirect) {
        checkOpen();
        if (dataType == DataType.STRING) {
            throw new UnsupportedOperationException("jitNN string arrays are read with toStringArray");
        }
        float[] v = hostValues();
        if (dataType == DataType.COMPLEX64) {
            ByteBuffer cb = jm().allocateDirect(v.length * 4);
            for (float x : v) {
                cb.putFloat(x);
            }
            return cb.rewind();
        }
        long[] longs = host != null ? host.longs : null;
        double[] doubles = host != null ? host.doubles : null;
        int n = Math.toIntExact(shape.size());
        ByteBuffer bb = jm().allocateDirect(n * dataType.getNumOfBytes());
        for (int i = 0; i < n; i++) {
            float x = v[i];
            switch (dataType) {
                case FLOAT32 -> bb.putFloat(x);
                case FLOAT64 -> bb.putDouble(doubles != null ? doubles[i] : x);
                case FLOAT16 -> bb.putShort(Float.floatToFloat16(x));
                case BFLOAT16 -> bb.putShort((short) (Float.floatToRawIntBits(x) >>> 16));
                case INT32, UINT32 -> bb.putInt(longs != null ? (int) longs[i] : (int) (long) x);
                case INT64, UINT64 -> bb.putLong(longs != null ? longs[i] : (long) x);
                case INT16, UINT16 -> bb.putShort((short) x);
                case INT8, UINT8 -> bb.put((byte) x);
                case BOOLEAN -> bb.put((byte) (x != 0 ? 1 : 0));
                default -> throw new UnsupportedOperationException("jitNN arrays cannot be read as " + dataType);
            }
        }
        bb.rewind();
        return bb;
    }

    @Override
    public float[] toFloatArray() {
        checkOpen();
        if (dataType == DataType.FLOAT32) {
            return hostValues();
        }
        return super.toFloatArray();
    }

    @Override
    public String[] toStringArray(java.nio.charset.Charset charset) {
        checkOpen();
        if (host != null && host.strings != null) {
            return host.strings.clone();
        }
        return super.toStringArray(charset);
    }

    @Override
    public NDArray toType(DataType type, boolean copy) {
        if (type == dataType && !copy) {
            return this;
        }
        if (type == DataType.COMPLEX64) {
            return wrap(asComplex(), type);
        }
        if (dataType == DataType.COMPLEX64) {
            // the real part, as torch does
            return wrap(tensor().narrow(tensor().rank() - 1, 0, 1).reshape(dims(shape)), DataType.FLOAT32).toType(type, false);
        }
        JitnnNDArray h = HostValues.convert(this, type);
        if (h != null) {
            return h;
        }
        if (type.isInteger() || type.isBoolean()) {
            return wrap(type.isBoolean() ? tensor().ne(Tensor.scalar(0)) : tensor().trunc(), type);
        }
        if (type == DataType.FLOAT16) {
            return wrap(tensor().half().toFloat(), type);
        }
        JitnnNDArray r = repacked(shape, type);
        return r != null ? r : wrap(tensor(), type);
    }

    @Override
    public NDArray duplicate() {
        JitnnNDArray h = HostValues.copy(this);
        if (h != null) {
            return h;
        }
        JitnnNDArray r = repacked(shape, dataType);
        if (r != null) {
            return r;
        }
        Tensor t = tensor;
        return wrap(t.isPersistent() ? t.mul(1f) : t, dataType);
    }

    @Override
    public NDArray toDevice(ai.djl.Device device, boolean copy) {
        return copy ? duplicate() : this;
    }

    @Override
    public String toString() {
        if (isReleased()) {
            return "This array is already closed";
        }
        if (host != null && host.strings != null) {
            return "ND: " + shape + " " + getDevice() + " string" + System.lineSeparator() + Arrays.toString(host.strings);
        }
        return NDFormat.format(this, 100, 10, 10, 20);
    }

    // ---------------------------------------------------------------- gradients

    @Override
    public void setRequiresGradient(boolean requiresGrad) {
        if (requiresGrad) {
            host = null;
            if (packed != null || !tensor.isPersistent()) {
                tensor = Tensor.parameter(tensor());
                packed = null;
            } else {
                tensor().requiresGrad(true);
            }
            JitnnEngine.getInstance().track(this);
        } else if (packed == null && tensor.isLeaf()) {
            tensor.requiresGrad(false);
        }
    }

    /**
     * The gradient kept in persistent device storage, written in place after each backward pass:
     * DJL reads values (loss, accuracy) between backward and the optimiser step, which splits
     * them into two plans, and a persistent buffer lets the step's update run at the head of the
     * next step's plan instead of moving every gradient through the host.
     */
    private Tensor gradBuffer;

    /** Copies the gradient of the last backward pass into the persistent buffer. */
    void storeGradient() {
        Tensor g = packed != null ? null : tensor.grad();
        if (g == null || isReleased()) {
            return;
        }
        if (gradBuffer == null) {
            gradBuffer = Tensor.persistent(Tensor.of(new float[Math.toIntExact(shape.size())], dims(shape)));
        }
        gradBuffer.assign(g);
    }

    @Override
    public NDArray getGradient() {
        if (gradBuffer != null) {
            return wrap(gradBuffer, DataType.FLOAT32);
        }
        Tensor g = packed != null ? null : tensor.grad();
        return wrap(g == null ? Tensor.zeros(dims(shape)) : g, DataType.FLOAT32);
    }

    @Override
    public boolean hasGradient() {
        return packed == null && tensor.requiresGrad();
    }

    @Override
    public NDArray stopGradient() {
        JitnnNDArray h = HostValues.copy(this);
        if (h != null) {
            return h;
        }
        return wrap(tensor().detach(), dataType);
    }

    void clearGradient(boolean stored) {
        if (!isReleased()) {
            if (packed == null) {
                tensor.zeroGrad();
            }
            if (stored && gradBuffer != null) {
                gradBuffer.assign(Tensor.zeros(dims(shape)));
            }
        }
    }

    // ---------------------------------------------------------------- comparisons and logic

    @Override
    public NDArray eq(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.EQ);
        return h != null ? h : bool(tensor().eq(scalar(n)));
    }

    @Override
    public NDArray eq(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.EQ);
        return h != null ? h : bool(tensor().eq(of(other)));
    }

    @Override
    public NDArray neq(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.NE);
        return h != null ? h : bool(tensor().ne(scalar(n)));
    }

    @Override
    public NDArray neq(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.NE);
        return h != null ? h : bool(tensor().ne(of(other)));
    }

    @Override
    public NDArray gt(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.GT);
        return h != null ? h : bool(tensor().gt(scalar(n)));
    }

    @Override
    public NDArray gt(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.GT);
        return h != null ? h : bool(tensor().gt(of(other)));
    }

    @Override
    public NDArray gte(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.GE);
        return h != null ? h : bool(tensor().ge(scalar(n)));
    }

    @Override
    public NDArray gte(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.GE);
        return h != null ? h : bool(tensor().ge(of(other)));
    }

    @Override
    public NDArray lt(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.LT);
        return h != null ? h : bool(tensor().lt(scalar(n)));
    }

    @Override
    public NDArray lt(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.LT);
        return h != null ? h : bool(tensor().lt(of(other)));
    }

    @Override
    public NDArray lte(Number n) {
        JitnnNDArray h = HostValues.compare(this, n, HostValues.Cmp.LE);
        return h != null ? h : bool(tensor().le(scalar(n)));
    }

    @Override
    public NDArray lte(NDArray other) {
        JitnnNDArray h = HostValues.compare(this, other, HostValues.Cmp.LE);
        return h != null ? h : bool(tensor().le(of(other)));
    }

    @Override
    public NDArray logicalAnd(NDArray other) {
        return bool(tensor().logicalAnd(of(other)));
    }

    @Override
    public NDArray logicalOr(NDArray other) {
        return bool(tensor().logicalOr(of(other)));
    }

    @Override
    public NDArray logicalXor(NDArray other) {
        return bool(tensor().logicalXor(of(other)));
    }

    @Override
    public NDArray logicalNot() {
        return bool(tensor().logicalNot());
    }

    @Override
    public NDArray isNaN() {
        return bool(tensor().isNaN());
    }

    @Override
    public NDArray isInfinite() {
        return bool(tensor().isInf());
    }

    @Override
    public boolean contentEquals(NDArray other) {
        if (other == null || isReleased() || other.isReleased() || !shape.equals(other.getShape()) || dataType != other.getDataType()) {
            return false;
        }
        Boolean h = HostValues.contentEquals(this, other);
        if (h != null) {
            return h;
        }
        return Arrays.equals(toFloatArrayAny(this), toFloatArrayAny(other));
    }

    private static float[] toFloatArrayAny(NDArray a) {
        return a instanceof JitnnNDArray j ? j.hostValues() : a.toType(DataType.FLOAT32, false).toFloatArray();
    }

    // ---------------------------------------------------------------- arithmetic

    @Override
    public NDArray add(Number n) {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().add(Tensor.of(new float[] { n.floatValue(), 0f }, 2)), dataType);
        }
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.ADD);
        return h != null ? h : withScalar(n, tensor().add(n.floatValue()));
    }

    @Override
    public NDArray add(NDArray other) {
        if (dataType == DataType.COMPLEX64 || isComplex(other)) {
            return complexArith('+', other);
        }
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.ADD);
        return h != null ? h : arith(other, tensor().add(of(other)));
    }

    @Override
    public NDArray sub(Number n) {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().add(Tensor.of(new float[] { -n.floatValue(), 0f }, 2)), dataType);
        }
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.SUB);
        return h != null ? h : withScalar(n, tensor().add(-n.floatValue()));
    }

    @Override
    public NDArray sub(NDArray other) {
        if (dataType == DataType.COMPLEX64 || isComplex(other)) {
            return complexArith('-', other);
        }
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.SUB);
        return h != null ? h : arith(other, tensor().sub(of(other)));
    }

    @Override
    public NDArray mul(Number n) {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().mul(n.floatValue()), dataType);
        }
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.MUL);
        return h != null ? h : withScalar(n, tensor().mul(n.floatValue()));
    }

    @Override
    public NDArray mul(NDArray other) {
        if (dataType == DataType.COMPLEX64 || isComplex(other)) {
            return complexArith('*', other);
        }
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.MUL);
        return h != null ? h : arith(other, tensor().mul(of(other)));
    }

    @Override
    public NDArray div(Number n) {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().div(scalar(n)), dataType);
        }
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.DIV);
        return h != null ? h : withScalar(n, tensor().div(scalar(n)));
    }

    @Override
    public NDArray div(NDArray other) {
        if (dataType == DataType.COMPLEX64 || isComplex(other)) {
            return complexArith('/', other);
        }
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.DIV);
        return h != null ? h : arith(other, tensor().div(of(other)));
    }

    @Override
    public NDArray mod(Number n) {
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.MOD);
        return h != null ? h : withScalar(n, tensor().remainder(scalar(n)));
    }

    @Override
    public NDArray mod(NDArray other) {
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.MOD);
        return h != null ? h : arith(other, tensor().remainder(of(other)));
    }

    @Override
    public NDArray pow(Number n) {
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.POW);
        return h != null ? h : withScalar(n, tensor().pow(n.floatValue()));
    }

    @Override
    public NDArray pow(NDArray other) {
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.POW);
        return h != null ? h : arith(other, tensor().pow(of(other)));
    }

    @Override
    public NDArray maximum(Number n) {
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.MAX);
        return h != null ? h : withScalar(n, tensor().maximum(scalar(n)));
    }

    @Override
    public NDArray maximum(NDArray other) {
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.MAX);
        return h != null ? h : arith(other, tensor().maximum(of(other)));
    }

    @Override
    public NDArray minimum(Number n) {
        JitnnNDArray h = HostValues.binary(this, n, HostValues.Op.MIN);
        return h != null ? h : withScalar(n, tensor().minimum(scalar(n)));
    }

    @Override
    public NDArray minimum(NDArray other) {
        JitnnNDArray h = HostValues.binary(this, other, HostValues.Op.MIN);
        return h != null ? h : arith(other, tensor().minimum(of(other)));
    }

    @Override
    public NDArray atan2(NDArray other) {
        return floating(tensor().atan2(of(other)));
    }

    @Override
    public NDArray addi(Number n) {
        return replace((JitnnNDArray) add(n));
    }

    @Override
    public NDArray addi(NDArray other) {
        return replace((JitnnNDArray) add(other));
    }

    @Override
    public NDArray subi(Number n) {
        return replace((JitnnNDArray) sub(n));
    }

    @Override
    public NDArray subi(NDArray other) {
        return replace((JitnnNDArray) sub(other));
    }

    @Override
    public NDArray muli(Number n) {
        return replace((JitnnNDArray) mul(n));
    }

    @Override
    public NDArray muli(NDArray other) {
        return replace((JitnnNDArray) mul(other));
    }

    @Override
    public NDArray divi(Number n) {
        return replace((JitnnNDArray) div(n));
    }

    @Override
    public NDArray divi(NDArray other) {
        return replace((JitnnNDArray) div(other));
    }

    @Override
    public NDArray modi(Number n) {
        return replace((JitnnNDArray) mod(n));
    }

    @Override
    public NDArray modi(NDArray other) {
        return replace((JitnnNDArray) mod(other));
    }

    @Override
    public NDArray powi(Number n) {
        return replace((JitnnNDArray) pow(n));
    }

    @Override
    public NDArray powi(NDArray other) {
        return replace((JitnnNDArray) pow(other));
    }

    @Override
    public NDArray signi() {
        return replace((JitnnNDArray) sign());
    }

    @Override
    public NDArray negi() {
        return replace((JitnnNDArray) neg());
    }

    // ---------------------------------------------------------------- unary

    @Override
    public NDArray sign() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.SIGN);
        return h != null ? h : same(tensor().sign());
    }

    @Override
    public NDArray neg() {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().neg(), dataType);
        }
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.NEG);
        return h != null ? h : same(tensor().neg());
    }

    @Override
    public NDArray abs() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.ABS);
        return h != null ? h : same(tensor().abs());
    }

    @Override
    public NDArray square() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.SQUARE);
        return h != null ? h : same(tensor().square());
    }

    @Override
    public NDArray sqrt() {
        return exact(Math::sqrt, () -> tensor().sqrt());
    }

    @Override
    public NDArray cbrt() {
        return floating(tensor().sign().mul(tensor().abs().pow(1f / 3)));
    }

    @Override
    public NDArray floor() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.FLOOR);
        return h != null ? h : same(tensor().floor());
    }

    @Override
    public NDArray ceil() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.CEIL);
        return h != null ? h : same(tensor().ceil());
    }

    @Override
    public NDArray round() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.ROUND);
        return h != null ? h : same(tensor().round());
    }

    @Override
    public NDArray trunc() {
        JitnnNDArray h = HostValues.unary(this, HostValues.Unary.TRUNC);
        return h != null ? h : same(tensor().trunc());
    }

    @Override
    public NDArray exp() {
        return exact(Math::exp, () -> tensor().exp());
    }

    @Override
    public NDArray log() {
        return exact(Math::log, () -> tensor().log());
    }

    @Override
    public NDArray log10() {
        return exact(Math::log10, () -> tensor().log().mul((float) (1 / Math.log(10))));
    }

    @Override
    public NDArray log2() {
        return exact(x -> Math.log(x) / Math.log(2), () -> tensor().log().mul((float) (1 / Math.log(2))));
    }

    @Override
    public NDArray sin() {
        return exact(Math::sin, () -> tensor().sin());
    }

    @Override
    public NDArray cos() {
        return exact(Math::cos, () -> tensor().cos());
    }

    @Override
    public NDArray tan() {
        return exact(Math::tan, () -> tensor().tan());
    }

    /**
     * An element-wise function: from the exact doubles of a FLOAT64 array created from host data
     * (FP32 overflows exp(204) and puts pi/2 past the pole of tan), otherwise on the device.
     */
    private JitnnNDArray exact(java.util.function.DoubleUnaryOperator f, java.util.function.Supplier<Tensor> fp32) {
        if (host == null || host.doubles == null) {
            return floating(fp32.get());
        }
        double[] r = new double[host.doubles.length];
        for (int i = 0; i < r.length; i++) {
            r[i] = f.applyAsDouble(host.doubles[i]);
        }
        return HostValues.array(this, HostValues.ofDoubles(r), shape, dataType);
    }

    @Override
    public NDArray asin() {
        return exact(Math::asin, () -> tensor().asin());
    }

    @Override
    public NDArray acos() {
        return exact(Math::acos, () -> tensor().acos());
    }

    @Override
    public NDArray atan() {
        return exact(Math::atan, () -> tensor().atan());
    }

    @Override
    public NDArray sinh() {
        return exact(Math::sinh, () -> tensor().sinh());
    }

    @Override
    public NDArray cosh() {
        return exact(Math::cosh, () -> tensor().cosh());
    }

    @Override
    public NDArray tanh() {
        return exact(Math::tanh, () -> tensor().tanh());
    }

    @Override
    public NDArray asinh() {
        return exact(JitnnNDArray::asinh, () -> tensor().asinh());
    }

    @Override
    public NDArray acosh() {
        return exact(JitnnNDArray::acosh, () -> tensor().acosh());
    }

    @Override
    public NDArray atanh() {
        return exact(JitnnNDArray::atanh, () -> tensor().atanh());
    }

    /** Above this, x^2 + 1 rounds to x^2 and the inverse hyperbolic functions are log(2x). */
    private static final double LARGE = 1e8;

    /** asinh in double without cancellation for negative x or overflow for large |x|. */
    static double asinh(double x) {
        double a = Math.abs(x);
        double r = a > LARGE ? Math.log(a) + Math.log(2) : Math.log1p(a + a * a / (1 + Math.sqrt(1 + a * a)));
        return Math.copySign(r, x);
    }

    /**
     * acosh in double: NaN below 1, log1p of x - 1 near 1 (no cancellation in x + sqrt(x^2 - 1)),
     * and no overflow for large x.
     */
    static double acosh(double x) {
        if (!(x >= 1)) {
            return Double.NaN;
        }
        if (x > LARGE) {
            return Math.log(x) + Math.log(2);
        }
        double t = x - 1;
        return Math.log1p(t + Math.sqrt(t * (t + 2)));
    }

    /** atanh in double, from |x| so that log1p does not cancel near -1; atanh(+-1) is +-infinity. */
    static double atanh(double x) {
        double a = Math.abs(x);
        return Math.copySign(0.5 * Math.log1p(2 * a / (1 - a)), x);
    }

    @Override
    public NDArray toDegrees() {
        return floating(tensor().mul((float) (180 / Math.PI)));
    }

    @Override
    public NDArray toRadians() {
        return floating(tensor().mul((float) (Math.PI / 180)));
    }

    @Override
    public NDArray erf() {
        return floating(tensor().erf());
    }

    @Override
    public NDArray erfinv() {
        return floating(erfinv(tensor()));
    }

    /** Inverse error function (Giles' single-precision approximation), from jitNN operators. */
    static Tensor erfinv(Tensor x) {
        Tensor w = x.mul(x).neg().add(1).log().neg();
        Tensor small = w.add(-2.5f);
        Tensor p1 = poly(small, 2.81022636e-08f, 3.43273939e-07f, -3.5233877e-06f, -4.39150654e-06f, 0.00021858087f, -0.00125372503f, -0.00417768164f, 0.246640727f, 1.50140941f);
        Tensor large = w.sqrt().add(-3);
        Tensor p2 = poly(large, -0.000200214257f, 0.000100950558f, 0.00134934322f, -0.00367342844f, 0.00573950773f, -0.0076224613f, 0.00943887047f, 1.00167406f, 2.83297682f);
        return F.where(w.lt(Tensor.scalar(5)), p1, p2).mul(x);
    }

    private static Tensor poly(Tensor w, float... c) {
        Tensor p = Tensor.full(c[0], w.shape().dims());
        for (int i = 1; i < c.length; i++) {
            p = p.mul(w).add(c[i]);
        }
        return p;
    }

    @Override
    public NDArray clip(Number min, Number max) {
        JitnnNDArray h = HostValues.clip(this, min, max);
        return h != null ? h : same(tensor().clamp(min.floatValue(), max.floatValue()));
    }

    // ---------------------------------------------------------------- reductions

    private int[] allAxes() {
        int[] a = new int[shape.dimension()];
        for (int i = 0; i < a.length; i++) {
            a[i] = i;
        }
        return a;
    }

    private interface Reducer {
        Tensor apply(Tensor t, int axis, boolean keepDim);
    }

    private Tensor reduce(Reducer r, int[] axes, boolean keepDims) {
        int[] sorted = axes.clone();
        for (int i = 0; i < sorted.length; i++) {
            sorted[i] = axis(sorted[i]);
        }
        Arrays.sort(sorted);
        Tensor t = tensor();
        for (int i = sorted.length - 1; i >= 0; i--) {
            t = r.apply(t, sorted[i], keepDims);
        }
        return t;
    }

    @Override
    public NDArray max() {
        JitnnNDArray h = HostValues.reduce(this, null, false, HostValues.Reduce.MAX, dataType);
        return h != null ? h : same(tensor().reshape(-1).max(0, false));
    }

    @Override
    public NDArray max(int[] axes, boolean keepDims) {
        JitnnNDArray h = HostValues.reduce(this, axes, keepDims, HostValues.Reduce.MAX, dataType);
        return h != null ? h : same(reduce(Tensor::max, axes, keepDims));
    }

    @Override
    public NDArray min() {
        JitnnNDArray h = HostValues.reduce(this, null, false, HostValues.Reduce.MIN, dataType);
        return h != null ? h : same(tensor().reshape(-1).min(0, false));
    }

    @Override
    public NDArray min(int[] axes, boolean keepDims) {
        JitnnNDArray h = HostValues.reduce(this, axes, keepDims, HostValues.Reduce.MIN, dataType);
        return h != null ? h : same(reduce(Tensor::min, axes, keepDims));
    }

    @Override
    public NDArray sum() {
        if (dataType == DataType.COMPLEX64) {
            return wrap(tensor().reshape(-1, 2).sum(0, false), dataType);
        }
        JitnnNDArray h = HostValues.reduce(this, null, false, HostValues.Reduce.SUM, sumType());
        return h != null ? h : wrap(tensor().sum(), sumType());
    }

    @Override
    public NDArray sum(int[] axes, boolean keepDims) {
        JitnnNDArray h = HostValues.reduce(this, axes, keepDims, HostValues.Reduce.SUM, sumType());
        return h != null ? h : wrap(reduce(Tensor::sum, axes, keepDims), sumType());
    }

    private DataType sumType() {
        return dataType == DataType.BOOLEAN || dataType.isInteger() ? DataType.INT64 : dataType;
    }

    @Override
    public NDArray prod() {
        JitnnNDArray h = HostValues.reduce(this, null, false, HostValues.Reduce.PROD, sumType());
        return h != null ? h : wrap(tensor().prod(), sumType());
    }

    @Override
    public NDArray prod(int[] axes, boolean keepDims) {
        JitnnNDArray h = HostValues.reduce(this, axes, keepDims, HostValues.Reduce.PROD, sumType());
        return h != null ? h : wrap(reduce(Tensor::prod, axes, keepDims), sumType());
    }

    @Override
    public NDArray mean() {
        return floating(tensor().mean());
    }

    @Override
    public NDArray mean(int[] axes, boolean keepDims) {
        return floating(reduce(Tensor::mean, axes, keepDims));
    }

    @Override
    public NDArray cumSum() {
        return wrap(tensor().reshape(-1).cumsum(0), sumType());
    }

    @Override
    public NDArray cumSum(int axis) {
        return wrap(tensor().cumsum(axis(axis)), sumType());
    }

    @Override
    public NDArray cumProd(int axis) {
        return wrap(tensor().cumprod(axis(axis)), sumType());
    }

    @Override
    public NDArray cumProd(int axis, DataType type) {
        return wrap(tensor().cumprod(axis(axis)), type);
    }

    @Override
    public NDArray argMax() {
        return index(tensor().reshape(-1).argmax(0));
    }

    @Override
    public NDArray argMax(int axis) {
        return index(tensor().argmax(axis(axis)));
    }

    @Override
    public NDArray argMin() {
        return index(tensor().reshape(-1).argmin(0));
    }

    @Override
    public NDArray argMin(int axis) {
        return index(tensor().argmin(axis(axis)));
    }

    @Override
    public NDArray norm(boolean keepDims) {
        Tensor n = tensor().reshape(-1).norm(2, 0, false);
        return floating(keepDims ? n.reshape(ones(shape.dimension())) : n);
    }

    @Override
    public NDArray norm(int ord, int[] axes, boolean keepDims) {
        if (axes.length != 1) {
            return super.norm(ord, axes, keepDims);
        }
        return floating(tensor().norm(ord, axis(axes[0]), keepDims));
    }

    @Override
    public NDArray normalize(double p, long dim, double eps) {
        Tensor n = tensor().norm((int) p, axis((int) dim), true).maximum(Tensor.scalar((float) eps));
        return floating(tensor().div(n));
    }

    private static int[] ones(int n) {
        int[] d = new int[n];
        Arrays.fill(d, 1);
        return d;
    }

    // ---------------------------------------------------------------- shapes

    @Override
    public NDArray reshape(Shape newShape) {
        if (packed != null) {
            return repacked(resolved(newShape), dataType);
        }
        return keep(tensor().reshape(withPair(dims(newShape))));
    }

    /** {@code s} with its -1 axis (if any) resolved against this array's size. */
    private Shape resolved(Shape s) {
        long[] d = s.getShape().clone();
        long known = 1;
        int free = -1;
        for (int i = 0; i < d.length; i++) {
            if (d[i] == -1) {
                free = i;
            } else {
                known *= d[i];
            }
        }
        if (free >= 0) {
            d[free] = known == 0 ? 0 : shape.size() / known;
        }
        if (new Shape(d).size() != shape.size()) {
            throw new IllegalArgumentException("cannot reshape " + shape + " to " + s);
        }
        return new Shape(d);
    }

    @Override
    public NDArray flatten() {
        return keep(tensor().reshape(withPair(new int[] { -1 })));
    }

    @Override
    public NDArray flatten(int startDim, int endDim) {
        int s = axis(startDim);
        int e = axis(endDim);
        int[] d = new int[shape.dimension() - (e - s)];
        int k = 0;
        for (int i = 0; i < s; i++) {
            d[k++] = (int) shape.get(i);
        }
        int merged = 1;
        for (int i = s; i <= e; i++) {
            merged *= (int) shape.get(i);
        }
        d[k++] = merged;
        for (int i = e + 1; i < shape.dimension(); i++) {
            d[k++] = (int) shape.get(i);
        }
        return keep(tensor().reshape(withPair(d)));
    }

    @Override
    public NDArray expandDims(int axis) {
        return keep(tensor().unsqueeze(axis < 0 ? axis + shape.dimension() + 1 : axis));
    }

    @Override
    public NDArray squeeze(int[] axes) {
        if (shape.dimension() == 0) {
            // a scalar has no axis to remove (DJL accepts axis 0 there)
            return keep(tensor());
        }
        int[] sorted = axes.clone();
        for (int i = 0; i < sorted.length; i++) {
            sorted[i] = axis(sorted[i]);
        }
        Arrays.sort(sorted);
        Tensor t = tensor();
        for (int i = sorted.length - 1; i >= 0; i--) {
            t = t.squeeze(sorted[i]);
        }
        return keep(t);
    }

    @Override
    public NDArray squeeze() {
        int[] d = Arrays.stream(dims(shape)).filter(x -> x != 1).toArray();
        return keep(tensor().reshape(withPair(d)));
    }

    @Override
    public NDArray transpose() {
        int r = shape.dimension();
        int[] order = new int[r];
        for (int i = 0; i < r; i++) {
            order[i] = r - 1 - i;
        }
        return transpose(order);
    }

    @Override
    public NDArray transpose(int... axes) {
        JitnnNDArray h = HostValues.moved(this, p -> p.transpose(axes));
        if (h != null) {
            return h;
        }
        int[] order = axes.clone();
        int r = shape.dimension();
        if (order.length != r) {
            throw new IllegalArgumentException("permutation of length " + order.length + " for rank " + r);
        }
        boolean[] seen = new boolean[r];
        for (int i = 0; i < order.length; i++) {
            order[i] = axis(order[i]);
            if (order[i] < 0 || order[i] >= r) {
                throw new IllegalArgumentException("axis " + axes[i] + " out of range for rank " + r);
            }
            if (seen[order[i]]) {
                throw new IllegalArgumentException("repeated axis in permutation");
            }
            seen[order[i]] = true;
        }
        if (dataType == DataType.COMPLEX64) {
            order = Arrays.copyOf(order, order.length + 1);
            order[order.length - 1] = order.length - 1;
        }
        Tensor t = tensor();
        float[] v = t.numel() <= HOST_RESULT_MAX ? onHost(t, false) : null;
        if (v != null) {
            int[] d = t.shape().dims();
            int[] out = new int[d.length];
            for (int i = 0; i < out.length; i++) {
                out[i] = d[order[i]];
            }
            return wrap(Tensor.of(permuteOnHost(v, d, order), out), dataType);
        }
        return wrap(t.permute(order), dataType);
    }

    @Override
    public NDArray broadcast(Shape target) {
        JitnnNDArray h = HostValues.fits(target.size()) ? HostValues.moved(this, p -> p.broadcast(target)) : null;
        if (h != null) {
            return h;
        }
        return wrap(tensor().expand(ai.beestream.jitnn.Shape.of(dims(target))), dataType);
    }

    @Override
    public NDList split(long sections, int axis) {
        NDList h = HostValues.movedList(this, p -> p.split(sections, axis));
        if (h != null) {
            return h;
        }
        int ax = axis(axis);
        int size = (int) shape.get(ax);
        if (size % sections != 0) {
            throw new IllegalArgumentException("axis " + axis + " of " + shape + " does not split into " + sections + " equal sections");
        }
        int[] sizes = new int[(int) sections];
        Arrays.fill(sizes, (int) (size / sections));
        return list(tensor().split(ax, sizes));
    }

    @Override
    public NDList split(long[] indices, int axis) {
        NDList h = HostValues.movedList(this, p -> p.split(indices, axis));
        if (h != null) {
            return h;
        }
        int ax = axis(axis);
        int size = (int) shape.get(ax);
        long[] bounds = indices.length > 0 && indices[0] == 0 ? indices : prepend0(indices);
        int[] sizes = new int[bounds.length];
        for (int i = 0; i < bounds.length; i++) {
            long end = i + 1 < bounds.length ? bounds[i + 1] : size;
            sizes[i] = (int) Math.max(0, Math.min(end, size) - Math.min(bounds[i], size));
        }
        return list(tensor().split(ax, sizes));
    }

    private static long[] prepend0(long[] a) {
        long[] b = new long[a.length + 1];
        System.arraycopy(a, 0, b, 1, a.length);
        return b;
    }

    private NDList list(Tensor[] parts) {
        NDList out = new NDList(parts.length);
        for (Tensor p : parts) {
            out.add(wrap(p, dataType));
        }
        return out;
    }

    @Override
    public NDArray tile(long repeats) {
        JitnnNDArray h = HostValues.fits(shape.size() * repeats) ? HostValues.moved(this, p -> p.tile(repeats)) : null;
        if (h != null) {
            return h;
        }
        if (shape.size() == 0) {
            // DJL leaves an empty array as it is
            return wrap(tensor(), dataType);
        }
        if (shape.dimension() == 0) {
            return scalarAsRow().tile(1, repeats);
        }
        int[] r = ones(shape.dimension());
        Arrays.fill(r, (int) repeats);
        return wrap(tensor().tile(r), dataType);
    }

    @Override
    public NDArray tile(int axis, long repeats) {
        JitnnNDArray h = HostValues.fits(shape.size() * repeats) ? HostValues.moved(this, p -> p.tile(axis, repeats)) : null;
        if (h != null) {
            return h;
        }
        if (shape.dimension() == 0) {
            return scalarAsRow().tile(axis, repeats);
        }
        int[] r = ones(shape.dimension());
        r[axis(axis)] = (int) repeats;
        return wrap(tensor().tile(r), dataType);
    }

    @Override
    public NDArray tile(long[] repeats) {
        JitnnNDArray h = HostValues.fits(shape.size() * Arrays.stream(repeats).reduce(1, Math::multiplyExact))
                ? HostValues.moved(this, p -> p.tile(repeats))
                : null;
        if (h != null) {
            return h;
        }
        return wrap(tensor().tile(Arrays.stream(repeats).mapToInt(Math::toIntExact).toArray()), dataType);
    }

    @Override
    public NDArray tile(Shape desired) {
        long[] r = new long[desired.dimension()];
        int offset = desired.dimension() - shape.dimension();
        for (int i = 0; i < r.length; i++) {
            long have = i < offset ? 1 : shape.get(i - offset);
            if (have == 0 ? desired.get(i) != 0 : desired.get(i) % have != 0) {
                throw new IllegalArgumentException("cannot tile " + shape + " to " + desired);
            }
            r[i] = have == 0 ? 1 : desired.get(i) / have;
        }
        return tile(r);
    }

    @Override
    public NDArray repeat(int axis, long repeats) {
        JitnnNDArray h = HostValues.fits(shape.size() * repeats) ? HostValues.moved(this, p -> p.repeat(axis, repeats)) : null;
        if (h != null) {
            return h;
        }
        int ax = axis(axis);
        int[] d = dims(shape);
        Tensor t = tensor().unsqueeze(ax + 1);
        int[] target = new int[d.length + 1];
        for (int i = 0, k = 0; i < target.length; i++) {
            target[i] = i == ax + 1 ? (int) repeats : d[k++];
        }
        t = t.expand(ai.beestream.jitnn.Shape.of(target));
        d[ax] *= (int) repeats;
        return wrap(t.reshape(d), dataType);
    }

    @Override
    public NDArray repeat(long repeats) {
        NDArray r = this;
        for (int i = 0; i < shape.dimension(); i++) {
            r = r.repeat(i, repeats);
        }
        return r;
    }

    @Override
    public NDArray repeat(long[] repeats) {
        NDArray r = this;
        for (int i = 0; i < repeats.length; i++) {
            r = r.repeat(i, repeats[i]);
        }
        return r;
    }

    @Override
    public NDArray flip(int... axes) {
        JitnnNDArray h = HostValues.moved(this, p -> p.flip(axes));
        if (h != null) {
            return h;
        }
        int[] a = axes.clone();
        for (int i = 0; i < a.length; i++) {
            a[i] = axis(a[i]);
        }
        return wrap(F.flip(tensor(), a), dataType);
    }

    // ---------------------------------------------------------------- linear algebra

    @Override
    public NDArray matMul(NDArray other) {
        Tensor b = of(other);
        Tensor a = tensor();
        boolean vecA = a.rank() == 1;
        boolean vecB = b.rank() == 1;
        if (vecA) {
            a = a.unsqueeze(0);
        }
        if (vecB) {
            b = b.unsqueeze(1);
        }
        Tensor y = a.matmul(b);
        if (vecA) {
            y = y.squeeze(-2);
        }
        if (vecB) {
            y = y.squeeze(-1);
        }
        return arith(other, y);
    }

    @Override
    public NDArray dot(NDArray other) {
        if (shape.dimension() == 1 && other.getShape().dimension() == 1) {
            return arith(other, tensor().mul(of(other)).sum());
        }
        if (shape.isScalar() || other.getShape().isScalar()) {
            return mul(other);
        }
        Tensor b = of(other);
        if (b.rank() <= 2) {
            return matMul(other);
        }
        // NumPy dot: contract the last axis of this array with the second-to-last axis of other
        int rb = b.rank();
        int m = b.dim(rb - 2);
        if (tensor().dim(tensor().rank() - 1) != m) {
            throw new IllegalArgumentException("dot: the last axis of " + shape + " does not match the second-to-last axis of " + other.getShape());
        }
        int[] order = new int[rb];
        order[0] = rb - 2;
        for (int i = 0; i < rb - 2; i++) {
            order[i + 1] = i;
        }
        order[rb - 1] = rb - 1;
        Tensor b2 = b.permute(order).reshape(m, Math.toIntExact(b.numel() / m));
        Tensor a2 = tensor().reshape(Math.toIntExact(tensor().numel() / m), m);
        int ra = tensor().rank();
        int[] out = new int[ra - 1 + rb - 1];
        int k = 0;
        for (int i = 0; i < ra - 1; i++) {
            out[k++] = tensor().dim(i);
        }
        for (int i = 0; i < rb - 2; i++) {
            out[k++] = b.dim(i);
        }
        out[k] = b.dim(rb - 1);
        return arith(other, a2.matmul(b2).reshape(out));
    }

    @Override
    public NDArray batchDot(NDArray other) {
        return matMul(other);
    }

    @Override
    public NDArray batchMatMul(NDArray other) {
        return matMul(other);
    }

    // ---------------------------------------------------------------- softmax, sorting

    /** A scalar as a [1, 1] array: DJL tiles a scalar as a one-element row. */
    private JitnnNDArray scalarAsRow() {
        return wrap(tensor().reshape(1, 1), dataType);
    }

    private Tensor lastAxis(int axis, java.util.function.UnaryOperator<Tensor> f) {
        if (shape.dimension() == 0) {
            // a scalar is a one-element vector along the axis
            return f.apply(tensor().reshape(1)).reshape();
        }
        int ax = axis(axis);
        int last = shape.dimension() - 1;
        if (ax == last) {
            return f.apply(tensor());
        }
        return f.apply(tensor().transpose(ax, last)).transpose(ax, last);
    }

    @Override
    public NDArray softmax(int axis) {
        return floating(lastAxis(axis, Tensor::softmax));
    }

    @Override
    public NDArray logSoftmax(int axis) {
        return floating(lastAxis(axis, Tensor::logSoftmax));
    }

    @Override
    public NDArray argSort(int axis, boolean ascending) {
        return index(tensor().argsort(axis(axis), !ascending));
    }

    @Override
    public NDArray sort(int axis) {
        if (shape.dimension() == 0) {
            return wrap(tensor(), dataType);
        }
        return wrap(tensor().sort(axis(axis), false)[0], dataType);
    }

    @Override
    public NDArray sort() {
        return sort(-1);
    }

    @Override
    public NDList topK(int k, int axis, boolean largest, boolean sorted) {
        int ax = axis(axis);
        int last = shape.dimension() - 1;
        Tensor t = ax == last ? tensor() : tensor().transpose(ax, last);
        Tensor[] r = (largest ? t : t.neg()).topk(k);
        Tensor values = largest ? r[0] : r[0].neg();
        Tensor indices = r[1];
        if (ax != last) {
            values = values.transpose(ax, last);
            indices = indices.transpose(ax, last);
        }
        return new NDList(wrap(values, dataType), index(indices));
    }

    // ---------------------------------------------------------------- indexing

    private JitnnIndexer indexer() {
        return new JitnnIndexer(jm());
    }

    @Override
    public NDArray get(NDIndex index) {
        JitnnNDArray h = HostValues.get(this, index);
        if (h != null) {
            return h;
        }
        return indexer().get(this, index);
    }

    @Override
    public void set(NDIndex index, NDArray value) {
        indexer().set(this, index, value);
    }

    @Override
    public void set(NDIndex index, Number value) {
        indexer().set(this, index, value);
    }

    @Override
    public void set(NDIndex index, java.util.function.Function<NDArray, NDArray> function) {
        set(index, function.apply(get(index)));
    }

    @Override
    public void set(NDArray index, Number value) {
        if (!index.getDataType().isBoolean()) {
            // an integer index array selects along the first axis
            replace(wrap(AdvancedIndex.scatter(tensor(), AdvancedIndex.take(jm(), shape, index), Tensor.scalar(value.floatValue())), dataType));
            return;
        }
        Tensor mask = of(index);
        replace(wrap(F.where(mask.ne(Tensor.scalar(0)), Tensor.full(value.floatValue(), dims(shape)), tensor()), dataType));
    }

    @Override
    public void setScalar(NDIndex index, Number value) {
        indexer().setScalar(this, index, value);
    }

    @Override
    public NDArray gather(NDArray index, int axis) {
        Tensor idx = ints(of(index));
        int ax = axis(axis);
        Tensor x = tensor();
        for (int d = 0; d < Math.min(x.rank(), idx.rank()); d++) {
            if (d != ax && idx.dim(d) < x.dim(d)) {
                x = x.narrow(d, 0, idx.dim(d));
            }
        }
        return wrap(x.gather(ax, idx), dataType);
    }

    @Override
    public NDArray gatherNd(NDArray index) {
        // DJL indexes with the first axis of index (MXNet's layout); jitNN with the last (ONNX's)
        Tensor idx = of(index);
        if (idx.dtype() != DType.F32) {
            idx = idx.to(DType.F32);
        }
        int r = idx.rank();
        int[] order = new int[r];
        for (int i = 0; i < r - 1; i++) {
            order[i] = i + 1;
        }
        order[r - 1] = 0;
        return wrap(F.gatherND(tensor(), ints(r == 1 ? idx.reshape(1, (int) idx.dim(0)) : idx.permute(order))), dataType);
    }

    @Override
    public NDArray take(NDManager m, NDArray index) {
        Tensor idx = ints(of(index));
        Tensor flat = tensor().reshape(-1).indexSelect(0, idx.reshape(-1));
        return wrap(flat.reshape(idx.shape().dims()), dataType);
    }

    @Override
    public NDArray put(NDArray index, NDArray value) {
        Tensor idx = ints(of(index)).reshape(-1);
        Tensor v = of(value).reshape(-1);
        return wrap(tensor().reshape(-1).scatter(0, idx, v).reshape(dims(shape)), dataType);
    }

    @Override
    public NDArray scatter(NDArray index, NDArray value, int axis) {
        Tensor idx = ints(of(index));
        Tensor src = of(value);
        for (int d = 0; d < Math.min(src.rank(), idx.rank()); d++) {
            if (idx.dim(d) < src.dim(d)) {
                src = src.narrow(d, 0, idx.dim(d));
            }
        }
        return wrap(scatterInto(tensor(), axis(axis), idx, src, 0), dataType);
    }

    /** Scatters into the leading block of {@code base} that the index covers; the rest is kept. */
    private static Tensor scatterInto(Tensor base, int axis, Tensor idx, Tensor src, int d) {
        if (d >= base.rank() || d >= idx.rank()) {
            return base.scatter(axis, idx, src);
        }
        int k = idx.dim(d);
        if (d == axis || k >= base.dim(d)) {
            return scatterInto(base, axis, idx, src, d + 1);
        }
        Tensor head = scatterInto(base.narrow(d, 0, k), axis, idx, src, d + 1);
        return Tensor.cat(d, head, base.narrow(d, k, base.dim(d) - k));
    }

    @Override
    public NDArray oneHot(int depth, float onValue, float offValue, DataType type) {
        Tensor oh = F.oneHot(ints(tensor()), depth);
        if (onValue != 1 || offValue != 0) {
            oh = oh.mul(onValue - offValue).add(offValue);
        }
        return wrap(oh, type);
    }

    @Override
    public NDArray sequenceMask(NDArray sequenceLength, float value) {
        if (shape.dimension() < 2) {
            throw new IllegalArgumentException("sequenceMask needs an array of rank 2 or more, got " + shape);
        }
        int t = (int) shape.get(1);
        int[] md = ones(shape.dimension());
        md[1] = t;
        Tensor positions = Tensor.arange(0, t, 1).reshape(md);
        int[] ld = ones(shape.dimension());
        ld[0] = (int) shape.get(0);
        Tensor keep = positions.lt(of(sequenceLength).reshape(ld));
        Tensor full = Tensor.full(value, dims(shape));
        Tensor x = tensor();
        return wrap(F.where(keep.expand(x.shape()), x, full), dataType);
    }

    @Override
    public NDArray booleanMask(NDArray index, int axis) {
        int ax = axis(axis);
        if (index.getShape().isScalar()) {
            // NumPy: a scalar mask adds an axis of length 1 (true) or 0 (false)
            Tensor one = tensor().reshape(prepend(1, dims(shape)));
            return wrap(index.getBoolean() ? one : one.narrow(0, 0, 0), dataType);
        }
        if (ax == 0 && index.getShape().equals(shape)) {
            return wrap(tensor().maskedSelect(of(index)), dataType);
        }
        if (index.getShape().dimension() == 1 && ax < shape.dimension() && index.getShape().get(0) == shape.get(ax)) {
            // a 1-D mask over one axis (DJL's SSD translator filters [k, anchors] on axis 1 twice with the
            // same mask): the result size depends on the data, so the mask is read to the host once and
            // the kept positions go back as an INT32 index for one indexSelect. They are not remembered for
            // a persistent mask, whose values can be written in place
            JitnnNDArray mask = index instanceof JitnnNDArray j && (j.packed != null || !j.tensor.isPersistent()) ? j : null;
            int[] kept = mask != null ? mask.maskKept : null;
            if (kept == null) {
                float[] m = hostValues(jm().from(index));
                int[] k = new int[m.length];
                int c = 0;
                for (int i = 0; i < m.length; i++) {
                    if (m[i] != 0f) {
                        k[c++] = i;
                    }
                }
                kept = Arrays.copyOf(k, c);
                if (mask != null) {
                    // the same mask is often applied to several arrays: read it from the device once
                    mask.maskKept = kept;
                }
            }
            int count = kept.length;
            if (count == 0) {
                long[] empty = shape.getShape().clone();
                empty[ax] = 0;
                return getManager().zeros(new Shape(empty), dataType);
            }
            if (host != null && dataType != DataType.STRING && HostValues.fits(shape.size() / shape.get(ax) * count)) {
                // exact host values (FLOAT64, integers): selected from them, they stay exact and on the host
                long[] selected = shape.getShape().clone();
                selected[ax] = count;
                return HostValues.array(this, host.gather(selectedPositions(dims(shape), ax, kept)), new Shape(selected), dataType);
            }
            // the mask's read ran the plan that computed this array: select on the host rather than upload the array,
            // and the kept positions, to another plan and read the selection back
            Tensor t = tensor();
            float[] v = onHost(t, true);
            if (v != null) {
                int[] d = t.shape().dims();
                int[] out = d.clone();
                out[ax] = count;
                return wrap(Tensor.of(selectOnHost(v, d, ax, kept), out), dataType);
            }
            return wrap(t.indexSelect(ax, Tensor.of(kept, count)), dataType);
        }
        AdvancedIndex ix = AdvancedIndex.mask(jm(), shape, index, ax);
        return wrap(AdvancedIndex.gather(tensor(), ix), dataType);
    }

    private static int[] prepend(int d, int[] dims) {
        int[] r = new int[dims.length + 1];
        r[0] = d;
        System.arraycopy(dims, 0, r, 1, dims.length);
        return r;
    }

    @Override
    public NDArray nonzero() {
        return index(tensor().nonzero());
    }

    @Override
    public NDArray pad(Shape padding, double value) {
        // DJL (as PyTorch) lists the pads of the last axis first: (left, right, top, bottom, ...)
        int r = shape.dimension();
        int pairs = padding.dimension() / 2;
        if (padding.dimension() % 2 != 0 || pairs > r) {
            throw new IllegalArgumentException("padding " + padding + " does not fit an array of shape " + shape);
        }
        if (r - pairs < 2) {
            // the padded axes reach the first two: pad axis by axis with constant blocks
            Tensor t = tensor();
            for (int i = 0; i < pairs; i++) {
                int ax = r - 1 - i;
                int lo = (int) padding.get(2 * i);
                int hi = (int) padding.get(2 * i + 1);
                if (lo == 0 && hi == 0) {
                    continue;
                }
                int[] d = t.shape().dims().clone();
                List<Tensor> parts = new java.util.ArrayList<>();
                if (lo > 0) {
                    d[ax] = lo;
                    parts.add(Tensor.full((float) value, d.clone()));
                }
                parts.add(t);
                if (hi > 0) {
                    d[ax] = hi;
                    parts.add(Tensor.full((float) value, d.clone()));
                }
                t = Tensor.cat(ax, parts.toArray(new Tensor[0]));
            }
            return wrap(t, dataType);
        }
        int[] before = new int[r - 2];
        int[] after = new int[r - 2];
        for (int i = 0; i < pairs; i++) {
            before[r - 3 - i] = (int) padding.get(2 * i);
            after[r - 3 - i] = (int) padding.get(2 * i + 1);
        }
        return wrap(F.pad(tensor(), before, after, F.PadMode.CONSTANT, (float) value), dataType);
    }

    // ---------------------------------------------------------------- shapes, reductions and maths

    @Override
    public NDArray repeat(Shape desiredShape) {
        // DJL aligns the desired shape with the last axes
        int r = shape.dimension();
        int k = desiredShape.dimension();
        if (k > r) {
            throw new IllegalArgumentException("cannot repeat " + shape + " to " + desiredShape);
        }
        long[] reps = new long[r];
        Arrays.fill(reps, 1);
        for (int i = 0; i < k; i++) {
            int a = r - k + i;
            long have = shape.get(a);
            long want = desiredShape.get(i);
            if (have == 0 || want % have != 0) {
                throw new IllegalArgumentException("cannot repeat " + shape + " to " + desiredShape);
            }
            reps[a] = want / have;
        }
        return repeat(reps);
    }

    /** NumPy's roll; DJL declares it from 0.39 on, so there is no {@code @Override} for 0.38. */
    public NDArray roll(long[] shifts, int[] axes) {
        if (axes.length == 0) {
            if (shifts.length != 1) {
                throw new IllegalArgumentException("a roll of the flattened array takes one shift, got " + shifts.length);
            }
            return wrap(rollAxis(tensor().reshape(tensor().numel()), 0, shifts[0]).reshape(dims(shape)), dataType);
        }
        if (shifts.length != axes.length) {
            throw new IllegalArgumentException(shifts.length + " shifts for " + axes.length + " axes");
        }
        Tensor t = tensor();
        for (int i = 0; i < axes.length; i++) {
            t = rollAxis(t, axis(axes[i]), shifts[i]);
        }
        return wrap(t, dataType);
    }

    private static Tensor rollAxis(Tensor t, int axis, long shift) {
        int n = t.dim(axis);
        int s = n == 0 ? 0 : (int) Math.floorMod(shift, (long) n);
        if (s == 0) {
            return t;
        }
        return Tensor.cat(axis, t.narrow(axis, n - s, s), t.narrow(axis, 0, n - s));
    }

    @Override
    public NDArray rotate90(int times, int[] axes) {
        if (axes.length != 2) {
            throw new IllegalArgumentException("rotate90 takes two axes, got " + axes.length);
        }
        int a = axis(axes[0]);
        int b = axis(axes[1]);
        if (a == b) {
            throw new IllegalArgumentException("rotate90 needs two different axes");
        }
        Tensor t = switch (Math.floorMod(times, 4)) {
            case 1 -> F.flip(tensor(), b).transpose(a, b);
            case 2 -> F.flip(tensor(), a, b);
            case 3 -> F.flip(tensor(), a).transpose(a, b);
            default -> tensor();
        };
        return wrap(t, dataType);
    }

    @Override
    public NDArray diagonal() {
        return diagonal(0, 0, 1);
    }

    @Override
    public NDArray diagonal(int offset) {
        return diagonal(offset, 0, 1);
    }

    @Override
    public NDArray diagonal(int offset, int axis1, int axis2) {
        return wrap(diagonalOf(offset, axis1, axis2), dataType);
    }

    /** NumPy's diagonal: the other axes in order, then the diagonal. */
    private Tensor diagonalOf(int offset, int axis1, int axis2) {
        int r = shape.dimension();
        int a = axis(axis1);
        int b = axis(axis2);
        if (r < 2 || a == b) {
            throw new IllegalArgumentException("diagonal needs two different axes of an array of rank 2 or more, got " + shape);
        }
        int[] d = dims(shape);
        int len = offset >= 0 ? Math.max(0, Math.min(d[a], d[b] - offset)) : Math.max(0, Math.min(d[a] + offset, d[b]));
        int[] stride = new int[r];
        for (int i = r - 1, s = 1; i >= 0; i--) {
            stride[i] = s;
            s *= d[i];
        }
        int[] other = new int[r - 2];
        for (int i = 0, k = 0; i < r; i++) {
            if (i != a && i != b) {
                other[k++] = i;
            }
        }
        int[] out = new int[r - 1];
        int count = len;
        for (int i = 0; i < other.length; i++) {
            out[i] = d[other[i]];
            count *= d[other[i]];
        }
        out[r - 2] = len;
        int[] pos = new int[count];
        int[] coord = new int[r - 1];
        int startA = offset >= 0 ? 0 : -offset;
        int startB = offset >= 0 ? offset : 0;
        for (int p = 0; p < count; p++) {
            int off = 0;
            for (int i = 0; i < other.length; i++) {
                off += coord[i] * stride[other[i]];
            }
            int j = coord[r - 2];
            pos[p] = off + (startA + j) * stride[a] + (startB + j) * stride[b];
            for (int i = r - 2; i >= 0; i--) {
                if (++coord[i] < out[i]) {
                    break;
                }
                coord[i] = 0;
            }
        }
        return AdvancedIndex.gather(tensor(), AdvancedIndex.positions(pos, out));
    }

    @Override
    public NDArray trace(int offset, int axis1, int axis2) {
        Tensor diag = diagonalOf(offset, axis1, axis2);
        int last = diag.rank() - 1;
        Tensor sum = diag.dim(last) == 0 ? Tensor.zeros(Arrays.copyOf(diag.shape().dims(), last)) : diag.sum(last, false);
        return wrap(sum, sumType());
    }

    @Override
    public NDArray diff(int n, int dim) {
        int a = axis(dim);
        Tensor t = tensor();
        for (int i = 0; i < n; i++) {
            int len = t.dim(a);
            if (len <= 1) {
                t = t.narrow(a, 0, 0);
                break;
            }
            t = t.narrow(a, 1, len - 1).sub(t.narrow(a, 0, len - 1));
        }
        return wrap(t, dataType);
    }

    @Override
    public NDArray median() {
        return quantile(50, null);
    }

    @Override
    public NDArray median(int[] axes) {
        return quantile(50, axes);
    }

    @Override
    public NDArray percentile(Number percentile) {
        return quantile(percentile.doubleValue(), null);
    }

    @Override
    public NDArray percentile(Number percentile, int[] axes) {
        return quantile(percentile.doubleValue(), axes);
    }

    /** NumPy's percentile with linear interpolation, over {@code axes} (all when null), on the host. */
    private NDArray quantile(double percent, int[] axes) {
        if (percent < 0 || percent > 100) {
            throw new IllegalArgumentException("percentile must be in [0, 100], got " + percent);
        }
        int r = shape.dimension();
        boolean[] reduced = new boolean[r];
        if (axes == null) {
            Arrays.fill(reduced, true);
        } else {
            for (int x : axes) {
                reduced[axis(x)] = true;
            }
        }
        int[] d = dims(shape);
        int[] order = new int[r];
        int k = 0;
        List<Integer> kept = new java.util.ArrayList<>();
        for (int i = 0; i < r; i++) {
            if (!reduced[i]) {
                order[k++] = i;
                kept.add(d[i]);
            }
        }
        int lane = 1;
        for (int i = 0; i < r; i++) {
            if (reduced[i]) {
                order[k++] = i;
                lane *= d[i];
            }
        }
        Tensor t = tensor();
        boolean moved = false;
        for (int i = 0; i < r; i++) {
            moved |= order[i] != i;
        }
        if (moved) {
            t = t.permute(order);
        }
        float[] v = hostValues(t);
        int lanes = lane == 0 ? 0 : v.length / lane;
        if (lane == 0) {
            lanes = 1;
            for (int x : kept) {
                lanes *= x;
            }
        }
        float[] out = new float[lanes];
        double[] buf = new double[lane];
        for (int l = 0; l < lanes; l++) {
            if (lane == 0) {
                out[l] = Float.NaN;
                continue;
            }
            for (int i = 0; i < lane; i++) {
                buf[i] = v[l * lane + i];
            }
            Arrays.sort(buf);
            double pos = percent * (lane - 1) / 100.0;
            int lo = (int) Math.floor(pos);
            int hi = (int) Math.ceil(pos);
            out[l] = (float) (buf[lo] + (buf[hi] - buf[lo]) * (pos - lo));
        }
        return floating(Tensor.of(out, kept.stream().mapToInt(Integer::intValue).toArray()));
    }

    @Override
    public NDArray gammaln() {
        return exact(JitnnNDArray::lgamma, () -> lgamma(tensor()));
    }

    /**
     * log|Gamma(x)| as tensor operators: Stirling's series at x + 6, shifted back by the logs of
     * x, x + 1, ..., x + 5, and the reflection formula below 0.5. Accurate to FP32 away from the poles.
     */
    private static Tensor lgamma(Tensor x) {
        Tensor reflect = x.lt(Tensor.scalar(0.5f));
        Tensor y = F.where(reflect, x.neg().add(1f), x);
        Tensor z = y.add(6f);
        Tensor zi = z.reciprocal();
        Tensor zi2 = zi.square();
        Tensor series = zi.mul(zi2.mul(zi2.mul(1f / 1260f).add(-1f / 360f)).add(1f / 12f));
        Tensor stirling = z.add(-0.5f).mul(z.log()).sub(z).add((float) (0.5 * Math.log(2 * Math.PI))).add(series);
        Tensor shift = y.log();
        for (int k = 1; k < 6; k++) {
            shift = shift.add(y.add(k).log());
        }
        Tensor l = stirling.sub(shift);
        // log|Gamma(x)| = log(pi / |sin(pi x)|) - log Gamma(1 - x)
        Tensor reflected = l.neg().add((float) Math.log(Math.PI)).sub(x.mul((float) Math.PI).sin().abs().log());
        return F.where(reflect, reflected, l);
    }

    /** log|Gamma(x)| in double, the same series as {@link #lgamma(Tensor)} with one more term. */
    static double lgamma(double x) {
        if (x < 0.5) {
            return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
        }
        double z = x + 6;
        double zi = 1 / z;
        double zi2 = zi * zi;
        double series = zi * (1.0 / 12 - zi2 * (1.0 / 360 - zi2 * (1.0 / 1260 - zi2 / 1680)));
        double shift = 0;
        for (int k = 0; k < 6; k++) {
            shift += Math.log(x + k);
        }
        return (z - 0.5) * Math.log(z) - z + 0.5 * Math.log(2 * Math.PI) + series - shift;
    }

    @Override
    public NDArray xlogy(NDArray other) {
        Tensor y = of(other);
        Tensor r = F.where(tensor().eq(Tensor.scalar(0)), Tensor.scalar(0), tensor().mul(y.log()));
        return floating(r);
    }

    @Override
    public NDArray inverse() {
        return floating(ai.beestream.jitnn.Linalg.inv(tensor()));
    }

    @Override
    public NDList unique(Integer dim, boolean sorted, boolean returnInverse, boolean returnCounts) {
        int[] d = dims(shape);
        Tensor t = tensor();
        int rows;
        int[] rest;
        int ax = dim == null ? -1 : axis(dim);
        if (ax < 0) {
            rows = tensor().numel();
            rest = new int[0];
        } else {
            int r = d.length;
            int[] order = new int[r];
            order[0] = ax;
            for (int i = 0, k = 1; i < r; i++) {
                if (i != ax) {
                    order[k++] = i;
                }
            }
            if (ax != 0) {
                t = t.permute(order);
            }
            rows = d[ax];
            rest = new int[r - 1];
            for (int i = 1; i < r; i++) {
                rest[i - 1] = d[order[i]];
            }
        }
        int width = 1;
        for (int x : rest) {
            width *= x;
        }
        float[] v = hostValues(t);
        for (int i = 0; i < v.length; i++) {
            if (v[i] == 0f) {
                v[i] = 0f; // -0.0 and 0.0 are one value
            }
        }
        final int w = width;
        Integer[] idx = new Integer[rows];
        for (int i = 0; i < rows; i++) {
            idx[i] = i;
        }
        java.util.Comparator<Integer> byRow = (p, q) -> java.util.Arrays.compare(v, p * w, p * w + w, v, q * w, q * w + w);
        // unique rows, in sorted order or in order of first appearance
        java.util.Map<Integer, Integer> group = new java.util.TreeMap<>(byRow);
        List<Integer> firsts = new java.util.ArrayList<>();
        int[] inverse = new int[rows];
        for (int i = 0; i < rows; i++) {
            Integer g = group.get(i);
            if (g == null) {
                g = firsts.size();
                group.put(i, g);
                firsts.add(i);
            }
            inverse[i] = g;
        }
        int u = firsts.size();
        int[] rank = new int[u];
        if (sorted) {
            int k = 0;
            for (Integer first : group.keySet()) {
                rank[group.get(first)] = k++;
            }
        } else {
            for (int g = 0; g < u; g++) {
                rank[g] = g;
            }
        }
        float[] values = new float[u * w];
        float[] counts = new float[u];
        for (int g = 0; g < u; g++) {
            System.arraycopy(v, firsts.get(g) * w, values, rank[g] * w, w);
        }
        float[] inv = new float[rows];
        for (int i = 0; i < rows; i++) {
            inv[i] = rank[inverse[i]];
            counts[rank[inverse[i]]]++;
        }
        int[] vd = new int[rest.length + 1];
        vd[0] = u;
        System.arraycopy(rest, 0, vd, 1, rest.length);
        Tensor vt = Tensor.of(values, vd);
        if (ax > 0) {
            int r = d.length;
            int[] back = new int[r];
            for (int i = 0; i < r; i++) {
                back[i] = i == ax ? 0 : (i < ax ? i + 1 : i);
            }
            vt = vt.permute(back);
        }
        JitnnNDArray none = wrap(Tensor.of(new float[0], 0), DataType.INT64);
        return new NDList(wrap(vt, dataType),
                returnInverse ? wrap(Tensor.of(inv, ax < 0 ? d : new int[] { rows }), DataType.INT64) : none,
                returnCounts ? wrap(Tensor.of(counts, u), DataType.INT64) : none);
    }

    // ---------------------------------------------------------------- sparse arrays (held dense)

    @Override
    public ai.djl.ndarray.types.SparseFormat getSparseFormat() {
        return sparse;
    }

    JitnnNDArray sparse(ai.djl.ndarray.types.SparseFormat fmt) {
        sparse = fmt;
        return this;
    }

    @Override
    public NDArray toDense() {
        return sparse == ai.djl.ndarray.types.SparseFormat.DENSE ? this : wrap(tensor().mul(1f), dataType);
    }

    @Override
    public NDArray toSparse(ai.djl.ndarray.types.SparseFormat fmt) {
        return wrap(tensor().mul(1f), dataType).sparse(fmt);
    }

    // ---------------------------------------------------------------- complex numbers and Fourier transforms

    /** This array as (re, im) pairs: a complex array's own tensor, a real one with zero imaginary parts. */
    private Tensor asComplex() {
        if (dataType == DataType.COMPLEX64) {
            return tensor();
        }
        Tensor t = tensor();
        Tensor re = t.unsqueeze(t.rank());
        return Tensor.cat(t.rank(), re, Tensor.zeros(re.shape().dims()));
    }

    private DataType checkReal(String op) {
        if (dataType == DataType.COMPLEX64) {
            throw new IllegalArgumentException(op + " takes a real array, got " + dataType);
        }
        return DataType.FLOAT32;
    }

    private int complexAxis(long axis) {
        int r = shape.dimension();
        int a = (int) (axis < 0 ? axis + r : axis);
        if (a < 0 || a >= r) {
            throw new IllegalArgumentException("axis " + axis + " is out of range for shape " + shape);
        }
        return a;
    }

    @Override
    public NDArray complex() {
        checkReal("complex");
        return wrap(tensor(), DataType.COMPLEX64);
    }

    @Override
    public NDArray real() {
        if (dataType != DataType.COMPLEX64) {
            throw new IllegalArgumentException("real takes a complex array, got " + dataType);
        }
        return wrap(tensor(), DataType.FLOAT32);
    }

    @Override
    public NDArray conj() {
        if (dataType != DataType.COMPLEX64) {
            return duplicate();
        }
        return wrap(tensor().mul(Tensor.of(new float[] { 1f, -1f }, 2)), DataType.COMPLEX64);
    }

    @Override
    public NDArray fft(long length, long axis) {
        return wrap(ai.beestream.jitnn.Fft.fft(asComplex(), (int) length, complexAxis(axis), ai.beestream.jitnn.Fft.Norm.BACKWARD), DataType.COMPLEX64);
    }

    @Override
    public NDArray ifft(long length, long axis) {
        return wrap(ai.beestream.jitnn.Fft.ifft(asComplex(), (int) length, complexAxis(axis), ai.beestream.jitnn.Fft.Norm.BACKWARD), DataType.COMPLEX64);
    }

    @Override
    public NDArray rfft(long length, long axis) {
        checkReal("rfft");
        return wrap(ai.beestream.jitnn.Fft.rfft(tensor(), (int) length, complexAxis(axis), ai.beestream.jitnn.Fft.Norm.BACKWARD), DataType.COMPLEX64);
    }

    @Override
    public NDArray irfft(long length, long axis) {
        return wrap(ai.beestream.jitnn.Fft.irfft(asComplex(), (int) length, complexAxis(axis), ai.beestream.jitnn.Fft.Norm.BACKWARD), DataType.FLOAT32);
    }

    @Override
    public NDArray fft2(long[] sizes, long[] axes) {
        return fourier2(sizes, axes, false);
    }

    @Override
    public NDArray ifft2(long[] sizes, long[] axes) {
        return fourier2(sizes, axes, true);
    }

    private NDArray fourier2(long[] sizes, long[] axes, boolean inverse) {
        if (sizes.length != axes.length) {
            throw new IllegalArgumentException(sizes.length + " sizes for " + axes.length + " axes");
        }
        Tensor t = asComplex();
        for (int i = axes.length - 1; i >= 0; i--) {
            int a = complexAxis(axes[i]);
            t = inverse ? ai.beestream.jitnn.Fft.ifft(t, (int) sizes[i], a, ai.beestream.jitnn.Fft.Norm.BACKWARD)
                    : ai.beestream.jitnn.Fft.fft(t, (int) sizes[i], a, ai.beestream.jitnn.Fft.Norm.BACKWARD);
        }
        return wrap(t, DataType.COMPLEX64);
    }

    @Override
    public NDArray stft(long nFft, long hopLength, boolean center, NDArray window, boolean normalize, boolean returnComplex) {
        checkReal("stft");
        Tensor w = window == null ? null : of(window);
        Tensor spec = ai.beestream.jitnn.Fft.stft(tensor(), (int) nFft, (int) hopLength, w, center, normalize);
        return wrap(spec, returnComplex ? DataType.COMPLEX64 : DataType.FLOAT32);
    }
}
