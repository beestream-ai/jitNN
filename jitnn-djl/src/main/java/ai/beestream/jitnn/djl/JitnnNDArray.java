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
     * closing (from any thread) and handing the array another tensor ({@link #replace}, {@link #intern}) take the
     * array's count off the upload exactly once.
     */
    private Upload upload;

    JitnnNDArray(JitnnNDManager manager, Tensor tensor, DataType dataType) {
        super(manager, manager.alternative(), shapeOf(tensor), dataType, UUID.randomUUID().toString());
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

    /**
     * Values packed four to an INT32 word (value i in bits 8 (i % 4) to 8 (i % 4) + 7 of word i / 4), unpacked on the
     * device as FP32 in the shape {@code dims}. The shift and mask amounts are made on the device from the first word
     * (0 * w + c, one element, broadcast): host constants would be one more upload in every plan.
     */
    static Tensor unpack(Tensor words, int count, boolean signed, int[] dims) {
        Tensor zero = words.to(DType.F32).narrow(0, 0, 1).mul(0f);
        Tensor[] bytes = new Tensor[4];
        for (int k = 0; k < 4; k++) {
            Tensor b;
            if (signed) {
                // the byte moved to the top and shifted back down, which extends its sign
                b = (k == 3 ? words : words.shiftLeft(intConstant(zero, 24 - 8 * k))).shiftRight(intConstant(zero, 24));
            } else {
                b = (k == 0 ? words : words.shiftRight(intConstant(zero, 8 * k))).bitwiseAnd(intConstant(zero, 255));
            }
            bytes[k] = b.to(DType.F32).unsqueeze(1);
        }
        Tensor v = Tensor.cat(1, bytes).reshape(-1);
        if (v.numel() != count) {
            v = v.narrow(0, 0, count);
        }
        return v.reshape(dims);
    }

    /**
     * Integer values in [0, 255] (an FP32 tensor, {@code numel} a multiple of 4) packed four to an INT32 word on the
     * device, for {@link #unpack}.
     */
    static Tensor pack(Tensor v) {
        int m = v.numel() / 4;
        Tensor q = v.reshape(m, 4);
        Tensor zero = q.narrow(0, 0, 1).narrow(1, 0, 1).reshape(1).mul(0f);
        Tensor w = q.narrow(1, 0, 1).reshape(m).to(DType.I32);
        for (int k = 1; k < 4; k++) {
            w = w.bitwiseOr(q.narrow(1, k, 1).reshape(m).to(DType.I32).shiftLeft(intConstant(zero, 8 * k)));
        }
        return w;
    }

    /** An INT32 tensor of {@code zero}'s shape (one element) holding {@code c}, computed on the device from {@code zero} (FP32 zeros). */
    private static Tensor intConstant(Tensor zero, int c) {
        return zero.add((float) c).to(DType.I32);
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
            return Arrays.copyOf(((uk.ac.manchester.tornado.api.types.arrays.FloatArray) a).toHeapArray(), n);
        }
        if (!s.isHostValid()) {
            return null;
        }
        return Arrays.copyOf(((uk.ac.manchester.tornado.api.types.arrays.FloatArray) s.host()).toHeapArray(), n);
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

    JitnnNDManager jm() {
        return (JitnnNDManager) manager;
    }

    JitnnNDArray wrap(Tensor t, DataType type) {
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
        Upload left;
        synchronized (this) {
            tensor = t;
            packed = null;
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

    /** A result of the same DJL type as this array (integer types truncate). */
    JitnnNDArray same(Tensor t) {
        return wrap(dataType.isFloating() ? t : t.trunc(), dataType);
    }

    /**
     * A result of this array and scalar {@code n}: an integer array with a floating scalar gives
     * FLOAT32 (as in PyTorch, so {@code uint8.div(255.0)} does not truncate); otherwise this type.
     */
    JitnnNDArray withScalar(Number n, Tensor t) {
        boolean floatScalar = n instanceof Float || n instanceof Double;
        return floatScalar && !dataType.isFloating() ? wrap(t, DataType.FLOAT32) : same(t);
    }

    JitnnNDArray floating(Tensor t) {
        return wrap(t, dataType.isFloating() ? dataType : DataType.FLOAT32);
    }

    JitnnNDArray bool(Tensor t) {
        return wrap(t, DataType.BOOLEAN);
    }

    JitnnNDArray index(Tensor t) {
        return wrap(t.dtype() == DType.I32 ? t.to(DType.F32) : t, DataType.INT64);
    }

    /** The jitNN tensor of any NDArray, copying arrays of other engines. */
    Tensor of(NDArray other) {
        return jm().from(other).tensor();
    }

    static Tensor scalar(Number n) {
        return Tensor.scalar(n.floatValue());
    }

    /** INT32 indices on the device. */
    static Tensor ints(Tensor t) {
        return t.dtype() == DType.I32 ? t : t.to(DType.I32);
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
        return dataType == DataType.BOOLEAN ? o : dataType;
    }

    private JitnnNDArray arith(NDArray other, Tensor result) {
        DataType type = promote(other);
        return wrap(type.isFloating() ? result : result.trunc(), type);
    }

    /** Makes this array hold {@code result} (the in-place operators); returns this array. */
    JitnnNDArray replace(JitnnNDArray result) {
        maskKept = null;
        rebind(result.tensor(), result.upload());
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
        dataType = r.dataType;
        shape = r.shape;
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
        if (dataType == DataType.STRING) {
            throw new UnsupportedOperationException("jitNN arrays hold numbers");
        }
        float[] v = hostValues();
        int n = Math.toIntExact(shape.size());
        ByteBuffer bb = jm().allocateDirect(n * dataType.getNumOfBytes());
        for (int i = 0; i < n; i++) {
            float x = v[i];
            switch (dataType) {
                case FLOAT32 -> bb.putFloat(x);
                case FLOAT64 -> bb.putDouble(x);
                case FLOAT16 -> bb.putShort(Float.floatToFloat16(x));
                case BFLOAT16 -> bb.putShort((short) (Float.floatToRawIntBits(x) >>> 16));
                case INT32, UINT32 -> bb.putInt((int) (long) x);
                case INT64, UINT64 -> bb.putLong((long) x);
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
        if (dataType == DataType.FLOAT32) {
            return hostValues();
        }
        return super.toFloatArray();
    }

    @Override
    public NDArray toType(DataType type, boolean copy) {
        if (type == dataType && !copy) {
            return this;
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
        return NDFormat.format(this, 100, 10, 10, 20);
    }

    // ---------------------------------------------------------------- gradients

    @Override
    public void setRequiresGradient(boolean requiresGrad) {
        if (requiresGrad) {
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
        return wrap(tensor().detach(), dataType);
    }

    void clearGradient() {
        if (!isReleased()) {
            if (packed == null) {
                tensor.zeroGrad();
            }
        }
    }

    // ---------------------------------------------------------------- comparisons and logic

    @Override
    public NDArray eq(Number n) {
        return bool(tensor().eq(scalar(n)));
    }

    @Override
    public NDArray eq(NDArray other) {
        return bool(tensor().eq(of(other)));
    }

    @Override
    public NDArray neq(Number n) {
        return bool(tensor().ne(scalar(n)));
    }

    @Override
    public NDArray neq(NDArray other) {
        return bool(tensor().ne(of(other)));
    }

    @Override
    public NDArray gt(Number n) {
        return bool(tensor().gt(scalar(n)));
    }

    @Override
    public NDArray gt(NDArray other) {
        return bool(tensor().gt(of(other)));
    }

    @Override
    public NDArray gte(Number n) {
        return bool(tensor().ge(scalar(n)));
    }

    @Override
    public NDArray gte(NDArray other) {
        return bool(tensor().ge(of(other)));
    }

    @Override
    public NDArray lt(Number n) {
        return bool(tensor().lt(scalar(n)));
    }

    @Override
    public NDArray lt(NDArray other) {
        return bool(tensor().lt(of(other)));
    }

    @Override
    public NDArray lte(Number n) {
        return bool(tensor().le(scalar(n)));
    }

    @Override
    public NDArray lte(NDArray other) {
        return bool(tensor().le(of(other)));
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
        if (other == null || isReleased() || other.isReleased() || !shape.equals(other.getShape())) {
            return false;
        }
        return Arrays.equals(toFloatArrayAny(this), toFloatArrayAny(other));
    }

    private static float[] toFloatArrayAny(NDArray a) {
        return a instanceof JitnnNDArray j ? j.hostValues() : a.toType(DataType.FLOAT32, false).toFloatArray();
    }

    // ---------------------------------------------------------------- arithmetic

    @Override
    public NDArray add(Number n) {
        return withScalar(n, tensor().add(n.floatValue()));
    }

    @Override
    public NDArray add(NDArray other) {
        return arith(other, tensor().add(of(other)));
    }

    @Override
    public NDArray sub(Number n) {
        return withScalar(n, tensor().add(-n.floatValue()));
    }

    @Override
    public NDArray sub(NDArray other) {
        return arith(other, tensor().sub(of(other)));
    }

    @Override
    public NDArray mul(Number n) {
        return withScalar(n, tensor().mul(n.floatValue()));
    }

    @Override
    public NDArray mul(NDArray other) {
        return arith(other, tensor().mul(of(other)));
    }

    @Override
    public NDArray div(Number n) {
        return withScalar(n, tensor().div(scalar(n)));
    }

    @Override
    public NDArray div(NDArray other) {
        return arith(other, tensor().div(of(other)));
    }

    @Override
    public NDArray mod(Number n) {
        return withScalar(n, tensor().remainder(scalar(n)));
    }

    @Override
    public NDArray mod(NDArray other) {
        return arith(other, tensor().remainder(of(other)));
    }

    @Override
    public NDArray pow(Number n) {
        return withScalar(n, tensor().pow(n.floatValue()));
    }

    @Override
    public NDArray pow(NDArray other) {
        return arith(other, tensor().pow(of(other)));
    }

    @Override
    public NDArray maximum(Number n) {
        return withScalar(n, tensor().maximum(scalar(n)));
    }

    @Override
    public NDArray maximum(NDArray other) {
        return arith(other, tensor().maximum(of(other)));
    }

    @Override
    public NDArray minimum(Number n) {
        return withScalar(n, tensor().minimum(scalar(n)));
    }

    @Override
    public NDArray minimum(NDArray other) {
        return arith(other, tensor().minimum(of(other)));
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
        return same(tensor().sign());
    }

    @Override
    public NDArray neg() {
        return same(tensor().neg());
    }

    @Override
    public NDArray abs() {
        return same(tensor().abs());
    }

    @Override
    public NDArray square() {
        return same(tensor().square());
    }

    @Override
    public NDArray sqrt() {
        return floating(tensor().sqrt());
    }

    @Override
    public NDArray cbrt() {
        return floating(tensor().sign().mul(tensor().abs().pow(1f / 3)));
    }

    @Override
    public NDArray floor() {
        return same(tensor().floor());
    }

    @Override
    public NDArray ceil() {
        return same(tensor().ceil());
    }

    @Override
    public NDArray round() {
        return same(tensor().round());
    }

    @Override
    public NDArray trunc() {
        return same(tensor().trunc());
    }

    @Override
    public NDArray exp() {
        return floating(tensor().exp());
    }

    @Override
    public NDArray log() {
        return floating(tensor().log());
    }

    @Override
    public NDArray log10() {
        return floating(tensor().log().mul((float) (1 / Math.log(10))));
    }

    @Override
    public NDArray log2() {
        return floating(tensor().log().mul((float) (1 / Math.log(2))));
    }

    @Override
    public NDArray sin() {
        return floating(tensor().sin());
    }

    @Override
    public NDArray cos() {
        return floating(tensor().cos());
    }

    @Override
    public NDArray tan() {
        return floating(tensor().tan());
    }

    @Override
    public NDArray asin() {
        return floating(tensor().asin());
    }

    @Override
    public NDArray acos() {
        return floating(tensor().acos());
    }

    @Override
    public NDArray atan() {
        return floating(tensor().atan());
    }

    @Override
    public NDArray sinh() {
        return floating(tensor().sinh());
    }

    @Override
    public NDArray cosh() {
        return floating(tensor().cosh());
    }

    @Override
    public NDArray tanh() {
        return floating(tensor().tanh());
    }

    @Override
    public NDArray asinh() {
        return floating(tensor().asinh());
    }

    @Override
    public NDArray acosh() {
        return floating(tensor().acosh());
    }

    @Override
    public NDArray atanh() {
        return floating(tensor().atanh());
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
        return same(tensor().clamp(min.floatValue(), max.floatValue()));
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
        return same(tensor().reshape(-1).max(0, false));
    }

    @Override
    public NDArray max(int[] axes, boolean keepDims) {
        return same(reduce(Tensor::max, axes, keepDims));
    }

    @Override
    public NDArray min() {
        return same(tensor().reshape(-1).min(0, false));
    }

    @Override
    public NDArray min(int[] axes, boolean keepDims) {
        return same(reduce(Tensor::min, axes, keepDims));
    }

    @Override
    public NDArray sum() {
        return wrap(tensor().sum(), sumType());
    }

    @Override
    public NDArray sum(int[] axes, boolean keepDims) {
        return wrap(reduce(Tensor::sum, axes, keepDims), sumType());
    }

    private DataType sumType() {
        return dataType == DataType.BOOLEAN ? DataType.INT64 : dataType;
    }

    @Override
    public NDArray prod() {
        return wrap(tensor().prod(), sumType());
    }

    @Override
    public NDArray prod(int[] axes, boolean keepDims) {
        return wrap(reduce(Tensor::prod, axes, keepDims), sumType());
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
        return wrap(tensor().reshape(dims(newShape)), dataType);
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
        return wrap(tensor().reshape(-1), dataType);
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
        return wrap(tensor().reshape(d), dataType);
    }

    @Override
    public NDArray expandDims(int axis) {
        return wrap(tensor().unsqueeze(axis < 0 ? axis + shape.dimension() + 1 : axis), dataType);
    }

    @Override
    public NDArray squeeze(int[] axes) {
        int[] sorted = axes.clone();
        for (int i = 0; i < sorted.length; i++) {
            sorted[i] = axis(sorted[i]);
        }
        Arrays.sort(sorted);
        Tensor t = tensor();
        for (int i = sorted.length - 1; i >= 0; i--) {
            t = t.squeeze(sorted[i]);
        }
        return wrap(t, dataType);
    }

    @Override
    public NDArray squeeze() {
        int[] d = Arrays.stream(dims(shape)).filter(x -> x != 1).toArray();
        return wrap(tensor().reshape(d), dataType);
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
        return wrap(tensor().expand(ai.beestream.jitnn.Shape.of(dims(target))), dataType);
    }

    @Override
    public NDList split(long sections, int axis) {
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
        int[] r = ones(shape.dimension());
        Arrays.fill(r, (int) repeats);
        return wrap(tensor().tile(r), dataType);
    }

    @Override
    public NDArray tile(int axis, long repeats) {
        int[] r = ones(shape.dimension());
        r[axis(axis)] = (int) repeats;
        return wrap(tensor().tile(r), dataType);
    }

    @Override
    public NDArray tile(long[] repeats) {
        return wrap(tensor().tile(Arrays.stream(repeats).mapToInt(Math::toIntExact).toArray()), dataType);
    }

    @Override
    public NDArray tile(Shape desired) {
        long[] r = new long[desired.dimension()];
        int offset = desired.dimension() - shape.dimension();
        for (int i = 0; i < r.length; i++) {
            long have = i < offset ? 1 : shape.get(i - offset);
            r[i] = desired.get(i) / have;
        }
        return tile(r);
    }

    @Override
    public NDArray repeat(int axis, long repeats) {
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
        return matMul(other);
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

    private Tensor lastAxis(int axis, java.util.function.UnaryOperator<Tensor> f) {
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
        Tensor mask = of(index);
        replace(wrap(F.where(mask.ne(Tensor.scalar(0)), Tensor.full(value.floatValue(), dims(shape)), tensor()), dataType));
    }

    @Override
    public void setScalar(NDIndex index, Number value) {
        indexer().setScalar(this, index, value);
    }

    @Override
    public NDArray gather(NDArray index, int axis) {
        return wrap(tensor().gather(axis(axis), ints(of(index))), dataType);
    }

    @Override
    public NDArray gatherNd(NDArray index) {
        // DJL indexes with the first axis of index (MXNet's layout); jitNN with the last (ONNX's)
        Tensor idx = ints(of(index));
        int r = idx.rank();
        int[] order = new int[r];
        for (int i = 0; i < r - 1; i++) {
            order[i] = i + 1;
        }
        order[r - 1] = 0;
        return wrap(F.gatherND(tensor(), r == 1 ? idx.reshape(1, (int) idx.dim(0)) : idx.permute(order)), dataType);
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
        return wrap(tensor().scatter(axis(axis), ints(of(index)), of(value)), dataType);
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
        int ax = axis < 0 ? axis + shape.dimension() : axis;
        if (ax == 0 && index.getShape().equals(shape)) {
            return wrap(tensor().maskedSelect(of(index)), dataType);
        }
        if (index.getShape().dimension() == 1 && ax < shape.dimension() && index.getShape().get(0) == shape.get(ax)) {
            // a 1-D mask over one axis (DJL's SSD translator filters [k, anchors] on axis 1 twice with the
            // same mask): the result size depends on the data, so the mask is read to the host once and
            // the kept positions go back as an INT32 index for one indexSelect
            JitnnNDArray mask = index instanceof JitnnNDArray j ? j : null;
            int[] kept = mask != null ? mask.maskKept : null;
            if (kept == null) {
                float[] m = of(index).toFloatArray();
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
        return super.booleanMask(index, axis);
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
        if (r - pairs < 2) {
            return super.pad(padding, value);
        }
        int[] before = new int[r - 2];
        int[] after = new int[r - 2];
        for (int i = 0; i < pairs; i++) {
            before[r - 3 - i] = (int) padding.get(2 * i);
            after[r - 3 - i] = (int) padding.get(2 * i + 1);
        }
        return wrap(F.pad(tensor(), before, after, F.PadMode.CONSTANT, (float) value), dataType);
    }
}
