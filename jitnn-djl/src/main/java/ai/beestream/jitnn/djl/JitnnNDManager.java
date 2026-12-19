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

import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.ShortBuffer;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;

import ai.djl.Device;
import ai.djl.engine.Engine;
import ai.djl.ndarray.BaseNDManager;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.Tensor;

/**
 * Creates {@link JitnnNDArray}s. Every numeric DJL type is held in an FP32 jitNN tensor tagged
 * with its DJL type, which arithmetic results and host copies follow; operators that take indices
 * convert to INT32 on the device. FLOAT64, INT64, INT32, UINT32 and UINT64 arrays created from host
 * data also keep their exact values, and string arrays live on the host only (see
 * {@link HostValues}).
 */
public class JitnnNDManager extends BaseNDManager {

    private static final JitnnNDManager SYSTEM = new SystemManager();

    JitnnNDManager(NDManager parent, Device device) {
        super(parent, device);
    }

    static JitnnNDManager getSystemManager() {
        return SYSTEM;
    }

    @Override
    public Engine getEngine() {
        return JitnnEngine.getInstance();
    }

    @Override
    public ByteBuffer allocateDirect(int capacity) {
        return ByteBuffer.allocateDirect(capacity).order(ByteOrder.nativeOrder());
    }

    @Override
    public JitnnNDArray from(NDArray array) {
        if (array == null || array instanceof JitnnNDArray) {
            return (JitnnNDArray) array;
        }
        if (array.getDataType() == DataType.STRING) {
            JitnnNDArray strings = create(array.toStringArray(), StandardCharsets.UTF_8, array.getShape());
            strings.setName(array.getName());
            return strings;
        }
        JitnnNDArray result = create(array.toByteBuffer(), array.getShape(), array.getDataType());
        result.setName(array.getName());
        return result;
    }

    @Override
    public NDManager newSubManager(Device device) {
        JitnnNDManager manager = new JitnnNDManager(this, device);
        attachUncappedInternal(manager.uid, manager);
        return manager;
    }

    /** The fallback engine's manager, or null. */
    NDManager alternative() {
        return alternativeManager;
    }

    /** Wraps a jitNN tensor as an array of this manager. */
    public JitnnNDArray wrap(Tensor tensor, DataType dataType) {
        return new JitnnNDArray(this, tensor, dataType);
    }

    /**
     * Wraps a tensor created from host data; a persistent one (an upload) is released when the last open array
     * over its storage closes ({@link JitnnNDArray.Upload}).
     */
    private JitnnNDArray created(Tensor tensor, DataType dataType) {
        JitnnNDArray r = wrap(tensor, dataType);
        if (tensor.isPersistent()) {
            r.own(new JitnnNDArray.Upload(tensor));
        }
        return r;
    }

    // ---------------------------------------------------------------- creation

    @Override
    public JitnnNDArray create(Buffer data, Shape shape, DataType dataType) {
        int size = Math.toIntExact(shape.size());
        Buffer b = data.duplicate();
        b.rewind();
        if (b instanceof ByteBuffer bytes) {
            bytes.order(ByteOrder.nativeOrder());
            b = dataType.asDataType(bytes);
        }
        if (b instanceof ByteBuffer bytes && size >= PACK_MIN && (long) size * 4 < PERSISTENT_BYTES) {
            // 8-bit values (a decoded image): kept packed, so a plan uploads one byte per value and converts on the
            // device; arrays that would be persistent as FP32 keep that path (uploaded once, as before)
            return new JitnnNDArray(this, new JitnnNDArray.Packed(Tensor.of(pack(bytes, size), (size + 3) / 4), size, dataType == DataType.INT8), shape, dataType);
        }
        float[] values = new float[size];
        if (b instanceof FloatBuffer f) {
            f.get(values, 0, size);
        } else if (b instanceof DoubleBuffer d) {
            for (int i = 0; i < size; i++) {
                values[i] = (float) d.get(i);
            }
        } else if (b instanceof IntBuffer in) {
            for (int i = 0; i < size; i++) {
                values[i] = dataType == DataType.UINT32 ? (float) Integer.toUnsignedLong(in.get(i)) : in.get(i);
            }
        } else if (b instanceof LongBuffer l) {
            for (int i = 0; i < size; i++) {
                values[i] = dataType == DataType.UINT64 ? (float) HostValues.unsignedToDouble(l.get(i)) : l.get(i);
            }
        } else if (b instanceof ShortBuffer s) {
            for (int i = 0; i < size; i++) {
                short v = s.get(i);
                values[i] = switch (dataType) {
                    case FLOAT16 -> Float.float16ToFloat(v);
                    case BFLOAT16 -> Float.intBitsToFloat((v & 0xFFFF) << 16);
                    case UINT16 -> v & 0xFFFF;
                    default -> v;
                };
            }
        } else if (b instanceof ByteBuffer bytes) {
            for (int i = 0; i < size; i++) {
                byte v = bytes.get(i);
                values[i] = dataType == DataType.INT8 ? v : v & 0xFF;
            }
        } else {
            throw new IllegalArgumentException("jitNN arrays cannot be created from " + data.getClass().getSimpleName() + " as " + dataType);
        }
        Tensor t = Tensor.of(values, JitnnNDArray.dims(shape));
        // large arrays (datasets) stay on the device: an ordinary host tensor is uploaded by every
        // step that reads it, a persistent one once
        boolean persistent = (long) size * 4 >= PERSISTENT_BYTES;
        JitnnNDArray array = created(persistent ? Tensor.persistent(t) : t, dataType);
        if (!persistent) {
            array.keepHost(HostValues.read(b, dataType, size));
        }
        return array;
    }

    /** 8-bit arrays of at least this many values are created packed ({@link JitnnNDArray#packed}). */
    static final int PACK_MIN = 16;

    /** The first {@code size} bytes of {@code bytes} (from its position), four to an INT32 word, the first in the low bits. */
    static int[] pack(ByteBuffer bytes, int size) {
        int[] w = new int[(size + 3) / 4];
        ByteBuffer le = bytes.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        le.asIntBuffer().get(w, 0, size / 4);
        int base = bytes.position();
        for (int i = size / 4 * 4; i < size; i++) {
            w[i >> 2] |= (bytes.get(base + i) & 0xFF) << ((i & 3) * 8);
        }
        return w;
    }

    /** Arrays created from host data at least this large are kept in persistent device storage. */
    static final long PERSISTENT_BYTES = JitnnConfig.current().get(JitnnConfig.DJL_PERSISTENT_BYTES);

    /** A string array, held on the host: it supports reading, equality and shape operations. */
    @Override
    public JitnnNDArray create(String[] data, Charset charset, Shape shape) {
        if (shape.size() != data.length) {
            throw new IllegalArgumentException("shape " + shape + " does not hold " + data.length + " strings");
        }
        JitnnNDArray array = wrap(Tensor.of(new float[data.length], JitnnNDArray.dims(shape)), DataType.STRING);
        array.keepHost(HostValues.ofStrings(data.clone()));
        return array;
    }

    @Override
    public JitnnNDArray create(Shape shape, DataType dataType) {
        return zeros(shape, dataType);
    }

    @Override
    public JitnnNDArray zeros(Shape shape, DataType dataType) {
        return full(shape, 0, dataType);
    }

    @Override
    public JitnnNDArray ones(Shape shape, DataType dataType) {
        return full(shape, 1, dataType);
    }

    @Override
    public JitnnNDArray full(Shape shape, float value, DataType dataType) {
        int n = Math.toIntExact(shape.size());
        HostValues exact = HostValues.filled(dataType, value, n);
        float[] v;
        if (exact != null) {
            // the tensor holds the values the host keeps (an unsigned type wraps -1, ...)
            v = exact.floats(dataType);
        } else {
            v = new float[n];
            java.util.Arrays.fill(v, value);
        }
        JitnnNDArray array = created(host(v, shape), dataType);
        if (exact != null && !array.tensor().isPersistent()) {
            array.keepHost(exact);
        }
        return array;
    }

    @Override
    public JitnnNDArray arange(float start, float stop, float step, DataType dataType) {
        int n = (int) Math.max(0, Math.ceil((stop - start) / step));
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = start + i * step;
        }
        return wrap(Tensor.of(v, n), dataType);
    }

    @Override
    public JitnnNDArray eye(int rows, int cols, int k, DataType dataType) {
        return created(onHost(() -> Tensor.eye(rows, cols, k)), dataType);
    }

    @Override
    public JitnnNDArray linspace(float start, float stop, int num, boolean endpoint) {
        float[] v = new float[num];
        double step = num <= 1 ? 0 : (stop - start) / (double) (endpoint ? num - 1 : num);
        for (int i = 0; i < num; i++) {
            v[i] = (float) (start + i * step);
        }
        return wrap(Tensor.of(v, num), DataType.FLOAT32);
    }

    /**
     * Created arrays hold host data, never a device intermediate: DJL keeps them (parameters,
     * running statistics) across steps, and an intermediate's buffer belongs to its cached plan,
     * which an identical later creation replays.
     */
    private static Tensor host(float[] values, Shape shape) {
        Tensor t = Tensor.of(values, JitnnNDArray.dims(shape));
        return (long) values.length * 4 >= PERSISTENT_BYTES ? Tensor.persistent(t) : t;
    }

    /** Computes {@code f} with jitNN's host reference (same values as the devices: Philox, exact ops) and returns host data. */
    private static Tensor onHost(java.util.function.Supplier<Tensor> f) {
        float[][] out = new float[1][];
        int[][] dims = new int[1][];
        ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.REFERENCE, () -> {
            Tensor t = f.get();
            out[0] = t.toFloatArray();
            dims[0] = t.shape().dims();
            return null;
        });
        Tensor t = Tensor.of(out[0], dims[0]);
        return (long) out[0].length * 4 >= PERSISTENT_BYTES ? Tensor.persistent(t) : t;
    }

    private long seed() {
        return JitnnEngine.getInstance().nextSeed();
    }

    @Override
    public JitnnNDArray randomUniform(float low, float high, Shape shape, DataType dataType) {
        long seed = seed();
        return created(onHost(() -> Tensor.uniform(seed, low, high, JitnnNDArray.dims(shape))), dataType);
    }

    @Override
    public JitnnNDArray randomNormal(float loc, float scale, Shape shape, DataType dataType) {
        long seed = seed();
        return created(onHost(() -> Tensor.normal(seed, loc, scale, JitnnNDArray.dims(shape))), dataType);
    }

    @Override
    public JitnnNDArray truncatedNormal(float loc, float scale, Shape shape, DataType dataType) {
        // inverse CDF of the normal truncated to [-2, 2] standard deviations, from a uniform draw
        double lo = 0.5 * (1 + erf(-2 / Math.sqrt(2)));
        double hi = 0.5 * (1 + erf(2 / Math.sqrt(2)));
        long seed = seed();
        return created(onHost(() -> {
            Tensor u = Tensor.uniform(seed, (float) lo, (float) hi, JitnnNDArray.dims(shape));
            return JitnnNDArray.erfinv(u.mul(2).add(-1)).mul((float) Math.sqrt(2)).mul(scale).add(loc);
        }), dataType);
    }

    private static double erf(double x) {
        // Abramowitz and Stegun 7.1.26 is enough for the two constants above
        double t = 1 / (1 + 0.3275911 * Math.abs(x));
        double y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
        return Math.signum(x) * y;
    }

    @Override
    public JitnnNDArray randomInteger(long low, long high, Shape shape, DataType dataType) {
        long seed = seed();
        return created(onHost(() -> Tensor.uniform(seed, low, high, JitnnNDArray.dims(shape)).floor().clamp(low, high - 1)), dataType);
    }

    @Override
    public JitnnNDArray randomPermutation(long n) {
        long seed = seed();
        return created(onHost(() -> Tensor.uniform(seed, 0, 1, Math.toIntExact(n)).argsort(0, false).to(ai.beestream.jitnn.DType.F32)), DataType.INT64);
    }

    /** The root manager: never closed, holds detached arrays. */
    private static final class SystemManager extends JitnnNDManager implements SystemNDManager {

        SystemManager() {
            super(null, null);
        }

        @Override
        public void attachInternal(String resourceId, AutoCloseable... resources) {
        }

        @Override
        public void attachUncappedInternal(String resourceId, AutoCloseable resource) {
        }

        @Override
        public void tempAttachInternal(NDManager originalManager, String resourceId, ai.djl.ndarray.NDResource resource) {
        }

        @Override
        public void detachInternal(String resourceId) {
        }

        @Override
        public void close() {
        }
    }

    // ---------------------------------------------------------------- sparse arrays (held dense)

    private static float[] floats(Buffer data, int n) {
        float[] v = new float[n];
        ai.djl.ndarray.types.DataType type = ai.djl.ndarray.types.DataType.fromBuffer(data);
        Buffer b = data.duplicate().rewind();
        for (int i = 0; i < n; i++) {
            v[i] = switch (type) {
                case FLOAT64 -> (float) ((DoubleBuffer) b).get(i);
                case INT32 -> ((IntBuffer) b).get(i);
                case INT64 -> ((LongBuffer) b).get(i);
                case FLOAT16 -> Float.float16ToFloat(((java.nio.ShortBuffer) b).get(i));
                case INT8 -> ((java.nio.ByteBuffer) b).get(i);
                default -> ((FloatBuffer) b).get(i);
            };
        }
        return v;
    }

    private JitnnNDArray dense(float[] v, Shape shape, Buffer data, ai.djl.ndarray.types.SparseFormat fmt) {
        DataType type = DataType.fromBuffer(data);
        return created(onHost(() -> Tensor.of(v, JitnnNDArray.dims(shape))), type == DataType.FLOAT64 ? DataType.FLOAT32 : type).sparse(fmt);
    }

    @Override
    public NDArray createCSR(Buffer data, long[] indptr, long[] indices, Shape shape) {
        int cols = (int) shape.get(1);
        float[] values = floats(data, indices.length);
        float[] v = new float[(int) shape.size()];
        for (int r = 0; r + 1 < indptr.length; r++) {
            for (long k = indptr[r]; k < indptr[r + 1]; k++) {
                v[r * cols + (int) indices[(int) k]] = values[(int) k];
            }
        }
        return dense(v, shape, data, ai.djl.ndarray.types.SparseFormat.CSR);
    }

    @Override
    public NDArray createRowSparse(Buffer data, Shape dataShape, long[] indices, Shape shape) {
        int row = (int) (shape.size() / shape.get(0));
        float[] values = floats(data, (int) dataShape.size());
        float[] v = new float[(int) shape.size()];
        for (int i = 0; i < indices.length; i++) {
            System.arraycopy(values, i * row, v, (int) indices[i] * row, row);
        }
        return dense(v, shape, data, ai.djl.ndarray.types.SparseFormat.ROW_SPARSE);
    }

    @Override
    public NDArray createCoo(Buffer data, long[][] indices, Shape shape) {
        int n = indices[0].length;
        float[] values = floats(data, n);
        float[] v = new float[(int) shape.size()];
        for (int k = 0; k < n; k++) {
            int off = 0;
            for (int d = 0; d < indices.length; d++) {
                off = off * (int) shape.get(d) + (int) indices[d][k];
            }
            v[off] = values[k];
        }
        return dense(v, shape, data, ai.djl.ndarray.types.SparseFormat.COO);
    }

    // ---------------------------------------------------------------- sampling: shape = parameter shape + shape

    /** The values of parameter {@code a} broadcast to {@code to}. */
    private float[] params(NDArray a, Shape to) {
        NDArray p = from(a);
        return (p.getShape().equals(to) ? p : p.broadcast(to)).toType(DataType.FLOAT32, false).toFloatArray();
    }

    /** The shape two parameter arrays broadcast to. */
    private static Shape broadcastShape(NDArray a, NDArray b) {
        Shape x = a.getShape();
        Shape y = b.getShape();
        int r = Math.max(x.dimension(), y.dimension());
        long[] d = new long[r];
        for (int i = 0; i < r; i++) {
            long p = i < r - x.dimension() ? 1 : x.get(i - (r - x.dimension()));
            long q = i < r - y.dimension() ? 1 : y.get(i - (r - y.dimension()));
            if (p != q && p != 1 && q != 1) {
                throw new IllegalArgumentException("the parameter shapes " + x + " and " + y + " do not broadcast");
            }
            d[i] = p == 1 ? q : p;
        }
        return new Shape(d);
    }

    private static int[] sampleDims(Shape param, Shape shape) {
        return JitnnNDArray.dims(param.addAll(shape));
    }

    @Override
    public NDArray sampleNormal(NDArray mu, NDArray sigma) {
        return sampleNormal(mu, sigma, new Shape());
    }

    @Override
    public NDArray sampleNormal(NDArray mu, NDArray sigma, Shape shape) {
        Shape ps = broadcastShape(mu, sigma);
        float[] m = params(mu, ps);
        float[] sd = params(sigma, ps);
        int per = (int) shape.size();
        long seed = seed();
        float[] z = onHost(() -> Tensor.normal(seed, 0f, 1f, m.length * per)).toFloatArray();
        for (int i = 0; i < z.length; i++) {
            z[i] = m[i / per] + sd[i / per] * z[i];
        }
        return created(onHost(() -> Tensor.of(z, sampleDims(ps, shape))), DataType.FLOAT32);
    }

    @Override
    public NDArray samplePoisson(NDArray lam) {
        return samplePoisson(lam, new Shape());
    }

    @Override
    public NDArray samplePoisson(NDArray lam, Shape shape) {
        float[] l = params(lam, lam.getShape());
        int per = (int) shape.size();
        java.util.SplittableRandom r = new java.util.SplittableRandom(seed());
        float[] v = new float[l.length * per];
        for (int i = 0; i < v.length; i++) {
            v[i] = poisson(r, l[i / per]);
        }
        return created(onHost(() -> Tensor.of(v, sampleDims(lam.getShape(), shape))), DataType.FLOAT32);
    }

    /** Knuth's method for small rates, Hormann's transformed rejection (PTRS) for large ones. */
    static int poisson(java.util.SplittableRandom r, double lam) {
        if (lam <= 0) {
            return 0;
        }
        if (lam < 10) {
            double limit = Math.exp(-lam);
            double p = r.nextDouble();
            int k = 0;
            while (p > limit) {
                p *= r.nextDouble();
                k++;
            }
            return k;
        }
        double slam = Math.sqrt(lam);
        double loglam = Math.log(lam);
        double b = 0.931 + 2.53 * slam;
        double a = -0.059 + 0.02483 * b;
        double invalpha = 1.1239 + 1.1328 / (b - 3.4);
        double vr = 0.9277 - 3.6224 / (b - 2);
        while (true) {
            double u = r.nextDouble() - 0.5;
            double v = r.nextDouble();
            double us = 0.5 - Math.abs(u);
            long k = (long) Math.floor((2 * a / us + b) * u + lam + 0.43);
            if (us >= 0.07 && v <= vr) {
                return (int) k;
            }
            if (k < 0 || (us < 0.013 && v > us)) {
                continue;
            }
            if (Math.log(v) + Math.log(invalpha) - Math.log(a / (us * us) + b) <= -lam + k * loglam - JitnnNDArray.lgamma(k + 1.0)) {
                return (int) k;
            }
        }
    }

    @Override
    public NDArray sampleGamma(NDArray alpha, NDArray beta) {
        return sampleGamma(alpha, beta, new Shape());
    }

    @Override
    public NDArray sampleGamma(NDArray alpha, NDArray beta, Shape shape) {
        Shape ps = broadcastShape(alpha, beta);
        float[] k = params(alpha, ps);
        float[] theta = params(beta, ps);
        int per = (int) shape.size();
        java.util.SplittableRandom r = new java.util.SplittableRandom(seed());
        float[] v = new float[k.length * per];
        for (int i = 0; i < v.length; i++) {
            v[i] = (float) (gamma(r, k[i / per]) * theta[i / per]);
        }
        return created(onHost(() -> Tensor.of(v, sampleDims(ps, shape))), DataType.FLOAT32);
    }

    /** Marsaglia and Tsang's method; shape below 1 is boosted by U^(1/shape). */
    static double gamma(java.util.SplittableRandom r, double shape) {
        if (shape <= 0) {
            return 0;
        }
        if (shape < 1) {
            return gamma(r, shape + 1) * Math.pow(r.nextDouble(), 1 / shape);
        }
        double d = shape - 1.0 / 3;
        double c = 1 / Math.sqrt(9 * d);
        while (true) {
            double x;
            double v;
            do {
                x = normal(r);
                v = 1 + c * x;
            } while (v <= 0);
            v = v * v * v;
            double u = r.nextDouble();
            if (u < 1 - 0.0331 * x * x * x * x || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) {
                return d * v;
            }
        }
    }

    private static double normal(java.util.SplittableRandom r) {
        double u1 = 1 - r.nextDouble();
        double u2 = r.nextDouble();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
}
