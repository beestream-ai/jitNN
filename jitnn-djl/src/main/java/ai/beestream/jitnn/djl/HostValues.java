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
import java.nio.DoubleBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;
import java.util.Optional;
import java.util.function.Function;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.index.full.NDIndexFullSlice;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/**
 * The exact values of a DJL array whose type an FP32 tensor cannot hold: the doubles of a FLOAT64
 * array, the integers of an INT64, INT32, UINT32 or UINT64 array, or the strings of a STRING array.
 * An array created from host data keeps them beside its FP32 tensor. Arithmetic, comparisons,
 * reductions, type conversions and shape operations whose inputs all have them compute on the host
 * and keep them; every other operator runs on the FP32 tensor and its result has none.
 *
 * <p>Exactly one of the three arrays is set. Values are in row-major order and never change, so
 * arrays may share them.
 */
final class HostValues {

    /** Shape operations map positions through an FP32 array, which holds integers exactly up to 2^24. */
    private static final int MAX_POSITIONS = 1 << 24;

    final double[] doubles;
    final long[] longs;
    final String[] strings;

    private HostValues(double[] doubles, long[] longs, String[] strings) {
        this.doubles = doubles;
        this.longs = longs;
        this.strings = strings;
    }

    /** Whether a result of {@code size} values is small enough to compute on the host. */
    static boolean fits(long size) {
        return size <= MAX_POSITIONS;
    }

    /** {@code v} read as an unsigned 64-bit integer. */
    static double unsignedToDouble(long v) {
        return v >= 0 ? v : ((double) ((v >>> 1) | (v & 1))) * 2.0;
    }

    static HostValues ofDoubles(double[] values) {
        return new HostValues(values, null, null);
    }

    static HostValues ofLongs(long[] values) {
        return new HostValues(null, values, null);
    }

    static HostValues ofStrings(String[] values) {
        return new HostValues(null, null, values);
    }

    /** Whether arrays of this type keep host values. */
    static boolean kept(DataType type) {
        return switch (type) {
            case FLOAT64, INT64, INT32, UINT32, UINT64, STRING -> true;
            default -> false;
        };
    }

    /** The values of host data read as {@code type}, or null if that type keeps none. */
    static HostValues read(Buffer b, DataType type, int size) {
        if (type == DataType.FLOAT64 && b instanceof DoubleBuffer d) {
            double[] v = new double[size];
            d.get(0, v, 0, size);
            return ofDoubles(v);
        }
        if ((type == DataType.INT32 || type == DataType.UINT32) && b instanceof IntBuffer in) {
            long[] v = new long[size];
            for (int i = 0; i < size; i++) {
                v[i] = type == DataType.UINT32 ? Integer.toUnsignedLong(in.get(i)) : in.get(i);
            }
            return ofLongs(v);
        }
        if ((type == DataType.INT64 || type == DataType.UINT64) && b instanceof LongBuffer l) {
            long[] v = new long[size];
            l.get(0, v, 0, size);
            return ofLongs(v);
        }
        return null;
    }

    /** {@code size} copies of {@code value} as {@code type}, or null if that type keeps none. */
    static HostValues filled(DataType type, float value, int size) {
        if (type == DataType.FLOAT64) {
            double[] v = new double[size];
            Arrays.fill(v, value);
            return ofDoubles(v);
        }
        if (type == DataType.STRING) {
            String[] v = new String[size];
            Arrays.fill(v, "");
            return ofStrings(v);
        }
        if (kept(type)) {
            long[] v = new long[size];
            Arrays.fill(v, wrap(type, (long) value));
            return ofLongs(v);
        }
        return null;
    }

    int length() {
        return doubles != null ? doubles.length : longs != null ? longs.length : strings.length;
    }

    private boolean numeric() {
        return strings == null;
    }

    private double asDouble(int i) {
        return doubles != null ? doubles[i] : longs[i];
    }

    /** Element {@code i} as a double; {@code unsigned}: the longs are UINT64. */
    private double asDouble(int i, boolean unsigned) {
        return doubles == null && unsigned ? unsignedToDouble(longs[i]) : asDouble(i);
    }

    private long asLong(int i) {
        return longs != null ? longs[i] : (long) doubles[i];
    }

    /** The values of the FP32 tensor beside these values of {@code type} (zeros for strings). */
    float[] floats(DataType type) {
        float[] v = new float[length()];
        boolean unsigned = type == DataType.UINT64;
        if (doubles != null) {
            for (int i = 0; i < v.length; i++) {
                v[i] = (float) doubles[i];
            }
        } else if (longs != null) {
            for (int i = 0; i < v.length; i++) {
                v[i] = unsigned ? (float) unsignedToDouble(longs[i]) : longs[i];
            }
        }
        return v;
    }

    /** The values at {@code positions}. */
    HostValues gather(int[] positions) {
        int n = positions.length;
        if (doubles != null) {
            double[] v = new double[n];
            for (int i = 0; i < n; i++) {
                v[i] = doubles[positions[i]];
            }
            return ofDoubles(v);
        }
        if (longs != null) {
            long[] v = new long[n];
            for (int i = 0; i < n; i++) {
                v[i] = longs[positions[i]];
            }
            return ofLongs(v);
        }
        String[] v = new String[n];
        for (int i = 0; i < n; i++) {
            v[i] = strings[positions[i]];
        }
        return ofStrings(v);
    }

    /** These values, of type {@code from}, as {@code type}, or null if that type keeps none. */
    HostValues to(DataType from, DataType type) {
        if (!numeric() || type == DataType.STRING) {
            return !numeric() && type == DataType.STRING ? this : null;
        }
        if (type == DataType.FLOAT64) {
            if (doubles != null) {
                return this;
            }
            double[] v = new double[longs.length];
            for (int i = 0; i < v.length; i++) {
                v[i] = asDouble(i, from == DataType.UINT64);
            }
            return ofDoubles(v);
        }
        if (!kept(type)) {
            return null;
        }
        long[] v = new long[length()];
        for (int i = 0; i < v.length; i++) {
            v[i] = wrap(type, asLong(i));
        }
        return ofLongs(v);
    }

    /** {@code v} in the range of integer type {@code type} (two's complement wrap-around, as in PyTorch). */
    static long wrap(DataType type, long v) {
        return switch (type) {
            case INT32 -> (int) v;
            case UINT32 -> v & 0xFFFFFFFFL;
            default -> v;
        };
    }

    // ---------------------------------------------------------------- results

    /** An array of {@code like}'s manager holding {@code values}. */
    static JitnnNDArray array(JitnnNDArray like, HostValues values, Shape shape, DataType type) {
        JitnnNDArray out = like.jm().wrap(Tensor.of(values.floats(type), JitnnNDArray.dims(shape)), type);
        out.keepHost(values);
        return out;
    }

    private static JitnnNDArray bools(JitnnNDArray like, boolean[] values, Shape shape) {
        float[] v = new float[values.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = values[i] ? 1 : 0;
        }
        return like.jm().wrap(Tensor.of(v, JitnnNDArray.dims(shape)), DataType.BOOLEAN);
    }

    /** A copy of {@code a} that shares its values, or null if it has none. */
    static JitnnNDArray copy(JitnnNDArray a) {
        HostValues x = a.host();
        return x == null ? null : array(a, x, a.getShape(), a.getDataType());
    }

    /** {@code a} as {@code type}, or null if either has no host values. */
    static JitnnNDArray convert(JitnnNDArray a, DataType type) {
        HostValues x = a.host();
        HostValues v = x == null ? null : x.to(a.getDataType(), type);
        return v == null ? null : array(a, v, a.getShape(), type);
    }

    private static HostValues numericHost(NDArray a) {
        HostValues x = a instanceof JitnnNDArray j ? j.host() : null;
        return x != null && x.numeric() ? x : null;
    }

    private static boolean integral(Number n) {
        return !(n instanceof Float || n instanceof Double);
    }

    // ---------------------------------------------------------------- broadcasting

    /** NumPy's broadcast of two shapes, or null if they do not broadcast. */
    private static Shape broadcast(Shape a, Shape b) {
        int r = Math.max(a.dimension(), b.dimension());
        long[] out = new long[r];
        for (int i = 0; i < r; i++) {
            long x = i < r - a.dimension() ? 1 : a.get(i - (r - a.dimension()));
            long y = i < r - b.dimension() ? 1 : b.get(i - (r - b.dimension()));
            if (x != y && x != 1 && y != 1) {
                return null;
            }
            out[i] = x == 1 ? y : x;
        }
        return new Shape(out);
    }

    /** For each position of shape {@code out}, the position in an array of shape {@code s} broadcast to it. */
    private static int[] positions(Shape s, Shape out) {
        int r = out.dimension();
        int offset = r - s.dimension();
        long[] strides = new long[r];
        long stride = 1;
        for (int d = r - 1; d >= offset; d--) {
            long dim = s.get(d - offset);
            strides[d] = dim == 1 ? 0 : stride;
            stride *= dim;
        }
        int n = Math.toIntExact(out.size());
        int[] p = new int[n];
        int[] coord = new int[r];
        long flat = 0;
        for (int i = 0; i < n; i++) {
            p[i] = (int) flat;
            for (int d = r - 1; d >= 0; d--) {
                coord[d]++;
                flat += strides[d];
                if (coord[d] < out.get(d)) {
                    break;
                }
                flat -= strides[d] * coord[d];
                coord[d] = 0;
            }
        }
        return p;
    }

    // ---------------------------------------------------------------- arithmetic

    /** A binary arithmetic operator. Integer division truncates; the remainder takes the divisor's sign. */
    enum Op {
        ADD, SUB, MUL, DIV, MOD, POW, MAX, MIN;

        double apply(double x, double y) {
            return switch (this) {
                case ADD -> x + y;
                case SUB -> x - y;
                case MUL -> x * y;
                case DIV -> x / y;
                case MOD -> x - Math.floor(x / y) * y;
                case POW -> Math.pow(x, y);
                case MAX -> Math.max(x, y);
                case MIN -> Math.min(x, y);
            };
        }

        /**
         * Throws ArithmeticException where the result is not an integer (division by zero, negative
         * powers). {@code unsigned}: both are UINT64.
         */
        long apply(long x, long y, boolean unsigned) {
            return switch (this) {
                case ADD -> x + y;
                case SUB -> x - y;
                case MUL -> x * y;
                case DIV -> unsigned ? Long.divideUnsigned(x, y) : x / y;
                case MOD -> unsigned ? Long.remainderUnsigned(x, y) : Math.floorMod(x, y);
                case POW -> pow(x, y);
                case MAX -> (unsigned ? Long.compareUnsigned(x, y) : Long.compare(x, y)) >= 0 ? x : y;
                case MIN -> (unsigned ? Long.compareUnsigned(x, y) : Long.compare(x, y)) <= 0 ? x : y;
            };
        }

        private static long pow(long x, long y) {
            if (y < 0) {
                throw new ArithmeticException("negative integer power");
            }
            long r = 1;
            while (y > 0) {
                if ((y & 1) != 0) {
                    r *= x;
                }
                x *= x;
                y >>= 1;
            }
            return r;
        }
    }

    /** {@code a op n} on the host, or null if {@code a} has no numeric host values or the result type keeps none. */
    static JitnnNDArray binary(JitnnNDArray a, Number n, Op op) {
        HostValues x = numericHost(a);
        DataType type = a.getDataType();
        if (x == null || (!integral(n) && !type.isFloating())) {
            return null;
        }
        HostValues s = type.isFloating() ? ofDoubles(new double[] { n.doubleValue() }) : ofLongs(new long[] { n.longValue() });
        return apply(a, x, a.getShape(), a.getDataType(), s, new Shape(), type, type, op);
    }

    /** {@code a op b} on the host, or null if either has no numeric host values or the result type keeps none. */
    static JitnnNDArray binary(JitnnNDArray a, NDArray b, Op op) {
        HostValues x = numericHost(a);
        HostValues y = numericHost(b);
        if (x == null || y == null) {
            return null;
        }
        DataType type = promote(a.getDataType(), b.getDataType());
        return kept(type) ? apply(a, x, a.getShape(), a.getDataType(), y, b.getShape(), b.getDataType(), type, op) : null;
    }

    /** The result type of arithmetic, as {@link JitnnNDArray} gives it. */
    private static DataType promote(DataType a, DataType b) {
        if (a.isFloating()) {
            return a;
        }
        if (b.isFloating()) {
            return b;
        }
        return wider(a, b);
    }

    /** Of two non-floating types, the one integer arithmetic results take: the wider (a BOOLEAN takes the other's). */
    static DataType wider(DataType a, DataType b) {
        if (a == DataType.BOOLEAN) {
            return b;
        }
        if (b == DataType.BOOLEAN) {
            return a;
        }
        return b.getNumOfBytes() > a.getNumOfBytes() ? b : a;
    }

    private static JitnnNDArray apply(JitnnNDArray like, HostValues x, Shape xs, DataType xt, HostValues y, Shape ys, DataType yt, DataType type,
            Op op) {
        Shape out = broadcast(xs, ys);
        if (out == null || !fits(out.size())) {
            return null;
        }
        int[] px = positions(xs, out);
        int[] py = positions(ys, out);
        int n = px.length;
        if (type == DataType.FLOAT64) {
            double[] v = new double[n];
            boolean ux = xt == DataType.UINT64;
            boolean uy = yt == DataType.UINT64;
            for (int i = 0; i < n; i++) {
                v[i] = op.apply(x.asDouble(px[i], ux), y.asDouble(py[i], uy));
            }
            return array(like, ofDoubles(v), out, type);
        }
        boolean unsigned = type == DataType.UINT64 && xt == DataType.UINT64 && yt == DataType.UINT64;
        long[] v = new long[n];
        try {
            for (int i = 0; i < n; i++) {
                v[i] = wrap(type, op.apply(x.asLong(px[i]), y.asLong(py[i]), unsigned));
            }
        } catch (ArithmeticException e) {
            // no integer result: computed in FP32 as before
            return null;
        }
        return array(like, ofLongs(v), out, type);
    }

    // ---------------------------------------------------------------- comparisons

    enum Cmp {
        EQ, NE, GT, GE, LT, LE;

        boolean test(int c) {
            return switch (this) {
                case EQ -> c == 0;
                case NE -> c != 0;
                case GT -> c > 0;
                case GE -> c >= 0;
                case LT -> c < 0;
                case LE -> c <= 0;
            };
        }

        boolean test(double x, double y) {
            return switch (this) {
                case EQ -> x == y;
                case NE -> x != y;
                case GT -> x > y;
                case GE -> x >= y;
                case LT -> x < y;
                case LE -> x <= y;
            };
        }
    }

    /** {@code a cmp n} on the host, or null if {@code a} has no numeric host values. */
    static JitnnNDArray compare(JitnnNDArray a, Number n, Cmp c) {
        HostValues x = numericHost(a);
        if (x == null) {
            return null;
        }
        // a whole double within long range compares as a long, so large INT64 values stay exact
        double d = n.doubleValue();
        boolean asLong = x.longs != null && (integral(n) || (d == Math.rint(d) && Math.abs(d) < 0x1p63));
        HostValues s = asLong ? ofLongs(new long[] { integral(n) ? n.longValue() : (long) d }) : ofDoubles(new double[] { d });
        boolean unsigned = a.getDataType() == DataType.UINT64 && asLong && s.longs[0] >= 0;
        return compare(a, x, a.getShape(), s, new Shape(), c, unsigned);
    }

    /** {@code a cmp b} on the host (strings: equality only), or null if either has no host values. */
    static JitnnNDArray compare(JitnnNDArray a, NDArray b, Cmp c) {
        HostValues x = a.host();
        HostValues y = b instanceof JitnnNDArray j ? j.host() : null;
        if (x == null || y == null || x.numeric() != y.numeric() || (!x.numeric() && c != Cmp.EQ && c != Cmp.NE)) {
            return null;
        }
        boolean unsigned = a.getDataType() == DataType.UINT64 && b.getDataType() == DataType.UINT64;
        return compare(a, x, a.getShape(), y, b.getShape(), c, unsigned);
    }

    private static JitnnNDArray compare(JitnnNDArray like, HostValues x, Shape xs, HostValues y, Shape ys, Cmp c, boolean unsigned) {
        Shape out = broadcast(xs, ys);
        if (out == null || !fits(out.size())) {
            return null;
        }
        int[] px = positions(xs, out);
        int[] py = positions(ys, out);
        boolean[] v = new boolean[px.length];
        for (int i = 0; i < v.length; i++) {
            if (!x.numeric()) {
                v[i] = c.test(x.strings[px[i]].equals(y.strings[py[i]]) ? 0 : 1);
            } else if (x.longs != null && y.longs != null) {
                long p = x.longs[px[i]];
                long q = y.longs[py[i]];
                v[i] = c.test(unsigned ? Long.compareUnsigned(p, q) : Long.compare(p, q));
            } else {
                v[i] = c.test(x.asDouble(px[i], unsigned), y.asDouble(py[i], unsigned));
            }
        }
        return bools(like, v, out);
    }

    /** Whether {@code a} and {@code b} have host values of the same type and these are equal; null if either has none. */
    static Boolean contentEquals(JitnnNDArray a, NDArray b) {
        HostValues x = a.host();
        HostValues y = b instanceof JitnnNDArray j ? j.host() : null;
        if (x == null || y == null) {
            return null;
        }
        if (x.doubles != null && y.doubles != null) {
            // as torch.equal: 0.0 equals -0.0, NaN equals nothing
            for (int i = 0; i < x.doubles.length; i++) {
                if (!(x.doubles[i] == y.doubles[i])) {
                    return false;
                }
            }
            return x.doubles.length == y.doubles.length;
        }
        return Arrays.equals(x.doubles, y.doubles) && Arrays.equals(x.longs, y.longs) && Arrays.equals(x.strings, y.strings);
    }

    // ---------------------------------------------------------------- unary

    enum Unary {
        NEG, ABS, SIGN, SQUARE, FLOOR, CEIL, ROUND, TRUNC;

        double apply(double x) {
            return switch (this) {
                case NEG -> -x;
                case ABS -> Math.abs(x);
                case SIGN -> Math.signum(x);
                case SQUARE -> x * x;
                case FLOOR -> Math.floor(x);
                case CEIL -> Math.ceil(x);
                case ROUND -> Math.rint(x);
                case TRUNC -> x < 0 ? Math.ceil(x) : Math.floor(x);
            };
        }

        long apply(long x) {
            return switch (this) {
                case NEG -> -x;
                case ABS -> Math.abs(x);
                case SIGN -> Long.signum(x);
                case SQUARE -> x * x;
                default -> x;
            };
        }
    }

    /** {@code u(a)} on the host, or null if {@code a} has no numeric host values. */
    static JitnnNDArray unary(JitnnNDArray a, Unary u) {
        HostValues x = numericHost(a);
        if (x == null) {
            return null;
        }
        DataType type = a.getDataType();
        if (x.doubles != null) {
            double[] v = new double[x.doubles.length];
            for (int i = 0; i < v.length; i++) {
                v[i] = u.apply(x.doubles[i]);
            }
            return array(a, ofDoubles(v), a.getShape(), type);
        }
        long[] v = new long[x.longs.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = wrap(type, u.apply(x.longs[i]));
        }
        return array(a, ofLongs(v), a.getShape(), type);
    }

    /** {@code a} clipped to [min, max] on the host, or null if it has no numeric host values. */
    static JitnnNDArray clip(JitnnNDArray a, Number min, Number max) {
        HostValues x = numericHost(a);
        if (x == null) {
            return null;
        }
        if (x.doubles != null) {
            double[] v = new double[x.doubles.length];
            for (int i = 0; i < v.length; i++) {
                v[i] = Math.min(Math.max(x.doubles[i], min.doubleValue()), max.doubleValue());
            }
            return array(a, ofDoubles(v), a.getShape(), a.getDataType());
        }
        if (!integral(min) || !integral(max)) {
            return null;
        }
        long[] v = new long[x.longs.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = wrap(a.getDataType(), Math.min(Math.max(x.longs[i], min.longValue()), max.longValue()));
        }
        return array(a, ofLongs(v), a.getShape(), a.getDataType());
    }

    // ---------------------------------------------------------------- reductions

    enum Reduce {
        SUM, PROD, MAX, MIN
    }

    /**
     * {@code a} reduced over {@code axes} (all axes if null) on the host, as {@code type}, or null if
     * it has no numeric host values or (MAX, MIN) is empty.
     */
    static JitnnNDArray reduce(JitnnNDArray a, int[] axes, boolean keepDims, Reduce r, DataType type) {
        HostValues x = numericHost(a);
        if (x == null) {
            return null;
        }
        Shape s = a.getShape();
        int rank = s.dimension();
        boolean[] reduced = new boolean[rank];
        if (axes == null) {
            Arrays.fill(reduced, true);
        } else {
            for (int ax : axes) {
                reduced[ax < 0 ? ax + rank : ax] = true;
            }
        }
        long[] collapsed = new long[rank];
        int outRank = 0;
        for (int d = 0; d < rank; d++) {
            if (!reduced[d] || keepDims) {
                outRank++;
            }
            collapsed[d] = reduced[d] ? 1 : s.get(d);
        }
        long[] outDims = new long[axes == null && !keepDims ? 0 : outRank];
        for (int d = 0, k = 0; d < rank && outDims.length > 0; d++) {
            if (!reduced[d] || keepDims) {
                outDims[k++] = collapsed[d];
            }
        }
        Shape out = new Shape(outDims);
        int n = Math.toIntExact(out.size());
        // each input position's output position: the input's coordinates with the reduced axes at 0
        int[] target = positions(new Shape(collapsed), s);
        if ((r == Reduce.MAX || r == Reduce.MIN) && target.length == 0) {
            return null;
        }
        boolean[] seen = new boolean[n];
        if (type == DataType.FLOAT64) {
            double[] v = new double[n];
            Arrays.fill(v, r == Reduce.PROD ? 1 : 0);
            for (int i = 0; i < target.length; i++) {
                int t = target[i];
                double e = x.asDouble(i, a.getDataType() == DataType.UINT64);
                v[t] = switch (r) {
                    case SUM -> v[t] + e;
                    case PROD -> v[t] * e;
                    case MAX -> seen[t] ? Math.max(v[t], e) : e;
                    case MIN -> seen[t] ? Math.min(v[t], e) : e;
                };
                seen[t] = true;
            }
            return array(a, ofDoubles(v), out, type);
        }
        if (!kept(type) || type == DataType.STRING) {
            return null;
        }
        long[] v = new long[n];
        Arrays.fill(v, r == Reduce.PROD ? 1 : 0);
        boolean unsigned = type == DataType.UINT64;
        for (int i = 0; i < target.length; i++) {
            int t = target[i];
            long e = x.asLong(i);
            int c = seen[t] ? (unsigned ? Long.compareUnsigned(e, v[t]) : Long.compare(e, v[t])) : 0;
            v[t] = switch (r) {
                case SUM -> v[t] + e;
                case PROD -> v[t] * e;
                case MAX -> !seen[t] || c > 0 ? e : v[t];
                case MIN -> !seen[t] || c < 0 ? e : v[t];
            };
            seen[t] = true;
        }
        for (int i = 0; i < n; i++) {
            v[i] = wrap(type, v[i]);
        }
        return array(a, ofLongs(v), out, type);
    }

    // ---------------------------------------------------------------- shape operations

    /** {@code a.get(index)} on the host values, or null if {@code a} has none. */
    static JitnnNDArray get(JitnnNDArray a, NDIndex index) {
        HostValues x = a.host();
        if (x == null) {
            return null;
        }
        // integers and slices (one sample of a dataset): straight to the positions
        Optional<NDIndexFullSlice> slice = NDIndexFullSlice.fromIndex(index, a.getShape());
        int[] p = slice.isPresent() ? positions(slice.get(), a.getShape()) : null;
        if (p != null) {
            return array(a, x.gather(p), slice.get().getSqueezedShape(), a.getDataType());
        }
        // an index with arrays (masks, integer indices) may hold device results: map the positions
        // on the current backend rather than the host reference
        NDList r = joined(new JitnnNDArray[] { a }, q -> new NDList(q.head().get(index)), false);
        return r == null ? null : (JitnnNDArray) r.head();
    }

    /** Positions of a slice that lies inside {@code full} with positive steps, in row-major order; else null. */
    private static int[] positions(NDIndexFullSlice slice, Shape full) {
        long[] min = slice.getMin();
        long[] step = slice.getStep();
        Shape region = slice.getShape();
        int rank = full.dimension();
        if (min.length != rank) {
            return null;
        }
        for (int d = 0; d < rank; d++) {
            long len = region.get(d);
            if (step[d] <= 0 || min[d] < 0 || (len > 0 && min[d] + (len - 1) * step[d] >= full.get(d))) {
                return null;
            }
        }
        int count = Math.toIntExact(region.size());
        int[] out = new int[count];
        int[] coord = new int[rank];
        long[] strides = new long[rank];
        long s = 1;
        for (int d = rank - 1; d >= 0; d--) {
            strides[d] = s;
            s *= full.get(d);
        }
        for (int i = 0; i < count; i++) {
            long flat = 0;
            for (int d = 0; d < rank; d++) {
                flat += (min[d] + coord[d] * step[d]) * strides[d];
            }
            out[i] = (int) flat;
            for (int d = rank - 1; d >= 0; d--) {
                if (++coord[d] < region.get(d)) {
                    break;
                }
                coord[d] = 0;
            }
        }
        return out;
    }

    /**
     * The result of a shape operation (reshape, transpose, indexing, tiling, ...) on {@code a}'s host
     * values: the operation runs on an array of positions with jitNN's host reference, and the
     * values are gathered from them. Null if {@code a} has no host values or too many to map.
     */
    static JitnnNDArray moved(JitnnNDArray a, Function<NDArray, NDArray> op) {
        NDList r = movedList(a, p -> new NDList(op.apply(p)));
        return r == null ? null : (JitnnNDArray) r.head();
    }

    /** {@link #moved} for an operation with several results ({@code split}). */
    static NDList movedList(JitnnNDArray a, Function<NDArray, NDList> op) {
        HostValues x = a.host();
        if (x == null) {
            return null;
        }
        return joined(new JitnnNDArray[] { a }, p -> op.apply(p.head()), true);
    }

    /** {@link #moved} for an operation on several arrays ({@code concat}, {@code stack}): all must have host values of one type. */
    static JitnnNDArray joined(JitnnNDArray first, NDList rest, Function<NDList, NDArray> op) {
        JitnnNDArray[] all = new JitnnNDArray[rest.size() + 1];
        all[0] = first;
        for (int i = 0; i < rest.size(); i++) {
            if (!(rest.get(i) instanceof JitnnNDArray j) || j.getDataType() != first.getDataType()) {
                return null;
            }
            all[i + 1] = j;
        }
        NDList r = joined(all, p -> new NDList(op.apply(p)), true);
        return r == null ? null : (JitnnNDArray) r.head();
    }

    /**
     * Runs {@code op} on arrays of the positions of {@code arrays}' values ({@code reference}: with
     * jitNN's host reference, else on the current backend) and gathers the values; null if a
     * result would be too large to compute on the host.
     */
    private static NDList joined(JitnnNDArray[] arrays, Function<NDList, NDList> op, boolean reference) {
        long total = 0;
        for (JitnnNDArray a : arrays) {
            if (a.host() == null) {
                return null;
            }
            total += a.host().length();
        }
        if (total > MAX_POSITIONS) {
            return null;
        }
        HostValues values = concat(arrays);
        if (values == null) {
            return null;
        }
        JitnnNDArray first = arrays[0];
        float[][][] positions = new float[1][][];
        Shape[][] shapes = new Shape[1][];
        java.util.function.Supplier<Void> run = () -> {
            try (NDManager scope = first.jm().newSubManager()) {
                JitnnNDManager m = (JitnnNDManager) scope;
                NDList in = new NDList(arrays.length);
                int offset = 0;
                for (JitnnNDArray a : arrays) {
                    int n = a.host().length();
                    float[] p = new float[n];
                    for (int i = 0; i < n; i++) {
                        p[i] = offset + i;
                    }
                    offset += n;
                    in.add(m.wrap(Tensor.of(p, JitnnNDArray.dims(a.getShape())), DataType.INT32));
                }
                NDList out = op.apply(in);
                positions[0] = new float[out.size()][];
                shapes[0] = new Shape[out.size()];
                for (int i = 0; i < out.size(); i++) {
                    JitnnNDArray o = (JitnnNDArray) out.get(i);
                    shapes[0][i] = o.getShape();
                    if (!fits(o.getShape().size())) {
                        positions[0] = null;
                        return null;
                    }
                    positions[0][i] = o.tensor().toFloatArray();
                }
            }
            return null;
        };
        if (reference) {
            JitnnRuntime.with(Backend.REFERENCE, run);
        } else {
            run.get();
        }
        if (positions[0] == null) {
            return null;
        }
        NDList results = new NDList(positions[0].length);
        for (int i = 0; i < positions[0].length; i++) {
            float[] p = positions[0][i];
            int[] at = new int[p.length];
            for (int k = 0; k < p.length; k++) {
                at[k] = (int) p[k];
            }
            results.add(array(first, values.gather(at), shapes[0][i], first.getDataType()));
        }
        return results;
    }

    /** All arrays' values, one after the other (all of one kind). */
    private static HostValues concat(JitnnNDArray[] arrays) {
        HostValues h = arrays[0].host();
        int n = 0;
        for (JitnnNDArray a : arrays) {
            HostValues x = a.host();
            if ((x.doubles == null) != (h.doubles == null) || (x.longs == null) != (h.longs == null)) {
                return null;
            }
            n += x.length();
        }
        Object out = h.doubles != null ? new double[n] : h.longs != null ? new long[n] : new String[n];
        int at = 0;
        for (JitnnNDArray a : arrays) {
            HostValues x = a.host();
            Object src = x.doubles != null ? x.doubles : x.longs != null ? x.longs : x.strings;
            System.arraycopy(src, 0, out, at, x.length());
            at += x.length();
        }
        return h.doubles != null ? ofDoubles((double[]) out) : h.longs != null ? ofLongs((long[]) out) : ofStrings((String[]) out);
    }
}
