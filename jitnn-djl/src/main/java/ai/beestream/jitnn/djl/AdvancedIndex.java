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

import java.util.ArrayList;
import java.util.List;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.index.dim.NDIndexAll;
import ai.djl.ndarray.index.dim.NDIndexBooleans;
import ai.djl.ndarray.index.dim.NDIndexElement;
import ai.djl.ndarray.index.dim.NDIndexFixed;
import ai.djl.ndarray.index.dim.NDIndexNull;
import ai.djl.ndarray.index.dim.NDIndexSlice;
import ai.djl.ndarray.index.dim.NDIndexTake;
import ai.djl.ndarray.types.Shape;

import ai.beestream.jitnn.Tensor;

/**
 * NumPy advanced indexing: integer and boolean index arrays, mixed with slices, fixed indices and
 * new axes. The element positions are worked out on the host from the index arrays, then one gather
 * (reads) or one scatter (writes) moves the data on the device.
 */
final class AdvancedIndex {

    /** The flat source position of every element of the result, and the result's shape. */
    final int[] positions;
    final int[] shape;

    private AdvancedIndex(int[] positions, int[] shape) {
        this.positions = positions;
        this.shape = shape;
    }

    /** Explicit positions: a gather of {@code positions} (flat source indices) shaped {@code shape}. */
    static AdvancedIndex positions(int[] positions, int[] shape) {
        return new AdvancedIndex(positions, shape);
    }

    /** True when the index needs advanced indexing: it holds an index array. */
    static boolean applies(NDIndex index) {
        for (NDIndexElement e : index.getIndices()) {
            if (e instanceof NDIndexTake || e instanceof NDIndexBooleans) {
                return true;
            }
        }
        return false;
    }

    static NDArray get(JitnnNDManager manager, NDArray array, NDIndex index) {
        JitnnNDArray a = manager.from(array);
        AdvancedIndex ix = of(manager, a.getShape(), index.getIndices(), index.getEllipsisIndex());
        return a.wrap(gather(a.tensor(), ix), a.getDataType());
    }

    static void set(JitnnNDManager manager, NDArray array, NDIndex index, Tensor value) {
        if (!(array instanceof JitnnNDArray a)) {
            // a copy would take the values and the caller's array would keep its old ones
            throw new IllegalArgumentException("jitNN sets values by index only in jitNN arrays, got an array of " + array.getManager().getEngine().getEngineName());
        }
        AdvancedIndex ix = of(manager, a.getShape(), index.getIndices(), index.getEllipsisIndex());
        a.replace(a.wrap(scatter(a.tensor(), ix, value), a.getDataType()));
    }

    static Tensor gather(Tensor t, AdvancedIndex ix) {
        if (ix.positions.length == 0) {
            return t.reshape(t.numel()).narrow(0, 0, 0).reshape(ix.shape);
        }
        return t.reshape(t.numel()).indexSelect(0, Tensor.of(ix.positions, ix.positions.length)).reshape(ix.shape);
    }

    static Tensor scatter(Tensor t, AdvancedIndex ix, Tensor value) {
        if (ix.positions.length == 0) {
            return t;
        }
        Tensor v = value;
        if (!v.shape().equals(ai.beestream.jitnn.Shape.of(ix.shape))) {
            v = v.expand(ai.beestream.jitnn.Shape.of(ix.shape)).mul(1f);
        }
        int[] dims = t.shape().dims();
        Tensor flat = t.reshape(t.numel()).scatter(0, Tensor.of(ix.positions, ix.positions.length), v.reshape(v.numel()));
        return flat.reshape(dims);
    }

    /** The positions selected by a boolean mask over {@code axis} and the axes after it. */
    static AdvancedIndex mask(JitnnNDManager manager, Shape shape, NDArray mask, int axis) {
        List<NDIndexElement> e = new ArrayList<>();
        for (int i = 0; i < axis; i++) {
            e.add(new NDIndexAll());
        }
        e.add(new NDIndexBooleans(mask));
        return of(manager, shape, e, -1);
    }

    /** The positions selected by an integer index array along the first axis. */
    static AdvancedIndex take(JitnnNDManager manager, Shape shape, NDArray index) {
        return of(manager, shape, List.of(new NDIndexTake(index)), -1);
    }

    // ---------------------------------------------------------------- planning

    /** One source axis: a basic range (start, step, length) or a column of the advanced indices. */
    private static final class Axis {
        int start;
        int step;
        int length;
        int[] adv;          // broadcast advanced index, or null
        int out = -1;       // output dimension of a basic range
    }

    static AdvancedIndex of(JitnnNDManager manager, Shape shape, List<NDIndexElement> elements, int ellipsis) {
        int rank = shape.dimension();
        long[] dims = shape.getShape();
        // expand the ellipsis and the missing trailing axes into full slices
        List<NDIndexElement> el = new ArrayList<>(elements);
        int used = 0;
        for (NDIndexElement e : el) {
            used += consumed(e);
        }
        if (used > rank) {
            throw new IllegalArgumentException("index of rank " + used + " for an array of shape " + shape);
        }
        int at = ellipsis >= 0 ? ellipsis : el.size();
        for (int i = used; i < rank; i++) {
            el.add(at, new NDIndexAll());
        }

        // the advanced indices: integer arrays, boolean arrays (as their nonzero coordinates) and,
        // alongside them, fixed integers
        boolean anyArray = false;
        for (NDIndexElement e : el) {
            anyArray |= e instanceof NDIndexTake || e instanceof NDIndexBooleans;
        }
        List<int[]> advValues = new ArrayList<>();
        List<int[]> advShapes = new ArrayList<>();
        List<Integer> advAxis = new ArrayList<>();
        int firstAdv = -1;
        int lastAdv = -1;
        boolean adjacent = true;
        Axis[] axes = new Axis[rank];
        List<Object> outPlan = new ArrayList<>();   // Axis (basic), "null" (new axis), "adv" (the block)
        int a = 0;
        for (int i = 0; i < el.size(); i++) {
            NDIndexElement e = el.get(i);
            boolean advanced = e instanceof NDIndexTake || e instanceof NDIndexBooleans || (anyArray && e instanceof NDIndexFixed);
            if (advanced) {
                if (lastAdv >= 0 && lastAdv != i - 1) {
                    adjacent = false;
                }
                if (firstAdv < 0) {
                    firstAdv = i;
                    outPlan.add("adv");
                }
                lastAdv = i;
            }
            if (e instanceof NDIndexNull) {
                outPlan.add("null");
            } else if (e instanceof NDIndexAll) {
                Axis x = new Axis();
                x.start = 0;
                x.step = 1;
                x.length = (int) dims[a];
                axes[a++] = x;
                outPlan.add(x);
            } else if (e instanceof NDIndexSlice s) {
                Axis x = slice(s, (int) dims[a]);
                axes[a++] = x;
                outPlan.add(x);
            } else if (e instanceof NDIndexFixed f) {
                int v = normalise(f.getIndex(), dims[a]);
                if (anyArray) {
                    advValues.add(new int[] { v });
                    advShapes.add(new int[0]);
                    advAxis.add(a++);
                } else {
                    Axis x = new Axis();
                    x.start = v;
                    x.step = 0;
                    x.length = 1;
                    axes[a++] = x;
                }
            } else if (e instanceof NDIndexTake t) {
                NDArray idx = t.getIndex();
                float[] raw = JitnnNDArray.hostValues(manager.from(idx).tensor());
                int[] v = new int[raw.length];
                for (int k = 0; k < raw.length; k++) {
                    v[k] = normalise((long) raw[k], dims[a]);
                }
                advValues.add(v);
                advShapes.add(toInts(idx.getShape().getShape()));
                advAxis.add(a++);
            } else if (e instanceof NDIndexBooleans b) {
                NDArray m = b.getIndex();
                int k = m.getShape().dimension();
                long[] md = m.getShape().getShape();
                for (int d = 0; d < k; d++) {
                    if (md[d] != dims[a + d]) {
                        throw new IllegalArgumentException("boolean index of shape " + m.getShape() + " does not match " + shape + " at axis " + (a + d));
                    }
                }
                float[] raw = JitnnNDArray.hostValues(manager.from(m).tensor());
                int count = 0;
                for (float f : raw) {
                    count += f != 0 ? 1 : 0;
                }
                int[][] coords = new int[k][count];
                int c = 0;
                for (int p = 0; p < raw.length; p++) {
                    if (raw[p] != 0) {
                        int rem = p;
                        for (int d = k - 1; d >= 0; d--) {
                            coords[d][c] = rem % (int) md[d];
                            rem /= (int) md[d];
                        }
                        c++;
                    }
                }
                for (int d = 0; d < k; d++) {
                    advValues.add(coords[d]);
                    advShapes.add(new int[] { count });
                    advAxis.add(a++);
                }
            } else {
                throw new UnsupportedOperationException("jitNN's DJL engine does not support the index element " + e.getClass().getSimpleName());
            }
        }

        // broadcast the advanced indices together
        int[] block = new int[0];
        for (int[] s : advShapes) {
            block = broadcast(block, s);
        }
        int blockSize = 1;
        for (int d : block) {
            blockSize *= d;
        }
        for (int j = 0; j < advValues.size(); j++) {
            Axis x = new Axis();
            x.adv = expand(advValues.get(j), advShapes.get(j), block);
            axes[advAxis.get(j)] = x;
        }

        // output dimensions: the block where the advanced indices were, or first when they are apart
        if (!adjacent && firstAdv >= 0) {
            outPlan.remove("adv");
            outPlan.add(0, "adv");
        }
        List<Integer> outDims = new ArrayList<>();
        int blockAt = -1;
        for (Object o : outPlan) {
            if (o instanceof Axis x) {
                x.out = outDims.size();
                outDims.add(x.length);
            } else if ("null".equals(o)) {
                outDims.add(1);
            } else {
                blockAt = outDims.size();
                for (int d : block) {
                    outDims.add(d);
                }
            }
        }
        int[] out = outDims.stream().mapToInt(Integer::intValue).toArray();
        long total = 1;
        for (int d : out) {
            total *= d;
        }

        long[] stride = new long[rank];
        long s = 1;
        for (int d = rank - 1; d >= 0; d--) {
            stride[d] = s;
            s *= dims[d];
        }
        int[] positions = new int[Math.toIntExact(total)];
        int[] coord = new int[out.length];
        for (int p = 0; p < positions.length; p++) {
            int advFlat = 0;
            if (blockAt >= 0) {
                for (int d = 0; d < block.length; d++) {
                    advFlat = advFlat * block[d] + coord[blockAt + d];
                }
            }
            long off = 0;
            for (int d = 0; d < rank; d++) {
                Axis x = axes[d];
                int v = x.adv != null ? x.adv[blockSize == 0 ? 0 : advFlat] : x.start + x.step * (x.out >= 0 ? coord[x.out] : 0);
                off += v * stride[d];
            }
            positions[p] = Math.toIntExact(off);
            for (int d = out.length - 1; d >= 0; d--) {
                if (++coord[d] < out[d]) {
                    break;
                }
                coord[d] = 0;
            }
        }
        return new AdvancedIndex(positions, out);
    }

    private static int consumed(NDIndexElement e) {
        if (e instanceof NDIndexNull) {
            return 0;
        }
        if (e instanceof NDIndexBooleans b) {
            return b.getIndex().getShape().dimension();
        }
        return 1;
    }

    private static Axis slice(NDIndexSlice s, int dim) {
        int step = s.getStep() == null ? 1 : Math.toIntExact(s.getStep());
        if (step == 0) {
            throw new IllegalArgumentException("slice step cannot be zero");
        }
        int start;
        int stop;
        if (step > 0) {
            start = s.getMin() == null ? 0 : clamp(s.getMin(), dim, 0, dim);
            stop = s.getMax() == null ? dim : clamp(s.getMax(), dim, 0, dim);
        } else {
            start = s.getMin() == null ? dim - 1 : clamp(s.getMin(), dim, -1, dim - 1);
            stop = s.getMax() == null ? -1 : clamp(s.getMax(), dim, -1, dim - 1);
        }
        Axis x = new Axis();
        x.start = start;
        x.step = step;
        x.length = step > 0 ? Math.max(0, (stop - start + step - 1) / step) : Math.max(0, (start - stop - step - 1) / -step);
        return x;
    }

    private static int clamp(long v, int dim, int lo, int hi) {
        long w = v < 0 ? v + dim : v;
        return (int) Math.max(lo, Math.min(hi, w));
    }

    private static int normalise(long v, long dim) {
        long w = v < 0 ? v + dim : v;
        if (w < 0 || w >= dim) {
            throw new IndexOutOfBoundsException("index " + v + " is out of bounds for an axis of size " + dim);
        }
        return (int) w;
    }

    private static int[] toInts(long[] d) {
        int[] r = new int[d.length];
        for (int i = 0; i < d.length; i++) {
            r[i] = Math.toIntExact(d[i]);
        }
        return r;
    }

    private static int[] broadcast(int[] a, int[] b) {
        int n = Math.max(a.length, b.length);
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            int x = i - (n - a.length) >= 0 ? a[i - (n - a.length)] : 1;
            int y = i - (n - b.length) >= 0 ? b[i - (n - b.length)] : 1;
            if (x != y && x != 1 && y != 1) {
                throw new IllegalArgumentException("index arrays of shapes " + java.util.Arrays.toString(a) + " and " + java.util.Arrays.toString(b) + " do not broadcast");
            }
            r[i] = x == 1 ? y : x;
        }
        return r;
    }

    /** {@code v} of shape {@code s}, broadcast to {@code to} and flattened. */
    private static int[] expand(int[] v, int[] s, int[] to) {
        int size = 1;
        for (int d : to) {
            size *= d;
        }
        int[] r = new int[size];
        int[] coord = new int[to.length];
        int off = to.length - s.length;
        for (int p = 0; p < size; p++) {
            int src = 0;
            for (int d = 0; d < s.length; d++) {
                src = src * s[d] + (s[d] == 1 ? 0 : coord[off + d]);
            }
            r[p] = v[src];
            for (int d = to.length - 1; d >= 0; d--) {
                if (++coord[d] < to[d]) {
                    break;
                }
                coord[d] = 0;
            }
        }
        return r;
    }
}
