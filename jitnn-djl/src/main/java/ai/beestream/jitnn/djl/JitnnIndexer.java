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

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.index.NDArrayIndexer;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.index.full.NDIndexFullPick;
import ai.djl.ndarray.index.full.NDIndexFullSlice;
import ai.djl.ndarray.index.full.NDIndexFullTake;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import ai.beestream.jitnn.Tensor;

/** NDIndex reads and writes on jitNN: slices narrow or select, picks gather, writes scatter. */
final class JitnnIndexer extends NDArrayIndexer {

    private final JitnnNDManager manager;

    JitnnIndexer(JitnnNDManager manager) {
        this.manager = manager;
    }

    @Override
    public NDArray get(NDArray array, NDIndex index) {
        if (AdvancedIndex.applies(index)) {
            return AdvancedIndex.get(manager, array, index);
        }
        return super.get(array, index);
    }

    @Override
    public void set(NDArray array, NDIndex index, Object value) {
        if (AdvancedIndex.applies(index)) {
            Tensor v;
            if (value instanceof Number n) {
                v = Tensor.scalar(n.floatValue());
            } else if (value instanceof NDArray a) {
                v = manager.from(a).tensor();
            } else {
                throw new IllegalArgumentException("The type of value to assign cannot be other than NDArray and Number.");
            }
            AdvancedIndex.set(manager, array, index, v);
            return;
        }
        super.set(array, index, value);
    }

    @Override
    public NDArray get(NDArray array, NDIndexFullPick fullPick) {
        JitnnNDArray a = manager.from(array);
        int axis = fullPick.getAxis();
        Tensor idx = JitnnNDArray.ints(a.of(fullPick.getIndices()));
        if (idx.rank() < a.getShape().dimension()) {
            idx = idx.unsqueeze(axis);
        }
        return a.wrap(a.tensor().gather(axis, idx), a.getDataType());
    }

    @Override
    public NDArray get(NDArray array, NDIndexFullTake fullTake) {
        JitnnNDArray a = manager.from(array);
        int axis = fullTake.getAxis();
        Tensor idx = JitnnNDArray.ints(a.of(fullTake.getIndices()));
        Tensor t = a.tensor();
        Tensor picked = t.indexSelect(axis, idx.reshape(-1));
        int[] d = t.shape().dims();
        int[] id = idx.shape().dims();
        int[] out = new int[d.length - 1 + id.length];
        int k = 0;
        for (int i = 0; i < axis; i++) {
            out[k++] = d[i];
        }
        for (int v : id) {
            out[k++] = v;
        }
        for (int i = axis + 1; i < d.length; i++) {
            out[k++] = d[i];
        }
        return a.wrap(picked.reshape(out), a.getDataType());
    }

    @Override
    public NDArray get(NDArray array, NDIndexFullSlice fullSlice) {
        JitnnNDArray a = manager.from(array);
        Tensor t = a.tensor();
        float[] v = a.getDataType() != DataType.COMPLEX64 && inside(fullSlice, array.getShape()) && fullSlice.getShape().size() <= JitnnNDArray.HOST_RESULT_MAX
                ? JitnnNDArray.onHost(t, false) : null;
        if (v != null) {
            // host data (a read result, a row of it read next): sliced on the host, see JitnnNDArray.onHost
            int[] pos = positions(fullSlice, array.getShape());
            float[] out = new float[pos.length];
            for (int i = 0; i < pos.length; i++) {
                out[i] = v[pos[i]];
            }
            return a.wrap(Tensor.of(out, JitnnNDArray.dims(fullSlice.getSqueezedShape())), a.getDataType());
        }
        long[] min = fullSlice.getMin();
        long[] step = fullSlice.getStep();
        long[] max = fullSlice.getMax();
        Shape region = fullSlice.getShape();
        java.util.Set<Integer> fixed = new java.util.HashSet<>();
        for (int a2 : fullSlice.getToSqueeze()) {
            fixed.add(a2);
        }
        int[] kept = new int[fullSlice.getSqueezedShape().dimension()];
        for (int axis = 0, k = 0; axis < min.length; axis++) {
            int len = (int) region.get(axis);
            long start = min[axis];
            if (!fixed.contains(axis) && step[axis] > 0) {
                // a slice past the end stops at the end, as in NumPy ("2:5" of 3 elements is "2:3")
                long dim = t.dim(axis);
                start = Math.min(start, dim);
                long stop = Math.min(max[axis], dim);
                len = (int) Math.max(0, (stop - start + step[axis] - 1) / step[axis]);
            }
            if (!fixed.contains(axis)) {
                kept[k++] = len;
            }
            if (start == 0 && step[axis] == 1 && len == t.dim(axis)) {
                continue;
            }
            if (step[axis] == 1 && start == 0) {
                t = t.narrow(axis, 0, len);
            } else if (len == 0) {
                t = t.narrow(axis, 0, 0);
            } else {
                // a moving window (a dataset read batch by batch) as an index list, a runtime input:
                // as narrow's start the offset would be part of the plan, recompiling every batch
                int[] pos = new int[len];
                for (int i = 0; i < len; i++) {
                    pos[i] = (int) (start + i * step[axis]);
                }
                t = t.indexSelect(axis, Tensor.of(pos, len));
            }
        }
        return a.wrap(t.reshape(kept), a.getDataType());
    }

    /** True when the slice selects something on every axis and nothing past an end. */
    private static boolean inside(NDIndexFullSlice slice, Shape full) {
        for (int d = 0; d < full.dimension(); d++) {
            long len = slice.getShape().get(d);
            long first = slice.getMin()[d];
            long last = first + (len - 1) * slice.getStep()[d];
            if (len <= 0 || Math.min(first, last) < 0 || Math.max(first, last) >= full.get(d)) {
                return false;
            }
        }
        return true;
    }

    /** Flat positions of a slice region, in row-major order. */
    private static int[] positions(NDIndexFullSlice slice, Shape full) {
        long[] min = slice.getMin();
        long[] step = slice.getStep();
        Shape region = slice.getShape();
        int rank = full.dimension();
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

    private void write(NDArray array, NDIndexFullSlice slice, Tensor value) {
        JitnnNDArray a = manager.from(array);
        Tensor t = a.tensor();
        int[] pos = positions(slice, array.getShape());
        int[] region = JitnnNDArray.dims(slice.getShape());
        Tensor v = value.numel() == pos.length ? value.reshape(region)
                : value.expand(ai.beestream.jitnn.Shape.of(JitnnNDArray.dims(slice.getSqueezedShape()))).reshape(region);
        Tensor out = t.reshape(-1).scatter(0, Tensor.of(pos, pos.length), v.reshape(-1)).reshape(t.shape().dims());
        ((JitnnNDArray) array).replace(a.wrap(out, a.getDataType()));
    }

    @Override
    public void set(NDArray array, NDIndexFullSlice fullSlice, NDArray value) {
        write(array, fullSlice, manager.from(value).tensor());
    }

    @Override
    public void set(NDArray array, NDIndexFullSlice fullSlice, Number value) {
        int n = Math.toIntExact(fullSlice.getShape().size());
        write(array, fullSlice, Tensor.full(value.floatValue(), n));
    }
}
