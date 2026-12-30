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
package ai.beestream.jitnn.ops;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.engine.Node;
import ai.beestream.jitnn.engine.Op;
import ai.beestream.jitnn.kernels.GridSampleKernels;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Samples x [N, C, H, W] at a grid [N, OH, OW, 2] of (x, y) in [-1, 1] (see {@link GridSampleKernels}).
 * iattr = [N, C, H, W, OH * OW, mode, padding, align].
 */
public final class GridSample implements Op {

    static final GridSample OP = new GridSample();
    static final InputGrad INPUT_GRAD = new InputGrad();
    static final GridGrad GRID_GRAD = new GridGrad();

    private static final int N = 0, C = 1, H = 2, W = 3, POINTS = 4, MODE = 5, PAD = 6, ALIGN = 7;

    private GridSample() {
    }

    /** {@code mode} and {@code pad} are {@link GridSampleKernels}' constants. */
    public static Tensor apply(Tensor x, Tensor grid, int mode, int pad, boolean align) {
        Checks.rank(x, 4);
        Checks.rank(grid, 4);
        Checks.f32(x, grid);
        if (grid.dim(0) != x.dim(0) || grid.dim(3) != 2) {
            throw new IllegalArgumentException("grid sample: a grid of [" + x.dim(0) + ", height, width, 2] is needed for " + x.shape() + ", got " + grid.shape());
        }
        if (x.dim(2) == 0 || x.dim(3) == 0) {
            throw new IllegalArgumentException("grid sample: an image without pixels, " + x.shape());
        }
        int[] a = { x.dim(0), x.dim(1), x.dim(2), x.dim(3), grid.dim(1) * grid.dim(2), mode, pad, align ? 1 : 0 };
        Tensor out = Tensor.result(Shape.of(x.dim(0), x.dim(1), grid.dim(1), grid.dim(2)), DType.F32);
        Tensor.record(OP, new Tensor[] { x, grid }, new Tensor[] { out }, a, null, true);
        return out;
    }

    @Override
    public String name() {
        return "grid_sample";
    }

    @Override
    public void emit(Emitter e, Node node) {
        int[] a = node.iattr;
        FloatArray x = e.f32(node.in(0));
        FloatArray grid = e.f32(node.in(1));
        FloatArray y = e.f32(node.out(0));
        int c = a[C], h = a[H], w = a[W], points = a[POINTS], mode = a[MODE], pad = a[PAD], align = a[ALIGN];
        int total = a[N] * c * points;
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, GridSampleKernels::forward, e.context(), x, grid, y, c, h, w, points, mode, pad, align, total));
    }

    @Override
    public void reference(Node node) {
        int[] a = node.iattr;
        FloatArray x = (FloatArray) node.in(0).storage().host();
        FloatArray grid = (FloatArray) node.in(1).storage().host();
        FloatArray y = (FloatArray) node.out(0).storage().host();
        for (int n = 0; n < a[N]; n++) {
            for (int p = 0; p < a[POINTS]; p++) {
                int at = 2 * (n * a[POINTS] + p);
                Axis ax = Axis.of(grid.get(at), a[W], a);
                Axis ay = Axis.of(grid.get(at + 1), a[H], a);
                for (int c = 0; c < a[C]; c++) {
                    int plane = n * a[C] + c;
                    double acc = 0;
                    for (int j = 0; j < 2; j++) {
                        for (int i = 0; i < 2; i++) {
                            if (ay.weight[j] != 0 && ax.weight[i] != 0) {
                                acc += ay.weight[j] * ax.weight[i] * x.get((plane * a[H] + ay.index[j]) * a[W] + ax.index[i]);
                            }
                        }
                    }
                    y.set(plane * a[POINTS] + p, (float) acc);
                }
            }
        }
    }

    /**
     * The one or two pixels a point reads along one axis, their weights (0 outside the image) and the
     * weights' derivatives with respect to the grid value, written independently of the kernels in
     * double precision.
     */
    record Axis(int[] index, double[] weight, double[] slope) {

        static Axis of(double g, int size, int[] a) {
            boolean align = a[ALIGN] != 0;
            double s = align ? (g + 1) / 2 * (size - 1) : ((g + 1) * size - 1) / 2;
            double ds = align ? (size - 1) / 2.0 : size / 2.0;
            if (a[PAD] == GridSampleKernels.REFLECTION) {
                // a triangle wave of period 2 * span that starts at the first pixel's centre or outer edge
                double low = align ? 0 : -0.5;
                double span = align ? size - 1 : size;
                double phase = span == 0 ? 0 : (s - low) - 2 * span * Math.floor((s - low) / (2 * span));
                s = phase < span ? low + phase : low + 2 * span - phase;
                ds = phase < span ? ds : -ds;
            }
            if (a[PAD] != GridSampleKernels.ZEROS) {
                ds = s <= 0 || s >= size - 1 ? 0 : ds;
                s = Math.min(Math.max(s, 0), size - 1);
            }
            int[] index = { 0, 0 };
            double[] weight = { 0, 0 };
            double[] slope = { 0, 0 };
            if (a[MODE] == GridSampleKernels.NEAREST) {
                double r = Math.rint(s);
                if (r >= 0 && r <= size - 1) {
                    index[0] = (int) r;
                    weight[0] = 1;
                }
            } else {
                double first = Math.floor(s);
                for (int k = 0; k < 2; k++) {
                    double i = first + k;
                    if (i >= 0 && i <= size - 1) {
                        index[k] = (int) i;
                        weight[k] = k == 0 ? 1 - (s - first) : s - first;
                        slope[k] = k == 0 ? -ds : ds;
                    }
                }
            }
            return new Axis(index, weight, slope);
        }
    }

    @Override
    public Tensor[] backward(Node node, Tensor gy) {
        Tensor x = node.in(0);
        Tensor grid = node.in(1);
        Tensor gx = null;
        Tensor gg = null;
        if (x.requiresGrad()) {
            if (gy.numel() == 0) {
                gx = Tensor.zeros(x.shape().dims()); // no point reads the image
            } else {
                gx = Tensor.result(x.shape(), DType.F32);
                Tensor.record(INPUT_GRAD, new Tensor[] { gy, grid }, new Tensor[] { gx }, node.iattr.clone(), null, true);
            }
        }
        if (grid.requiresGrad()) {
            if (node.iattr[MODE] == GridSampleKernels.NEAREST || gy.numel() == 0) {
                gg = Tensor.zeros(grid.shape().dims()); // piecewise constant in the grid, or no channel reads it
            } else {
                gg = Tensor.result(grid.shape(), DType.F32);
                Tensor.record(GRID_GRAD, new Tensor[] { gy, x, grid }, new Tensor[] { gg }, node.iattr.clone(), null, true);
            }
        }
        return new Tensor[] { gx, gg };
    }

    /** dx from dy and the grid: the points are sorted by cell, then each pixel gathers those that touch it. */
    static final class InputGrad implements Op {

        /** Sorted runs merged by one launch: 4 launches sort 65,536 points. */
        private static final int WAYS = 16;

        @Override
        public String name() {
            return "grid_sample_input_grad";
        }

        @Override
        public void emit(Emitter e, Node node) {
            int[] a = node.iattr;
            FloatArray gy = e.f32(node.in(0));
            FloatArray grid = e.f32(node.in(1));
            FloatArray gx = e.f32(node.out(0));
            int c = a[C], h = a[H], w = a[W], points = a[POINTS], mode = a[MODE], pad = a[PAD], align = a[ALIGN];
            int all = a[N] * points;
            IntArray cells = e.scratchI32(all);
            IntArray order = e.scratchI32(all);
            IntArray cells0 = cells;
            IntArray order0 = order;
            e.task(Emitter.grid1D(all), (g, id) -> g.task(id, GridSampleKernels::cells, e.context(), grid, cells0, order0, h, w, points, mode, pad, align, all));
            if (points > 1) {
                IntArray cellsNext = e.scratchI32(all);
                IntArray orderNext = e.scratchI32(all);
                for (long run = 1; run < points; run *= WAYS) {
                    IntArray from = cells, fromOrder = order, to = cellsNext, toOrder = orderNext;
                    int length = (int) run;
                    int ways = Math.min(WAYS, Emitter.ceilDiv(points, length));
                    e.task(Emitter.grid1D(all), (g, id) -> g.task(id, GridSampleKernels::merge, e.context(), from, fromOrder, to, toOrder, points, length, ways, all));
                    cells = to;
                    order = toOrder;
                    cellsNext = from;
                    orderNext = fromOrder;
                }
            }
            IntArray sorted = cells, sortedOrder = order;
            int count = (h + 1) * (w + 1) + 1;
            int entries = a[N] * count;
            IntArray starts = e.scratchI32(entries);
            e.task(Emitter.grid1D(entries), (g, id) -> g.task(id, GridSampleKernels::starts, e.context(), sorted, starts, points, count, entries));
            int total = a[N] * c * h * w;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, GridSampleKernels::backwardInput, e.context(), gy, grid, sortedOrder, starts, gx, c, h, w, points, mode, pad, align, total));
        }

        @Override
        public void reference(Node node) {
            int[] a = node.iattr;
            FloatArray gy = (FloatArray) node.in(0).storage().host();
            FloatArray grid = (FloatArray) node.in(1).storage().host();
            FloatArray gx = (FloatArray) node.out(0).storage().host();
            double[] acc = new double[a[N] * a[C] * a[H] * a[W]];
            for (int n = 0; n < a[N]; n++) {
                for (int p = 0; p < a[POINTS]; p++) {
                    int at = 2 * (n * a[POINTS] + p);
                    Axis ax = Axis.of(grid.get(at), a[W], a);
                    Axis ay = Axis.of(grid.get(at + 1), a[H], a);
                    for (int c = 0; c < a[C]; c++) {
                        int plane = n * a[C] + c;
                        for (int j = 0; j < 2; j++) {
                            for (int i = 0; i < 2; i++) {
                                acc[(plane * a[H] + ay.index[j]) * a[W] + ax.index[i]] += ay.weight[j] * ax.weight[i] * gy.get(plane * a[POINTS] + p);
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < acc.length; i++) {
                gx.set(i, (float) acc[i]);
            }
        }
    }

    /** dgrid from dy, x and the grid (bilinear). */
    static final class GridGrad implements Op {

        @Override
        public String name() {
            return "grid_sample_grid_grad";
        }

        @Override
        public void emit(Emitter e, Node node) {
            int[] a = node.iattr;
            FloatArray gy = e.f32(node.in(0));
            FloatArray x = e.f32(node.in(1));
            FloatArray grid = e.f32(node.in(2));
            FloatArray gg = e.f32(node.out(0));
            int c = a[C], h = a[H], w = a[W], points = a[POINTS], pad = a[PAD], align = a[ALIGN];
            int total = 2 * a[N] * points;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, GridSampleKernels::backwardGrid, e.context(), gy, x, grid, gg, c, h, w, points, pad, align, total));
        }

        @Override
        public void reference(Node node) {
            int[] a = node.iattr;
            FloatArray gy = (FloatArray) node.in(0).storage().host();
            FloatArray x = (FloatArray) node.in(1).storage().host();
            FloatArray grid = (FloatArray) node.in(2).storage().host();
            FloatArray gg = (FloatArray) node.out(0).storage().host();
            for (int n = 0; n < a[N]; n++) {
                for (int p = 0; p < a[POINTS]; p++) {
                    int at = 2 * (n * a[POINTS] + p);
                    Axis ax = Axis.of(grid.get(at), a[W], a);
                    Axis ay = Axis.of(grid.get(at + 1), a[H], a);
                    double dx = 0;
                    double dy = 0;
                    for (int c = 0; c < a[C]; c++) {
                        int plane = n * a[C] + c;
                        double up = gy.get(plane * a[POINTS] + p);
                        for (int j = 0; j < 2; j++) {
                            for (int i = 0; i < 2; i++) {
                                double v = up * x.get((plane * a[H] + ay.index[j]) * a[W] + ax.index[i]);
                                dx += ay.weight[j] * ax.slope[i] * v;
                                dy += ay.slope[j] * ax.weight[i] * v;
                            }
                        }
                    }
                    gg.set(at, (float) dx);
                    gg.set(at + 1, (float) dy);
                }
            }
        }
    }
}
