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
package ai.beestream.jitnn.kernels;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Sampling of [N, C, H, W] images at the points of a [N, P, 2] grid of (x, y) in [-1, 1], PyTorch's
 * grid_sample semantics. The gradient of the image sorts the points by the pixel they start from and
 * then gathers, one thread per input element over the points that touch it, so it is deterministic
 * and uses no atomics.
 */
public final class GridSampleKernels {

    public static final int NEAREST = 0;
    public static final int BILINEAR = 1;

    public static final int ZEROS = 0;
    public static final int BORDER = 1;
    public static final int REFLECTION = 2;

    private GridSampleKernels() {
    }

    /** The pixel coordinate of grid value {@code g} on an axis of {@code size} pixels, before padding. */
    public static float unnormalize(float g, int size, int align) {
        return align != 0 ? (g + 1.0f) * 0.5f * (size - 1) : ((g + 1.0f) * size - 1.0f) * 0.5f;
    }

    /** {@code s} mirrored into the image: about the pixel centres at its ends (align) or its outer edges. */
    public static float reflect(float s, int size, int align) {
        float low = align != 0 ? 0.0f : -0.5f;
        float span = align != 0 ? size - 1.0f : (float) size;
        float r = 0.0f;
        if (span > 0.0f) {
            float d = TornadoMath.abs(s - low);
            float flips = TornadoMath.floor(d / span);
            float extra = d - flips * span;
            boolean odd = flips - 2.0f * TornadoMath.floor(flips * 0.5f) > 0.5f;
            r = odd ? span - extra + low : extra + low;
        }
        return r;
    }

    /**
     * The coordinate to sample at. Border and reflection end inside the image; zeros is only kept
     * near it, where every neighbour is still outside, so that the conversion to int is defined.
     */
    public static float source(float g, int size, int pad, int align) {
        float s = unnormalize(g, size, align);
        if (pad == REFLECTION) {
            s = reflect(s, size, align);
        }
        float lo = pad == ZEROS ? -2.0f : 0.0f;
        float hi = pad == ZEROS ? size + 1.0f : size - 1.0f;
        s = s > lo ? s : lo;
        return s < hi ? s : hi;
    }

    /** d source / d g: the pixels per grid unit, negated where reflected, 0 where clamped to the border. */
    public static float slope(float g, int size, int pad, int align) {
        float k = align != 0 ? (size - 1) * 0.5f : size * 0.5f;
        if (pad != ZEROS) {
            float s = unnormalize(g, size, align);
            if (pad == REFLECTION) {
                float low = align != 0 ? 0.0f : -0.5f;
                float span = align != 0 ? size - 1.0f : (float) size;
                float d = s - low;
                if (d < 0.0f) {
                    k = -k;
                    d = -d;
                }
                float flips = span > 0.0f ? TornadoMath.floor(d / span) : 0.0f;
                if (flips - 2.0f * TornadoMath.floor(flips * 0.5f) > 0.5f) {
                    k = -k;
                }
                s = reflect(s, size, align);
            }
            if ((s <= 0.0f) | (s >= size - 1.0f)) {
                k = 0.0f;
            }
        }
        return k;
    }

    /** The nearest pixel, halves to even. */
    public static int nearest(float s) {
        float f = TornadoMath.floor(s);
        float d = s - f;
        int i = (int) f;
        boolean up = (d > 0.5f) | ((d == 0.5f) & ((i & 1) != 0));
        return up ? i + 1 : i;
    }

    /** x[base + iy * w + ix], or 0 outside the image. */
    public static float pixel(FloatArray x, int base, int iy, int ix, int h, int w) {
        boolean inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h);
        float v = 0.0f;
        if (inside) {
            v = x.get(base + iy * w + ix);
        }
        return v;
    }

    /** y[n, c, p] = x[n, c] sampled at grid[n, p]. */
    public static void forward(KernelContext kc, FloatArray x, FloatArray grid, FloatArray y, int c, int h, int w, int points, int mode, int pad, int align, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            int p = idx % points;
            int plane = idx / points;
            int at = 2 * ((plane / c) * points + p);
            int base = plane * h * w;
            float sx = source(grid.get(at), w, pad, align);
            float sy = source(grid.get(at + 1), h, pad, align);
            float v;
            if (mode == NEAREST) {
                v = pixel(x, base, nearest(sy), nearest(sx), h, w);
            } else {
                float fx = TornadoMath.floor(sx);
                float fy = TornadoMath.floor(sy);
                int x0 = (int) fx;
                int y0 = (int) fy;
                float lx = sx - fx;
                float ly = sy - fy;
                float top = (1.0f - lx) * pixel(x, base, y0, x0, h, w) + lx * pixel(x, base, y0, x0 + 1, h, w);
                float bottom = (1.0f - lx) * pixel(x, base, y0 + 1, x0, h, w) + lx * pixel(x, base, y0 + 1, x0 + 1, h, w);
                v = (1.0f - ly) * top + ly * bottom;
            }
            y.set(idx, v);
        }
    }

    /** Weight of pixel {@code i} at coordinate {@code s} along one axis. */
    public static float weight(float s, int i, int mode) {
        float r;
        if (mode == NEAREST) {
            r = nearest(s) == i ? 1.0f : 0.0f;
        } else {
            float d = 1.0f - TornadoMath.abs(s - i);
            r = d > 0.0f ? d : 0.0f;
        }
        return r;
    }

    /**
     * The cell of each point, cells[n, p], and its number, order[n, p] = p. There is a cell for every
     * pixel a point can start from: [h + 1, w + 1], one row and one column before the image included.
     * A point that touches no pixel gets the number of cells, past all of them.
     */
    public static void cells(KernelContext kc, FloatArray grid, IntArray cells, IntArray order, int h, int w, int points, int mode, int pad, int align, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            float sx = source(grid.get(2 * idx), w, pad, align);
            float sy = source(grid.get(2 * idx + 1), h, pad, align);
            int x0 = mode == NEAREST ? nearest(sx) : (int) TornadoMath.floor(sx);
            int y0 = mode == NEAREST ? nearest(sy) : (int) TornadoMath.floor(sy);
            boolean touches = (x0 >= -1) & (x0 < w) & (y0 >= -1) & (y0 < h);
            cells.set(idx, touches ? (y0 + 1) * (w + 1) + x0 + 1 : (h + 1) * (w + 1));
            order.set(idx, idx % points);
        }
    }

    /** How many of the sorted keys[from .. to - 1] are below {@code key}. */
    public static int below(IntArray keys, int from, int to, int key) {
        int lo = from;
        int hi = to;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (keys.get(mid) < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo - from;
    }

    /**
     * One pass of a stable merge sort of each image's points by cell: every {@code ways} sorted runs of
     * {@code run} points become one. A point finds its place by counting, with a binary search in each
     * other run, the points that go before it, so no two threads write the same element.
     */
    public static void merge(KernelContext kc, IntArray cells, IntArray order, IntArray cellsOut, IntArray orderOut, int points, int run, int ways, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            int p = idx % points;
            int image = idx - p;
            int mine = p / run;
            int first = mine - mine % ways;
            int key = cells.get(idx);
            int place = first * run + p - mine * run;
            for (int k = 0; k < ways; k++) {
                int r = first + k;
                int from = r * run;
                if ((r != mine) & (from < points)) {
                    int to = points - from < run ? points : from + run;
                    // equal cells keep their order: those of earlier runs go first
                    place += below(cells, image + from, image + to, r < mine ? key + 1 : key);
                }
            }
            cellsOut.set(image + place, key);
            orderOut.set(image + place, order.get(idx));
        }
    }

    /** starts[n, cell]: where the points of each cell begin in the sorted order; count = cells per image + 1. */
    public static void starts(KernelContext kc, IntArray cells, IntArray starts, int points, int count, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            int n = idx / count;
            starts.set(idx, below(cells, n * points, (n + 1) * points, idx - n * count));
        }
    }

    /**
     * dx[n, c, iy, ix] = sum over the points p that touch the pixel of dy[n, c, p] * weight(p, iy, ix):
     * those of its own cell (nearest), or of the four cells around it (bilinear).
     */
    public static void backwardInput(KernelContext kc, FloatArray gy, FloatArray grid, IntArray order, IntArray starts, FloatArray gx, int c, int h, int w, int points, int mode, int pad, int align, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            int ix = idx % w;
            int iy = (idx / w) % h;
            int plane = idx / (w * h);
            int n = plane / c;
            int before = mode == NEAREST ? 0 : 1;
            int table = n * ((h + 1) * (w + 1) + 1);
            float acc = 0.0f;
            for (int row = iy + 1 - before; row <= iy + 1; row++) {
                int cell = table + row * (w + 1) + ix + 1;
                int to = starts.get(cell + 1);
                for (int k = starts.get(cell - before); k < to; k++) {
                    int p = order.get(n * points + k);
                    int at = 2 * (n * points + p);
                    float wx = weight(source(grid.get(at), w, pad, align), ix, mode);
                    float wy = weight(source(grid.get(at + 1), h, pad, align), iy, mode);
                    acc += wx * wy * gy.get(plane * points + p);
                }
            }
            gx.set(idx, acc);
        }
    }

    /** dgrid[n, p, 0 or 1] (bilinear): the slope of the interpolation along x or y, summed over the channels. */
    public static void backwardGrid(KernelContext kc, FloatArray gy, FloatArray x, FloatArray grid, FloatArray gg, int c, int h, int w, int points, int pad, int align, int total) {
        int idx = kc.globalIdx;
        if (idx < total) {
            int axis = idx & 1;
            int p = (idx / 2) % points;
            int n = idx / (2 * points);
            int at = idx - axis;
            float gridX = grid.get(at);
            float gridY = grid.get(at + 1);
            float sx = source(gridX, w, pad, align);
            float sy = source(gridY, h, pad, align);
            float fx = TornadoMath.floor(sx);
            float fy = TornadoMath.floor(sy);
            int x0 = (int) fx;
            int y0 = (int) fy;
            float lx = sx - fx;
            float ly = sy - fy;
            float acc = 0.0f;
            for (int k = 0; k < c; k++) {
                int base = (n * c + k) * h * w;
                float v00 = pixel(x, base, y0, x0, h, w);
                float v01 = pixel(x, base, y0, x0 + 1, h, w);
                float v10 = pixel(x, base, y0 + 1, x0, h, w);
                float v11 = pixel(x, base, y0 + 1, x0 + 1, h, w);
                float d;
                if (axis == 0) {
                    d = (1.0f - ly) * (v01 - v00) + ly * (v11 - v10);
                } else {
                    d = (1.0f - lx) * (v10 - v00) + lx * (v11 - v01);
                }
                acc += d * gy.get((n * c + k) * points + p);
            }
            float k = axis == 0 ? slope(gridX, w, pad, align) : slope(gridY, h, pad, align);
            gg.set(idx, acc * k);
        }
    }
}
