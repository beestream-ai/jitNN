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
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;

/**
 * FP16 forward convolution on TornadoVM's matrix fragments, which run on the WMMA matrix cores of AMD
 * RDNA3 and RDNA4 GPUs under HIP: an implicit GEMM of the filters [cout, K] by the input windows
 * [positions, K], K = (kh, kw, ci), staged in local memory 32 deep at a time, with FP32 accumulation.
 */
public final class FragmentConvKernels {

    /** K step. */
    public static final int BK = 32;
    /** Fragment groups per work-group, each computing 64 channels x 32 positions. */
    public static final int GROUPS = 8;
    /** Channels of a fragment group. */
    public static final int GROUP_ROWS = 64;
    private static final int GROUP_COLS = 32;
    private static final int T = 16;
    /** Local rows padded to 40 halves, off the bank stride. */
    private static final int LD = BK + 8;
    /** Most staged rows: 64 channels and 256 positions. */
    private static final int MAX_ROWS = 320;
    private static final int MAX_COLS = 256;
    /** Outside the input on either axis, for any tap. */
    private static final int OUTSIDE = -(1 << 24);

    private FragmentConvKernels() {
    }

    /**
     * out [n, cout, oh, ow] = conv(x [n, cin, h, wd], w [cout, cin, ks, ks]) for one group, windows reading
     * zeros outside the input. A work-group computes {@code 64 * rowGroups} channels by
     * {@code 256 / rowGroups} of the {@code n * oh * ow} positions, rowGroups being 1 or 2; tiles may be
     * partly empty. With one slice, bias (epilogue bit 0) and ReLU (bit 1) are applied and out written; with
     * more, slice z = groupIdz covers a multiple of 32 of K, as deep as an even split needs, and
     * writes its sums to {@code part}, for {@link #sumSlices}. Grid: channel tiles x position tiles x
     * slices groups of 256 threads.
     */
    public static void conv2d(
            KernelContext ctx,
            HalfFloatArray x,
            HalfFloatArray w,
            HalfFloatArray out,
            FloatArray part,
            FloatArray bias,
            int n,
            int cin,
            int h,
            int wd,
            int cout,
            int oh,
            int ow,
            int ks,
            int stride,
            int pad,
            int dil,
            int rowGroups,
            int slices,
            int epilogue) {
        HalfFloat[] t = ctx.allocateHalfFloatLocalArray(MAX_ROWS * LD);
        // each position of the tile's offset in its output channel, -1 past the last
        int[] position = ctx.allocateIntLocalArray(MAX_COLS);
        int plane = oh * ow;
        int positions = n * plane;
        int rows = GROUP_ROWS * rowGroups;
        int cols = MAX_COLS / rowGroups;
        int row0 = rows * ctx.groupIdx;
        int col0 = cols * ctx.groupIdy;
        int z = ctx.groupIdz;
        if (row0 < cout && col0 < positions && z < slices) {
            int taps = ks * ks;
            int K = cin * taps;
            int depth = ((K + slices - 1) / slices + BK - 1) / BK * BK;
            int g = ctx.fragmentGroupId();
            int across = GROUPS / rowGroups;
            int gr = (g / across) * GROUP_ROWS;
            int gc = (g % across) * GROUP_COLS;
            int lid = ctx.localIdx;
            int threads = ctx.localGroupSizeX;
            // the position this thread stages, always the same: its window's corner in the input
            int c = lid % cols;
            int p = col0 + c;
            int i = p / plane;
            int q = p - i * plane;
            int y = q / ow;
            int top = p < positions ? y * stride - pad : OUTSIDE;
            int left = (q - y * ow) * stride - pad;
            int corner = (i * cin * h + top) * wd + left;
            if (lid < cols) {
                position[c] = p < positions ? i * cout * plane + q : -1;
            }
            // and the filter
            int f = lid % rows;
            int filter = Math.min(row0 + f, cout - 1) * K;
            ctx.localBarrier();
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            int kEnd = (z + 1) * depth < K ? (z + 1) * depth : K;
            for (int k0 = z * depth; k0 < kEnd; k0 += BK) {
                if (cin % BK == 0) {
                    // One tap for the whole step. Eight loads go out before the first value is stored, so that
                    // they overlap; rows and positions past the end read other values, which are not written out.
                    int tap = k0 / cin;
                    int ci = k0 - tap * cin;
                    if (taps == 1) {
                        // 1x1 filters are contiguous along K: neighbouring threads read neighbouring values
                        int kk = lid % BK;
                        int step = threads / BK;
                        for (int r = lid / BK; r < rows; r += 8 * step) {
                            HalfFloat v0 = w.get(Math.min(row0 + r, cout - 1) * K + k0 + kk);
                            HalfFloat v1 = w.get(Math.min(row0 + r + step, cout - 1) * K + k0 + kk);
                            HalfFloat v2 = w.get(Math.min(row0 + r + 2 * step, cout - 1) * K + k0 + kk);
                            HalfFloat v3 = w.get(Math.min(row0 + r + 3 * step, cout - 1) * K + k0 + kk);
                            HalfFloat v4 = w.get(Math.min(row0 + r + 4 * step, cout - 1) * K + k0 + kk);
                            HalfFloat v5 = w.get(Math.min(row0 + r + 5 * step, cout - 1) * K + k0 + kk);
                            HalfFloat v6 = w.get(Math.min(row0 + r + 6 * step, cout - 1) * K + k0 + kk);
                            HalfFloat v7 = w.get(Math.min(row0 + r + 7 * step, cout - 1) * K + k0 + kk);
                            t[r * LD + kk] = v0;
                            t[(r + step) * LD + kk] = v1;
                            t[(r + 2 * step) * LD + kk] = v2;
                            t[(r + 3 * step) * LD + kk] = v3;
                            t[(r + 4 * step) * LD + kk] = v4;
                            t[(r + 5 * step) * LD + kk] = v5;
                            t[(r + 6 * step) * LD + kk] = v6;
                            t[(r + 7 * step) * LD + kk] = v7;
                        }
                    } else {
                        int step = threads / rows;
                        int at = filter + ci * taps + tap;
                        for (int kk = lid / rows; kk < BK; kk += 8 * step) {
                            HalfFloat v0 = w.get(at + kk * taps);
                            HalfFloat v1 = w.get(at + (kk + step) * taps);
                            HalfFloat v2 = w.get(at + (kk + 2 * step) * taps);
                            HalfFloat v3 = w.get(at + (kk + 3 * step) * taps);
                            HalfFloat v4 = w.get(at + (kk + 4 * step) * taps);
                            HalfFloat v5 = w.get(at + (kk + 5 * step) * taps);
                            HalfFloat v6 = w.get(at + (kk + 6 * step) * taps);
                            HalfFloat v7 = w.get(at + (kk + 7 * step) * taps);
                            t[f * LD + kk] = v0;
                            t[f * LD + kk + step] = v1;
                            t[f * LD + kk + 2 * step] = v2;
                            t[f * LD + kk + 3 * step] = v3;
                            t[f * LD + kk + 4 * step] = v4;
                            t[f * LD + kk + 5 * step] = v5;
                            t[f * LD + kk + 6 * step] = v6;
                            t[f * LD + kk + 7 * step] = v7;
                        }
                    }
                    int dy = tap / ks * dil;
                    int dx = tap % ks * dil;
                    int channel = h * wd;
                    int at = corner + ci * channel + dy * wd + dx;
                    int step = threads / cols;
                    if (top + dy >= 0 && top + dy < h && left + dx >= 0 && left + dx < wd) {
                        for (int kk = lid / cols; kk < BK; kk += 8 * step) {
                            HalfFloat v0 = x.get(at + kk * channel);
                            HalfFloat v1 = x.get(at + (kk + step) * channel);
                            HalfFloat v2 = x.get(at + (kk + 2 * step) * channel);
                            HalfFloat v3 = x.get(at + (kk + 3 * step) * channel);
                            HalfFloat v4 = x.get(at + (kk + 4 * step) * channel);
                            HalfFloat v5 = x.get(at + (kk + 5 * step) * channel);
                            HalfFloat v6 = x.get(at + (kk + 6 * step) * channel);
                            HalfFloat v7 = x.get(at + (kk + 7 * step) * channel);
                            t[(rows + c) * LD + kk] = v0;
                            t[(rows + c) * LD + kk + step] = v1;
                            t[(rows + c) * LD + kk + 2 * step] = v2;
                            t[(rows + c) * LD + kk + 3 * step] = v3;
                            t[(rows + c) * LD + kk + 4 * step] = v4;
                            t[(rows + c) * LD + kk + 5 * step] = v5;
                            t[(rows + c) * LD + kk + 6 * step] = v6;
                            t[(rows + c) * LD + kk + 7 * step] = v7;
                        }
                    } else {
                        for (int kk = lid / cols; kk < BK; kk += step) {
                            t[(rows + c) * LD + kk] = new HalfFloat(0.0f);
                        }
                    }
                } else {
                    for (int kk = lid / rows; kk < BK; kk += threads / rows) {
                        int k = k0 + kk;
                        HalfFloat v = new HalfFloat(0.0f);
                        if (row0 + f < cout && k < K) {
                            int tap = k / cin;
                            v = w.get(filter + (k - tap * cin) * taps + tap);
                        }
                        t[f * LD + kk] = v;
                    }
                    for (int kk = lid / cols; kk < BK; kk += threads / cols) {
                        int k = k0 + kk;
                        int tap = k / cin;
                        int dy = tap / ks * dil;
                        int dx = tap % ks * dil;
                        HalfFloat v = new HalfFloat(0.0f);
                        if (k < K && top + dy >= 0 && top + dy < h && left + dx >= 0 && left + dx < wd) {
                            v = x.get(corner + ((k - tap * cin) * h + dy) * wd + dx);
                        }
                        t[(rows + c) * LD + kk] = v;
                    }
                }
                ctx.localBarrier();
                for (int kk = 0; kk < BK; kk += T) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(t, gr, kk, LD);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(t, gr + T, kk, LD);
                    MatrixFragmentA a2 = ctx.fragmentLoadA(t, gr + 2 * T, kk, LD);
                    MatrixFragmentA a3 = ctx.fragmentLoadA(t, gr + 3 * T, kk, LD);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(t, rows + gc, kk, LD);
                    MatrixFragmentB b1 = ctx.fragmentLoadBKMajor(t, rows + gc + T, kk, LD);
                    c00 = ctx.fragmentMultiplyAccumulate(a0, b0, c00);
                    c01 = ctx.fragmentMultiplyAccumulate(a0, b1, c01);
                    c10 = ctx.fragmentMultiplyAccumulate(a1, b0, c10);
                    c11 = ctx.fragmentMultiplyAccumulate(a1, b1, c11);
                    c20 = ctx.fragmentMultiplyAccumulate(a2, b0, c20);
                    c21 = ctx.fragmentMultiplyAccumulate(a2, b1, c21);
                    c30 = ctx.fragmentMultiplyAccumulate(a3, b0, c30);
                    c31 = ctx.fragmentMultiplyAccumulate(a3, b1, c31);
                }
                ctx.localBarrier();
            }
            int partBase = z * positions * cout;
            store(ctx, c00, out, part, bias, position, row0 + gr, gc, cout, plane, partBase, slices, epilogue);
            store(ctx, c01, out, part, bias, position, row0 + gr, gc + T, cout, plane, partBase, slices, epilogue);
            store(ctx, c10, out, part, bias, position, row0 + gr + T, gc, cout, plane, partBase, slices, epilogue);
            store(ctx, c11, out, part, bias, position, row0 + gr + T, gc + T, cout, plane, partBase, slices, epilogue);
            store(ctx, c20, out, part, bias, position, row0 + gr + 2 * T, gc, cout, plane, partBase, slices, epilogue);
            store(ctx, c21, out, part, bias, position, row0 + gr + 2 * T, gc + T, cout, plane, partBase, slices, epilogue);
            store(ctx, c30, out, part, bias, position, row0 + gr + 3 * T, gc, cout, plane, partBase, slices, epilogue);
            store(ctx, c31, out, part, bias, position, row0 + gr + 3 * T, gc + T, cout, plane, partBase, slices, epilogue);
        }
    }

    /** Writes the accumulator at channel {@code row} and tile position {@code col}, elements past the output aside. */
    private static void store(KernelContext ctx, MatrixFragmentAcc acc, HalfFloatArray out, FloatArray part, FloatArray bias, int[] position, int row, int col, int cout, int plane,
            int partBase, int slices, int epilogue) {
        for (int e = 0; e < ctx.fragmentElements(); e++) {
            int co = row + ctx.fragmentRowOf(e);
            int p = position[col + ctx.fragmentColOf(e)];
            if (co < cout && p >= 0) {
                float v = ctx.fragmentGet(acc, e);
                int at = p + co * plane;
                if (slices > 1) {
                    part.set(partBase + at, v);
                } else {
                    if ((epilogue & 1) != 0) {
                        v = v + bias.get(co);
                    }
                    if ((epilogue & 2) != 0) {
                        v = v > 0.0f ? v : 0.0f;
                    }
                    out.set(at, new HalfFloat(v));
                }
            }
        }
    }

    /**
     * Sums the partial outputs of {@link #conv2d} in slice order, applies the epilogue and rounds to FP16.
     * {@code total} = n * cout * plane, {@code plane} = oh * ow. Grid: total threads, rounded up.
     */
    public static void sumSlices(KernelContext ctx, FloatArray part, HalfFloatArray out, FloatArray bias, int slices, int total, int cout, int plane, int epilogue) {
        int i = ctx.globalIdx;
        if (i < total) {
            float v = 0.0f;
            for (int z = 0; z < slices; z++) {
                v += part.get(z * total + i);
            }
            if ((epilogue & 1) != 0) {
                v = v + bias.get((i / plane) % cout);
            }
            if ((epilogue & 2) != 0) {
                v = v > 0.0f ? v : 0.0f;
            }
            out.set(i, new HalfFloat(v));
        }
    }
}
