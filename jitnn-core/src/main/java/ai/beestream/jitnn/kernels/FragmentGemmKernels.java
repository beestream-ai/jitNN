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
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.ShortArray;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentA;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentAcc;
import uk.ac.manchester.tornado.api.types.matrix.MatrixFragmentB;

/**
 * FP16 and BF16 GEMMs on TornadoVM's matrix fragments (the {@code KernelContext} fragment methods), which run
 * on the WMMA matrix cores of AMD RDNA3 and RDNA4 GPUs under HIP. A work-group of 8 fragment groups
 * (256 threads in groups of 32 lanes) computes a 128 x 128 tile of C: per 32-deep K step it stages
 * the 128 x 32 tiles of A and B in local memory, and each group computes a 64 x 32 block (4 x 2
 * accumulators of 16 x 16) from there, with FP32 accumulation.
 *
 * <p>The fragments multiply FP16 values. BF16 operands are staged as FP16 scaled by a power of two per
 * row of A and per column of B, chosen by {@link #exponentsBF16} so that the largest value of the row or
 * column lands at the top of FP16's range, and the results are scaled back in FP32. FP16 holds every
 * scaled value down to 2^-29 of that largest value exactly; what smaller values lose is below 2^-39 of it.
 */
public final class FragmentGemmKernels {

    /** Output tile edge. */
    public static final int TILE = 128;
    /** K step; K must be a multiple of it. */
    public static final int BK = 32;
    /** Fragment groups per work-group. */
    public static final int GROUPS = 8;
    private static final int T = 16;
    /** Local rows padded to 40 halves, off the bank stride. */
    private static final int LD = BK + 8;

    private FragmentGemmKernels() {
    }

    /**
     * This thread's part of a {@link #TILE} x {@link #BK} tile of an operand, from X into local memory: element
     * (r, k) is at {@code base + r * sr + k * sk}. Eight loads go out before the first value is stored, so that
     * they overlap; a group has 256 threads, each staging 16 values.
     */
    private static void stage(HalfFloatArray X, HalfFloat[] t, int lid, int threads, int base, int sr, int sk) {
        if (sk == 1) {
            // K is contiguous: neighbouring threads read along it
            int step = threads / BK;
            int kk = lid % BK;
            for (int r = lid / BK; r < TILE; r += 8 * step) {
                HalfFloat v0 = X.get(base + r * sr + kk);
                HalfFloat v1 = X.get(base + (r + step) * sr + kk);
                HalfFloat v2 = X.get(base + (r + 2 * step) * sr + kk);
                HalfFloat v3 = X.get(base + (r + 3 * step) * sr + kk);
                HalfFloat v4 = X.get(base + (r + 4 * step) * sr + kk);
                HalfFloat v5 = X.get(base + (r + 5 * step) * sr + kk);
                HalfFloat v6 = X.get(base + (r + 6 * step) * sr + kk);
                HalfFloat v7 = X.get(base + (r + 7 * step) * sr + kk);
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
            // else along the rows
            int step = threads / TILE;
            int r = lid % TILE;
            int at = base + r * sr;
            for (int kk = lid / TILE; kk < BK; kk += 8 * step) {
                HalfFloat v0 = X.get(at + kk * sk);
                HalfFloat v1 = X.get(at + (kk + step) * sk);
                HalfFloat v2 = X.get(at + (kk + 2 * step) * sk);
                HalfFloat v3 = X.get(at + (kk + 3 * step) * sk);
                HalfFloat v4 = X.get(at + (kk + 4 * step) * sk);
                HalfFloat v5 = X.get(at + (kk + 5 * step) * sk);
                HalfFloat v6 = X.get(at + (kk + 6 * step) * sk);
                HalfFloat v7 = X.get(at + (kk + 7 * step) * sk);
                t[r * LD + kk] = v0;
                t[r * LD + kk + step] = v1;
                t[r * LD + kk + 2 * step] = v2;
                t[r * LD + kk + 3 * step] = v3;
                t[r * LD + kk + 4 * step] = v4;
                t[r * LD + kk + 5 * step] = v5;
                t[r * LD + kk + 6 * step] = v6;
                t[r * LD + kk + 7 * step] = v7;
            }
        }
    }

    /**
     * C = op(A) op(B) on strided FP16 operands, so any transpose works: element (r, k) of A is at
     * {@code r * sAr + k * sAk} and element (c, k) of B at {@code c * sBc + k * sBk}. Work-group z =
     * groupIdz reads A from {@code z * zA}, B from {@code z * zB} and writes rows {@code z * M ..} of C:
     * a batch of products, or the slices of a split along K (K is then the slice depth). Whole tiles
     * only: M and N multiples of 128, K of 32. Grid: (M/128) x (N/128) x z groups of
     * {@code 8 * fragmentGroupSize} threads.
     */
    public static void gemmStrided(
            KernelContext ctx,
            HalfFloatArray A,
            HalfFloatArray B,
            FloatArray C,
            int M,
            int N,
            int K,
            int sAr,
            int sAk,
            int sBc,
            int sBk,
            int zA,
            int zB) {
        HalfFloat[] ta = ctx.allocateHalfFloatLocalArray(TILE * LD);
        HalfFloat[] tb = ctx.allocateHalfFloatLocalArray(TILE * LD);
        int blockRow = TILE * ctx.groupIdx;
        int blockCol = TILE * ctx.groupIdy;
        int z = ctx.groupIdz;
        if (blockRow < M && blockCol < N) {
            int aBase = z * zA;
            int bBase = z * zB;
            int g = ctx.fragmentGroupId();
            int gr = (g / 4) * 64;
            int gc = (g % 4) * 32;
            int lid = ctx.localIdx;
            int threads = ctx.localGroupSizeX;
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            for (int k0 = 0; k0 < K; k0 += BK) {
                stage(A, ta, lid, threads, aBase + blockRow * sAr + k0 * sAk, sAr, sAk);
                stage(B, tb, lid, threads, bBase + blockCol * sBc + k0 * sBk, sBc, sBk);
                ctx.localBarrier();
                for (int kk = 0; kk < BK; kk += T) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(ta, gr, kk, LD);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(ta, gr + T, kk, LD);
                    MatrixFragmentA a2 = ctx.fragmentLoadA(ta, gr + 2 * T, kk, LD);
                    MatrixFragmentA a3 = ctx.fragmentLoadA(ta, gr + 3 * T, kk, LD);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(tb, gc, kk, LD);
                    MatrixFragmentB b1 = ctx.fragmentLoadBKMajor(tb, gc + T, kk, LD);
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
            int r0 = z * M + blockRow + gr;
            int col = blockCol + gc;
            ctx.fragmentStore(c00, C, r0, col, N);
            ctx.fragmentStore(c01, C, r0, col + T, N);
            ctx.fragmentStore(c10, C, r0 + T, col, N);
            ctx.fragmentStore(c11, C, r0 + T, col + T, N);
            ctx.fragmentStore(c20, C, r0 + 2 * T, col, N);
            ctx.fragmentStore(c21, C, r0 + 2 * T, col + T, N);
            ctx.fragmentStore(c30, C, r0 + 3 * T, col, N);
            ctx.fragmentStore(c31, C, r0 + 3 * T, col + T, N);
        }
    }

    /**
     * Smallest exponent {@link #exponentsBF16} reports: below it the scale 2^(142 - exponent) would leave
     * FP32's range, and FP16 holds every normal value of such a row exactly at this scale already.
     */
    private static final int LEAST_EXPONENT = 16;
    /** Threads per row in {@link #exponentsBF16}. */
    public static final int EXPONENT_THREADS = 64;
    /** Rows per work-group in {@link #exponentsColumnsBF16}. */
    public static final int COLUMN_ROWS = 8;
    /** Threads per work-group in {@link #exponentsColumnsBF16}. */
    public static final int COLUMN_THREADS = 256;

    /** 2^p, for p in -126 .. 127. */
    private static float powerOfTwo(int p) {
        return Float.intBitsToFloat((p + 127) << 23);
    }

    /** The accumulator with the scales of its rows and columns undone, in two steps since their product can leave FP32's range. */
    private static MatrixFragmentAcc unscale(KernelContext ctx, MatrixFragmentAcc acc, int[] tops, int row, int col) {
        MatrixFragmentAcc c = acc;
        for (int e = 0; e < ctx.fragmentElements(); e++) {
            int p = tops[row + ctx.fragmentRowOf(e)] + tops[TILE + col + ctx.fragmentColOf(e)] - 284;
            int half = p >> 1;
            c = ctx.fragmentSet(c, e, ctx.fragmentGet(c, e) * powerOfTwo(half) * powerOfTwo(p - half));
        }
        return c;
    }

    /**
     * The largest exponent field of each row of a BF16 operand, at least 16 and infinities and NaNs aside:
     * element (r, k) of matrix z is at {@code z * zX + r * sr + k * sk}, and its row's exponent goes to
     * {@code z * zE + offset + r}. For rows stored contiguously. Grid: rows x matrices groups of
     * {@link #EXPONENT_THREADS}.
     */
    public static void exponentsBF16(KernelContext ctx, ShortArray X, IntArray exponents, int rows, int K, int sr, int sk, int zX, int zE, int offset) {
        int[] tops = ctx.allocateIntLocalArray(EXPONENT_THREADS);
        int r = ctx.groupIdx;
        int z = ctx.groupIdy;
        int l = ctx.localIdx;
        if (r < rows) {
            int base = z * zX + r * sr;
            int top = LEAST_EXPONENT;
            for (int k = l; k < K; k += EXPONENT_THREADS) {
                int e = (X.get(base + k * sk) >> 7) & 0xFF;
                top = e > top && e < 0xFF ? e : top;
            }
            tops[l] = top;
            ctx.localBarrier();
            if (l == 0) {
                int max = LEAST_EXPONENT;
                for (int i = 0; i < EXPONENT_THREADS; i++) {
                    max = tops[i] > max ? tops[i] : max;
                }
                exponents.set(z * zE + offset + r, max);
            }
        }
    }

    /**
     * {@link #exponentsBF16} for a K-major operand: a group scans {@link #COLUMN_ROWS} neighbouring rows, which
     * are contiguous there. Grid: ceil(rows / COLUMN_ROWS) x matrices groups of {@link #COLUMN_THREADS}.
     */
    public static void exponentsColumnsBF16(KernelContext ctx, ShortArray X, IntArray exponents, int rows, int K, int sr, int sk, int zX, int zE, int offset) {
        int[] tops = ctx.allocateIntLocalArray(COLUMN_THREADS);
        int z = ctx.groupIdy;
        int l = ctx.localIdx;
        int r = ctx.groupIdx * COLUMN_ROWS + l % COLUMN_ROWS;
        int top = LEAST_EXPONENT;
        if (r < rows) {
            int base = z * zX + r * sr;
            for (int k = l / COLUMN_ROWS; k < K; k += COLUMN_THREADS / COLUMN_ROWS) {
                int e = (X.get(base + k * sk) >> 7) & 0xFF;
                top = e > top && e < 0xFF ? e : top;
            }
        }
        tops[l] = top;
        ctx.localBarrier();
        if (l < COLUMN_ROWS && r < rows) {
            int max = LEAST_EXPONENT;
            for (int i = l; i < COLUMN_THREADS; i += COLUMN_ROWS) {
                max = tops[i] > max ? tops[i] : max;
            }
            exponents.set(z * zE + offset + r, max);
        }
    }

    /**
     * {@link #stage} for a BF16 operand (raw bits), row r scaled by {@code scales[first + r]}.
     */
    private static void stageBF16(ShortArray X, HalfFloat[] t, float[] scales, int first, int lid, int threads, int base, int sr, int sk) {
        if (sk == 1) {
            // K is contiguous: neighbouring threads read along it
            int step = threads / BK;
            int kk = lid % BK;
            for (int r = lid / BK; r < TILE; r += 8 * step) {
                short v0 = X.get(base + r * sr + kk);
                short v1 = X.get(base + (r + step) * sr + kk);
                short v2 = X.get(base + (r + 2 * step) * sr + kk);
                short v3 = X.get(base + (r + 3 * step) * sr + kk);
                short v4 = X.get(base + (r + 4 * step) * sr + kk);
                short v5 = X.get(base + (r + 5 * step) * sr + kk);
                short v6 = X.get(base + (r + 6 * step) * sr + kk);
                short v7 = X.get(base + (r + 7 * step) * sr + kk);
                t[r * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v0) * scales[first + r]);
                t[(r + step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v1) * scales[first + r + step]);
                t[(r + 2 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v2) * scales[first + r + 2 * step]);
                t[(r + 3 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v3) * scales[first + r + 3 * step]);
                t[(r + 4 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v4) * scales[first + r + 4 * step]);
                t[(r + 5 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v5) * scales[first + r + 5 * step]);
                t[(r + 6 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v6) * scales[first + r + 6 * step]);
                t[(r + 7 * step) * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v7) * scales[first + r + 7 * step]);
            }
        } else {
            // else along the rows
            int step = threads / TILE;
            int r = lid % TILE;
            int at = base + r * sr;
            for (int kk = lid / TILE; kk < BK; kk += 8 * step) {
                short v0 = X.get(at + kk * sk);
                short v1 = X.get(at + (kk + step) * sk);
                short v2 = X.get(at + (kk + 2 * step) * sk);
                short v3 = X.get(at + (kk + 3 * step) * sk);
                short v4 = X.get(at + (kk + 4 * step) * sk);
                short v5 = X.get(at + (kk + 5 * step) * sk);
                short v6 = X.get(at + (kk + 6 * step) * sk);
                short v7 = X.get(at + (kk + 7 * step) * sk);
                t[r * LD + kk] = new HalfFloat(LowPrecision.fromBF16(v0) * scales[first + r]);
                t[r * LD + kk + step] = new HalfFloat(LowPrecision.fromBF16(v1) * scales[first + r]);
                t[r * LD + kk + 2 * step] = new HalfFloat(LowPrecision.fromBF16(v2) * scales[first + r]);
                t[r * LD + kk + 3 * step] = new HalfFloat(LowPrecision.fromBF16(v3) * scales[first + r]);
                t[r * LD + kk + 4 * step] = new HalfFloat(LowPrecision.fromBF16(v4) * scales[first + r]);
                t[r * LD + kk + 5 * step] = new HalfFloat(LowPrecision.fromBF16(v5) * scales[first + r]);
                t[r * LD + kk + 6 * step] = new HalfFloat(LowPrecision.fromBF16(v6) * scales[first + r]);
                t[r * LD + kk + 7 * step] = new HalfFloat(LowPrecision.fromBF16(v7) * scales[first + r]);
            }
        }
    }

    /**
     * {@link #gemmStrided} on BF16 operands (raw bits). {@code exponents} holds, from {@code z * zE}, those
     * of the M rows of A and then of the N columns of B ({@link #exponentsBF16}); zE is 0 for the slices of
     * a split along K, which share them.
     */
    public static void gemmStridedBF16(
            KernelContext ctx,
            ShortArray A,
            ShortArray B,
            IntArray exponents,
            FloatArray C,
            int M,
            int N,
            int K,
            int sAr,
            int sAk,
            int sBc,
            int sBk,
            int zA,
            int zB,
            int zE) {
        HalfFloat[] ta = ctx.allocateHalfFloatLocalArray(TILE * LD);
        HalfFloat[] tb = ctx.allocateHalfFloatLocalArray(TILE * LD);
        int[] tops = ctx.allocateIntLocalArray(2 * TILE);
        float[] scales = ctx.allocateFloatLocalArray(2 * TILE);
        int blockRow = TILE * ctx.groupIdx;
        int blockCol = TILE * ctx.groupIdy;
        int z = ctx.groupIdz;
        if (blockRow < M && blockCol < N) {
            int aBase = z * zA;
            int bBase = z * zB;
            int eA = z * zE + blockRow;
            int eB = z * zE + M + blockCol;
            int g = ctx.fragmentGroupId();
            int gr = (g / 4) * 64;
            int gc = (g % 4) * 32;
            int lid = ctx.localIdx;
            int threads = ctx.localGroupSizeX;
            for (int e = lid; e < TILE; e += threads) {
                int topA = exponents.get(eA + e);
                int topB = exponents.get(eB + e);
                tops[e] = topA;
                tops[TILE + e] = topB;
                scales[e] = powerOfTwo(142 - topA);
                scales[TILE + e] = powerOfTwo(142 - topB);
            }
            ctx.localBarrier();
            MatrixFragmentAcc c00 = ctx.fragmentZero();
            MatrixFragmentAcc c01 = ctx.fragmentZero();
            MatrixFragmentAcc c10 = ctx.fragmentZero();
            MatrixFragmentAcc c11 = ctx.fragmentZero();
            MatrixFragmentAcc c20 = ctx.fragmentZero();
            MatrixFragmentAcc c21 = ctx.fragmentZero();
            MatrixFragmentAcc c30 = ctx.fragmentZero();
            MatrixFragmentAcc c31 = ctx.fragmentZero();
            for (int k0 = 0; k0 < K; k0 += BK) {
                stageBF16(A, ta, scales, 0, lid, threads, aBase + blockRow * sAr + k0 * sAk, sAr, sAk);
                stageBF16(B, tb, scales, TILE, lid, threads, bBase + blockCol * sBc + k0 * sBk, sBc, sBk);
                ctx.localBarrier();
                for (int kk = 0; kk < BK; kk += T) {
                    MatrixFragmentA a0 = ctx.fragmentLoadA(ta, gr, kk, LD);
                    MatrixFragmentA a1 = ctx.fragmentLoadA(ta, gr + T, kk, LD);
                    MatrixFragmentA a2 = ctx.fragmentLoadA(ta, gr + 2 * T, kk, LD);
                    MatrixFragmentA a3 = ctx.fragmentLoadA(ta, gr + 3 * T, kk, LD);
                    MatrixFragmentB b0 = ctx.fragmentLoadBKMajor(tb, gc, kk, LD);
                    MatrixFragmentB b1 = ctx.fragmentLoadBKMajor(tb, gc + T, kk, LD);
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
            int r0 = z * M + blockRow + gr;
            int col = blockCol + gc;
            ctx.fragmentStore(unscale(ctx, c00, tops, gr, gc), C, r0, col, N);
            ctx.fragmentStore(unscale(ctx, c01, tops, gr, gc + T), C, r0, col + T, N);
            ctx.fragmentStore(unscale(ctx, c10, tops, gr + T, gc), C, r0 + T, col, N);
            ctx.fragmentStore(unscale(ctx, c11, tops, gr + T, gc + T), C, r0 + T, col + T, N);
            ctx.fragmentStore(unscale(ctx, c20, tops, gr + 2 * T, gc), C, r0 + 2 * T, col, N);
            ctx.fragmentStore(unscale(ctx, c21, tops, gr + 2 * T, gc + T), C, r0 + 2 * T, col + T, N);
            ctx.fragmentStore(unscale(ctx, c30, tops, gr + 3 * T, gc), C, r0 + 3 * T, col, N);
            ctx.fragmentStore(unscale(ctx, c31, tops, gr + 3 * T, gc + T), C, r0 + 3 * T, col + T, N);
        }
    }
}
