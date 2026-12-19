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
 * FP16 GEMMs on TornadoVM's matrix fragments (the {@code KernelContext} fragment methods), which run
 * on the WMMA matrix cores of AMD RDNA3 and RDNA4 GPUs under HIP. A work-group of 8 fragment groups
 * (256 threads in groups of 32 lanes) computes a 128 x 128 tile of C: per 32-deep K step it stages
 * the 128 x 32 tiles of A and B in local memory, and each group computes a 64 x 32 block (4 x 2
 * accumulators of 16 x 16) from there, with FP32 accumulation.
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
                // neighbouring threads read neighbouring addresses: along K when K is contiguous, else along the rows
                if (sAk == 1) {
                    for (int e = lid; e < TILE * BK; e += threads) {
                        int r = e / BK;
                        int kk = e % BK;
                        ta[r * LD + kk] = A.get(aBase + (blockRow + r) * sAr + k0 + kk);
                    }
                } else {
                    for (int e = lid; e < TILE * BK; e += threads) {
                        int kk = e / TILE;
                        int r = e % TILE;
                        ta[r * LD + kk] = A.get(aBase + (blockRow + r) * sAr + (k0 + kk) * sAk);
                    }
                }
                if (sBk == 1) {
                    for (int e = lid; e < TILE * BK; e += threads) {
                        int r = e / BK;
                        int kk = e % BK;
                        tb[r * LD + kk] = B.get(bBase + (blockCol + r) * sBc + k0 + kk);
                    }
                } else {
                    for (int e = lid; e < TILE * BK; e += threads) {
                        int kk = e / TILE;
                        int r = e % TILE;
                        tb[r * LD + kk] = B.get(bBase + (blockCol + r) * sBc + (k0 + kk) * sBk);
                    }
                }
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
}
