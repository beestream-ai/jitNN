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
package ai.beestream.jitnn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/**
 * Products of two FP16 or two BF16 operands, FP32 result, on whole 128 x 128 tiles: the shapes the
 * matrix-core kernels take (tensor cores on CUDA, WMMA on HIP), for every transpose, with a split
 * along K and batched. The result equals the FP32 product of the same half-precision values.
 */
class HalfMatMulAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    private static void close(float[] want, float[] got, String what) {
        assertEquals(want.length, got.length);
        double err = 0;
        double scale = 0;
        for (int i = 0; i < want.length; i++) {
            err = Math.max(err, Math.abs(want[i] - got[i]));
            scale = Math.max(scale, Math.abs(want[i]));
        }
        assertTrue(err <= 1e-4 * scale, what + ": max error " + err + " of " + scale);
    }

    private static void products(DType half) {
        int[][] shapes = { { 256, 384, 128 }, { 128, 256, 2048 }, { 256, 128, 48 } };
        for (int[] s : shapes) {
            int m = s[0], n = s[1], k = s[2];
            for (boolean ta : new boolean[] { false, true }) {
                for (boolean tb : new boolean[] { false, true }) {
                    Tensor a = Tensor.uniform(1, -1, 1, ta ? k : m, ta ? m : k).to(half);
                    Tensor b = Tensor.uniform(2, -1, 1, tb ? n : k, tb ? k : n).to(half);
                    float[] got = a.matmul(b, ta, tb).toFloatArray();
                    float[] want = a.to(DType.F32).matmul(b.to(DType.F32), ta, tb).toFloatArray();
                    close(want, got, half + " " + m + "x" + n + "x" + k + " ta=" + ta + " tb=" + tb);
                }
            }
        }
    }

    private static void batches(DType half) {
        int batch = 3, m = 128, n = 256, k = 64;
        Tensor a = Tensor.uniform(3, -1, 1, batch, m, k).to(half);
        Tensor b = Tensor.uniform(4, -1, 1, batch, k, n).to(half);
        float[] got = a.matmul(b).toFloatArray();
        float[] want = a.to(DType.F32).matmul(b.to(DType.F32)).toFloatArray();
        close(want, got, half + " batched " + batch + " x " + m + "x" + n + "x" + k);
    }

    @Test
    void fp16TimesFp16() {
        products(DType.F16);
    }

    @Test
    void bf16TimesBf16() {
        products(DType.BF16);
    }

    /** Values far outside the range of FP16, which BF16 holds. */
    @Test
    void bf16KeepsItsRange() {
        int m = 128, n = 128, k = 64;
        Tensor a = Tensor.uniform(5, -1e10f, 1e10f, m, k).to(DType.BF16);
        Tensor b = Tensor.uniform(6, -1e-10f, 1e-10f, k, n).to(DType.BF16);
        float[] got = a.matmul(b).toFloatArray();
        float[] want = a.to(DType.F32).matmul(b.to(DType.F32)).toFloatArray();
        close(want, got, "BF16 range");
    }

    /** Rows and columns of very different magnitudes: each result is as precise as its own row and column. */
    @Test
    void bf16ScalesEachRow() {
        int m = 128, n = 128, k = 64;
        float[] a = new float[m * k];
        float[] b = new float[k * n];
        java.util.Random r = new java.util.Random(7);
        for (int i = 0; i < a.length; i++) {
            a[i] = (r.nextFloat() - 0.5f) * (float) Math.pow(10, (i / k) % 61 - 30);
        }
        for (int i = 0; i < b.length; i++) {
            b[i] = (r.nextFloat() - 0.5f) * (float) Math.pow(10, (i % n) % 13 - 6);
        }
        Tensor ta = Tensor.of(a, m, k).to(DType.BF16);
        Tensor tb = Tensor.of(b, k, n).to(DType.BF16);
        float[] ra = ta.to(DType.F32).toFloatArray();
        float[] rb = tb.to(DType.F32).toFloatArray();
        float[] got = ta.matmul(tb).toFloatArray();
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double want = 0;
                double size = 0;
                for (int l = 0; l < k; l++) {
                    double v = (double) ra[i * k + l] * rb[l * n + j];
                    want += v;
                    size += Math.abs(v);
                }
                assertTrue(Math.abs(got[i * n + j] - want) <= 1e-5 * size, "[" + i + ", " + j + "]: " + got[i * n + j] + " for " + want);
            }
        }
    }

    /** Infinities and NaNs reach the rows they are in, and only those: loss scaling relies on it. */
    @Test
    void bf16KeepsInfinitiesAndNaNs() {
        int m = 128, n = 128, k = 32;
        float[] a = new float[m * k];
        float[] b = new float[k * n];
        java.util.Arrays.fill(a, 1f);
        java.util.Arrays.fill(b, 1f);
        a[3 * k + 5] = Float.POSITIVE_INFINITY;
        a[7 * k + 1] = Float.NaN;
        float[] got = Tensor.of(a, m, k).to(DType.BF16).matmul(Tensor.of(b, k, n).to(DType.BF16)).toFloatArray();
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float want = i == 3 ? Float.POSITIVE_INFINITY : (i == 7 ? Float.NaN : k);
                assertEquals(want, got[i * n + j], "[" + i + ", " + j + "]");
            }
        }
    }

    @Test
    void batched() {
        batches(DType.F16);
    }

    @Test
    void batchedBf16() {
        batches(DType.BF16);
    }
}
