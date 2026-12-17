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
 * Products of two FP16 operands, FP32 result, on whole 128 x 128 tiles: the shapes the matrix-core
 * kernels take (tensor cores on CUDA, WMMA fragments on HIP), for every transpose, with a split
 * along K and batched. The result equals the FP32 product of the same FP16 values.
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

    @Test
    void fp16TimesFp16() {
        int[][] shapes = { { 256, 384, 128 }, { 128, 256, 2048 } };
        for (int[] s : shapes) {
            int m = s[0], n = s[1], k = s[2];
            for (boolean ta : new boolean[] { false, true }) {
                for (boolean tb : new boolean[] { false, true }) {
                    Tensor a = Tensor.uniform(1, -1, 1, ta ? k : m, ta ? m : k).to(DType.F16);
                    Tensor b = Tensor.uniform(2, -1, 1, tb ? n : k, tb ? k : n).to(DType.F16);
                    float[] got = a.matmul(b, ta, tb).toFloatArray();
                    float[] want = a.to(DType.F32).matmul(b.to(DType.F32), ta, tb).toFloatArray();
                    close(want, got, m + "x" + n + "x" + k + " ta=" + ta + " tb=" + tb);
                }
            }
        }
    }

    @Test
    void batched() {
        int batch = 3, m = 128, n = 256, k = 64;
        Tensor a = Tensor.uniform(3, -1, 1, batch, m, k).to(DType.F16);
        Tensor b = Tensor.uniform(4, -1, 1, batch, k, n).to(DType.F16);
        float[] got = a.matmul(b).toFloatArray();
        float[] want = a.to(DType.F32).matmul(b.to(DType.F32)).toFloatArray();
        close(want, got, "batched " + batch + " x " + m + "x" + n + "x" + k);
    }
}
