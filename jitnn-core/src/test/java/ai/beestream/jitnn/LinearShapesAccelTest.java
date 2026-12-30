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

/** Linear layers with a bias, over output shapes that take each of the GEMM kernels. */
class LinearShapesAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void linearMatchesTheDefinition() {
        int[][] shapes = { { 1, 384, 384 }, { 16, 384, 384 }, { 16, 384, 1536 }, { 512, 16, 384 }, { 128, 384, 384 }, { 100, 130, 70 }, { 512, 384, 384 }, { 1024, 384, 384 }, { 24, 4096, 128 } };
        for (int[] s : shapes) {
            int m = s[0], n = s[1], k = s[2];
            Tensor x = Tensor.uniform(1, -1, 1, m, k);
            Tensor w = Tensor.uniform(2, -1, 1, n, k);
            Tensor b = Tensor.uniform(3, -1, 1, n);
            float[] xf = x.toFloatArray(), wf = w.toFloatArray(), bf = b.toFloatArray();
            float[] got = F.linear(x, w, b).toFloatArray();
            assertEquals(m * n, got.length);
            double err = 0;
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double want = bf[j];
                    for (int q = 0; q < k; q++) {
                        want += (double) xf[i * k + q] * wf[j * k + q];
                    }
                    err = Math.max(err, Math.abs(want - got[i * n + j]));
                }
            }
            assertTrue(err <= 1e-5 * k, m + "x" + n + "x" + k + ": max error " + err);
        }
    }
}
