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
package ai.beestream.jitnn.engine;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/**
 * Convolution bias/ReLU epilogue fusion and uneven SAME padding (ops.Fusion, F.conv, F.pool) on the
 * cpu backend (which records and rewrites traces as the device does): the nodes left and their values against the unfused reference.
 */
class ConvEpilogueFusionTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void rewritesAndValuesOnTheCpuBackend() {
        ConvEpilogueCases.check(Backend.CPU);
    }

    @Test
    void unevenConvolutionsRunOnTheCpuKernels() {
        // {batch, cin, h, w, cout, k, stride, before, after, groups}
        for (int[] c : new int[][] { { 1, 3, 12, 12, 8, 7, 2, 2, 3, 1 }, { 2, 4, 10, 8, 6, 3, 2, 0, 1, 1 }, { 3, 4, 9, 9, 8, 2, 1, 0, 1, 2 }, { 2, 3, 8, 8, 5, 1, 1, 0, 1, 1 } }) {
            java.util.Random r = new java.util.Random(3);
            float[] x = new float[c[0] * c[1] * c[2] * c[3]];
            float[] w = new float[c[4] * (c[1] / c[9]) * c[5] * c[5]];
            float[] b = new float[c[4]];
            for (float[] v : new float[][] { x, w, b }) {
                for (int i = 0; i < v.length; i++) {
                    v[i] = r.nextFloat() - 0.5f;
                }
            }
            java.util.function.Supplier<float[]> run = () -> F.conv(Tensor.of(x, c[0], c[1], c[2], c[3]), Tensor.of(w, c[4], c[1] / c[9], c[5], c[5]), Tensor.of(b, c[4]),
                    new int[] { c[6], c[6] }, new int[] { c[7], c[7], c[8], c[8] }, new int[] { 1, 1 }, c[9]).toFloatArray();
            float[] expected = JitnnRuntime.with(Backend.REFERENCE, run);
            long before = references();
            // several runs: the first ones take the kernel and the BLAS library in turn
            for (int i = 0; i < 8; i++) {
                ConvEpilogueCases.close(expected, JitnnRuntime.with(Backend.CPU, run), java.util.Arrays.toString(c) + " run " + i);
            }
            org.junit.jupiter.api.Assertions.assertEquals(before, references(), "reference runs of " + java.util.Arrays.toString(c));
        }
    }

    private static long references() {
        long[] s = Engine.cpuStats().get("conv2d");
        return s == null ? 0 : s[2];
    }
}
