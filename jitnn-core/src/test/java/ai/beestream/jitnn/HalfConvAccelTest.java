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

import java.util.Random;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Convolutions in half-precision inference against the host reference in FP32. Inputs and weights are
 * values FP16 holds exactly, so the results differ only in how the output is rounded.
 */
@Tag("accel")
class HalfConvAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    private static float[] exact(int seed, int count) {
        Random r = new Random(seed);
        float[] v = new float[count];
        for (int i = 0; i < count; i++) {
            v[i] = (r.nextInt(129) - 64) / 64f;
        }
        return v;
    }

    private static float[] run(Backend backend, boolean half, boolean relu, boolean separate, float[] xv, float[] wv, float[] bv, int[] xs, int[] ws, int stride, int pad, int dil) {
        return JitnnRuntime.with(backend, () -> Grad.inference(() -> {
            Tensor x = Tensor.of(xv, xs);
            Tensor w = Tensor.persistent(Tensor.of(wv, ws));
            Tensor b = bv == null ? null : Tensor.persistent(Tensor.of(bv, bv.length));
            if (!half) {
                return relu ? F.conv2dRelu(x, w, b, stride, pad, dil, 1) : F.conv2d(x, w, b, stride, pad, dil, 1);
            }
            try (Grad.Scope ignored = Autocast.enableHalf()) {
                if (separate) {
                    // the bias and the ReLU as operators of their own, as ONNX models have them
                    Tensor y = F.conv2d(x, w, null, stride, pad, dil, 1);
                    y = b == null ? y : y.add(Tensor.persistent(Tensor.of(bv, 1, bv.length, 1, 1)));
                    return relu ? y.relu() : y;
                }
                return relu ? F.conv2dRelu(x, w, b, stride, pad, dil, 1) : F.conv2d(x, w, b, stride, pad, dil, 1);
            }
        }).toFloatArray());
    }

    private static void check(int n, int cin, int h, int wd, int cout, int k, int stride, int pad, int dil, boolean bias, boolean relu) {
        int[] xs = { n, cin, h, wd };
        int[] ws = { cout, cin, k, k };
        float[] x = exact(1, n * cin * h * wd);
        float[] w = exact(2, cout * cin * k * k);
        float[] b = bias ? exact(3, cout) : null;
        float[] want = run(Backend.REFERENCE, false, relu, false, x, w, b, xs, ws, stride, pad, dil);
        for (boolean separate : new boolean[] { false, true }) {
            float[] got = run(Backend.TORNADO, true, relu, separate, x, w, b, xs, ws, stride, pad, dil);
            String what = n + "x" + cin + "x" + h + "x" + wd + " to " + cout + ", k " + k + " s " + stride + " p " + pad + " d " + dil + (separate ? ", separate epilogue" : "");
            assertEquals(want.length, got.length, what);
            // the sums' terms are at most 1; FP32 accumulation in any order, then one rounding to FP16
            float slack = 1e-6f * cin * k * k + 1e-3f;
            for (int i = 0; i < want.length; i++) {
                assertTrue(Math.abs(want[i] - got[i]) <= 1e-3f * Math.abs(want[i]) + slack, what + " [" + i + "]: " + got[i] + " for " + want[i]);
            }
        }
    }

    @Test
    void pointwise() {
        check(8, 64, 16, 16, 256, 1, 1, 0, 1, true, true);
        check(2, 256, 14, 14, 64, 1, 1, 0, 1, true, false);
        check(3, 48, 7, 9, 130, 1, 1, 0, 1, false, false);
    }

    @Test
    void spatial() {
        check(4, 64, 28, 28, 64, 3, 1, 1, 1, true, true);
        check(2, 128, 15, 13, 192, 3, 1, 0, 1, false, true);
        check(1, 32, 9, 9, 24, 5, 1, 2, 1, true, false);
    }

    @Test
    void stridedAndDilated() {
        check(2, 3, 64, 64, 64, 7, 2, 3, 1, true, true);
        check(2, 128, 28, 28, 128, 3, 2, 1, 1, true, false);
        check(2, 64, 28, 28, 256, 1, 2, 0, 1, true, false);
        check(2, 32, 20, 24, 96, 3, 1, 2, 2, true, true);
    }

    /** One image, few output tiles: the reduction is split into slices. */
    @Test
    void singleImage() {
        check(1, 512, 7, 7, 512, 3, 1, 1, 1, true, true);
        check(1, 1024, 14, 14, 256, 1, 1, 0, 1, true, true);
        check(1, 100, 7, 7, 60, 3, 1, 1, 1, true, false);
    }
}
