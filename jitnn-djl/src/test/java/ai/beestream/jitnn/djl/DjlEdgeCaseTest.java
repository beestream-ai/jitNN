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
package ai.beestream.jitnn.djl;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.engine.Engine;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.GradientCollector;

import org.junit.jupiter.api.Test;

/** Edge cases of DJL arrays on jitNN: extreme FLOAT64 inputs, writes into parameters, empty and mismatched shapes. */
class DjlEdgeCaseTest {

    @Test
    void inverseHyperbolicFunctionsOfExtremeDoubles() {
        try (NDManager m = NDManager.newBaseManager()) {
            double[] x = { -1e8, -3, -1e-18, 0, 1e-18, 2.5, 1e200 };
            double[] asinh = m.create(x).asinh().toDoubleArray();
            for (int i = 0; i < x.length; i++) {
                double want = Math.copySign(Math.log(Math.abs(x[i]) + Math.sqrt(x[i] * x[i] + 1)), x[i]);
                if (Math.abs(x[i]) > 1e8 || Math.abs(x[i]) < 1e-8) {
                    want = Math.abs(x[i]) < 1e-8 ? x[i] : Math.copySign(Math.log(2 * Math.abs(x[i])), x[i]);
                }
                assertEquals(want, asinh[i], Math.abs(want) * 1e-12, "asinh(" + x[i] + ")");
            }
            assertEquals(Math.log(2e200), m.create(new double[] { 1e200 }).acosh().toDoubleArray()[0], 1e-12);
            assertEquals(1e-18, m.create(new double[] { 1e-18 }).atanh().toDoubleArray()[0], 1e-30);
            assertEquals(0.5 * Math.log(3), m.create(new double[] { 0.5 }).atanh().toDoubleArray()[0], 1e-15);
            // atanh near -1 and at 1; acosh near 1 and below 1
            assertEquals(-18.714973875118524, m.create(new double[] { -0.9999999999999999 }).atanh().toDoubleArray()[0], 1e-12);
            assertEquals(Double.POSITIVE_INFINITY, m.create(new double[] { 1 }).atanh().toDoubleArray()[0]);
            assertEquals(Double.NEGATIVE_INFINITY, m.create(new double[] { -1 }).atanh().toDoubleArray()[0]);
            assertEquals(2.1073424255447017e-8, m.create(new double[] { 1.0000000000000002 }).acosh().toDoubleArray()[0], 1e-20);
            assertTrue(Double.isNaN(m.create(new double[] { -1e8 }).acosh().toDoubleArray()[0]));
            assertTrue(Double.isNaN(m.create(new double[] { -1e200 }).acosh().toDoubleArray()[0]));
            assertTrue(Double.isNaN(m.create(new double[] { 0.5 }).acosh().toDoubleArray()[0]));
            // FLOAT32 atanh runs the kernel, which computes from |x| too: one float closer to -1
            // than -0.9999999f, where the old form was about 360,000 ulp off, and at +-1
            float near = -0.99999994f;
            double want = 0.5 * Math.log((1.0 + near) / (1.0 - near));
            assertEquals(want, m.create(new float[] { near }).atanh().toFloatArray()[0], Math.abs(want) * 1e-5);
            assertEquals(Float.NEGATIVE_INFINITY, m.create(new float[] { -1 }).atanh().toFloatArray()[0]);
            assertEquals(Float.POSITIVE_INFINITY, m.create(new float[] { 1 }).atanh().toFloatArray()[0]);
            assertEquals(Float.floatToIntBits(-0f), Float.floatToIntBits(m.create(new float[] { -0f }).atanh().toFloatArray()[0]));
        }
    }

    @Test
    void settingAParameterKeepsItsGradient() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray w = m.create(new float[] { 1, 2, 3 });
            w.setRequiresGradient(true);
            w.set(new float[] { 4, 5, 6 });
            assertArrayEquals(new float[] { 4, 5, 6 }, w.toFloatArray());
            try (GradientCollector gc = Engine.getInstance().newGradientCollector()) {
                gc.backward(w.mul(w).sum());
            }
            assertArrayEquals(new float[] { 8, 10, 12 }, w.getGradient().toFloatArray());
        }
    }

    @Test
    void shapesThatDoNotFit() {
        try (NDManager m = NDManager.newBaseManager()) {
            assertEquals(new Shape(0, 4), m.zeros(new Shape(0, 2)).tile(new Shape(0, 4)).getShape());
            assertThrows(IllegalArgumentException.class, () -> m.zeros(new Shape(0, 2)).tile(new Shape(3, 4)));
            assertThrows(IllegalArgumentException.class, () -> m.ones(new Shape(4, 1)).dot(m.ones(new Shape(2, 2, 3))));
        }
    }
}
