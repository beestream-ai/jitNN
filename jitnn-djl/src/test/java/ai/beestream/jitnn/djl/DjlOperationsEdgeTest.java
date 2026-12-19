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

import java.nio.ByteBuffer;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import org.junit.jupiter.api.Test;

/** Edge cases of the DJL operators on jitNN: complex arithmetic, log-gamma, unique, sampling, images, sparse arrays. */
class DjlOperationsEdgeTest {

    @Test
    void complexArithmetic() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new float[] { 1, 2, 3, 4 }, new Shape(2, 2)).complex();
            NDArray b = m.create(new float[] { 5, 6, 7, 8 }, new Shape(2, 2)).complex();
            assertEquals(new Shape(2), a.getShape());
            assertArrayEquals(new float[] { -7, 16, -11, 52 }, a.mul(b).real().toFloatArray(), 1e-5f);
            assertArrayEquals(new float[] { 17f / 61, 4f / 61, 53f / 113, 4f / 113 }, a.div(b).real().toFloatArray(), 1e-6f);
            assertArrayEquals(new float[] { 6, 8, 10, 12 }, a.add(b).real().toFloatArray(), 1e-6f);
            assertArrayEquals(new float[] { 2, 2, 4, 4 }, a.add(1).real().toFloatArray(), 1e-6f);
            assertArrayEquals(new float[] { 2, 4, 6, 8 }, a.mul(2).real().toFloatArray(), 1e-6f);
            assertArrayEquals(new float[] { 4, 6 }, a.sum().real().toFloatArray(), 1e-6f);
            assertEquals(new Shape(2, 1, 2), a.reshape(new Shape(2, 1)).real().getShape());
            assertThrows(UnsupportedOperationException.class, () -> a.exp());
        }
    }

    @Test
    void convolutionThroughTheFourierTransform() {
        try (NDManager m = NDManager.newBaseManager()) {
            float[] x = { 1, 2, 3, 4, 0, 0, 0, 0 };
            float[] y = { 1, -1, 2, 0, 0, 0, 0, 0 };
            float[] want = new float[8];
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    want[(i + j) % 8] += x[i] * y[j];
                }
            }
            NDArray c = m.create(x).fft(8).mul(m.create(y).fft(8)).ifft(8).real();
            float[] re = new float[8];
            float[] pairs = c.toFloatArray();
            for (int i = 0; i < 8; i++) {
                re[i] = pairs[2 * i];
            }
            assertArrayEquals(want, re, 1e-4f);
        }
    }

    @Test
    void logGammaOfLargeAndNegativeInputs() {
        try (NDManager m = NDManager.newBaseManager()) {
            double big = 1e7;
            double stirling = (big - 0.5) * Math.log(big) - big + 0.5 * Math.log(2 * Math.PI) + 1 / (12 * big);
            double prod = 1;
            for (double k = 0.5; k <= 6.5; k++) {
                prod *= k;
            }
            double neg = Math.log(Math.sqrt(Math.PI) / prod);
            float[] g = m.create(new float[] { 0.5f, 3f, 1e7f, -6.5f, -0.5f }).gammaln().toFloatArray();
            assertEquals(Math.log(Math.sqrt(Math.PI)), g[0], 1e-5);
            assertEquals(Math.log(2), g[1], 1e-5);
            assertEquals(stirling, g[2], stirling * 1e-6);
            assertEquals(neg, g[3], 1e-4);
            assertEquals(Math.log(2 * Math.sqrt(Math.PI)), g[4], 1e-4);
            assertEquals(stirling, JitnnNDArray.lgamma(big), stirling * 1e-12);
            assertEquals(neg, JitnnNDArray.lgamma(-6.5), 1e-10);
        }
    }

    @Test
    void uniqueKeepsTheInputShapeForTheInverse() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray x = m.create(new float[] { 1, 2, 1, 0, -0f, 2 }, new Shape(2, 3));
            NDList u = x.unique(null, true, true, true);
            assertArrayEquals(new float[] { 0, 1, 2 }, u.get(0).toFloatArray());
            assertEquals(new Shape(2, 3), u.get(1).getShape());
            assertArrayEquals(new long[] { 1, 2, 1, 0, 0, 2 }, u.get(1).toLongArray());
            assertArrayEquals(new long[] { 2, 2, 2 }, u.get(2).toLongArray());
        }
    }

    @Test
    void samplersBroadcastTheirParameters() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray s = m.sampleNormal(m.create(new float[] { 0, 10, 20 }), m.create(0f));
            assertArrayEquals(new float[] { 0, 10, 20 }, s.toFloatArray(), 1e-6f);
            NDArray g = m.sampleGamma(m.create(new float[] { 1, 2 }), m.create(1f), new Shape(4));
            assertEquals(new Shape(2, 4), g.getShape());
        }
    }

    @Test
    void colourJitterKeepsUint8Images() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray image = m.create(new int[] { 200, 250, 10, 128, 255, 0 }, new Shape(1, 2, 3)).toType(DataType.UINT8, false);
            for (int i = 0; i < 8; i++) {
                NDArray out = image.getNDArrayInternal().randomColorJitter(0.9f, 0.9f, 0.9f, 0.2f);
                assertEquals(DataType.UINT8, out.getDataType());
                for (float v : out.toType(DataType.FLOAT32, false).toFloatArray()) {
                    assertTrue(v >= 0 && v <= 255 && v == Math.rint(v), "value " + v);
                }
            }
        }
    }

    @Test
    void sparseArraysFromByteBuffers() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.createCSR(ByteBuffer.wrap(new byte[] { 3, 4 }), new long[] { 0, 1, 2 }, new long[] { 1, 0 }, new Shape(2, 2));
            assertArrayEquals(new float[] { 0, 3, 4, 0 }, a.toType(DataType.FLOAT32, false).toFloatArray());
        }
    }
}
