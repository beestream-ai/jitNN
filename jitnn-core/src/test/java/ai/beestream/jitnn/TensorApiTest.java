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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.ShortArray;

/** Tensor methods the modules use instead of internals, on the reference backend. */
class TensorApiTest {

    @Test
    void assignCopiesIntoAPersistentTensor() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            Tensor w = Tensor.persistent(Tensor.of(new float[] { 1, 2, 3 }, 3));
            assertTrue(w.isPersistent());
            w.assign(w.mul(2).add(1));
            assertArrayEquals(new float[] { 3, 5, 7 }, w.toFloatArray());
            Tensor plain = Tensor.of(new float[] { 1, 2, 3 }, 3);
            assertFalse(plain.isPersistent());
            assertThrows(IllegalArgumentException.class, () -> plain.assign(w));
            return null;
        });
    }

    @Test
    void ofFloatArraySharesTheArray() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            FloatArray a = FloatArray.fromElements(1, 2, 3, 4, 5, 6);
            Tensor x = Tensor.of(a, 2, 3);
            assertArrayEquals(new int[] { 2, 3 }, x.shape().dims());
            assertArrayEquals(new float[] { 2, 4, 6, 8, 10, 12 }, x.mul(2).toFloatArray(), 1e-6f);
            // no copy: a later change to the array is seen by the next operators
            a.set(0, 10);
            assertArrayEquals(new float[] { 11, 2, 3, 4, 5, 6 }, x.add(Tensor.of(new float[] { 1, 0, 0, 0, 0, 0 }, 2, 3)).toFloatArray(), 1e-6f);
            assertArrayEquals(new int[] { 6 }, Tensor.of(a).shape().dims());
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(a, 4, 2));
            x.release();
            assertEquals(10, a.get(0), 0);
            return null;
        });
    }

    @Test
    void ofIntArraySharesTheArray() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            IntArray ids = IntArray.fromElements(3, 1, 4, 1, 5, 9);
            Tensor t = Tensor.of(ids, 2, 3);
            assertEquals(DType.I32, t.dtype());
            assertArrayEquals(new int[] { 3, 1, 4, 1, 5, 9 }, t.toIntArray());
            ids.set(5, 2);
            assertArrayEquals(new int[] { 3, 1, 4, 1, 5, 2 }, Tensor.of(ids).toIntArray());
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(ids, 4));
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(new IntArray(0)));
            return null;
        });
    }

    @Test
    void ofNativeArrayWithItsType() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            // BF16 bits of 1, 2, -0.5 and 3
            ShortArray bits = ShortArray.fromElements((short) 0x3F80, (short) 0x4000, (short) 0xBF00, (short) 0x4040);
            Tensor b = Tensor.of(bits, DType.BF16, 2, 2);
            assertEquals(DType.BF16, b.dtype());
            assertArrayEquals(new float[] { 1, 2, -0.5f, 3 }, b.toFloatArray(), 0);
            assertArrayEquals(new float[] { 2, 4, -1, 6 }, b.to(DType.F32).mul(2).toFloatArray(), 1e-6f);
            FloatArray f = FloatArray.fromElements(1, 2, 3);
            assertArrayEquals(new float[] { 1, 2, 3 }, Tensor.of(f, DType.F32).toFloatArray(), 0);
            assertArrayEquals(new int[] { 7, 8 }, Tensor.of(IntArray.fromElements(7, 8), DType.I32, 2).toIntArray());
            // the array class must hold the type, and block or FP8 data are weights
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(f, DType.BF16, 3));
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(bits, DType.BF16, 3));
            assertThrows(IllegalArgumentException.class, () -> Tensor.of(new ByteArray(34), DType.Q8_0, 32));
            return null;
        });
    }

    @Test
    void leavesAndPowers() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            Tensor x = Tensor.of(new float[] { 1, 2, 3 }, 3).requiresGrad(true);
            Tensor y = x.pow(Tensor.of(new float[] { 2 }, 1));
            assertTrue(x.isLeaf());
            assertFalse(y.isLeaf());
            assertArrayEquals(new float[] { 1, 4, 9 }, y.toFloatArray(), 1e-6f);
            assertArrayEquals(new float[] { 0.5f, 1, 1.5f }, F.fakeQuantize(Tensor.of(new float[] { 0.4f, 1.1f, 1.6f }, 3), 0.5f, -128, 8).toFloatArray(), 1e-6f);
            return null;
        });
    }
}
