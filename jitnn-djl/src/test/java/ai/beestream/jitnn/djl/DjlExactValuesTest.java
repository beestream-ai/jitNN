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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.LongBuffer;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import org.junit.jupiter.api.Test;

/** FLOAT64, large integers and strings: the exact host values DJL arrays keep beside their FP32 tensors. */
class DjlExactValuesTest {

    private static final long BIG = 16_777_217L; // 2^24 + 1, the first integer FP32 rounds

    @Test
    void largeIntegersStayExact() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new long[] { BIG, 1L << 40, -BIG });
            assertArrayEquals(new long[] { BIG, 1L << 40, -BIG }, a.toLongArray());
            assertArrayEquals(new long[] { BIG + 1, (1L << 40) + 1, -BIG + 1 }, a.add(1).toLongArray());
            assertArrayEquals(new long[] { 2 * BIG, 1L << 41, -2 * BIG }, a.mul(2).toLongArray());
            assertArrayEquals(new long[] { BIG / 3, (1L << 40) / 3, -BIG / 3 }, a.div(3).toLongArray());
            assertArrayEquals(new long[] { Math.floorMod(BIG, 10), Math.floorMod(1L << 40, 10), Math.floorMod(-BIG, 10) }, a.mod(10).toLongArray());
            assertArrayEquals(new long[] { -BIG, -(1L << 40), BIG }, a.neg().toLongArray());
            assertArrayEquals(new long[] { BIG, 1L << 40, BIG }, a.abs().toLongArray());
            assertEquals(1L << 40, a.sum().getLong());
            assertEquals(1L << 40, a.max().getLong());
            assertEquals(-BIG, a.min().getLong());
            assertEquals(DataType.INT64, a.sum().getDataType());
            assertArrayEquals(new boolean[] { true, false, false }, a.eq(BIG).toBooleanArray());
            assertArrayEquals(new boolean[] { false, true, false }, a.gt(BIG).toBooleanArray());

            NDArray b = m.create(new long[] { BIG, BIG + 1, BIG - 1 });
            assertArrayEquals(new long[] { 2 * BIG, (1L << 40) + BIG + 1, -1 }, a.add(b).toLongArray());
            assertArrayEquals(new boolean[] { true, false, false }, a.eq(b).toBooleanArray());
            assertArrayEquals(new long[] { BIG, 1L << 40, BIG - 1 }, a.maximum(b).toLongArray());

            // INT64 wraps around as in PyTorch
            assertEquals(Long.MIN_VALUE, m.create(new long[] { Long.MAX_VALUE }).add(1).toLongArray()[0]);
            assertEquals(1L << 62, m.create(new long[] { 2 }).pow(62).toLongArray()[0]);
        }
    }

    @Test
    void int32AndUint32() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray i = m.create(new int[] { Integer.MAX_VALUE, 123_456_789 });
            assertArrayEquals(new int[] { Integer.MAX_VALUE, 123_456_789 }, i.toIntArray());
            assertArrayEquals(new int[] { Integer.MIN_VALUE, 123_456_790 }, i.add(1).toIntArray());
            assertEquals(DataType.INT64, i.sum().getDataType());
            assertEquals((long) Integer.MAX_VALUE + 123_456_789, i.sum().getLong());
            assertArrayEquals(new long[] { Integer.MAX_VALUE, 123_456_789 }, i.toType(DataType.INT64, false).toLongArray());

            NDArray u = m.create(java.nio.IntBuffer.wrap(new int[] { (int) 4_000_000_001L }), new Shape(1), DataType.UINT32);
            assertEquals((int) 4_000_000_001L, u.toByteBuffer().getInt(0));
            assertEquals(4_000_000_001L, u.toType(DataType.INT64, false).toLongArray()[0]);
        }
    }

    @Test
    void float64KeepsDoublePrecisionAndRange() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray d = m.create(new double[] { 1e300 }).mul(10);
            assertEquals(1e301, d.toDoubleArray()[0]);
            assertEquals(DataType.FLOAT64, d.getDataType());

            NDArray x = m.create(new double[] { 0.1, 0.2, 1e-300 });
            NDArray y = m.create(new double[] { 0.2, 0.1, 1e-300 });
            assertArrayEquals(new double[] { 0.1 + 0.2, 0.2 + 0.1, 2e-300 }, x.add(y).toDoubleArray());
            assertArrayEquals(new double[] { 0.1 / 3, 0.2 / 3, 1e-300 / 3 }, x.div(3).toDoubleArray());
            assertEquals(0.1 + 0.2 + 1e-300, x.sum().getDouble());
            assertArrayEquals(new double[] { Math.sqrt(0.1), Math.sqrt(0.2), Math.sqrt(1e-300) }, x.sqrt().toDoubleArray());
            assertArrayEquals(new boolean[] { true, false, false }, x.lt(y).toBooleanArray());

            // an integer array and a FLOAT64 array give FLOAT64
            NDArray big = m.create(new long[] { BIG });
            NDArray sum = big.add(m.create(new double[] { 0.5 }));
            assertEquals(DataType.FLOAT64, sum.getDataType());
            assertEquals(BIG + 0.5, sum.toDoubleArray()[0]);
            assertEquals(BIG, big.toType(DataType.FLOAT64, false).toType(DataType.INT64, false).toLongArray()[0]);
        }
    }

    @Test
    void shapeOperationsAndIndexingKeepValues() {
        try (NDManager m = NDManager.newBaseManager()) {
            long[] v = { BIG, BIG + 2, BIG + 4, BIG + 6, BIG + 8, BIG + 10 };
            NDArray a = m.create(v, new Shape(2, 3));
            assertArrayEquals(v, a.reshape(3, 2).toLongArray());
            assertArrayEquals(v, a.flatten().toLongArray());
            assertArrayEquals(v, a.expandDims(0).squeeze().toLongArray());
            assertArrayEquals(new long[] { BIG, BIG + 6, BIG + 2, BIG + 8, BIG + 4, BIG + 10 }, a.transpose().toLongArray());
            assertArrayEquals(new long[] { BIG + 6, BIG + 8, BIG + 10 }, a.get(1).toLongArray());
            assertArrayEquals(new long[] { BIG + 2, BIG + 4, BIG + 8, BIG + 10 }, a.get(":, 1:").toLongArray());
            assertArrayEquals(new long[] { BIG + 4, BIG + 10 }, a.get(":, -1").toLongArray());
            assertEquals(BIG + 8, a.getLong(1, 1));
            assertArrayEquals(new long[] { BIG + 4, BIG + 2, BIG, BIG + 10, BIG + 8, BIG + 6 }, a.flip(1).toLongArray());
            assertArrayEquals(new long[] { BIG + 2, BIG + 8 }, a.split(3, 1).get(1).toLongArray());
            assertArrayEquals(new long[] { BIG, BIG + 2, BIG + 4, BIG, BIG + 2, BIG + 4 }, a.get(0).tile(2).toLongArray());
            assertArrayEquals(new long[] { 3 * BIG + 6, 3 * BIG + 24 }, a.sum(new int[] { 1 }).toLongArray());
            assertArrayEquals(new long[] { BIG + 4, BIG + 10 }, a.max(new int[] { 1 }).toLongArray());
            assertEquals(new Shape(2, 1), a.sum(new int[] { 1 }, true).getShape());

            NDArray c = NDArrays.concat(new NDList(a, a.add(1)));
            assertEquals(new Shape(4, 3), c.getShape());
            assertEquals(BIG + 11, c.getLong(3, 2));
            NDArray s = NDArrays.stack(new NDList(a, a));
            assertEquals(new Shape(2, 2, 3), s.getShape());
            assertEquals(BIG + 10, s.getLong(1, 1, 2));
        }
    }

    @Test
    void inPlaceOperators() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new long[] { BIG, BIG });
            a.addi(2);
            assertArrayEquals(new long[] { BIG + 2, BIG + 2 }, a.toLongArray());
            NDArray z = m.zeros(new Shape(2), DataType.INT64);
            z.addi(a);
            assertArrayEquals(new long[] { BIG + 2, BIG + 2 }, z.toLongArray());
            // an index write goes through the FP32 tensor: the array has FP32 values after it
            a.set(new NDIndex(0), 1);
            assertEquals(1L, a.toLongArray()[0]);
        }
    }

    @Test
    void otherOperatorsRunInFp32() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new long[] { 1, 2, 3 });
            assertArrayEquals(new float[] { 1, 2, 3 }, a.toType(DataType.FLOAT32, false).toFloatArray());
            NDArray w = m.create(new float[] { 1, 1, 1 }, new Shape(3, 1));
            assertArrayEquals(new float[] { 6 }, a.toType(DataType.FLOAT32, false).reshape(1, 3).matMul(w).toFloatArray());
            assertEquals(2L, a.argMax().getLong());
        }
    }

    @Test
    void stringArrays() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray s = m.create(new String[] { "a", "bb", "ccc", "dddd" }, new Shape(2, 2));
            assertEquals(DataType.STRING, s.getDataType());
            assertArrayEquals(new String[] { "a", "bb", "ccc", "dddd" }, s.toStringArray());
            assertArrayEquals(new String[] { "a", "ccc", "bb", "dddd" }, s.transpose().toStringArray());
            assertArrayEquals(new String[] { "ccc", "dddd" }, s.get(1).toStringArray());
            assertArrayEquals(new String[] { "a", "bb", "ccc", "dddd" }, s.flatten().toStringArray());
            assertEquals("bb", s.get(0, 1).toStringArray()[0]);
            assertArrayEquals(new boolean[] { true, false, false, true }, s.eq(m.create(new String[] { "a", "x", "y", "dddd" }, new Shape(2, 2))).toBooleanArray());
            NDArray stacked = NDArrays.stack(new NDList(s, s.duplicate()));
            assertEquals(new Shape(2, 2, 2), stacked.getShape());
            assertEquals("dddd", stacked.get(1, 1, 1).toStringArray()[0]);
            assertEquals("hello", m.create("hello").toStringArray()[0]);
            assertTrue(s.toString().contains("ccc"));
            assertTrue(s.contentEquals(s.duplicate()));
            assertFalse(s.contentEquals(s.transpose()));
            assertThrows(UnsupportedOperationException.class, () -> s.add(1));
            assertThrows(UnsupportedOperationException.class, s::toByteBuffer);
        }
    }

    @Test
    void mixedTypesUnsignedAndEdgeCases() {
        try (NDManager m = NDManager.newBaseManager()) {
            // INT32 with INT64 gives INT64, as in PyTorch
            NDArray sum = m.create(new int[] { 1 }).add(m.create(new long[] { 1L << 40 }));
            assertEquals(DataType.INT64, sum.getDataType());
            assertArrayEquals(new long[] { (1L << 40) + 1 }, sum.toLongArray());

            // UINT64 above 2^63 compares, reduces and converts as unsigned
            NDArray u = m.create(LongBuffer.wrap(new long[] { -1L, 5 }), new Shape(2), DataType.UINT64);
            assertArrayEquals(new boolean[] { true, false }, u.gt(5).toBooleanArray());
            assertArrayEquals(new long[] { -1L }, u.max().toType(DataType.INT64, false).toLongArray());
            assertEquals(18446744073709551615.0, u.toType(DataType.FLOAT64, false).toDoubleArray()[0]);

            // full of an unsigned type: the tensor holds the wrapped value too
            assertEquals(4294967295f, m.full(new Shape(2), -1, DataType.UINT32).toType(DataType.FLOAT32, false).toFloatArray()[0]);

            // INT64 against a whole double compares exactly
            assertFalse(m.create(new long[] { (1L << 53) + 1 }).eq(9007199254740992.0).toBooleanArray()[0]);

            // contentEquals as torch.equal
            assertTrue(m.create(new double[] { 0.0 }).contentEquals(m.create(new double[] { -0.0 })));
            assertFalse(m.create(new double[] { Double.NaN }).contentEquals(m.create(new double[] { Double.NaN })));

            // a boolean mask keeps exact values
            NDArray big = m.create(new long[] { 1L << 60, 2, 3 });
            assertArrayEquals(new long[] { 1L << 60, 3 }, big.get(m.create(new boolean[] { true, false, true })).toLongArray());
        }
    }
}
