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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import ai.djl.Model;
import ai.djl.engine.Engine;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.translate.NoopTranslator;

import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxSession;
import org.junit.jupiter.api.Test;

/** DJL code on jitNN's host reference: NDArray semantics, training with DJL's Trainer, ONNX models. */
class DjlEngineTest {

    @Test
    void isTheDefaultEngine() {
        assertEquals("jitNN", Engine.getInstance().getEngineName());
    }

    @Test
    void arrays() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3));
            NDArray b = m.create(new float[] { 10, 20, 30 });
            assertArrayEquals(new float[] { 11, 22, 33, 14, 25, 36 }, a.add(b).toFloatArray());
            assertArrayEquals(new float[] { 6, 15 }, a.sum(new int[] { 1 }).toFloatArray());
            assertArrayEquals(new float[] { 2.5f, 3.5f, 4.5f }, a.mean(new int[] { 0 }).toFloatArray());
            assertEquals(21f, a.sum().getFloat());
            assertArrayEquals(new float[] { 140, 320 }, a.matMul(b.reshape(3, 1)).toFloatArray());
            assertArrayEquals(new float[] { 1, 4, 2, 5, 3, 6 }, a.transpose().toFloatArray());
            assertArrayEquals(new float[] { 2, 3, 5, 6 }, a.get(":, 1:").toFloatArray());
            assertArrayEquals(new float[] { 4, 5, 6 }, a.get(1).toFloatArray());
            assertArrayEquals(new float[] { 1, 3, 4, 6 }, a.get(":, ::2").toFloatArray());
            assertArrayEquals(new long[] { 2, 2 }, a.argMax(1).toLongArray());
            assertEquals(DataType.INT64, a.argMax(1).getDataType());
            assertArrayEquals(new boolean[] { false, false, true, true, true, true }, a.gt(2).toBooleanArray());
            NDArray s = a.softmax(1);
            assertEquals(1.0, s.sum(new int[] { 1 }).toFloatArray()[0], 1e-6);
            assertArrayEquals(new float[] { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6 }, NDArrays.concat(new NDList(a, a)).toFloatArray());
            assertEquals(new Shape(2, 2, 3), NDArrays.stack(new NDList(a, a)).getShape());
            NDList parts = a.split(3, 1);
            assertArrayEquals(new float[] { 2, 5 }, parts.get(1).toFloatArray());
            NDArray c = a.duplicate();
            c.set(new NDIndex("0, :"), 0f);
            assertArrayEquals(new float[] { 0, 0, 0, 4, 5, 6 }, c.toFloatArray());
            assertArrayEquals(new float[] { 1, 2, 3, 4, 5, 6 }, a.toFloatArray());
            c.addi(1);
            assertArrayEquals(new float[] { 1, 1, 1, 5, 6, 7 }, c.toFloatArray());
            NDArray ints = m.create(new int[] { 7, -7 });
            assertArrayEquals(new int[] { 3, -3 }, ints.div(2).toIntArray());
            assertArrayEquals(new int[] { 1, 1 }, ints.mod(2).toIntArray());
            // a floating scalar promotes integer arrays, as DJL's ToTensor needs for uint8 images
            assertArrayEquals(new float[] { 3.5f, -3.5f }, ints.div(2.0).toFloatArray());
            NDArray pixels = m.create(java.nio.ByteBuffer.wrap(new byte[] { 0, (byte) 128, (byte) 255 }), new Shape(3), DataType.UINT8);
            assertEquals(DataType.FLOAT32, pixels.div(255.0).getDataType());
            assertArrayEquals(new float[] { 0, 128 / 255f, 1 }, pixels.div(255.0).toFloatArray(), 1e-6f);
            assertEquals(DataType.UINT8, pixels.div(2).getDataType());
            assertArrayEquals(new float[] { 2, 5 }, a.get(new NDIndex(":, {}", m.create(new int[] { 1, 2 }))).get(":, 0").toFloatArray());
        }
    }

    @Test
    void createsBytesPacked() {
        try (NDManager m = NDManager.newBaseManager()) {
            byte[] px = new byte[19];
            for (int i = 0; i < px.length; i++) {
                px[i] = (byte) (i * 37 - 100);
            }
            for (DataType type : new DataType[] { DataType.UINT8, DataType.INT8 }) {
                float[] expected = new float[px.length];
                for (int i = 0; i < px.length; i++) {
                    expected[i] = type == DataType.INT8 ? px[i] : px[i] & 0xFF;
                }
                JitnnNDArray a = (JitnnNDArray) m.create(java.nio.ByteBuffer.wrap(px), new Shape(19), type);
                // one byte per value through the upload: four values to an INT32 word, the last word partly filled
                assertTrue(a.packed() != null, type + " not packed");
                assertEquals(5, a.packed().words().numel());
                assertEquals(type, a.getDataType());
                assertArrayEquals(expected, a.toType(DataType.FLOAT32, false).toFloatArray());
                assertArrayEquals(expected, a.tensor().toFloatArray());
                assertArrayEquals(px, a.toByteArray());
                // reshape, retagging and duplicates stay packed (host data); arithmetic reads the unpacked values
                assertTrue(((JitnnNDArray) a.reshape(1, 19)).packed() != null);
                assertTrue(((JitnnNDArray) a.duplicate()).packed() != null);
                float[] plus = a.add(0.5f).toFloatArray();
                for (int i = 0; i < px.length; i++) {
                    assertEquals(expected[i] + 0.5f, plus[i]);
                }
                // in place: the array then holds an ordinary tensor
                a.addi(1);
                assertTrue(a.packed() == null);
                assertEquals(expected[3] + 1, a.toType(DataType.FLOAT32, false).toFloatArray()[3]);
            }
            // fewer than 16 values: plain FP32 host data, as before
            assertTrue(((JitnnNDArray) m.create(java.nio.ByteBuffer.wrap(new byte[] { 1, 2, 3 }), new Shape(3), DataType.UINT8)).packed() == null);
        }
    }

    @Test
    void packedBytesInPlaceWritesMasksAndIndexes() {
        try (NDManager m = NDManager.newBaseManager()) {
            int n = 20;
            byte[] first = new byte[n];
            byte[] second = new byte[n];
            first[3] = 1;
            second[5] = 1;
            second[19] = 1;
            NDArray rows = m.arange((float) n).reshape(1, n);
            NDArray mask = m.create(java.nio.ByteBuffer.wrap(first), new Shape(n), DataType.BOOLEAN);
            assertTrue(((JitnnNDArray) mask).packed() != null);
            assertArrayEquals(new float[] { 3 }, rows.booleanMask(mask, 1).toFloatArray());
            // new contents stay packed and the mask's remembered positions go
            mask.set(java.nio.ByteBuffer.wrap(second));
            assertTrue(((JitnnNDArray) mask).packed() != null);
            assertArrayEquals(second, mask.toByteArray());
            assertArrayEquals(new float[] { 5, 19 }, rows.booleanMask(mask, 1).toFloatArray());
            // reading packed indices runs nothing that is recorded
            NDArray pending = rows.add(1);
            int recorded = ai.beestream.jitnn.JitnnRuntime.pending();
            NDArray picked = rows.reshape(n).get(new NDIndex("{}", mask));
            assertTrue(ai.beestream.jitnn.JitnnRuntime.pending() >= recorded, "the index read ran recorded operators");
            assertArrayEquals(new float[] { 5, 19 }, picked.toFloatArray());
            assertEquals(1, pending.toFloatArray()[0]);
        }
    }

    @Test
    void masksKeepExactDoubles() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new double[] { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }, new Shape(2, 3));
            NDArray r = a.booleanMask(m.create(new boolean[] { true, false, true }), 1);
            assertEquals(new Shape(2, 2), r.getShape());
            assertArrayEquals(new double[] { 0.1, 0.3, 0.4, 0.6 }, r.toDoubleArray());
            assertArrayEquals(new double[] { 0.4, 0.5, 0.6 }, a.booleanMask(m.create(new boolean[] { false, true }), 0).toDoubleArray());
        }
    }

    @Test
    void complexHostDataIsNotSlicedAsReal() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray c = m.create(new float[] { 1, 2, 3, 4 }).toType(DataType.COMPLEX64, false);
            c.toByteBuffer();
            org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> c.get("1:3"));
        }
    }

    @Test
    void emptyArrays() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray e = m.create(new Shape(2, 0, 1));
            assertEquals(new Shape(2, 0, 1), e.getShape());
            assertEquals(0, e.toFloatArray().length);
            assertEquals(new Shape(2, 0, 1), e.add(1).getShape());
            assertEquals(new Shape(2, 0, 1), e.mul(e).getShape());
            assertEquals(new Shape(2, 0, 1), e.eq(e).getShape());
            assertEquals(new Shape(2, 0, 1), e.softmax(0).getShape());
            assertEquals(new Shape(0, 2), e.reshape(0, 2).getShape());
            assertEquals(new Shape(2, 0), e.squeeze().getShape());
            assertEquals(new Shape(10, 0), m.zeros(new Shape(2, 0)).tile(0, 5).getShape());
            assertEquals(m.create(new Shape(2, 0, 1)), e.exp());
            assertArrayEquals(new float[] { 0, 0 }, e.sum(new int[] { 1 }).toFloatArray());
            assertEquals(new Shape(0), m.create(new float[0]).getShape());
            NDArray full = m.create(new float[] { 1, 2, 3, 4 }, new Shape(2, 2));
            assertEquals(new Shape(2, 2), NDArrays.concat(new NDList(full, m.create(new Shape(0, 2)))).getShape());
            // slices past the end stop at the end
            assertEquals(new Shape(2, 0), full.get(":4, 3:4").getShape());
            assertEquals(new Shape(0), m.create(new Shape(2)).get("2:3").getShape());
            assertArrayEquals(new float[] { 3, 4 }, full.get("1:5, :").toFloatArray());
        }
    }

    @Test
    void resizesPackedBytesExactly() {
        try (NDManager m = NDManager.newBaseManager()) {
            int h = 23, w = 31;
            byte[] px = new byte[h * w * 3];
            float[] f = new float[px.length];
            float[] v = DjlWorkloads.resizeInput(px.length, 256f);
            for (int i = 0; i < px.length; i++) {
                px[i] = (byte) (int) v[i];
                f[i] = px[i] & 0xFF;
            }
            NDArray packed = m.create(java.nio.ByteBuffer.wrap(px), new Shape(h, w, 3), DataType.UINT8);
            NDArray plain = m.create(f, new Shape(h, w, 3)).toType(DataType.UINT8, false);
            assertTrue(((JitnnNDArray) plain).packed() == null);
            for (int[] size : new int[][] { { 12, 8 }, { 40, 20 } }) {
                NDArray a = ai.djl.modality.cv.util.NDImageUtils.resize(packed, size[0], size[1], ai.djl.modality.cv.Image.Interpolation.BILINEAR);
                NDArray b = ai.djl.modality.cv.util.NDImageUtils.resize(plain, size[0], size[1], ai.djl.modality.cv.Image.Interpolation.BILINEAR);
                // the output of packed bytes is packed bytes again, with the same values as the FP32 path
                assertTrue(((JitnnNDArray) a).packed() != null);
                assertEquals(b.getShape(), a.getShape());
                assertEquals(DataType.UINT8, a.getDataType());
                assertArrayEquals(b.toType(DataType.FLOAT32, false).toFloatArray(), a.toType(DataType.FLOAT32, false).toFloatArray());
                assertArrayEquals(b.toType(DataType.FLOAT32, false).div(255.0).toFloatArray(), a.div(255.0).toFloatArray());
            }
        }
    }

    /**
     * Words of random bytes and, per byte, its UINT8 and INT8 value; {@code count} values (a tail word when not a
     * multiple of 4). Shared with the device test.
     */
    /** Edge bytes: signed -128, -1, 0, 127 and unsigned 0, 128, 255, 6 values (a tail of 2 in the second word). */
    static int[] edgeWords() {
        byte[] b = { -128, -1, 0, 127, 0, (byte) 128, (byte) 255, 0 };
        int[] w = new int[2];
        for (int i = 0; i < b.length; i++) {
            w[i / 4] |= (b[i] & 0xFF) << (8 * (i % 4));
        }
        return w;
    }

    static final float[] EDGE_SIGNED = { -128, -1, 0, 127, 0, -128 };
    static final float[] EDGE_UNSIGNED = { 128, 255, 0, 127, 0, 128 };

    @Test
    void unpacksEdgeBytesAndRejectsTooLargeCount() {
        Tensor w = Tensor.of(edgeWords(), 2);
        assertArrayEquals(EDGE_SIGNED, PackedBytes.unpack(w, 6, true, new int[] { 6 }).toFloatArray());
        assertArrayEquals(EDGE_UNSIGNED, PackedBytes.unpack(w, 6, false, new int[] { 6 }).toFloatArray());
        org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> PackedBytes.unpack(w, 9, false, new int[] { 9 }));
    }

    @Test
    void packsValuesNotFromUnpack() {
        float[] v = { 0, 1, 127, 128, 255, 128, 1, 0 };
        int[] expect = { 0 | (1 << 8) | (127 << 16) | (128 << 24), 255 | (128 << 8) | (1 << 16) };
        assertArrayEquals(expect, PackedBytes.pack(Tensor.of(v, 8)).toIntArray());
    }

    static Object[] randomPackedBytes(int count, long seed) {
        java.util.Random r = new java.util.Random(seed);
        byte[] b = new byte[(count + 3) / 4 * 4];
        r.nextBytes(b);
        int[] words = new int[b.length / 4];
        float[] unsigned = new float[count];
        float[] signed = new float[count];
        for (int i = 0; i < b.length; i++) {
            words[i / 4] |= (b[i] & 0xFF) << (8 * (i % 4));
            if (i < count) {
                unsigned[i] = b[i] & 0xFF;
                signed[i] = b[i];
            }
        }
        return new Object[] { words, unsigned, signed };
    }

    @Test
    void unpacksAndPacksBytesExactly() {
        for (int count : new int[] { 16, 1001 }) {
            Object[] d = randomPackedBytes(count, count);
            int[] words = (int[]) d[0];
            Tensor w = Tensor.of(words, words.length);
            assertArrayEquals((float[]) d[1], PackedBytes.unpack(w, count, false, new int[] { count }).toFloatArray());
            assertArrayEquals((float[]) d[2], PackedBytes.unpack(w, count, true, new int[] { count }).toFloatArray());
            // shape and the full words back
            Tensor all = PackedBytes.unpack(w, words.length * 4, false, new int[] { words.length, 4 });
            assertArrayEquals(new int[] { words.length, 4 }, all.shape().dims());
            assertArrayEquals(words, PackedBytes.pack(all).toIntArray());
        }
    }

    @Test
    void numpyStyleOperators() {
        try (NDManager m = NDManager.newBaseManager()) {
            // reverse subtraction of equal values gives +0
            float[] r = NDArrays.sub(180, m.create(new float[] { 6, 180 })).toFloatArray();
            assertEquals(Float.floatToIntBits(0f), Float.floatToIntBits(r[1]));
            assertEquals(Float.floatToIntBits(-0f), Float.floatToIntBits(m.create(new float[] { -0.3f }).round().toFloatArray()[0]));
            // dot with an N-D right-hand side contracts its second-to-last axis
            NDArray d = m.create(new float[] { 1, 2 }, new Shape(2, 1)).dot(m.arange(1f, 5f).reshape(2, 1, 2));
            assertEquals(new Shape(2, 2, 2), d.getShape());
            assertArrayEquals(new float[] { 1, 2, 3, 4, 2, 4, 6, 8 }, d.toFloatArray(), 0f);
            // a 1-D condition the size of the first axis selects rows
            NDArray w = NDArrays.where(m.create(new boolean[] { false, true }), m.ones(new Shape(2, 2)), m.zeros(new Shape(2, 2)));
            assertArrayEquals(new float[] { 0, 0, 1, 1 }, w.toFloatArray(), 0f);
            // gather and scatter with an index smaller than the array
            NDArray g = m.arange(20f).reshape(-1, 4).gather(m.create(new float[] { 0, 0, 2, 1, 1, 2 }, new Shape(3, 2)), 1);
            assertArrayEquals(new float[] { 0, 0, 6, 5, 9, 10 }, g.toFloatArray(), 0f);
            NDArray s = m.zeros(new Shape(3, 5)).scatter(m.create(new float[] { 0, 1, 2, 0 }, new Shape(1, 4)), m.arange(1f, 11f).reshape(2, 5), 0);
            assertArrayEquals(new float[] { 1, 0, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0 }, s.toFloatArray(), 0f);
            // FLOAT64 tan next to its pole uses the exact doubles
            double t = m.create(new double[] { Math.PI / 2 }).tan().toDoubleArray()[0];
            assertEquals(Math.tan(Math.PI / 2), t, 1e3);
            // integer sums are INT64; arrays of different types are not equal
            assertEquals(DataType.INT64, m.ones(new Shape(2), DataType.INT32).sum().getDataType());
            assertTrue(!m.create(1f).contentEquals(m.create(1d)));
            // only one gradient collector at a time
            try (ai.djl.training.GradientCollector gc = Engine.getInstance().newGradientCollector()) {
                org.junit.jupiter.api.Assertions.assertThrows(IllegalStateException.class, () -> Engine.getInstance().newGradientCollector());
            }
            Engine.getInstance().newGradientCollector().close();
        }
    }

    @Test
    void slicesTransposesAndMasksHostDataOnTheHost() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3));
            NDArray mask = m.create(new boolean[] { true, false, true });
            for (NDArray r : new NDArray[] { a.get(1), a.get(":, 1:"), a.transpose(), a.transpose().get(2) }) {
                assertTrue(((JitnnNDArray) r).tensor().storage().isHostValid(), "not host data");
            }
            // a mask selects on the host only a result this thread's sync computed (masksOnTheHostOnlyWhatThisThreadComputed)
            assertArrayEquals(new float[] { 4, 5, 6 }, a.get(1).toFloatArray());
            assertArrayEquals(new float[] { 2, 3, 5, 6 }, a.get(":, 1:").toFloatArray());
            assertArrayEquals(new float[] { 1, 4, 2, 5, 3, 6 }, a.transpose().toFloatArray());
            assertArrayEquals(new float[] { 3, 6 }, a.transpose().get(2).toFloatArray());
            assertArrayEquals(new float[] { 1, 3, 4, 6 }, a.booleanMask(mask, 1).toFloatArray());
            assertArrayEquals(new float[] { 1, 3, 4, 6 }, a.transpose().booleanMask(mask, 0).transpose().toFloatArray());
            NDArray c = m.create(DjlWorkloads.resizeInput(24, 1f), new Shape(2, 3, 4));
            assertArrayEquals(c.toFloatArray(), c.transpose(2, 0, 1).transpose(1, 2, 0).toFloatArray());
            assertEquals(c.get(1, 2, 3).getFloat(), c.transpose(2, 0, 1).get(3, 1, 2).getFloat());
            assertEquals(new Shape(4, 2, 3), c.transpose(2, 0, 1).getShape());
            List<Float> reads = DjlWorkloads.ssdReads(null);
            assertTrue(reads.size() > 0 && reads.size() % 6 == 0);
        }
    }

    @Test
    void hostResultCapPicksThePath() {
        int max = JitnnNDArray.HOST_RESULT_MAX;
        try (NDManager m = NDManager.newBaseManager()) {
            // slices: a row of exactly HOST_RESULT_MAX values runs on the host, a row of one more stays on the device path
            for (int n : new int[] { max, max + 1 }) {
                float[] v = DjlWorkloads.resizeInput(3 * n, 1f);
                NDArray a = m.create(v, new Shape(3, n));
                NDArray row = a.get(1);
                assertEquals(n == max, onHost(row), "slice of " + n + " values on the host");
                assertArrayEquals(java.util.Arrays.copyOfRange(v, n, 2 * n), row.toFloatArray());
            }
            // transposes: 64 x 64 = HOST_RESULT_MAX values on the host, 17 x 241 = HOST_RESULT_MAX + 1 on the device path
            for (int[] d : new int[][] { { 64, 64 }, { 17, 241 } }) {
                int n = d[0] * d[1];
                float[] v = DjlWorkloads.resizeInput(n, 1f);
                NDArray t = m.create(v, new Shape(d[0], d[1])).transpose();
                assertEquals(n == max, onHost(t), "transpose of " + n + " values on the host");
                float[] expected = new float[n];
                for (int i = 0; i < d[0]; i++) {
                    for (int j = 0; j < d[1]; j++) {
                        expected[j * d[0] + i] = v[i * d[1] + j];
                    }
                }
                assertArrayEquals(expected, t.toFloatArray());
            }
        }
    }

    private static boolean onHost(NDArray a) {
        return ((JitnnNDArray) a).tensor().storage().isHostValid();
    }

    @Test
    void transposeRejectsBadPermutations() {
        try (NDManager m = NDManager.newBaseManager()) {
            // host data (the host path) and a device result (the device path) reject the same permutations
            NDArray host = m.create(new float[] { 1, 2, 3, 4 }, new Shape(2, 2));
            NDArray device = host.mul(2f);
            for (NDArray a : new NDArray[] { host, device }) {
                for (int[] axes : new int[][] { { 0, 0 }, { 1, 1 }, { 0, 1, 2 }, { 0 }, { 0, 2 } }) {
                    org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> a.transpose(axes),
                            java.util.Arrays.toString(axes));
                }
            }
            assertArrayEquals(new float[] { 1, 3, 2, 4 }, host.transpose(1, 0).toFloatArray());
            assertArrayEquals(new float[] { 1, 2, 3, 4 }, host.transpose(-2, -1).toFloatArray());
        }
    }

    @Test
    void masksATensorStillQueuedOnAnotherThread() throws Exception {
        java.util.concurrent.ExecutorService other = java.util.concurrent.Executors.newSingleThreadExecutor();
        try (NDManager m = NDManager.newBaseManager()) {
            // x is recorded on this thread and not run yet; the other thread's trace is empty, so nothing there says
            // x is waiting: the selection must not read x's storage (it has no contents) but stay lazy
            NDArray x = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3)).mul(2f);
            NDArray mask = m.create(new boolean[] { true, false, true });
            NDArray r = other.submit(() -> x.booleanMask(mask, 1)).get();
            assertArrayEquals(new float[] { 2, 4, 6, 8, 10, 12 }, x.toFloatArray());
            assertArrayEquals(new float[] { 2, 6, 8, 12 }, other.submit(() -> r.toFloatArray()).get());
        } finally {
            other.shutdown();
        }
    }

    @Test
    void masksOnTheHostOnlyWhatThisThreadComputed() {
        // the host path takes only an output whose plan a sync on this thread ran to completion: host data the user
        // created, and a result still pending on this thread, stay lazy; the values are the same either way
        ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
            try (NDManager m = NDManager.newBaseManager()) {
                NDArray mask = m.create(new boolean[] { true, false, true });
                NDArray host = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3));
                NDArray r = host.booleanMask(mask, 1);
                assertTrue(!onHost(r), "host data the user created: lazy");
                assertArrayEquals(new float[] { 1, 3, 4, 6 }, r.toFloatArray());
                NDArray y = host.mul(2f);
                // a computed mask: its read syncs this thread, which runs y's plan too, so y is this thread's own result
                NDArray cut = m.create(new float[] { 1, 0, 1 }).gt(0.5f);
                NDArray s = y.booleanMask(cut, 1);
                assertTrue(onHost(s), "this thread's synced result: on the host");
                assertEquals(0, ai.beestream.jitnn.JitnnRuntime.pending());
                assertArrayEquals(new float[] { 2, 6, 8, 12 }, s.toFloatArray());
            }
            return null;
        });
    }

    @Test
    void masksAnotherThreadsResultLazily() throws Exception {
        // a CPU-backend result computed on another thread, finished or still being written, never takes the host path:
        // the selection stays lazy and reads the finished values
        java.util.concurrent.ExecutorService other = java.util.concurrent.Executors.newSingleThreadExecutor();
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray mask = m.create(new boolean[] { true, false, true });
            Tensor x = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
            Tensor done = other.submit(() -> ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
                Tensor y = x.mul(3f);
                y.toFloatArray();
                return y;
            })).get();
            float[] read = ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
                NDArray r = new JitnnNDArray((JitnnNDManager) m, done, DataType.FLOAT32).booleanMask(mask, 1);
                assertTrue(!onHost(r), "another thread's finished result: lazy");
                return r.toFloatArray();
            });
            assertArrayEquals(new float[] { 3, 9, 12, 18 }, read);

            BlockingCopy op = new BlockingCopy();
            Tensor y = Tensor.result(x.shape(), ai.beestream.jitnn.DType.F32);
            java.util.concurrent.Future<float[]> run = other.submit(() -> ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
                Tensor.record(op, new Tensor[] { x }, new Tensor[] { y }, null, null, true);
                return y.toFloatArray();
            }));
            try {
                assertTrue(op.started.await(10, java.util.concurrent.TimeUnit.SECONDS), "kernel started");
                // one block: JitnnRuntime.with runs what is pending when it ends, so the read stays after the kernel
                float[] late = ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
                    NDArray r = new JitnnNDArray((JitnnNDManager) m, y, DataType.FLOAT32).booleanMask(mask, 1);
                    assertTrue(!onHost(r), "another thread's result being written: lazy");
                    op.release.countDown();
                    try {
                        assertArrayEquals(new float[] { 101, 102, 103, 104, 105, 106 }, run.get());
                    } catch (Exception e) {
                        throw new IllegalStateException(e);
                    }
                    return r.toFloatArray();
                });
                assertArrayEquals(new float[] { 101, 103, 104, 106 }, late);
            } finally {
                op.release.countDown();
            }
        } finally {
            other.shutdown();
        }
    }

    @Test
    void aFailedKernelLeavesNoHostMask() {
        // the CPU backend's kernel throws after writing part of its output: the sync fails, so the output is not this
        // thread's finished result, and a selection of it stays lazy instead of copying the partial values
        Failing op = new Failing();
        ai.beestream.jitnn.JitnnRuntime.with(ai.beestream.jitnn.Backend.CPU, () -> {
            try (NDManager m = NDManager.newBaseManager()) {
                Tensor x = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
                Tensor y = Tensor.result(x.shape(), ai.beestream.jitnn.DType.F32);
                Tensor.record(op, new Tensor[] { x }, new Tensor[] { y }, null, null, true);
                org.junit.jupiter.api.Assertions.assertThrows(RuntimeException.class, () -> ai.beestream.jitnn.JitnnRuntime.sync());
                assertTrue(!y.storage().isSyncedHere(), "a failed run marks nothing");
                NDArray r = new JitnnNDArray((JitnnNDManager) m, y, DataType.FLOAT32).booleanMask(m.create(new boolean[] { true, false, true }), 1);
                assertTrue(!onHost(r), "lazy");
                assertTrue(ai.beestream.jitnn.JitnnRuntime.pending() > 0, "the selection is recorded, not run");
                r.close();
            }
            return null;
        });
    }

    /** Writes its output's first value, then throws, on the CPU backend. */
    private static final class Failing implements ai.beestream.jitnn.engine.Op {
        @Override
        public String name() {
            return "testFailing";
        }

        @Override
        public void emit(ai.beestream.jitnn.engine.Emitter e, ai.beestream.jitnn.engine.Node node) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void reference(ai.beestream.jitnn.engine.Node node) {
            cpu(node);
        }

        @Override
        public boolean cpu(ai.beestream.jitnn.engine.Node node) {
            ((uk.ac.manchester.tornado.api.types.arrays.FloatArray) node.out(0).storage().host()).set(0, 42f);
            throw new IllegalStateException("kernel failed");
        }
    }

    /** Copies its input plus 100, on the CPU backend once {@link #release} opens. */
    private static final class BlockingCopy implements ai.beestream.jitnn.engine.Op {
        final java.util.concurrent.CountDownLatch started = new java.util.concurrent.CountDownLatch(1);
        final java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);

        @Override
        public String name() {
            return "testBlockingCopy";
        }

        @Override
        public void emit(ai.beestream.jitnn.engine.Emitter e, ai.beestream.jitnn.engine.Node node) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void reference(ai.beestream.jitnn.engine.Node node) {
            cpu(node);
        }

        @Override
        public boolean cpu(ai.beestream.jitnn.engine.Node node) {
            started.countDown();
            try {
                release.await();
            } catch (InterruptedException e) {
                throw new IllegalStateException(e);
            }
            var in = (uk.ac.manchester.tornado.api.types.arrays.FloatArray) node.in(0).storage().host();
            var out = (uk.ac.manchester.tornado.api.types.arrays.FloatArray) node.out(0).storage().host();
            for (int i = 0; i < node.out(0).numel(); i++) {
                out.set(i, in.get(i) + 100);
            }
            return true;
        }
    }

    @Test
    void scalarArrays() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray s = m.create(2f);
            assertEquals(new Shape(), s.getShape());
            assertEquals(1f, s.softmax(0).getFloat());
            assertEquals(0f, s.logSoftmax(0).getFloat());
            assertEquals(s, s.sort());
            assertEquals(s, s.squeeze(0));
            assertEquals(s, s.squeeze(new int[] { 0 }));
            assertEquals(m.create(new float[] { 2, 2, 2 }, new Shape(1, 3)), s.tile(3));
            assertEquals(m.create(new float[] { 2, 2, 2 }, new Shape(1, 3)), s.tile(1, 3));
        }
    }

    @Test
    void trainsAnMlp() {
        List<Float> losses = DjlWorkloads.trainMlp(60, Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.02f)).build());
        assertTrue(losses.get(losses.size() - 1) < 0.1f * losses.get(0), "loss " + losses.get(0) + " -> " + losses.get(losses.size() - 1));
    }

    @Test
    void trainsACnnWithBatchNorm() {
        List<Float> losses = DjlWorkloads.trainCnn(30);
        assertTrue(losses.get(losses.size() - 1) < 0.5f * losses.get(0), "loss " + losses.get(0) + " -> " + losses.get(losses.size() - 1));
    }

    @Test
    void masksWithTheContentsAnInternGave() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3));
            NDArray mask = m.create(new boolean[] { true, false, true });
            assertArrayEquals(new float[] { 1, 3, 4, 6 }, a.booleanMask(mask, 1).toFloatArray());
            mask.intern(m.create(new boolean[] { false, true, false }));
            assertArrayEquals(new float[] { 2, 5 }, a.booleanMask(mask, 1).toFloatArray());
            mask.set(java.nio.ByteBuffer.wrap(new byte[] { 0, 0, 1 }));
            assertArrayEquals(new float[] { 3, 6 }, a.booleanMask(mask, 1).toFloatArray());
            // a mask large enough for persistent storage is written in place
            float[] v = new float[UPLOAD];
            v[3] = 3;
            v[5] = 5;
            NDArray wide = m.create(v, new Shape(1, UPLOAD));
            byte[] keep = new byte[UPLOAD];
            keep[3] = 1;
            NDArray large = m.create(java.nio.ByteBuffer.wrap(keep.clone()), new Shape(UPLOAD), DataType.BOOLEAN);
            assertTrue(storage(large).isPersistent());
            assertArrayEquals(new float[] { 3 }, wide.booleanMask(large, 1).toFloatArray());
            keep[3] = 0;
            keep[5] = 1;
            large.set(java.nio.ByteBuffer.wrap(keep));
            assertArrayEquals(new float[] { 5 }, wide.booleanMask(large, 1).toFloatArray());
        }
    }

    @Test
    void trainsAnLstm() {
        List<Float> losses = DjlWorkloads.trainLstm(40);
        assertTrue(losses.get(losses.size() - 1) < 0.5f * losses.get(0), "loss " + losses.get(0) + " -> " + losses.get(losses.size() - 1));
    }

    @Test
    void loadsOnnxModels() throws Exception {
        Path file = Path.of("../jitnn-onnx/src/test/resources/onnx/torch_cnn.onnx");
        OnnxSession direct = OnnxSession.load(file);
        String in = direct.inputNames().get(0);
        float[] image = Tensor.uniform(5, -1, 1, 2, 3, 16, 16).toFloatArray();
        float[] expected = direct.run(Map.of(in, Tensor.of(image, 2, 3, 16, 16))).values().iterator().next().toFloatArray();
        try (Model model = Model.newInstance("cnn")) {
            model.load(file);
            try (Predictor<NDList, NDList> p = model.newPredictor(new NoopTranslator())) {
                NDList out = p.predict(new NDList(model.getNDManager().create(image, new Shape(2, 3, 16, 16))));
                assertArrayEquals(expected, out.head().toFloatArray(), 1e-6f);
            }
        }
    }

    @Test
    void advancedIndexing() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.arange(12f).reshape(3, 4);
            // index arrays broadcast together; a slice keeps its axis
            NDArray rows = m.create(new long[] { 0, 2 });
            assertArrayEquals(new float[] { 0, 1, 2, 3, 8, 9, 10, 11 }, a.get(new NDIndex("{}", rows)).toFloatArray(), 0f);
            NDArray p = a.get(new NDIndex("{}, {}", rows, m.create(new long[] { 1, 3 })));
            assertArrayEquals(new float[] { 1, 11 }, p.toFloatArray(), 0f);
            NDArray q = a.get(new NDIndex(":, {}", m.create(new long[] { 3, 0 })));
            assertEquals(new Shape(3, 2), q.getShape());
            assertArrayEquals(new float[] { 3, 0, 7, 4, 11, 8 }, q.toFloatArray(), 0f);
            // a boolean mask on one axis
            NDArray mask = m.create(new boolean[] { true, false, true, false });
            assertArrayEquals(new float[] { 0, 2, 4, 6, 8, 10 }, a.get(new NDIndex(":, {}", mask)).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 0, 2, 4, 6, 8, 10 }, a.booleanMask(mask, 1).toFloatArray(), 0f);
            // set through an index array
            NDArray b = m.zeros(new Shape(4));
            b.set(m.create(new long[] { 1, 3 }), 5);
            assertArrayEquals(new float[] { 0, 5, 0, 5 }, b.toFloatArray(), 0f);
            NDArray c = m.zeros(new Shape(2, 3));
            c.set(new NDIndex("{}, {}", m.create(new long[] { 0, 1 }), m.create(new long[] { 2, 0 })), m.create(new float[] { 7, 8 }));
            assertArrayEquals(new float[] { 0, 0, 7, 8, 0, 0 }, c.toFloatArray(), 0f);
        }
    }

    @Test
    void shapeOperators() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray a = m.create(new float[] { 1, 2, 3, 4 }, new Shape(2, 2));
            assertArrayEquals(new float[] { 1, 1, 2, 2, 3, 3, 4, 4 }, a.repeat(new Shape(4)).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 6, 7, 0, 1, 2, 3, 4, 5 }, ((JitnnNDArray) m.arange(8f)).roll(new long[] { 2 }, new int[0]).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 4, 5, 6, 7, 0, 1, 2, 3 }, ((JitnnNDArray) m.arange(8f).reshape(2, 4)).roll(new long[] { 1 }, new int[] { 0 }).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 2, 4, 1, 3 }, a.rotate90(1, new int[] { 0, 1 }).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 4, 3, 2, 1 }, a.rotate90(2, new int[] { 0, 1 }).toFloatArray(), 0f);
            NDArray n = m.arange(9f).reshape(3, 3);
            assertArrayEquals(new float[] { 1, 5 }, n.diagonal(1).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 3, 7 }, n.diagonal(-1).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 0, 4, 8, 9, 13, 17, 18, 22, 26 }, m.arange(27f).reshape(3, 3, 3).diagonal(0, 1, 2).toFloatArray(), 0f);
            assertArrayEquals(new float[] { 6, 8 }, m.arange(8f).reshape(2, 2, 2).trace().toFloatArray(), 0f);
            assertArrayEquals(new float[] { 1, 3, -4 }, m.create(new float[] { 1, 2, 5, 1 }).diff(1, 0).toFloatArray(), 0f);
            NDArray padded = m.zeros(new Shape(2, 3)).pad(new Shape(1, 1), 1);
            assertEquals(new Shape(2, 5), padded.getShape());
            assertArrayEquals(new float[] { 1, 0, 0, 0, 1, 1, 0, 0, 0, 1 }, padded.toFloatArray(), 0f);
            NDList u = m.create(new float[] { 3, 1, 2, 3, 1, 2, 1, 3, 2 }, new Shape(3, 3)).unique(0, true, true, true);
            assertArrayEquals(new float[] { 1, 3, 2, 3, 1, 2 }, u.get(0).toFloatArray(), 0f);
            assertArrayEquals(new long[] { 1, 1, 0 }, u.get(1).toLongArray());
            assertArrayEquals(new long[] { 1, 2 }, u.get(2).toLongArray());
        }
    }

    @Test
    void mathOperators() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray v = m.create(new float[] { 1, 3, 2, 5, 4 });
            assertEquals(3f, v.median().getFloat(), 0f);
            assertEquals(1.4f, v.percentile(10).getFloat(), 1e-5f);
            NDArray g = m.create(new float[] { 0.1f, 0.5f, 1, 1.3782f, 0.8f }).gammaln();
            assertArrayEquals(new float[] { 2.2527f, 0.5724f, 0f, -0.1180f, 0.1521f }, g.toFloatArray(), 1e-4f);
            NDArray x = m.create(new float[] { 6, 0 }).xlogy(m.create(new float[] { 3, 3 }));
            assertArrayEquals(new float[] { 6.5917f, 0f }, x.toFloatArray(), 1e-4f);
            NDArray inv = m.create(new float[] { 4, 7, 2, 6 }, new Shape(2, 2)).inverse();
            assertArrayEquals(new float[] { 0.6f, -0.7f, -0.2f, 0.4f }, inv.toFloatArray(), 1e-5f);
            NDArray f = m.create(new float[] { 1, 2, 3, 4, 5 }).fft(5);
            assertEquals(new Shape(5), f.getShape());
            assertArrayEquals(new float[] { 15, 0, -2.5f, 3.440955f }, java.util.Arrays.copyOf(f.real().toFloatArray(), 4), 1e-4f);
            assertArrayEquals(new float[] { 1, 2, 3, 4, 5 }, f.ifft(5).real().get(":, 0").toFloatArray(), 1e-4f);
            assertArrayEquals(new float[] { 1, 2, 3, 4, 5 }, m.create(new float[] { 1, 2, 3, 4, 5 }).rfft(5).irfft(5).toFloatArray(), 1e-4f);
        }
    }

    @Test
    void sparseAndSampling() {
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray csr = m.createCSR(java.nio.FloatBuffer.wrap(new float[] { 7, 8, 9 }), new long[] { 0, 2, 2, 3 }, new long[] { 0, 2, 1 }, new Shape(3, 4));
            assertTrue(csr.isSparse());
            assertArrayEquals(new float[] { 7, 0, 8, 0, 0, 0, 0, 0, 0, 9, 0, 0 }, csr.toDense().toFloatArray(), 0f);
            NDArray mu = m.create(new float[] { 0, 2.5f });
            NDArray normal = m.sampleNormal(mu, m.create(new float[] { 1, 3.7f }), new Shape(200, 200));
            assertEquals(new Shape(2, 200, 200), normal.getShape());
            assertArrayEquals(new float[] { 0, 2.5f }, normal.mean(new int[] { 1, 2 }).toFloatArray(), 0.1f);
            NDArray poisson = m.samplePoisson(m.create(new float[] { 1, 30 }), new Shape(200, 200));
            assertArrayEquals(new float[] { 1, 30 }, poisson.mean(new int[] { 1, 2 }).toFloatArray(), 0.1f);
            NDArray gamma = m.sampleGamma(m.create(new float[] { 0.5f, 2.5f }), m.create(new float[] { 1, 0.7f }), new Shape(200, 200));
            assertArrayEquals(new float[] { 0.5f, 1.75f }, gamma.mean(new int[] { 1, 2 }).toFloatArray(), 0.05f);
        }
    }

    @Test
    void blockOutputsBelongToTheCallsManager() throws Exception {
        Path file = Path.of("../jitnn-onnx/src/test/resources/onnx/torch_cnn.onnx");
        float[] image = Tensor.uniform(5, -1, 1, 2, 3, 16, 16).toFloatArray();
        try (Model model = Model.newInstance("cnn")) {
            model.load(file);
            NDArray out;
            try (NDManager call = model.getNDManager().newSubManager()) {
                out = model.getBlock().forward(new ai.djl.training.ParameterStore(call, false), new NDList(call.create(image, new Shape(2, 3, 16, 16))), false).head();
                // on the model's manager the outputs (and arrays derived from them) stayed open until the model closed
                assertTrue(out.getManager() == call, "output on " + out.getManager());
            }
            assertTrue(out.isReleased());
        }
    }

    @Test
    void joinsHostDataOnTheHost() {
        try (NDManager m = NDManager.newBaseManager()) {
            // DJL's padding batchifier: token ids of different lengths padded with zeros, then stacked
            NDArray a = m.create(new long[] { 1, 2, 3 });
            NDArray b = m.create(new long[] { 4 }).concat(m.zeros(new Shape(2), DataType.INT64));
            NDArray s = NDArrays.stack(new NDList(a, b));
            assertEquals(new Shape(2, 3), s.getShape());
            assertEquals(DataType.INT64, s.getDataType());
            assertArrayEquals(new long[] { 1, 2, 3, 4, 0, 0 }, s.toLongArray());
            assertTrue(((JitnnNDArray) s).tensor().storage().isHostValid());
            NDArray x = m.create(new float[] { 1, 2, 3, 4 }, new Shape(2, 2));
            NDArray y = m.create(new float[] { 5, 6 }, new Shape(2, 1));
            assertArrayEquals(new float[] { 1, 2, 5, 3, 4, 6 }, x.concat(y, 1).toFloatArray());
            assertArrayEquals(new float[] { 1, 2, 3, 4, 1, 2, 3, 4 }, x.concat(x, 0).toFloatArray());
            assertArrayEquals(new float[] { 1, 2, 1, 2, 3, 4, 3, 4 }, NDArrays.stack(new NDList(x, x), 1).toFloatArray());
            assertArrayEquals(new float[] { 1, 1, 2, 2, 3, 3, 4, 4 }, NDArrays.stack(new NDList(x, x), 2).toFloatArray());
        }
    }

    /**
     * Runs {@code body} with a release hook that collects every persistent storage released meanwhile; the hook is
     * unregistered when {@code body} returns or throws, so it neither outlives the test nor keeps storages reachable.
     */
    static java.util.Set<ai.beestream.jitnn.engine.Storage> watchReleases(java.util.function.Consumer<java.util.Set<ai.beestream.jitnn.engine.Storage>> body) {
        java.util.Set<ai.beestream.jitnn.engine.Storage> released = java.util.concurrent.ConcurrentHashMap.newKeySet();
        java.util.function.Consumer<ai.beestream.jitnn.engine.Storage> hook = released::add;
        ai.beestream.jitnn.engine.Storage.onRelease(hook);
        try {
            body.accept(released);
        } finally {
            ai.beestream.jitnn.engine.Storage.removeOnRelease(hook);
        }
        return released;
    }

    /** At least jitnn.djl.persistentBytes (4 MiB) of FP32: created as an upload into persistent storage. */
    static final int UPLOAD = 1 << 20;

    static ai.beestream.jitnn.engine.Storage storage(NDArray a) {
        return ((JitnnNDArray) a).tensor().storage();
    }

    @Test
    void releasesAnUploadWhenItsLastArrayCloses() {
        watchReleases(released -> {
            try (NDManager m = NDManager.newBaseManager()) {
                NDArray upload = m.create(new float[UPLOAD], new Shape(1024, 1024));
                ai.beestream.jitnn.engine.Storage storage = storage(upload);
                assertTrue(storage.isPersistent());
                NDArray view = upload.reshape(UPLOAD);
                upload.close();
                assertTrue(!released.contains(storage), "released while a view of it is open");
                view.close();
                assertTrue(released.contains(storage), "not released when its last array closed");
            }
        });
    }

    @Test
    void newContentsMoveTheCountToTheirUpload() {
        watchReleases(released -> {
            try (NDManager m = NDManager.newBaseManager()) {
                NDArray a = m.create(new float[UPLOAD], new Shape(1024, 1024));
                ai.beestream.jitnn.engine.Storage first = storage(a);
                NDArray b = m.create(new float[UPLOAD], new Shape(1024, 1024));
                ai.beestream.jitnn.engine.Storage second = storage(b);
                // intern closes the array it takes the contents from
                a.intern(b);
                assertTrue(b.isReleased());
                assertTrue(released.contains(first), "the replaced upload is not released");
                assertTrue(!released.contains(second), "released while the array that took it is open");
                a.close();
                assertTrue(released.contains(second), "not released when its last array closed");
                // an array without an upload takes the one its new contents are in
                JitnnNDArray c = (JitnnNDArray) m.create(new float[UPLOAD], new Shape(1024, 1024));
                c.replace(c.same(c.tensor().add(1)));
                float[] values = new float[UPLOAD];
                values[7] = 7;
                c.set(java.nio.FloatBuffer.wrap(values));
                ai.beestream.jitnn.engine.Storage third = storage(c);
                assertTrue(third.isPersistent());
                assertTrue(!released.contains(third), "released while the array set to it is open");
                assertArrayEquals(values, c.toFloatArray());
                c.close();
                assertTrue(released.contains(third), "not released when the array set to it closed");
                // large samples are uploads too
                NDArray n = m.sampleNormal(m.create(new float[] { 0 }), m.create(new float[] { 1 }), new Shape(1024, 1024));
                ai.beestream.jitnn.engine.Storage sample = storage(n);
                assertTrue(sample.isPersistent());
                n.close();
                assertTrue(released.contains(sample), "a large sample is not released");
            }
        });
    }

    @Test
    void releaseWatchesEndWithTheirTest() {
        java.util.Set<ai.beestream.jitnn.engine.Storage> released = watchReleases(r -> { });
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray upload = m.create(new float[UPLOAD], new Shape(1024, 1024));
            ai.beestream.jitnn.engine.Storage storage = storage(upload);
            upload.close();
            // a hook left registered would keep collecting (and holding) every storage released after its test
            assertTrue(!released.contains(storage), "a finished watch still saw a release");
        }
    }

    @Test
    void concurrentClosesKeepAViewsUpload() throws Exception {
        java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(2);
        try {
            watchReleases(released -> {
                try (NDManager m = NDManager.newBaseManager()) {
                    for (int i = 0; i < 5000; i++) {
                        NDArray upload = m.create(new float[UPLOAD], new Shape(1024, 1024));
                        ai.beestream.jitnn.engine.Storage storage = storage(upload);
                        NDArray view = upload.reshape(UPLOAD);
                        java.util.concurrent.CyclicBarrier start = new java.util.concurrent.CyclicBarrier(2);
                        java.util.concurrent.Callable<Void> close = () -> {
                            start.await();
                            upload.close();
                            return null;
                        };
                        try {
                            for (java.util.concurrent.Future<Void> f : pool.invokeAll(List.of(close, close))) {
                                f.get();
                            }
                        } catch (Exception e) {
                            throw new AssertionError(e);
                        }
                        // two closes of one array count once: the view still holds the upload
                        assertTrue(!released.contains(storage), "released while a view of it is open, round " + i);
                        view.close();
                        assertTrue(released.contains(storage), "not released when its last array closed, round " + i);
                        // the watch holds what it saw: let each round's 4 MiB go
                        released.clear();
                    }
                }
            });
        } finally {
            pool.shutdownNow();
        }
    }

    /** An ONNX model with one Identity node from a float input of {@code dims} to its output. */
    static Path identityModel(Path dir, long... dims) throws java.io.IOException {
        java.io.ByteArrayOutputStream shape = new java.io.ByteArrayOutputStream();
        for (long d : dims) {
            field(shape, 1, varint(1, d));
        }
        byte[] tensorType = concat(varint(1, 1), field(2, shape.toByteArray()));
        byte[] type = field(1, tensorType);
        byte[] in = concat(field(1, "x".getBytes()), field(2, type));
        byte[] out = concat(field(1, "y".getBytes()), field(2, type));
        byte[] node = concat(field(1, "x".getBytes()), field(2, "y".getBytes()), field(3, "id".getBytes()), field(4, "Identity".getBytes()));
        byte[] graph = concat(field(1, node), field(2, "identity".getBytes()), field(11, in), field(12, out));
        byte[] model = concat(varint(1, 8), field(7, graph), field(8, concat(field(1, new byte[0]), varint(2, 13))));
        Path file = dir.resolve("identity.onnx");
        java.nio.file.Files.write(file, model);
        return file;
    }

    private static void field(java.io.ByteArrayOutputStream o, int number, byte[] value) {
        o.writeBytes(field(number, value));
    }

    private static byte[] field(int number, byte[] value) {
        return concat(raw((long) number << 3 | 2), raw(value.length), value);
    }

    private static byte[] varint(int number, long value) {
        return concat(raw((long) number << 3), raw(value));
    }

    private static byte[] raw(long v) {
        java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
        while ((v & ~0x7FL) != 0) {
            o.write((int) (v & 0x7F) | 0x80);
            v >>>= 7;
        }
        o.write((int) v);
        return o.toByteArray();
    }

    private static byte[] concat(byte[]... parts) {
        java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
        for (byte[] p : parts) {
            o.writeBytes(p);
        }
        return o.toByteArray();
    }

    @Test
    void identityOutputKeepsItsInputsUpload(@org.junit.jupiter.api.io.TempDir Path dir) throws Exception {
        Path file = identityModel(dir, 1024, 1024);
        float[] image = Tensor.uniform(7, -1, 1, 1024, 1024).toFloatArray();
        watchReleases(released -> {
            try (Model model = Model.newInstance("identity")) {
                model.load(file);
                try (NDManager call = model.getNDManager().newSubManager()) {
                    NDArray in = call.create(image, new Shape(1024, 1024));
                    ai.beestream.jitnn.engine.Storage storage = storage(in);
                    assertTrue(storage.isPersistent());
                    NDArray out = model.getBlock().forward(new ai.djl.training.ParameterStore(call, false), new NDList(in), false).head();
                    // ONNX Identity returns its input: the output reads the input's upload
                    assertTrue(storage(out) == storage, "the output does not share the input's storage");
                    in.close();
                    assertTrue(!released.contains(storage), "released while the Identity output is open");
                    assertArrayEquals(image, out.toFloatArray());
                    out.close();
                    assertTrue(released.contains(storage), "not released when the output closed");
                }
            } catch (Exception e) {
                throw new AssertionError(e);
            }
        });
    }

    @Test
    void resizesLikePyTorch() {
        // PyTorch's antialiased bilinear interpolation, computed directly (not separably) in double
        List<Float> got = DjlWorkloads.resizeImages();
        int[][] cases = { { 37, 53, 11, 17 }, { 5, 7, 13, 9 } };
        int k = 0;
        for (int[] c : cases) {
            float[] x = DjlWorkloads.resizeInput(c[0] * c[1] * 3, 1f);
            for (double e : resizeReference(x, 1, c[0], c[1], c[2], c[3])) {
                assertEquals(e, got.get(k++), 1e-5, "float resize " + java.util.Arrays.toString(c));
            }
        }
        float[] v = DjlWorkloads.resizeInput(2 * 41 * 29 * 3, 255f);
        float[] px = new float[v.length];
        for (int i = 0; i < v.length; i++) {
            px[i] = (int) v[i];
        }
        int off = 0;
        for (double e : resizeReference(px, 2, 41, 29, 12, 8)) {
            float g = got.get(k++);
            assertEquals(Math.floor(g), g, "uint8 output is an integer");
            assertTrue(Math.abs(e - g) < 1 + 1e-4, "uint8 resize " + e + " vs " + g);
            off += (int) Math.floor(e + 1e-9) != (int) g ? 1 : 0;
        }
        assertTrue(off <= 2 * 12 * 8 * 3 / 100, off + " uint8 values off by one");
        assertEquals(got.size(), k);
    }

    private static double[] resizeReference(float[] x, int n, int h, int w, int oh, int ow) {
        double[] out = new double[n * oh * ow * 3];
        for (int b = 0; b < n; b++) {
            for (int i = 0; i < oh; i++) {
                double[] wy = taps(h, oh, i);
                for (int j = 0; j < ow; j++) {
                    double[] wx = taps(w, ow, j);
                    for (int ch = 0; ch < 3; ch++) {
                        double acc = 0;
                        for (int r = 0; r < h; r++) {
                            for (int q = 0; q < w; q++) {
                                acc += wy[r] * wx[q] * x[((b * h + r) * w + q) * 3 + ch];
                            }
                        }
                        out[((b * oh + i) * ow + j) * 3 + ch] = acc;
                    }
                }
            }
        }
        return out;
    }

    /** The weight of every input index for output index i (PyTorch's _compute_indices_weights_aa, triangle filter). */
    private static double[] taps(int in, int out, int i) {
        double scale = (double) in / out, support = Math.max(scale, 1), inv = scale >= 1 ? 1 / scale : 1;
        double center = scale * (i + 0.5);
        int lo = Math.max((int) (center - support + 0.5), 0), hi = Math.min((int) (center + support + 0.5), in);
        double[] wt = new double[in];
        double total = 0;
        for (int j = lo; j < hi; j++) {
            double d = Math.abs((j - center + 0.5) * inv);
            wt[j] = d < 1 ? 1 - d : 0;
            total += wt[j];
        }
        for (int j = 0; j < in; j++) {
            wt[j] = total != 0 ? wt[j] / total : 0;
        }
        return wt;
    }
}
