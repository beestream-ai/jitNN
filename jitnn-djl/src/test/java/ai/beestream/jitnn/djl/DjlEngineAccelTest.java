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

import java.util.List;
import java.util.function.Supplier;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/** DJL training programs on a TornadoVM device, step by step against the host reference. */
class DjlEngineAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    private static void same(String what, Supplier<List<Float>> program, double tol) {
        List<Float> expected = JitnnRuntime.with(Backend.REFERENCE, program);
        List<Float> actual = JitnnRuntime.with(Backend.TORNADO, program);
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            double e = expected.get(i);
            double a = actual.get(i);
            assertEquals(e, a, tol * Math.max(1, Math.abs(e)), what + " loss at step " + i + ": " + expected + " vs " + actual);
        }
        System.out.println("[djl] " + what + " losses " + actual.get(0) + " -> " + actual.get(actual.size() - 1));
    }

    @Test
    void mlpAdam() {
        same("MLP Adam", () -> DjlWorkloads.trainMlp(30, Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.02f)).build()), 1e-3);
    }

    @Test
    void mlpSgd() {
        same("MLP SGD", () -> DjlWorkloads.trainMlp(30, Optimizer.sgd().setLearningRateTracker(Tracker.fixed(0.1f)).build()), 1e-3);
    }

    @Test
    void cnnBatchNorm() {
        same("CNN BatchNorm", () -> DjlWorkloads.trainCnn(20), 2e-3);
    }

    @Test
    void lstm() {
        same("LSTM", () -> DjlWorkloads.trainLstm(20), 2e-3);
    }

    /** Resizes {@code images} images of one size, as a Predictor does for a batch, and stacks them afterwards. */
    private static List<Float> resizedBatch(int images, boolean bytes, boolean toTensor) {
        List<Float> out = new java.util.ArrayList<>();
        try (NDManager m = NDManager.newBaseManager()) {
            NDList all = new NDList();
            for (int k = 0; k < images; k++) {
                float[] v = DjlWorkloads.resizeInput(24 * 20 * 3, 60f * (k + 1));
                byte[] px = new byte[v.length];
                for (int i = 0; i < px.length; i++) {
                    px[i] = (byte) (int) v[i];
                }
                Shape shape = new Shape(24, 20, 3);
                NDArray img = bytes ? m.create(java.nio.ByteBuffer.wrap(px), shape, DataType.UINT8) : m.create(v, shape);
                NDArray r = ai.djl.modality.cv.util.NDImageUtils.resize(img, 10, 12, ai.djl.modality.cv.Image.Interpolation.BILINEAR);
                all.add(toTensor ? ai.djl.modality.cv.util.NDImageUtils.toTensor(r) : r);
            }
            for (float x : NDArrays.stack(all).toType(DataType.FLOAT32, false).toFloatArray()) {
                out.add(x);
            }
        }
        return out;
    }

    @Test
    void resizesABatchOfEqualSizesBeforeStacking() {
        for (boolean bytes : new boolean[] { false, true }) {
            for (boolean toTensor : new boolean[] { false, true }) {
                String what = (bytes ? "UINT8" : "FP32") + (toTensor ? " with ToTensor" : "");
                List<Float> expected = JitnnRuntime.with(Backend.REFERENCE, () -> resizedBatch(4, bytes, toTensor));
                List<Float> actual = JitnnRuntime.with(Backend.TORNADO, () -> resizedBatch(4, bytes, toTensor));
                assertEquals(expected.size(), actual.size());
                // uint8 outputs truncate, so FP32 rounding near an integer may move a value by one
                double tol = !bytes ? 1e-3 : toTensor ? 1.01 / 255 : 1.0;
                for (int i = 0; i < expected.size(); i++) {
                    assertEquals(expected.get(i), actual.get(i), tol, what + " value " + i);
                }
            }
        }
    }

    @Test
    void aSizeThatComesBackAfterEvictionReusesItsPlan() {
        int max = JitnnNDArrayEx.TAPS_MAX;
        JitnnNDArrayEx.TAPS_MAX = 4;
        try {
            JitnnRuntime.with(Backend.TORNADO, () -> {
                try (NDManager m = NDManager.newBaseManager()) {
                    java.util.function.IntFunction<float[]> resize = h -> ai.djl.modality.cv.util.NDImageUtils
                            .resize(m.create(DjlWorkloads.resizeInput(h * 31 * 3, 1f), new Shape(h, 31, 3)), 9, 9, ai.djl.modality.cv.Image.Interpolation.BILINEAR).toFloatArray();
                    float[] first = resize.apply(33);
                    for (int h = 34; h < 44; h++) {
                        resize.apply(h);
                    }
                    long[] before = JitnnRuntime.planStats();
                    assertArrayEquals(first, resize.apply(33), 0f);
                    long[] after = JitnnRuntime.planStats();
                    assertEquals(before[0], after[0], "plans compiled");
                    assertEquals(before[2] + 1, after[2], "plans bound to new matrices");
                }
                return null;
            });
        } finally {
            JitnnNDArrayEx.TAPS_MAX = max;
        }
    }

    @Test
    void joinsHostDataOnTheHost() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            try (NDManager m = NDManager.newBaseManager()) {
                NDArray padded = m.create(new long[] { 4 }).concat(m.zeros(new Shape(2), DataType.INT64));
                NDArray s = NDArrays.stack(new NDList(m.create(new long[] { 1, 2, 3 }), padded));
                // traced, the plan's key would hold both lengths: a new plan for every batch of new lengths
                assertTrue(((JitnnNDArray) s).tensor().storage().isHostValid());
                assertArrayEquals(new long[] { 1, 2, 3, 4, 0, 0 }, s.toLongArray());
            }
            return null;
        });
    }

    @Test
    void hostIndicesConvertOnTheHost() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            float[] ids = { 101, 2023, -3, 0, 7, 16777215 };
            ai.beestream.jitnn.Tensor host = ai.beestream.jitnn.Tensor.of(ids, 2, 3);
            ai.beestream.jitnn.Tensor i = JitnnNDArray.ints(host);
            // token ids a translator created: converted without a plan, so reading them back needs no sync
            assertEquals(ai.beestream.jitnn.DType.I32, i.dtype());
            assertTrue(i.storage().isHostValid());
            assertArrayEquals(new int[] { 2, 3 }, i.shape().dims());
            assertArrayEquals(new int[] { 101, 2023, -3, 0, 7, 16777215 }, i.toIntArray());
            // device data (pending operators) still converts on the device, to the same values
            ai.beestream.jitnn.Tensor lazy = JitnnNDArray.ints(ai.beestream.jitnn.Tensor.of(ids, 2, 3).mul(1f));
            assertArrayEquals(new int[] { 101, 2023, -3, 0, 7, 16777215 }, lazy.toIntArray());
            return null;
        });
    }

    @Test
    void identityOutputOutlivesItsInput(@org.junit.jupiter.api.io.TempDir java.nio.file.Path dir) throws Exception {
        java.nio.file.Path file = DjlEngineTest.identityModel(dir, 1024, 1024);
        float[] image = ai.beestream.jitnn.Tensor.uniform(7, -1, 1, 1024, 1024).toFloatArray();
        JitnnRuntime.with(Backend.TORNADO, () -> {
            try (ai.djl.Model model = ai.djl.Model.newInstance("identity")) {
                model.load(file);
                try (NDManager call = model.getNDManager().newSubManager()) {
                    NDArray in = call.create(image, new Shape(1024, 1024));
                    NDArray out = model.getBlock().forward(new ai.djl.training.ParameterStore(call, false), new NDList(in), false).head();
                    in.close();
                    // a device operation on the output: it read a released persistent storage when the input closed first
                    float[] plusOne = out.add(1f).toFloatArray();
                    for (int i = 0; i < image.length; i++) {
                        assertEquals(image[i] + 1f, plusOne[i], 0f);
                    }
                }
            } catch (Exception e) {
                throw new AssertionError(e);
            }
            return null;
        });
    }

    @Test
    void ssdOutputReadsWithoutRoundTrips() {
        List<Float> expected = JitnnRuntime.with(Backend.REFERENCE, () -> DjlWorkloads.ssdReads(null));
        long[] transfers = new long[6];
        List<Float> actual = JitnnRuntime.with(Backend.TORNADO, () -> DjlWorkloads.ssdReads(transfers));
        assertEquals(expected, actual);
        assertTrue(actual.size() >= 6 * 10, actual.size() + " values read");
        // the second filter, the transpose and every row read work on data the mask's read already brought to the
        // host: nothing goes back to the device and nothing more is read from it, save the filtered array's one fetch
        assertEquals(0, transfers[2] + transfers[4], "uploads " + java.util.Arrays.toString(transfers));
        assertTrue(transfers[0] <= 1, "fetches " + java.util.Arrays.toString(transfers));
    }

    @Test
    void masksOnTheHostOnlyThisThreadsResult() throws Exception {
        // a plan output synced on another thread stays lazy here and reads the right values; the same output masked
        // on the thread that synced it is selected on the host
        java.util.concurrent.ExecutorService other = java.util.concurrent.Executors.newSingleThreadExecutor();
        try (NDManager m = NDManager.newBaseManager()) {
            NDArray mask = m.create(new boolean[] { true, false, true });
            other.submit(() -> JitnnRuntime.setBackend(Backend.TORNADO)).get();
            JitnnNDArray y = (JitnnNDArray) other.submit(() -> {
                NDArray v = m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3)).mul(2f);
                assertEquals(42f, v.sum().getFloat());
                return v;
            }).get();
            assertTrue(!y.tensor().storage().isHostValid(), "computed by the plan, not fetched");
            float[] read = JitnnRuntime.with(Backend.TORNADO, () -> {
                NDArray r = y.booleanMask(mask, 1);
                assertTrue(!((JitnnNDArray) r).tensor().storage().isHostValid(), "another thread's result: lazy");
                return r.toFloatArray();
            });
            assertArrayEquals(new float[] { 2, 6, 8, 12 }, read);
            NDArray own = other.submit(() -> y.booleanMask(mask, 1)).get();
            assertTrue(((JitnnNDArray) own).tensor().storage().isHostValid(), "the syncing thread's result: on the host");
            assertArrayEquals(new float[] { 2, 6, 8, 12 }, own.toFloatArray());
        } finally {
            other.shutdown();
        }
    }

    @Test
    void maskOfAnOutputReusedMeanwhileStaysLazy() {
        // this thread's result, whose plan buffer a later execution then reused (as another thread running the same
        // plan does): the host path does not throw but stays lazy, and reading the selection reports the data as gone
        JitnnRuntime.with(Backend.TORNADO, () -> {
            try (NDManager m = NDManager.newBaseManager()) {
                JitnnNDArray y = (JitnnNDArray) m.create(new float[] { 1, 2, 3, 4, 5, 6 }, new Shape(2, 3)).mul(2f);
                assertEquals(42f, y.sum().getFloat());
                assertTrue(y.tensor().storage().isSyncedHere() && !y.tensor().storage().isHostValid(), "synced here, not fetched");
                ai.beestream.jitnn.engine.StorageRaceHooks.rebind(y.tensor());
                NDArray r = y.booleanMask(m.create(new boolean[] { true, false, true }), 1);
                assertTrue(!((JitnnNDArray) r).tensor().storage().isHostValid(), "lazy");
                RuntimeException gone = org.junit.jupiter.api.Assertions.assertThrows(RuntimeException.class, r::toFloatArray);
                StringBuilder causes = new StringBuilder();
                for (Throwable c = gone; c != null; c = c.getCause()) {
                    causes.append(c).append(" / ");
                }
                assertTrue(causes.toString().contains("gone") || causes.toString().contains("reused"), causes.toString());
            }
            return null;
        });
    }

    @Test
    void packedBytesUnpackAndPackInOneKernelEach() {
        for (int count : new int[] { 16, 1001, 4096 }) {
            Object[] d = DjlEngineTest.randomPackedBytes(count, count);
            int[] words = (int[]) d[0];
            for (boolean signed : new boolean[] { false, true }) {
                java.util.function.Supplier<float[]> unpack = () -> PackedBytes.unpack(ai.beestream.jitnn.Tensor.of(words, words.length), count, signed, new int[] { count }).toFloatArray();
                long[] k0 = JitnnRuntime.trafficStats();
                float[] dev = JitnnRuntime.with(Backend.TORNADO, unpack);
                long[] k1 = JitnnRuntime.trafficStats();
                assertArrayEquals((float[]) d[signed ? 2 : 1], dev, count + (signed ? " INT8" : " UINT8"));
                assertArrayEquals(JitnnRuntime.with(Backend.REFERENCE, unpack), dev);
                assertEquals(1, k1[0] - k0[0], "plans");
                assertEquals(1, k1[1] - k0[1], "kernels of the unpack plan");
            }
            if (count % 4 == 0) {
                // unpack then pack in one plan: two kernels, the words back
                long[] k0 = JitnnRuntime.trafficStats();
                int[] back = JitnnRuntime.with(Backend.TORNADO,
                        () -> PackedBytes.pack(PackedBytes.unpack(ai.beestream.jitnn.Tensor.of(words, words.length), count, false, new int[] { count / 4, 4 })).toIntArray());
                long[] k1 = JitnnRuntime.trafficStats();
                assertArrayEquals(words, back);
                assertEquals(2, k1[1] - k0[1], "kernels of the unpack and pack plan");
            }
        }
    }

    @Test
    void packedBytesEdgeValuesAndPackOnDevice() {
        ai.beestream.jitnn.Tensor w = ai.beestream.jitnn.Tensor.of(DjlEngineTest.edgeWords(), 2);
        for (boolean signed : new boolean[] { false, true }) {
            float[] dev = JitnnRuntime.with(Backend.TORNADO, () -> PackedBytes.unpack(w, 6, signed, new int[] { 6 }).toFloatArray());
            assertArrayEquals(signed ? DjlEngineTest.EDGE_SIGNED : DjlEngineTest.EDGE_UNSIGNED, dev, signed ? "INT8" : "UINT8");
        }
        float[] v = { 0, 1, 127, 128, 255, 128, 1, 0 };
        int[] expect = { 0 | (1 << 8) | (127 << 16) | (128 << 24), 255 | (128 << 8) | (1 << 16) };
        assertArrayEquals(expect, JitnnRuntime.with(Backend.TORNADO, () -> PackedBytes.pack(ai.beestream.jitnn.Tensor.of(v, 8)).toIntArray()));
    }

    @Test
    void packedBytesUploadOneBytePerValue() {
        byte[] px = new byte[48 * 64 * 3];
        float[] f = new float[px.length];
        float[] v = DjlWorkloads.resizeInput(px.length, 256f);
        for (int i = 0; i < px.length; i++) {
            px[i] = (byte) (int) v[i];
            f[i] = px[i] & 0xFF;
        }
        // the same UINT8 image packed (bytes) and unpacked (FP32 retagged), on the same backend: the same FP32 bits
        java.util.function.Function<Boolean, List<Float>> program = packed -> {
            try (NDManager m = NDManager.newBaseManager()) {
                NDArray img = packed ? m.create(java.nio.ByteBuffer.wrap(px), new Shape(48, 64, 3), DataType.UINT8)
                        : m.create(f, new Shape(48, 64, 3)).toType(DataType.UINT8, false);
                assertEquals(packed, ((JitnnNDArray) img).packed() != null);
                List<Float> out = new java.util.ArrayList<>();
                for (float x : img.div(255.0).sum(new int[] { 2 }).toFloatArray()) {
                    out.add(x);
                }
                // 30 x 20 x 3 outputs (a multiple of 4) stay packed; 31 x 21 x 3 = 1,953 do not and are unpacked
                for (int[] size : new int[][] { { 30, 20 }, { 31, 21 } }) {
                    NDArray r = ai.djl.modality.cv.util.NDImageUtils.resize(img, size[0], size[1], ai.djl.modality.cv.Image.Interpolation.BILINEAR);
                    assertEquals(packed && size[0] * size[1] * 3 % 4 == 0, ((JitnnNDArray) r).packed() != null, java.util.Arrays.toString(size));
                    assertEquals(DataType.UINT8, r.getDataType());
                    for (float x : r.toType(DataType.FLOAT32, false).div(255.0).toFloatArray()) {
                        out.add(x);
                    }
                }
                return out;
            }
        };
        long[] t0 = JitnnRuntime.transferStats();
        List<Float> unpacked = JitnnRuntime.with(Backend.TORNADO, () -> program.apply(false));
        long[] t1 = JitnnRuntime.transferStats();
        List<Float> packed = JitnnRuntime.with(Backend.TORNADO, () -> program.apply(true));
        long[] t2 = JitnnRuntime.transferStats();
        assertEquals(unpacked.size(), packed.size());
        assertEquals(48 * 64 + 30 * 20 * 3 + 31 * 21 * 3, packed.size());
        for (int i = 0; i < unpacked.size(); i++) {
            assertEquals(Float.floatToRawIntBits(unpacked.get(i)), Float.floatToRawIntBits(packed.get(i)), "value " + i);
        }
        // the packed image goes up as 48 * 64 * 3 / 4 words per plan (three plans), the unpacked one as one FP32 per value
        long packedElements = t2[5] - t1[5];
        long unpackedElements = t1[5] - t0[5];
        assertTrue(unpackedElements >= 3L * px.length, unpackedElements + " input elements uploaded unpacked");
        // (both runs upload the same resize constants besides the image)
        assertTrue(2 * packedElements < unpackedElements, packedElements + " input elements uploaded packed, " + unpackedElements + " unpacked");
    }

    @Test
    void resizeLikePyTorch() {
        List<Float> expected = JitnnRuntime.with(Backend.REFERENCE, DjlWorkloads::resizeImages);
        List<Float> actual = JitnnRuntime.with(Backend.TORNADO, DjlWorkloads::resizeImages);
        assertEquals(expected.size(), actual.size());
        int flips = 0;
        for (int i = 0; i < expected.size(); i++) {
            double d = Math.abs(expected.get(i) - actual.get(i));
            // uint8 outputs truncate, so FP32 rounding near an integer may move a value by one
            if (d > 1e-4 * Math.max(1, Math.abs(expected.get(i)))) {
                assertEquals(1.0, d, 1e-6, "resize value " + i);
                flips++;
            }
        }
        org.junit.jupiter.api.Assertions.assertTrue(flips <= expected.size() / 100, flips + " values off by one");
    }
}
