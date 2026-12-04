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
}
