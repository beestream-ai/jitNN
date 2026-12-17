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
}
