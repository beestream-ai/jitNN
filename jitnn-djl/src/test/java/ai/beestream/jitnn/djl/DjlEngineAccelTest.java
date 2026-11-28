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
