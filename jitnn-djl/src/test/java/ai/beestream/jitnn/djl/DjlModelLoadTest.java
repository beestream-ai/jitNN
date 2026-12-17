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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import ai.djl.MalformedModelException;
import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.translate.NoopTranslator;

import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxSession;
import ai.beestream.jitnn.tf.TfModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@code Model.load} on jitNN: the formats it reads, streams, and the errors for the formats it does not. */
class DjlModelLoadTest {

    /** The repository root, found from this module's compiled test classes, whatever the working directory. */
    private static final Path ROOT = root();
    private static final Path ONNX = ROOT.resolve("jitnn-onnx/src/test/resources/onnx/torch_cnn.onnx");
    private static final Path TF = ROOT.resolve("jitnn-tf/src/test/resources/tf");

    @TempDir
    Path tmp;

    @Test
    void loadsOnnxFromAStream() throws Exception {
        OnnxSession direct = OnnxSession.load(ONNX);
        float[] image = Tensor.uniform(5, -1, 1, 2, 3, 16, 16).toFloatArray();
        float[] expected = direct.run(Map.of(direct.inputNames().get(0), Tensor.of(image, 2, 3, 16, 16))).values().iterator().next().toFloatArray();
        try (Model model = Model.newInstance("cnn"); InputStream in = Files.newInputStream(ONNX)) {
            model.load(in);
            assertArrayEquals(expected, predict(model, image, new Shape(2, 3, 16, 16)), 1e-6f);
        }
    }

    @Test
    void loadsDjlParametersFromAStream() throws Exception {
        float[] saved;
        try (Model model = Model.newInstance("mlp")) {
            Block block = mlp();
            block.initialize(model.getNDManager(), DataType.FLOAT32, new Shape(2, 3));
            model.setBlock(block);
            saved = block.getParameters().get(0).getValue().getArray().toFloatArray();
            model.save(tmp, "mlp");
        }
        try (Model model = Model.newInstance("mlp"); InputStream in = Files.newInputStream(tmp.resolve("mlp-0000.params"))) {
            Block block = mlp();
            block.initialize(model.getNDManager(), DataType.FLOAT32, new Shape(2, 3));
            model.setBlock(block);
            model.load(in);
            assertArrayEquals(saved, block.getParameters().get(0).getValue().getArray().toFloatArray());
        }
    }

    @Test
    void loadsATensorFlowSavedModel() throws Exception {
        Path dir = TF.resolve("mlp");
        float[] x = Tensor.uniform(7, -1, 1, 3, 12).toFloatArray();
        float[] expected;
        try (TfModel direct = TfModel.load(dir)) {
            expected = direct.run(Map.of(direct.inputNames().get(0), Tensor.of(x, 3, 12))).values().iterator().next().toFloatArray();
        }
        try (Model model = Model.newInstance("tf")) {
            model.load(dir);
            assertTrue(model.getBlock() instanceof JitnnSymbolBlock);
            assertArrayEquals(expected, predict(model, x, new Shape(3, 12)), 1e-5f);
        }
    }

    @Test
    void loadsAFrozenGraphDef() throws Exception {
        Path file = TF.resolve("mlp_frozen.pb");
        float[] x = Tensor.uniform(8, -1, 1, 3, 12).toFloatArray();
        float[] expected;
        try (TfModel direct = TfModel.load(file)) {
            expected = direct.run(Map.of(direct.inputNames().get(0), Tensor.of(x, 3, 12))).values().iterator().next().toFloatArray();
        }
        try (Model model = Model.newInstance("frozen")) {
            model.load(file);
            assertArrayEquals(expected, predict(model, x, new Shape(3, 12)), 1e-5f);
        }
        Files.copy(file, tmp.resolve("frozen.pb"));
        try (Model model = Model.newInstance("frozen")) {
            model.load(tmp);
            assertArrayEquals(expected, predict(model, x, new Shape(3, 12)), 1e-5f);
        }
    }

    @Test
    void namesTheOnnxExportForTorchScript() throws IOException {
        Files.write(tmp.resolve("resnet18.pt"), new byte[16]);
        Files.writeString(tmp.resolve("synset.txt"), "cat\n");
        try (Model model = Model.newInstance("resnet")) {
            UnsupportedOperationException e = assertThrows(UnsupportedOperationException.class, () -> model.load(tmp));
            assertTrue(e.getMessage().contains("torch.onnx.export"), e.getMessage());
        }
    }

    @Test
    void namesTheOnnxExportForMxnet() throws IOException {
        Files.writeString(tmp.resolve("resnet-symbol.json"), "{}");
        Files.write(tmp.resolve("resnet-0000.params"), new byte[16]);
        try (Model model = Model.newInstance("resnet")) {
            UnsupportedOperationException e = assertThrows(UnsupportedOperationException.class, () -> model.load(tmp));
            assertTrue(e.getMessage().contains("ONNX"), e.getMessage());
        }
    }

    @Test
    void rejectsGguf() throws IOException {
        Path file = tmp.resolve("model.gguf");
        Files.write(file, new byte[16]);
        try (Model model = Model.newInstance("llm")) {
            UnsupportedOperationException e = assertThrows(UnsupportedOperationException.class, () -> model.load(file));
            assertTrue(e.getMessage().contains("GGUF"), e.getMessage());
        }
    }

    @Test
    void djlParametersNeedABlock() throws Exception {
        try (Model model = Model.newInstance("mlp")) {
            Block block = mlp();
            block.initialize(model.getNDManager(), DataType.FLOAT32, new Shape(2, 3));
            model.setBlock(block);
            model.save(tmp, "mlp");
        }
        try (Model model = Model.newInstance("mlp")) {
            IOException e = assertThrows(IOException.class, () -> model.load(tmp));
            assertTrue(e.getMessage().contains("block"), e.getMessage());
        }
        try (Model model = Model.newInstance("mlp"); InputStream in = Files.newInputStream(tmp.resolve("mlp-0000.params"))) {
            assertThrows(MalformedModelException.class, () -> model.load(in));
        }
        try (Model model = Model.newInstance("mlp")) {
            model.setBlock(mlp());
            assertThrows(MalformedModelException.class, () -> model.load(new ByteArrayInputStream(new byte[] { 1, 2, 3, 4, 5 })));
        }
    }

    @Test
    void anEmptyDirectorySaysWhatLoads() {
        try (Model model = Model.newInstance("none")) {
            IOException e = assertThrows(IOException.class, () -> model.load(tmp));
            assertTrue(e.getMessage().contains("SavedModel"), e.getMessage());
        }
    }

    @Test
    void loadsAFrozenGraphDefFromAStream() throws Exception {
        Path file = TF.resolve("mlp_frozen.pb");
        float[] x = Tensor.uniform(9, -1, 1, 3, 12).toFloatArray();
        float[] expected;
        try (TfModel direct = TfModel.load(file)) {
            expected = direct.run(Map.of(direct.inputNames().get(0), Tensor.of(x, 3, 12))).values().iterator().next().toFloatArray();
        }
        try (Model model = Model.newInstance("frozen"); InputStream in = Files.newInputStream(file)) {
            model.load(in);
            assertArrayEquals(expected, predict(model, x, new Shape(3, 12)), 1e-5f);
        }
    }

    @Test
    void anUnknownStreamSaysWhatLoads() {
        try (Model model = Model.newInstance("junk")) {
            MalformedModelException e = assertThrows(MalformedModelException.class,
                    () -> model.load(new ByteArrayInputStream(new byte[] { 0x0a, 0x7f, 1, 2, 3 })));
            assertTrue(e.getMessage().contains("GraphDef"), e.getMessage());
        }
    }

    @Test
    void aSavedModelNextToOnnxFilesIsAmbiguous() throws IOException {
        Files.write(tmp.resolve("saved_model.pb"), new byte[16]);
        Files.write(tmp.resolve("exported.onnx"), new byte[16]);
        try (Model model = Model.newInstance("classifier")) {
            IOException e = assertThrows(IOException.class, () -> model.load(tmp));
            assertTrue(e.getMessage().contains("saved_model.pb") && e.getMessage().contains("exported.onnx"), e.getMessage());
        }
    }

    private static Path root() {
        try {
            Path dir = Path.of(DjlModelLoadTest.class.getProtectionDomain().getCodeSource().getLocation().toURI()).toAbsolutePath();
            while (dir != null && !Files.isDirectory(dir.resolve("jitnn-tf"))) {
                dir = dir.getParent();
            }
            if (dir == null) {
                throw new IllegalStateException("cannot find the repository root above " + DjlModelLoadTest.class.getProtectionDomain().getCodeSource());
            }
            return dir;
        } catch (java.net.URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }

    private static Block mlp() {
        SequentialBlock block = new SequentialBlock();
        block.add(Linear.builder().setUnits(4).build());
        return block;
    }

    private static float[] predict(Model model, float[] x, Shape shape) throws Exception {
        try (Predictor<NDList, NDList> p = model.newPredictor(new NoopTranslator())) {
            NDManager m = model.getNDManager();
            NDList out = p.predict(new NDList(m.create(x, shape)));
            assertEquals(1, out.size());
            return out.head().toFloatArray();
        }
    }
}
