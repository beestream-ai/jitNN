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

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;
import java.util.stream.Stream;

import ai.djl.BaseModel;
import ai.djl.Device;
import ai.djl.MalformedModelException;
import ai.djl.ndarray.types.DataType;
import ai.djl.nn.Parameter;
import ai.djl.training.Trainer;
import ai.djl.training.TrainingConfig;
import ai.djl.training.initializer.Initializer;
import ai.djl.util.Pair;

import ai.beestream.jitnn.onnx.OnnxSession;

/**
 * A DJL model on jitNN. {@code load} picks the format from the files it is given:
 * <ul>
 * <li>ONNX ({@code <prefix>.onnx} in the model directory, a {@code .onnx} file, or the directory's
 * only {@code .onnx} file), through jitnn-onnx;</li>
 * <li>a TensorFlow SavedModel (a directory with {@code saved_model.pb} and no other {@code .onnx}
 * file) or a frozen GraphDef ({@code <prefix>.pb}, a {@code .pb} file, or the directory's only
 * {@code .pb} file), through
 * jitnn-tf, which must be on the class path; the option {@code "signature"} names the SavedModel's
 * signature ({@code serving_default} by default);</li>
 * <li>DJL's own parameter files, for a model whose block was set in Java.</li>
 * </ul>
 * {@code load(InputStream)} reads an ONNX model or a frozen GraphDef, or DJL parameters for a model
 * with a block. The option
 * {@code "fp16" = "true"} runs an ONNX or TensorFlow model's products in half precision. TorchScript,
 * MXNet, TensorFlow Lite and GGUF files fail with an error that says how to export them to ONNX.
 */
public final class JitnnModel extends BaseModel {

    private static final byte[] DJL_MAGIC = "DJL@".getBytes(StandardCharsets.US_ASCII);

    JitnnModel(String name, Device device) {
        super(name);
        manager = JitnnEngine.getInstance().newBaseManager(device);
        manager.setName("jitnnModel");
        dataType = DataType.FLOAT32;
    }

    @Override
    public void load(Path modelPath, String prefix, Map<String, ?> options) throws IOException, MalformedModelException {
        setModelDir(Files.isRegularFile(modelPath) ? modelPath.toAbsolutePath().getParent() : modelPath);
        if (prefix == null) {
            prefix = modelName;
        }
        if (block != null) {
            loadBlock(prefix, options);
            wasLoaded = true;
            return;
        }
        block = new JitnnSymbolBlock((JitnnNDManager) manager, session(modelPath, prefix, options));
        wasLoaded = true;
    }

    /**
     * Reads DJL parameters into the model's block when it has one, and otherwise an ONNX model or,
     * with jitnn-tf on the class path, a frozen TensorFlow GraphDef. The stream is read to its end.
     * SavedModels are directories, so they load from a path only.
     */
    @Override
    public void load(InputStream is, Map<String, ?> options) throws IOException, MalformedModelException {
        BufferedInputStream in = new BufferedInputStream(is);
        in.mark(DJL_MAGIC.length);
        boolean djl = Arrays.equals(DJL_MAGIC, in.readNBytes(DJL_MAGIC.length));
        in.reset();
        if (block != null) {
            if (!djl || !readParameters(in, options)) {
                throw new MalformedModelException("not a DJL parameter file: a model with a block loads DJL parameters");
            }
            wasLoaded = true;
            return;
        }
        if (djl) {
            throw new MalformedModelException("DJL parameters need the model's block: set it with Model.setBlock before loading them");
        }
        Path tmp = Files.createTempFile("jitnn-model", ".bin");
        try {
            Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
            block = new JitnnSymbolBlock((JitnnNDManager) manager, streamSession(tmp, options));
        } finally {
            try {
                Files.deleteIfExists(tmp);
            } catch (IOException e) {
                tmp.toFile().deleteOnExit();
            }
        }
        wasLoaded = true;
    }

    /**
     * Releases the model's weights before closing it, so that loading the same model again reuses
     * the plans compiled for this one.
     */
    @Override
    public void close() {
        if (block instanceof JitnnSymbolBlock symbol && symbol.session() != null) {
            symbol.session().close();
        } else if (block != null) {
            for (Pair<String, Parameter> p : block.getParameters()) {
                if (p.getValue().isInitialized() && p.getValue().getArray() instanceof JitnnNDArray a && a.packed() == null && a.tensor().isPersistent()) {
                    a.tensor().release();
                }
            }
        }
        super.close();
    }

    @Override
    public Trainer newTrainer(TrainingConfig config) {
        if (block == null) {
            throw new IllegalStateException("set a block on the model before creating a trainer");
        }
        if (wasLoaded) {
            block.freezeParameters(false);
        }
        for (Pair<Initializer, Predicate<Parameter>> pair : config.getInitializers()) {
            if (pair.getKey() != null && pair.getValue() != null) {
                block.setInitializer(pair.getKey(), pair.getValue());
            }
        }
        return new Trainer(this, config);
    }

    private static boolean half(Map<String, ?> options) {
        return options != null && Boolean.parseBoolean(String.valueOf(options.get("fp16")));
    }

    private static String signature(Map<String, ?> options) {
        if (options != null) {
            for (String key : new String[] { "signature", "SignatureDefKey" }) {
                if (options.get(key) != null) {
                    return String.valueOf(options.get(key));
                }
            }
        }
        return "serving_default";
    }

    /** The session for a model copied from a stream: ONNX, else a frozen GraphDef. */
    private static OnnxSession streamSession(Path file, Map<String, ?> options) throws MalformedModelException {
        try {
            return OnnxSession.load(file, half(options));
        } catch (IOException | RuntimeException onnx) {
            if (TfLoader.available()) {
                try {
                    return TfLoader.load(file, signature(options), half(options));
                } catch (IOException | RuntimeException tf) {
                    onnx.addSuppressed(tf);
                }
            }
            throw new MalformedModelException("the stream holds neither an ONNX model nor a frozen TensorFlow GraphDef: a stream "
                    + "carries one of those or DJL parameters; load SavedModels and other formats from a path", onnx);
        }
    }

    /** The session for the model at {@code modelPath}, read in the format its files are in. */
    private OnnxSession session(Path modelPath, String prefix, Map<String, ?> options) throws IOException {
        Path file = Files.isRegularFile(modelPath) ? modelPath : modelFile(prefix);
        String name = file.getFileName().toString();
        if (name.equals("saved_model.pb")) {
            return tensorFlow(file.toAbsolutePath().getParent(), options);
        }
        if (name.endsWith(".pb")) {
            return tensorFlow(file, options);
        }
        rejectUnsupported(file);
        if (name.endsWith(".params")) {
            throw noBlock(List.of(file));
        }
        return OnnxSession.load(file, half(options));
    }

    private IOException noBlock(List<Path> params) {
        return new IOException("found DJL parameter files " + params + " in " + modelDir
                + " but no block: set the model's block (Model.setBlock, or a block factory in Criteria) before loading them");
    }

    private static OnnxSession tensorFlow(Path path, Map<String, ?> options) throws IOException {
        if (!TfLoader.available()) {
            throw new UnsupportedOperationException("loading the TensorFlow model " + path + " needs ai.beestream:jitnn-tf on the class path");
        }
        return TfLoader.load(path, signature(options), half(options));
    }

    /**
     * The model file in the model directory: {@code <prefix>.onnx} or {@code <prefix>.pb}, then a
     * SavedModel's {@code saved_model.pb} (an error if other {@code .onnx} files sit next to it), then
     * the only {@code .onnx} or {@code .pb} file.
     */
    private Path modelFile(String prefix) throws IOException {
        for (String candidate : new String[] { prefix.endsWith(".onnx") ? prefix : prefix + ".onnx", prefix + ".pb" }) {
            Path p = modelDir.resolve(candidate);
            if (Files.isRegularFile(p)) {
                return p;
            }
        }
        Path savedModel = Files.isRegularFile(modelDir.resolve("saved_model.pb")) ? modelDir.resolve("saved_model.pb") : null;
        List<Path> files;
        try (Stream<Path> list = Files.list(modelDir)) {
            files = list.filter(Files::isRegularFile).sorted().toList();
        }
        List<Path> onnx = withSuffix(files, ".onnx");
        List<Path> pb = withSuffix(files, ".pb");
        if (savedModel != null) {
            if (!onnx.isEmpty()) {
                throw new IOException("both a TensorFlow SavedModel (saved_model.pb) and ONNX files " + onnx + " in " + modelDir
                        + ": pass the file to load, or name the model after the .onnx file");
            }
            return savedModel;
        }
        if (onnx.size() == 1) {
            return onnx.get(0);
        }
        if (onnx.isEmpty() && pb.size() == 1) {
            return pb.get(0);
        }
        if (onnx.size() > 1) {
            throw new IOException("no " + prefix + ".onnx in " + modelDir + ", and several other .onnx files: " + onnx);
        }
        for (Path f : files) {
            rejectUnsupported(f);
        }
        List<Path> params = withSuffix(files, ".params");
        if (!params.isEmpty()) {
            throw noBlock(params);
        }
        throw new IOException("no model in " + modelDir + ": jitNN loads " + prefix + ".onnx or another single .onnx file, "
                + "a TensorFlow SavedModel (saved_model.pb) or a frozen GraphDef (.pb), or DJL parameters into a block set in Java");
    }

    private static List<Path> withSuffix(List<Path> files, String suffix) {
        return files.stream().filter(p -> p.getFileName().toString().endsWith(suffix)).toList();
    }

    /** Fails with an explanation for the formats jitNN does not read, and names the way to ONNX. */
    private static void rejectUnsupported(Path file) {
        String name = file.getFileName().toString();
        if (name.endsWith(".pt") || name.endsWith(".pth") || name.endsWith(".torchscript")) {
            throw new UnsupportedOperationException("TorchScript models (" + file + ") do not run on jitNN: export the model to ONNX "
                    + "with torch.onnx.export and load the .onnx file");
        }
        if (name.endsWith("-symbol.json")) {
            throw new UnsupportedOperationException("MXNet models (" + file + ") do not run on jitNN: export the model to ONNX "
                    + "with mxnet.onnx.export_model and load the .onnx file");
        }
        if (name.endsWith(".tflite")) {
            throw new UnsupportedOperationException("TensorFlow Lite models (" + file + ") do not run on jitNN: load the SavedModel "
                    + "they were converted from, or export it to ONNX with tf2onnx");
        }
        if (name.endsWith(".gguf")) {
            throw new UnsupportedOperationException("GGUF files (" + file + ") hold weights without a graph, so they do not load as "
                    + "a DJL model: read them with jitnn-gguf, run language models with jitnn-llm, or export the model to ONNX");
        }
    }
}
