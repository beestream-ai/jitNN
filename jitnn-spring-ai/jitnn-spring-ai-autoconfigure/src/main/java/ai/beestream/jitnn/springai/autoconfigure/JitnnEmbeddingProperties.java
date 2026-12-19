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
package ai.beestream.jitnn.springai.autoconfigure;

import java.nio.file.Path;

import ai.beestream.jitnn.springai.JitnnEmbeddingModel;
import ai.beestream.jitnn.springai.Pooling;
import org.jspecify.annotations.Nullable;
import org.springframework.boot.context.properties.ConfigurationProperties;

/** Configuration properties of the jitNN embedding model. */
@ConfigurationProperties(JitnnEmbeddingProperties.CONFIG_PREFIX)
public class JitnnEmbeddingProperties {

    public static final String CONFIG_PREFIX = "spring.ai.jitnn.embedding";

    /** The value of {@code spring.ai.model.embedding} that selects jitNN as the embedding model. */
    public static final String MODEL_ID = "jitnn";

    /**
     * The ONNX embedding model file. Set this or model-url.
     */
    private @Nullable Path modelPath;

    /**
     * The ONNX model to download, once, into the cache directory: an https URL, or
     * hf://owner/repository/file for a file on a Hugging Face repository's main branch. Set this or
     * model-path.
     */
    private @Nullable String modelUrl;

    /**
     * The model's tokenizer.json, or its directory. Defaults to the one next to the model or in the
     * directory above, or at the root of the hf:// repository.
     */
    private @Nullable Path tokenizerPath;

    /**
     * The tokenizer.json to download, as model-url. Set this or tokenizer-path.
     */
    private @Nullable String tokenizerUrl;

    /**
     * Where downloaded models are kept. Defaults to ~/.cache/jitnn/models.
     */
    private @Nullable Path cacheDirectory;

    /**
     * The Hugging Face access token, for gated or private models.
     */
    private @Nullable String huggingFaceToken;

    /**
     * The model name reported in response metadata. Defaults to the model file name.
     */
    private @Nullable String modelName;

    /**
     * The model output to read. Defaults to sentence_embedding when the model has it, else its first.
     */
    private @Nullable String output;

    /**
     * How token vectors become one vector, when the output is not pooled already.
     */
    private Pooling pooling = Pooling.MEAN;

    /**
     * Whether vectors are scaled to length 1.
     */
    private boolean normalize = true;

    /**
     * The longest text, in tokens; longer texts are cut.
     */
    private int maxLength = JitnnEmbeddingModel.Builder.DEFAULT_MAX_LENGTH;

    /**
     * The most texts that run together.
     */
    private int batchSize = JitnnEmbeddingModel.Builder.DEFAULT_BATCH_SIZE;

    /**
     * Whether the model runs in FP16.
     */
    private boolean halfPrecision;

    public @Nullable Path getModelPath() {
        return modelPath;
    }

    public void setModelPath(@Nullable Path modelPath) {
        this.modelPath = modelPath;
    }

    public @Nullable String getModelUrl() {
        return modelUrl;
    }

    public void setModelUrl(@Nullable String modelUrl) {
        this.modelUrl = modelUrl;
    }

    public @Nullable Path getTokenizerPath() {
        return tokenizerPath;
    }

    public void setTokenizerPath(@Nullable Path tokenizerPath) {
        this.tokenizerPath = tokenizerPath;
    }

    public @Nullable String getTokenizerUrl() {
        return tokenizerUrl;
    }

    public void setTokenizerUrl(@Nullable String tokenizerUrl) {
        this.tokenizerUrl = tokenizerUrl;
    }

    public @Nullable Path getCacheDirectory() {
        return cacheDirectory;
    }

    public void setCacheDirectory(@Nullable Path cacheDirectory) {
        this.cacheDirectory = cacheDirectory;
    }

    public @Nullable String getHuggingFaceToken() {
        return huggingFaceToken;
    }

    public void setHuggingFaceToken(@Nullable String huggingFaceToken) {
        this.huggingFaceToken = huggingFaceToken;
    }

    public @Nullable String getModelName() {
        return modelName;
    }

    public void setModelName(@Nullable String modelName) {
        this.modelName = modelName;
    }

    public @Nullable String getOutput() {
        return output;
    }

    public void setOutput(@Nullable String output) {
        this.output = output;
    }

    public Pooling getPooling() {
        return pooling;
    }

    public void setPooling(Pooling pooling) {
        this.pooling = pooling;
    }

    public boolean isNormalize() {
        return normalize;
    }

    public void setNormalize(boolean normalize) {
        this.normalize = normalize;
    }

    public int getMaxLength() {
        return maxLength;
    }

    public void setMaxLength(int maxLength) {
        this.maxLength = maxLength;
    }

    public int getBatchSize() {
        return batchSize;
    }

    public void setBatchSize(int batchSize) {
        this.batchSize = batchSize;
    }

    public boolean isHalfPrecision() {
        return halfPrecision;
    }

    public void setHalfPrecision(boolean halfPrecision) {
        this.halfPrecision = halfPrecision;
    }
}
