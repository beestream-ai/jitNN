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
package ai.beestream.jitnn.springai;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

import ai.beestream.jitnn.nn.text.Tokenizer;
import ai.beestream.jitnn.onnx.OnnxSession;
import io.micrometer.observation.ObservationRegistry;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.embedding.EmbeddingResponseMetadata;
import org.springframework.ai.embedding.observation.DefaultEmbeddingModelObservationConvention;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationContext;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationConvention;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationDocumentation;
import org.springframework.util.Assert;

/**
 * A Spring AI {@link EmbeddingModel} over an ONNX text encoder (all-MiniLM, BGE, E5, GTE and other
 * BERT or RoBERTa relatives) and its Hugging Face {@code tokenizer.json}, run by jitNN in the JVM: on
 * a GPU through TornadoVM, else on the CPU. jitNN's own options, such as {@code -Djitnn.backend} and
 * {@code -Djitnn.device}, choose where. Several threads may use one model.
 *
 * <pre>{@code
 * try (JitnnEmbeddingModel model = JitnnEmbeddingModel.builder()
 *         .modelUrl("hf://sentence-transformers/all-MiniLM-L6-v2/onnx/model.onnx")
 *         .build()) {
 *     float[] vector = model.embed("Hello");
 * }
 * }</pre>
 */
public final class JitnnEmbeddingModel implements EmbeddingModel, AutoCloseable {

    /** The provider name in observations. */
    static final String PROVIDER = "jitnn";

    private static final Logger logger = LoggerFactory.getLogger(JitnnEmbeddingModel.class);
    private static final EmbeddingModelObservationConvention DEFAULT_OBSERVATION_CONVENTION = new DefaultEmbeddingModelObservationConvention();

    private final Embedder embedder;
    private final String modelName;
    private final ObservationRegistry observationRegistry;
    /** Requests share the read lock; close waits for them. */
    private final ReadWriteLock lock = new ReentrantReadWriteLock();
    private final AtomicBoolean dimensionsWarned = new AtomicBoolean();
    private boolean closed;
    private volatile EmbeddingModelObservationConvention observationConvention = DEFAULT_OBSERVATION_CONVENTION;

    JitnnEmbeddingModel(Embedder embedder, String modelName, ObservationRegistry observationRegistry) {
        this.embedder = embedder;
        this.modelName = modelName;
        this.observationRegistry = observationRegistry;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        Assert.notNull(request, "request cannot be null");
        EmbeddingRequest named = withModelName(request);
        EmbeddingModelObservationContext context = EmbeddingModelObservationContext.builder().embeddingRequest(named).provider(PROVIDER).build();
        EmbeddingResponse response = EmbeddingModelObservationDocumentation.EMBEDDING_MODEL_OPERATION
                .observation(observationConvention, DEFAULT_OBSERVATION_CONVENTION, () -> context, observationRegistry)
                .observe(() -> {
                    EmbeddingResponse r = embedAll(named.getInstructions());
                    context.setResponse(r);
                    return r;
                });
        return Objects.requireNonNull(response);
    }

    @Override
    public float[] embed(Document document) {
        return embed(getEmbeddingContent(document));
    }

    @Override
    public float[] embed(String text) {
        return call(new EmbeddingRequest(List.of(text), null)).getResult().getOutput();
    }

    /** The width of the vectors: read from the model, or from one embedded text when the model does not state it. */
    @Override
    public int dimensions() {
        lock.readLock().lock();
        try {
            Assert.state(!closed, "the embedding model is closed");
            return embedder.dimensions();
        } finally {
            lock.readLock().unlock();
        }
    }

    /** Sets how observations are named and tagged. */
    public void setObservationConvention(EmbeddingModelObservationConvention observationConvention) {
        Assert.notNull(observationConvention, "observationConvention cannot be null");
        this.observationConvention = observationConvention;
    }

    /** Releases the model's weights once the requests in progress have finished. */
    @Override
    public void close() {
        lock.writeLock().lock();
        try {
            if (!closed) {
                closed = true;
                embedder.close();
            }
        } finally {
            lock.writeLock().unlock();
        }
    }

    private EmbeddingResponse embedAll(List<String> texts) {
        Embedder.Result result;
        lock.readLock().lock();
        try {
            Assert.state(!closed, "the embedding model is closed");
            result = embedder.embed(texts);
        } finally {
            lock.readLock().unlock();
        }
        List<Embedding> embeddings = new ArrayList<>(texts.size());
        for (float[] v : result.vectors()) {
            embeddings.add(new Embedding(v, embeddings.size()));
        }
        return new EmbeddingResponse(embeddings, new EmbeddingResponseMetadata(modelName, new DefaultUsage(result.tokens(), 0)));
    }

    /** The request with its options naming this model, for observations. */
    private EmbeddingRequest withModelName(EmbeddingRequest request) {
        EmbeddingOptions options = request.getOptions();
        Integer dimensions = options != null ? options.getDimensions() : null;
        if (dimensions != null && dimensions != dimensions() && dimensionsWarned.compareAndSet(false, true)) {
            logger.warn("jitNN returns the model's own {}-dimension vectors; the requested {} dimensions are ignored", dimensions(), dimensions);
        }
        return new EmbeddingRequest(request.getInstructions(), EmbeddingOptions.builder().model(modelName).dimensions(dimensions).build());
    }

    /** Loads a {@link JitnnEmbeddingModel}. */
    public static final class Builder {

        /** The default longest text, in tokens: the position limit of BERT and its relatives. */
        public static final int DEFAULT_MAX_LENGTH = 512;
        /** The default number of texts that run together. */
        public static final int DEFAULT_BATCH_SIZE = 32;
        /** Where downloaded models are kept unless {@link #cacheDirectory} says otherwise. */
        public static final Path DEFAULT_CACHE_DIRECTORY = Path.of(System.getProperty("user.home"), ".cache", "jitnn", "models");

        private @Nullable Path modelPath;
        private @Nullable String modelUrl;
        private @Nullable Path tokenizerPath;
        private @Nullable String tokenizerUrl;
        private Path cacheDirectory = DEFAULT_CACHE_DIRECTORY;
        private @Nullable String huggingFaceToken;
        private @Nullable String modelName;
        private @Nullable String output;
        private Pooling pooling = Pooling.MEAN;
        private boolean normalize = true;
        private int maxLength = DEFAULT_MAX_LENGTH;
        private int batchSize = DEFAULT_BATCH_SIZE;
        private boolean halfPrecision;
        private ObservationRegistry observationRegistry = ObservationRegistry.NOOP;

        private Builder() {
        }

        /** The ONNX model file. Set this or {@link #modelUrl}. */
        public Builder modelPath(@Nullable Path modelPath) {
            this.modelPath = modelPath;
            return this;
        }

        /**
         * The ONNX model to download, once, into {@link #cacheDirectory}: an {@code https} URL, or
         * {@code hf://<owner>/<repository>/<file>} for a file on a Hugging Face repository's
         * {@code main} branch. Set this or {@link #modelPath}.
         */
        public Builder modelUrl(@Nullable String modelUrl) {
            this.modelUrl = modelUrl;
            return this;
        }

        /**
         * The model's {@code tokenizer.json}, or the directory that holds it. Default: the one next to
         * the model file or in the directory above, or at the root of the {@code hf://} repository.
         */
        public Builder tokenizerPath(@Nullable Path tokenizerPath) {
            this.tokenizerPath = tokenizerPath;
            return this;
        }

        /** The {@code tokenizer.json} to download, as {@link #modelUrl}; instead of {@link #tokenizerPath}. */
        public Builder tokenizerUrl(@Nullable String tokenizerUrl) {
            this.tokenizerUrl = tokenizerUrl;
            return this;
        }

        /** Where downloaded models are kept (default {@link #DEFAULT_CACHE_DIRECTORY}). */
        public Builder cacheDirectory(Path cacheDirectory) {
            this.cacheDirectory = cacheDirectory;
            return this;
        }

        /** The Hugging Face access token, for gated or private models; sent only to Hugging Face. */
        public Builder huggingFaceToken(@Nullable String huggingFaceToken) {
            this.huggingFaceToken = huggingFaceToken;
            return this;
        }

        /** The name in response metadata and observations (default: the model's file name). */
        public Builder modelName(@Nullable String modelName) {
            this.modelName = modelName;
            return this;
        }

        /**
         * The model output to read: {@code [texts, tokens, width]}, which is pooled, or
         * {@code [texts, width]}, used as it is. Default: {@code sentence_embedding} when the model has
         * it, else its first output.
         */
        public Builder output(@Nullable String output) {
            this.output = output;
            return this;
        }

        /** How token vectors become one vector (default {@link Pooling#MEAN}). */
        public Builder pooling(Pooling pooling) {
            this.pooling = pooling;
            return this;
        }

        /** Whether vectors are scaled to length 1 (default true). */
        public Builder normalize(boolean normalize) {
            this.normalize = normalize;
            return this;
        }

        /**
         * The longest text, in tokens with the special ones; longer texts are cut (default
         * {@link #DEFAULT_MAX_LENGTH}). It must not exceed the positions the model was trained with.
         */
        public Builder maxLength(int maxLength) {
            this.maxLength = maxLength;
            return this;
        }

        /** The most texts that run together (default {@link #DEFAULT_BATCH_SIZE}). */
        public Builder batchSize(int batchSize) {
            this.batchSize = batchSize;
            return this;
        }

        /** Runs the model in FP16, as {@link OnnxSession#load(Path, boolean)} (default false). */
        public Builder halfPrecision(boolean halfPrecision) {
            this.halfPrecision = halfPrecision;
            return this;
        }

        public Builder observationRegistry(ObservationRegistry observationRegistry) {
            this.observationRegistry = observationRegistry;
            return this;
        }

        /** Downloads what has to be, and loads the model and its tokenizer. */
        public JitnnEmbeddingModel build() {
            Assert.isTrue(modelPath != null ^ modelUrl != null, "exactly one of modelPath and modelUrl must be set");
            Assert.isTrue(tokenizerPath == null || tokenizerUrl == null, "at most one of tokenizerPath and tokenizerUrl may be set");
            Assert.isTrue(maxLength > 0, "maxLength must be positive");
            Assert.isTrue(batchSize > 0, "batchSize must be positive");
            ModelDownloader downloader = new ModelDownloader(cacheDirectory, huggingFaceToken);
            // the tokenizer first: it is small, and a missing one fails before the model downloads
            Path tokenizerFile = tokenizer(downloader);
            Path modelFile = modelPath != null ? modelPath : downloader.resolve(Objects.requireNonNull(modelUrl));
            Tokenizer tokenizer;
            OnnxSession session;
            try {
                tokenizer = Tokenizer.load(tokenizerFile);
            } catch (IOException e) {
                throw new UncheckedIOException("Failed to load the tokenizer from " + tokenizerFile, e);
            }
            try {
                session = OnnxSession.load(modelFile, halfPrecision);
            } catch (IOException e) {
                throw new UncheckedIOException("Failed to load the model from " + modelFile, e);
            }
            try {
                Embedder embedder = new OnnxEmbedder(session, tokenizer, output, pooling, normalize, maxLength, batchSize);
                return new JitnnEmbeddingModel(embedder, modelName != null ? modelName : String.valueOf(modelFile.getFileName()), observationRegistry);
            } catch (RuntimeException e) {
                session.close();
                throw e;
            }
        }

        private Path tokenizer(ModelDownloader downloader) {
            if (tokenizerPath != null) {
                return tokenizerPath;
            }
            if (tokenizerUrl != null) {
                return downloader.resolve(tokenizerUrl);
            }
            if (modelUrl != null) {
                URI uri = URI.create(modelUrl);
                String[] path = uri.getPath() == null ? new String[0] : uri.getPath().split("/");
                Assert.isTrue(ModelDownloader.HUGGING_FACE_SCHEME.equals(uri.getScheme()) && path.length > 2,
                        "set tokenizerPath or tokenizerUrl: only an hf://<owner>/<repository>/<file> model has a default tokenizer");
                return downloader.resolve("hf://" + ModelDownloader.huggingFaceRepository(uri) + "/tokenizer.json");
            }
            Path directory = Objects.requireNonNull(modelPath).toAbsolutePath().getParent();
            for (int up = 0; up < 2 && directory != null; up++, directory = directory.getParent()) {
                Path file = directory.resolve("tokenizer.json");
                if (Files.isRegularFile(file)) {
                    return file;
                }
            }
            throw new IllegalArgumentException("no tokenizer.json next to " + modelPath + " or in the directory above: set tokenizerPath");
        }
    }
}
