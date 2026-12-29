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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import io.micrometer.observation.tck.TestObservationRegistry;
import io.micrometer.observation.tck.TestObservationRegistryAssert;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;

/** The Spring AI side of the model, over a fake engine. */
class JitnnEmbeddingModelTests {

    private final TestObservationRegistry registry = TestObservationRegistry.create();
    private final FakeEmbedder embedder = new FakeEmbedder();
    private final JitnnEmbeddingModel model = new JitnnEmbeddingModel(embedder, "test-embedding", registry);

    @Test
    void callEmbedsTheTextsInOrderWithUsageAndAnObservation() {
        EmbeddingResponse response = model.call(new EmbeddingRequest(List.of("dog", "cat"), null));

        assertThat(response.getResults()).hasSize(2);
        assertThat(response.getResults().get(0).getIndex()).isZero();
        assertThat(response.getResults().get(0).getOutput()).containsExactly(1f, 0f, 0f);
        assertThat(response.getResults().get(1).getIndex()).isEqualTo(1);
        assertThat(response.getResults().get(1).getOutput()).containsExactly(0f, 1f, 0f);
        assertThat(response.getMetadata().getModel()).isEqualTo("test-embedding");
        assertThat(response.getMetadata().getUsage().getPromptTokens()).isEqualTo(6);
        TestObservationRegistryAssert.assertThat(registry)
                .hasObservationWithNameEqualTo("gen_ai.client.operation")
                .that()
                .hasLowCardinalityKeyValue("gen_ai.operation.name", "embedding")
                .hasLowCardinalityKeyValue("gen_ai.system", "jitnn")
                .hasLowCardinalityKeyValue("gen_ai.request.model", "test-embedding");
    }

    @Test
    void aDocumentIsEmbeddedByItsText() {
        assertThat(model.embed(new Document("dog"))).containsExactly(1f, 0f, 0f);
    }

    @Test
    void requestedDimensionsDoNotChangeTheVectors() {
        EmbeddingResponse response = model.call(new EmbeddingRequest(List.of("dog"), EmbeddingOptions.builder().dimensions(2).build()));

        assertThat(response.getResult().getOutput()).hasSize(3);
    }

    @Test
    void aVectorStoreFindsTheClosestDocument() {
        SimpleVectorStore store = SimpleVectorStore.builder(model).build();
        store.add(List.of(new Document("dog"), new Document("cat")));

        List<Document> found = store.similaritySearch(SearchRequest.builder().query("cat").topK(1).build());

        assertThat(found).extracting(Document::getText).containsExactly("cat");
    }

    @Test
    void closeReleasesTheModelOnceAndLaterCallsFail() {
        model.close();
        model.close();

        assertThat(embedder.closed).isEqualTo(1);
        assertThatIllegalStateException().isThrownBy(() -> model.embed("dog")).withMessageContaining("closed");
        assertThatIllegalStateException().isThrownBy(model::dimensions).withMessageContaining("closed");
    }

    @Test
    void theBuilderNeedsExactlyOneModelSource() {
        assertThatIllegalArgumentException().isThrownBy(() -> JitnnEmbeddingModel.builder().build()).withMessageContaining("exactly one of modelPath and modelUrl");
        assertThatIllegalArgumentException().isThrownBy(() -> JitnnEmbeddingModel.builder().modelPath(Path.of("a.onnx")).modelUrl("hf://o/r/a.onnx").build())
                .withMessageContaining("exactly one of modelPath and modelUrl");
    }

    @Test
    void aMissingTokenizerIsReported(@TempDir Path dir) {
        assertThatIllegalArgumentException().isThrownBy(() -> JitnnEmbeddingModel.builder().modelPath(dir.resolve("onnx/model.onnx")).build())
                .withMessageContaining("tokenizer.json");
        assertThatIllegalArgumentException().isThrownBy(() -> JitnnEmbeddingModel.builder().modelUrl("https://example.com/model.onnx").build())
                .withMessageContaining("tokenizerUrl");
    }

    @Test
    void aHuggingFaceModelAndItsTokenizerComeFromTheCache(@TempDir Path cache) throws Exception {
        Path repository = cache.resolve("my_org/repo");
        Files.createDirectories(repository.resolve("onnx"));
        TestModels.writeTokenizer(repository);
        TestModels.writeBert(repository.resolve("onnx/model.onnx"), 2, 16);

        try (JitnnEmbeddingModel m = JitnnEmbeddingModel.builder().modelUrl("hf://my_org/repo/onnx/model.onnx").cacheDirectory(cache).build()) {
            assertThat(m.dimensions()).isEqualTo(TestModels.BERT_WIDTH);
            assertThat(m.embed("dog")).hasSize(TestModels.BERT_WIDTH);
        }
    }

    /** Embeds "dog", "cat" and anything else as the three unit vectors; three tokens a text. */
    private static final class FakeEmbedder implements Embedder {

        private int closed;

        @Override
        public int dimensions() {
            return 3;
        }

        @Override
        public Result embed(List<String> texts) {
            List<float[]> vectors = new ArrayList<>();
            for (String text : texts) {
                vectors.add(switch (text) {
                    case "dog" -> new float[] { 1f, 0f, 0f };
                    case "cat" -> new float[] { 0f, 1f, 0f };
                    default -> new float[] { 0f, 0f, 1f };
                });
            }
            return new Result(vectors, 3 * texts.size());
        }

        @Override
        public void close() {
            closed++;
        }
    }
}
