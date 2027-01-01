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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import java.util.List;

import ai.beestream.jitnn.springai.JitnnEmbeddingModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

/** Runs the ONNX embedding model EMBEDDING_MODEL names (with its tokenizer.json), such as all-MiniLM-L6-v2. */
@EnabledIfEnvironmentVariable(named = "EMBEDDING_MODEL", matches = ".+")
class JitnnEmbeddingAutoConfigurationIT {

    private final ApplicationContextRunner runner = new ApplicationContextRunner().withConfiguration(AutoConfigurations.of(JitnnEmbeddingAutoConfiguration.class))
            .withPropertyValues("spring.ai.jitnn.embedding.model-path=" + System.getenv("EMBEDDING_MODEL"));

    @Test
    void theConfiguredModelEmbedsTextsByMeaning() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(JitnnEmbeddingModel.class);
            EmbeddingModel model = context.getBean(EmbeddingModel.class);

            List<float[]> vectors = model.embed(List.of("a dog", "a puppy", "a tax return"));

            assertThat(vectors).allSatisfy(v -> assertThat(v).hasSize(model.dimensions()));
            assertThat(dot(vectors.get(0), vectors.get(0))).isCloseTo(1.0, within(1e-3));
            assertThat(dot(vectors.get(0), vectors.get(1))).isGreaterThan(dot(vectors.get(0), vectors.get(2)));

            SimpleVectorStore store = SimpleVectorStore.builder(model).build();
            store.add(List.of(new Document("Dr. Ortega treats cats and dogs' teeth: dentistry."), new Document("Dr. Leary specialises in radiology and X-rays."),
                    new Document("Dr. Douglas performs surgery on large animals.")));
            List<Document> found = store.similaritySearch(SearchRequest.builder().query("Which vet can clean my dog's teeth?").topK(1).build());
            assertThat(found).extracting(Document::getText).singleElement().asString().contains("dentistry");
        });
    }

    private static double dot(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return sum;
    }
}
