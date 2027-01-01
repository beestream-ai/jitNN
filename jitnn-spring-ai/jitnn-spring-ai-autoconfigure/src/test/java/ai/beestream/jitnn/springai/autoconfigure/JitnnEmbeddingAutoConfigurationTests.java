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

import java.nio.file.Path;
import java.util.Map;

import ai.beestream.jitnn.springai.JitnnEmbeddingModel;
import ai.beestream.jitnn.springai.Pooling;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.context.properties.bind.Binder;
import org.springframework.boot.context.properties.source.MapConfigurationPropertySource;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

class JitnnEmbeddingAutoConfigurationTests {

    private final ApplicationContextRunner runner = new ApplicationContextRunner().withConfiguration(AutoConfigurations.of(JitnnEmbeddingAutoConfiguration.class));

    @Test
    void noModelIsCreatedWithoutAModel() {
        runner.run(context -> assertThat(context).hasNotFailed().doesNotHaveBean(EmbeddingModel.class).doesNotHaveBean(JitnnEmbeddingProperties.class));
    }

    @Test
    void noModelIsCreatedWhenAnotherEmbeddingModelIsSelected() {
        runner.withPropertyValues("spring.ai.model.embedding=none", "spring.ai.jitnn.embedding.model-path=/models/model.onnx")
                .run(context -> assertThat(context).hasNotFailed().doesNotHaveBean(EmbeddingModel.class));
    }

    @Test
    void aModelPathOrUrlActivatesTheModel(@TempDir Path dir) {
        // both fail at startup for want of a tokenizer: proof that the property reached the builder
        runner.withPropertyValues("spring.ai.jitnn.embedding.model-path=" + dir.resolve("a/b/model.onnx"))
                .run(context -> assertThat(context).getFailure().rootCause().hasMessageContaining("no tokenizer.json"));
        runner.withPropertyValues("spring.ai.jitnn.embedding.model-url=https://example.com/model.onnx")
                .run(context -> assertThat(context).getFailure().rootCause().hasMessageContaining("tokenizerUrl"));
    }

    @Test
    void aModelPathMayHoldAnyCharacter(@TempDir Path dir) {
        for (String name : new String[] { "o'brien", "it''s", "#{1 + 1}", "with space", "false" }) {
            String path = dir.resolve(name).resolve("a/model.onnx").toString();
            runner.withPropertyValues("spring.ai.jitnn.embedding.model-path=" + path)
                    .run(context -> assertThat(context).getFailure().rootCause().hasMessageContaining("no tokenizer.json next to " + path));
        }
        runner.withPropertyValues("spring.ai.jitnn.embedding.model-url=https://example.com/o'brien/model.onnx")
                .run(context -> assertThat(context).getFailure().rootCause().hasMessageContaining("tokenizerUrl"));
    }

    @Test
    void windowsPathsReachTheModel() {
        for (String path : new String[] { "C:\\Users\\o'brien\\model.onnx", "C:/Users/o'brien/model.onnx", "\\\\server\\share\\model.onnx" }) {
            runner.withPropertyValues("spring.ai.jitnn.embedding.model-path=" + path)
                    .run(context -> assertThat(context).getFailure().rootCause().hasMessageContaining("no tokenizer.json next to " + Path.of(path)));
        }
    }

    @Test
    void anEmptyModelPathIsNoModel() {
        runner.withPropertyValues("spring.ai.jitnn.embedding.model-path=", "spring.ai.jitnn.embedding.model-url=")
                .run(context -> assertThat(context).hasNotFailed().doesNotHaveBean(EmbeddingModel.class));
    }

    @Test
    void propertiesBind() {
        Map<String, String> source = Map.of(
                "spring.ai.jitnn.embedding.model-url", "hf://BAAI/bge-small-en-v1.5/onnx/model.onnx",
                "spring.ai.jitnn.embedding.tokenizer-path", "/models/tokenizer.json",
                "spring.ai.jitnn.embedding.cache-directory", "/var/cache/models",
                "spring.ai.jitnn.embedding.output", "last_hidden_state",
                "spring.ai.jitnn.embedding.pooling", "cls",
                "spring.ai.jitnn.embedding.normalize", "false",
                "spring.ai.jitnn.embedding.max-length", "256",
                "spring.ai.jitnn.embedding.batch-size", "8",
                "spring.ai.jitnn.embedding.half-precision", "true");

        JitnnEmbeddingProperties p = new Binder(new MapConfigurationPropertySource(source)).bind(JitnnEmbeddingProperties.CONFIG_PREFIX, JitnnEmbeddingProperties.class).get();

        assertThat(p.getModelUrl()).isEqualTo("hf://BAAI/bge-small-en-v1.5/onnx/model.onnx");
        assertThat(p.getTokenizerPath()).isEqualTo(Path.of("/models/tokenizer.json"));
        assertThat(p.getCacheDirectory()).isEqualTo(Path.of("/var/cache/models"));
        assertThat(p.getOutput()).isEqualTo("last_hidden_state");
        assertThat(p.getPooling()).isEqualTo(Pooling.CLS);
        assertThat(p.isNormalize()).isFalse();
        assertThat(p.getMaxLength()).isEqualTo(256);
        assertThat(p.getBatchSize()).isEqualTo(8);
        assertThat(p.isHalfPrecision()).isTrue();
    }

    @Test
    void theDefaultsAreTheBuilders() {
        JitnnEmbeddingProperties p = new JitnnEmbeddingProperties();
        assertThat(p.getMaxLength()).isEqualTo(JitnnEmbeddingModel.Builder.DEFAULT_MAX_LENGTH);
        assertThat(p.getBatchSize()).isEqualTo(JitnnEmbeddingModel.Builder.DEFAULT_BATCH_SIZE);
        assertThat(p.getPooling()).isEqualTo(Pooling.MEAN);
        assertThat(p.isNormalize()).isTrue();
    }
}
