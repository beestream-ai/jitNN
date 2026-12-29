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

import ai.beestream.jitnn.springai.JitnnEmbeddingModel;
import io.micrometer.observation.ObservationRegistry;
import org.springframework.ai.embedding.observation.EmbeddingModelObservationConvention;
import org.springframework.ai.model.SpringAIModelProperties;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionMessage;
import org.springframework.boot.autoconfigure.condition.ConditionOutcome;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.SpringBootCondition;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.ConditionContext;
import org.springframework.context.annotation.Conditional;
import org.springframework.core.type.AnnotatedTypeMetadata;
import org.springframework.util.StringUtils;

/**
 * Auto-configuration of the jitNN embedding model, active when
 * {@code spring.ai.jitnn.embedding.model-path} or {@code spring.ai.jitnn.embedding.model-url} is set.
 */
@AutoConfiguration
@ConditionalOnClass(JitnnEmbeddingModel.class)
@ConditionalOnProperty(name = SpringAIModelProperties.EMBEDDING_MODEL, havingValue = JitnnEmbeddingProperties.MODEL_ID, matchIfMissing = true)
@Conditional(JitnnEmbeddingAutoConfiguration.OnModel.class)
@EnableConfigurationProperties(JitnnEmbeddingProperties.class)
public class JitnnEmbeddingAutoConfiguration {

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean
    public JitnnEmbeddingModel jitnnEmbeddingModel(JitnnEmbeddingProperties properties, ObjectProvider<ObservationRegistry> observationRegistry,
            ObjectProvider<EmbeddingModelObservationConvention> observationConvention) {
        JitnnEmbeddingModel.Builder builder = JitnnEmbeddingModel.builder()
                .modelPath(properties.getModelPath())
                .modelUrl(properties.getModelUrl())
                .tokenizerPath(properties.getTokenizerPath())
                .tokenizerUrl(properties.getTokenizerUrl())
                .huggingFaceToken(properties.getHuggingFaceToken())
                .modelName(properties.getModelName())
                .output(properties.getOutput())
                .pooling(properties.getPooling())
                .normalize(properties.isNormalize())
                .maxLength(properties.getMaxLength())
                .batchSize(properties.getBatchSize())
                .halfPrecision(properties.isHalfPrecision())
                .observationRegistry(observationRegistry.getIfUnique(() -> ObservationRegistry.NOOP));
        if (properties.getCacheDirectory() != null) {
            builder.cacheDirectory(properties.getCacheDirectory());
        }
        JitnnEmbeddingModel model = builder.build();
        observationConvention.ifAvailable(model::setObservationConvention);
        return model;
    }

    /** Matches when a model is named. The values are only read, never evaluated: a path may hold any character. */
    static class OnModel extends SpringBootCondition {

        @Override
        public ConditionOutcome getMatchOutcome(ConditionContext context, AnnotatedTypeMetadata metadata) {
            ConditionMessage.Builder message = ConditionMessage.forCondition("jitNN embedding model");
            for (String name : new String[] { "model-path", "model-url" }) {
                String property = JitnnEmbeddingProperties.CONFIG_PREFIX + "." + name;
                if (StringUtils.hasText(context.getEnvironment().getProperty(property))) {
                    return ConditionOutcome.match(message.foundExactly(property));
                }
            }
            return ConditionOutcome.noMatch(message.because("neither model-path nor model-url is set"));
        }
    }
}
