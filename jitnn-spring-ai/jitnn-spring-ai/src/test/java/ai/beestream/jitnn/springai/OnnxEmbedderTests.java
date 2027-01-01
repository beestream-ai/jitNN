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
import static org.assertj.core.api.Assertions.within;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import ai.beestream.jitnn.nn.text.Tokenizer;
import ai.beestream.jitnn.onnx.OnnxSession;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The engine side of the model on jitNN, with hand-computed vectors and a small BERT. */
class OnnxEmbedderTests {

    @TempDir
    Path dir;
    private Tokenizer tokenizer;

    @BeforeEach
    void tokenizer() throws IOException {
        TestModels.writeTokenizer(dir);
        tokenizer = Tokenizer.load(dir);
    }

    private OnnxEmbedder table(Pooling pooling, boolean normalize, int maxLength, int batchSize) {
        return new OnnxEmbedder(OnnxSession.of(TestModels.table(), false), tokenizer, null, pooling, normalize, maxLength, batchSize);
    }

    @Test
    void tokenVectorsArePooled() {
        // "dog cat" is [CLS]=2 dog=4 cat=5 [SEP]=3, and token t is the vector (t, t * t)
        List<String> text = List.of("dog cat");
        assertVector(table(Pooling.MEAN, false, 512, 32).embed(text).vectors().get(0), 3.5f, 13.5f);
        assertVector(table(Pooling.CLS, false, 512, 32).embed(text).vectors().get(0), 2f, 4f);
        assertVector(table(Pooling.LAST_TOKEN, false, 512, 32).embed(text).vectors().get(0), 3f, 9f);
        float norm = (float) Math.sqrt(2 * 2 + 4 * 4);
        assertVector(table(Pooling.CLS, true, 512, 32).embed(text).vectors().get(0), 2f / norm, 4f / norm);
    }

    @Test
    void textsOfAnyLengthAndNumberKeepTheirOrder() {
        String longText = "cat ".repeat(40);
        Embedder.Result result = table(Pooling.MEAN, false, 512, 2).embed(List.of(longText, "dog", "", "bird", "cat dog"));

        assertThat(result.tokens()).isEqualTo(42 + 3 + 2 + 3 + 4);
        assertVector(result.vectors().get(0), (2 + 3 + 40 * 5) / 42f, (4 + 9 + 40 * 25) / 42f);
        assertVector(result.vectors().get(1), 3f, 29 / 3f);
        assertVector(result.vectors().get(2), 2.5f, 6.5f);
        assertVector(result.vectors().get(3), 11 / 3f, 49 / 3f);
        assertVector(result.vectors().get(4), 3.5f, 13.5f);
    }

    @Test
    void longTextsAreCutToTheMaximumLength() {
        Embedder.Result result = table(Pooling.MEAN, false, 5, 32).embed(List.of("cat ".repeat(40)));

        assertThat(result.tokens()).isEqualTo(5);
        assertVector(result.vectors().get(0), 20 / 5f, 88 / 5f);
    }

    @Test
    void noTextsGiveNoVectors() {
        assertThat(table(Pooling.MEAN, true, 512, 32).embed(List.of()).vectors()).isEmpty();
    }

    @Test
    void theWidthIsMeasuredWhenTheModelDoesNotStateIt() {
        assertThat(table(Pooling.MEAN, true, 512, 32).dimensions()).isEqualTo(2);
    }

    @Test
    void anUnknownOutputIsRejected() {
        assertThatIllegalArgumentException()
                .isThrownBy(() -> new OnnxEmbedder(OnnxSession.of(TestModels.table(), false), tokenizer, "pooled", Pooling.MEAN, true, 512, 32))
                .withMessageContaining("last_hidden_state");
    }

    @Test
    void aTextsVectorDoesNotDependOnThePaddingOrItsBatch() throws IOException {
        List<String> texts = List.of("dog", "a cat a dog a bird", "bird cat");
        TestModels.writeBert(dir.resolve("exact.onnx"), 1, 3);
        TestModels.writeBert(dir.resolve("padded.onnx"), 4, 16);
        try (OnnxEmbedder exact = bert("exact.onnx"); OnnxEmbedder padded = bert("padded.onnx")) {
            assertThat(padded.dimensions()).isEqualTo(TestModels.BERT_WIDTH);
            List<float[]> together = padded.embed(texts).vectors();
            assertVector(together.get(0), exact.embed(List.of("dog")).vectors().get(0));
            for (int i = 0; i < texts.size(); i++) {
                assertVector(together.get(i), padded.embed(List.of(texts.get(i))).vectors().get(0));
            }
        }
    }

    @Test
    void severalThreadsMayEmbedAtOnce() throws Exception {
        OnnxEmbedder embedder = table(Pooling.MEAN, false, 512, 32);
        try (ExecutorService pool = Executors.newFixedThreadPool(4)) {
            List<Callable<float[]>> calls = new ArrayList<>();
            for (int i = 0; i < 32; i++) {
                String text = i % 2 == 0 ? "dog" : "bird";
                calls.add(() -> embedder.embed(List.of(text)).vectors().get(0));
            }
            List<Future<float[]>> done = pool.invokeAll(calls);
            for (int i = 0; i < done.size(); i++) {
                assertVector(done.get(i).get(), i % 2 == 0 ? new float[] { 3f, 29 / 3f } : new float[] { 11 / 3f, 49 / 3f });
            }
        }
    }

    private OnnxEmbedder bert(String file) throws IOException {
        return new OnnxEmbedder(OnnxSession.load(dir.resolve(file)), tokenizer, null, Pooling.MEAN, true, 512, 32);
    }

    private static void assertVector(float[] actual, float... expected) {
        assertThat(actual).hasSameSizeAs(expected);
        for (int i = 0; i < expected.length; i++) {
            assertThat(actual[i]).isCloseTo(expected[i], within(1e-4f));
        }
    }
}
