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
package ai.beestream.jitnn.examples.llm;

import java.util.Arrays;
import java.util.Random;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.examples.Examples;

/**
 * Writes text one token at a time: the model scores what may come next, one token is picked and
 * appended, and the longer text goes back in.
 */
final class TextGenerator {

    /** Inputs are padded to a multiple of this many tokens, so that a few compiled plans serve every length. */
    private static final int STEP = 64;

    private final GptModel model;
    private final BpeTokenizer tokenizer;
    private final float temperature;
    private final int topK;
    private final Random random;

    private TextGenerator(GptModel model, BpeTokenizer tokenizer, float temperature, int topK, Random random) {
        this.model = model;
        this.tokenizer = tokenizer;
        this.temperature = temperature;
        this.topK = topK;
        this.random = random;
    }

    /** Always picks the most likely token. */
    static TextGenerator greedy(GptModel model, BpeTokenizer tokenizer) {
        return new TextGenerator(model, tokenizer, 0, 1, null);
    }

    /** Draws from the {@code topK} most likely tokens; a higher {@code temperature} gives the less likely ones more of a chance. */
    static TextGenerator sampling(GptModel model, BpeTokenizer tokenizer, float temperature, int topK, long seed) {
        if (temperature <= 0 || topK < 1) {
            throw new IllegalArgumentException("sampling needs a temperature above 0 and at least one token to draw from");
        }
        return new TextGenerator(model, tokenizer, temperature, topK, new Random(seed));
    }

    /**
     * What the model adds to {@code prompt}: {@code maxTokens} tokens, or fewer if it ends the text. An
     * empty prompt starts a new text, which for GPT-2 is what follows an end-of-text token.
     */
    String complete(String prompt, int maxTokens) {
        boolean training = model.isTraining();
        model.train(false);
        int[] text = prompt.isEmpty() ? new int[] { tokenizer.endOfText() } : tokenizer.encode(prompt);
        int start = text.length;
        for (int i = 0; i < maxTokens; i++) {
            int next = pick(nextScores(text));
            if (next == tokenizer.endOfText()) {
                break;
            }
            text = Arrays.copyOf(text, text.length + 1);
            text[text.length - 1] = next;
        }
        model.train(training);
        return tokenizer.decode(Arrays.copyOfRange(text, start, text.length));
    }

    /** The scores of every token to follow {@code text}, of which the model sees as much as fits its context. */
    private float[] nextScores(int[] text) {
        int context = model.config().context();
        int length = Math.min(text.length, context);
        int window = Math.min(context, (length + STEP - 1) / STEP * STEP);
        // padded at the end, which the tokens before it never see
        int[] ids = new int[window];
        Arrays.fill(ids, tokenizer.endOfText());
        System.arraycopy(text, text.length - length, ids, 0, length);
        Tensor last = Tensor.of(new int[] { length - 1 }, 1);
        return Grad.inference(() -> {
            Tensor features = model.features(Tensor.of(ids, 1, window)).reshape(window, model.config().dim());
            return model.head(F.embedding(last, features));
        }).toFloatArray();
    }

    private int pick(float[] scores) {
        if (random == null) {
            int best = 0;
            for (int i = 1; i < scores.length; i++) {
                best = scores[i] > scores[best] ? i : best;
            }
            return best;
        }
        int[] candidates = Examples.topK(scores, topK);
        float[] kept = new float[candidates.length];
        for (int i = 0; i < kept.length; i++) {
            kept[i] = scores[candidates[i]];
        }
        return candidates[Examples.sample(Examples.softmax(kept, 0, kept.length, temperature), random)];
    }
}
