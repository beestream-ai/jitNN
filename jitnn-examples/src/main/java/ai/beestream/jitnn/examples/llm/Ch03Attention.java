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

import java.util.Locale;
import java.util.SplittableRandom;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Linear;

/**
 * Attention one step at a time, after chapter 3 of "Build a Large Language Model (From Scratch)":
 * plain dot products between words, then trainable queries, keys and values, then a mask over the
 * future, then several heads.
 *
 * <pre>run.sh llm.Ch03Attention</pre>
 */
public final class Ch03Attention {

    static final String[] WORDS = { "Your", "journey", "starts", "with", "one", "step" };

    /** The book's made-up three-number embeddings of {@link #WORDS}. */
    static Tensor words() {
        return Tensor.of(new float[] {
            0.43f, 0.15f, 0.89f,
            0.55f, 0.87f, 0.66f,
            0.57f, 0.85f, 0.64f,
            0.22f, 0.58f, 0.33f,
            0.77f, 0.25f, 0.10f,
            0.05f, 0.80f, 0.55f }, 6, 3);
    }

    /** Attention weights [t, t] without anything to train: how similar each word is to each other one. */
    static Tensor similarity(Tensor x) {
        return x.matmul(x.t()).softmax();
    }

    public static void main(String[] args) {
        Tensor x = words();
        Tensor weights = similarity(x);
        print("1. similarity between words, as weights that add up to 1", weights);
        print("   each word as the weighted average of all of them", weights.matmul(x));

        int dim = 2;
        Tensor q = new Linear(3, dim, false, 1).forward(x);
        Tensor k = new Linear(3, dim, false, 2).forward(x);
        Tensor v = new Linear(3, dim, false, 3).forward(x);
        Tensor scores = q.matmul(k.t()).mul((float) (1 / Math.sqrt(dim)));
        print("2. weights from trainable queries and keys (not trained yet)", scores.softmax());

        Tensor causal = F.where(MultiHeadAttention.causalMask(6), Tensor.scalar(Float.NEGATIVE_INFINITY), scores).softmax();
        print("3. the same without looking at later words", causal);
        print("   each word as the weighted average of the values", causal.matmul(v));

        MultiHeadAttention attention = new MultiHeadAttention(3, 4, 2, 0, false, MultiHeadAttention.causalMask(6), new SplittableRandom(123));
        Tensor out = attention.forward(x.reshape(1, 6, 3));
        print("4. two heads with two features each, joined", out.reshape(6, 4));
    }

    private static void print(String title, Tensor t) {
        float[] values = t.toFloatArray();
        int columns = t.dim(1);
        System.out.println(title);
        for (int r = 0; r < t.dim(0); r++) {
            StringBuilder line = new StringBuilder(String.format("   %-8s", WORDS[r]));
            for (int c = 0; c < columns; c++) {
                line.append(String.format(Locale.ROOT, "%8.4f", values[r * columns + c]));
            }
            System.out.println(line);
        }
        System.out.println();
    }
}
