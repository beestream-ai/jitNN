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

import java.util.SplittableRandom;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Dropout;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;

/**
 * Causal multi-head attention, written out step by step. Every token asks a question (its query),
 * compares it with what the tokens up to itself offer (their keys), and takes the average of their
 * values, weighted by how well they match. Each head does this in its own slice of the embedding.
 */
final class MultiHeadAttention extends Module {

    private final int heads;
    private final Tensor mask;
    private final Dropout dropout;
    private final Linear query;
    private final Linear key;
    private final Linear value;
    private final Linear out;
    private Lora queryLora;
    private Lora keyLora;
    private Lora valueLora;
    private Lora outLora;

    /** {@code mask}, from {@link #causalMask}, must cover the longest sequence; it belongs to the caller. */
    MultiHeadAttention(int in, int dim, int heads, float dropout, boolean qkvBias, Tensor mask, SplittableRandom seeds) {
        if (dim % heads != 0) {
            throw new IllegalArgumentException(dim + " features do not divide into " + heads + " heads");
        }
        this.heads = heads;
        this.mask = mask;
        this.query = child(new Linear(in, dim, qkvBias, seeds.nextLong()));
        this.key = child(new Linear(in, dim, qkvBias, seeds.nextLong()));
        this.value = child(new Linear(in, dim, qkvBias, seeds.nextLong()));
        this.out = child(new Linear(dim, dim, seeds.nextLong()));
        this.dropout = child(new Dropout(dropout, seeds.nextLong()));
    }

    /** [context, context] with 1 above the diagonal: the future tokens that row t must not see. */
    static Tensor causalMask(int context) {
        float[] m = new float[context * context];
        for (int row = 0; row < context; row++) {
            for (int col = row + 1; col < context; col++) {
                m[row * context + col] = 1;
            }
        }
        return Tensor.of(m, context, context);
    }

    @Override
    public Tensor forward(Tensor x) {
        int b = x.dim(0);
        int t = x.dim(1);
        Tensor q = splitHeads(Lora.apply(query, queryLora, x));
        Tensor k = splitHeads(Lora.apply(key, keyLora, x));
        Tensor v = splitHeads(Lora.apply(value, valueLora, x));

        // how well each query matches each key: [b, heads, t, t], scaled to keep softmax's gradients alive
        Tensor scores = q.matmul(k.transpose(2, 3)).mul((float) (1 / Math.sqrt(q.dim(3))));
        Tensor future = mask.narrow(0, 0, t).narrow(1, 0, t);
        scores = F.where(future, Tensor.scalar(Float.NEGATIVE_INFINITY), scores);
        Tensor weights = dropout.forward(scores.softmax());

        Tensor context = weights.matmul(v).transpose(1, 2).reshape(b, t, out.weight().dim(1));
        return Lora.apply(out, outLora, context);
    }

    /** [b, t, dim] to [b, heads, t, dim / heads]. */
    private Tensor splitHeads(Tensor x) {
        return x.reshape(x.dim(0), x.dim(1), heads, x.dim(2) / heads).transpose(1, 2);
    }

    /** Adds a low-rank update to each of the four projections. */
    void addLora(int rank, float alpha, SplittableRandom seeds) {
        queryLora = child(new Lora(query, rank, alpha, seeds.nextLong()));
        keyLora = child(new Lora(key, rank, alpha, seeds.nextLong()));
        valueLora = child(new Lora(value, rank, alpha, seeds.nextLong()));
        outLora = child(new Lora(out, rank, alpha, seeds.nextLong()));
    }

    Linear query() {
        return query;
    }

    Linear key() {
        return key;
    }

    Linear value() {
        return value;
    }

    Linear out() {
        return out;
    }
}
