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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.SplittableRandom;

import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.examples.Examples;
import ai.beestream.jitnn.nn.Dropout;
import ai.beestream.jitnn.nn.Embedding;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;
import ai.beestream.jitnn.nn.models.HfCheckpoint;

/**
 * GPT-2 built from its parts: token and position embeddings, a stack of {@link TransformerBlock}s,
 * a final {@link LayerNorm} and a linear head that scores every token of the vocabulary. The head
 * has its own weights; {@link #replaceHead} swaps it for a classifier's.
 */
final class GptModel extends Module {

    /** Gives every token's features mean 0 and variance 1, then a learned scale and shift. */
    static final class LayerNorm extends Module {

        private final Tensor scale;
        private final Tensor shift;

        LayerNorm(int dim) {
            this.scale = parameter(Tensor.ones(dim));
            this.shift = parameter(Tensor.zeros(dim));
        }

        @Override
        public Tensor forward(Tensor x) {
            Tensor centred = x.sub(x.mean(-1, true));
            Tensor variance = centred.square().mean(-1, true);
            return centred.div(variance.add(1e-5f).sqrt()).mul(scale).add(shift);
        }
    }

    /** GELU in the tanh form GPT-2 was trained with: a smooth ReLU. */
    static Tensor gelu(Tensor x) {
        Tensor inner = x.add(x.cube().mul(0.044715f)).mul((float) Math.sqrt(2 / Math.PI));
        return x.mul(0.5f).mul(inner.tanh().add(1));
    }

    /** Two linear layers with a GELU between them, four times as wide inside, applied to every token alone. */
    static final class FeedForward extends Module {

        private final Linear expand;
        private final Linear contract;
        private Lora expandLora;
        private Lora contractLora;

        FeedForward(int dim, SplittableRandom seeds) {
            this.expand = child(new Linear(dim, 4 * dim, seeds.nextLong()));
            this.contract = child(new Linear(4 * dim, dim, seeds.nextLong()));
        }

        @Override
        public Tensor forward(Tensor x) {
            return Lora.apply(contract, contractLora, gelu(Lora.apply(expand, expandLora, x)));
        }

        void addLora(int rank, float alpha, SplittableRandom seeds) {
            expandLora = child(new Lora(expand, rank, alpha, seeds.nextLong()));
            contractLora = child(new Lora(contract, rank, alpha, seeds.nextLong()));
        }
    }

    /** Attention, then the feed-forward network, each on normalised input and added back to what came in. */
    static final class TransformerBlock extends Module {

        private final LayerNorm norm1;
        private final MultiHeadAttention attention;
        private final LayerNorm norm2;
        private final FeedForward feedForward;
        private final Dropout dropout;

        TransformerBlock(GptConfig c, Tensor mask, SplittableRandom seeds) {
            this.norm1 = child(new LayerNorm(c.dim()));
            this.attention = child(new MultiHeadAttention(c.dim(), c.dim(), c.heads(), c.dropout(), c.qkvBias(), mask, seeds));
            this.norm2 = child(new LayerNorm(c.dim()));
            this.feedForward = child(new FeedForward(c.dim(), seeds));
            this.dropout = child(new Dropout(c.dropout(), seeds.nextLong()));
        }

        @Override
        public Tensor forward(Tensor x) {
            x = x.add(dropout.forward(attention.forward(norm1.forward(x))));
            return x.add(dropout.forward(feedForward.forward(norm2.forward(x))));
        }
    }

    private final GptConfig config;
    private final Embedding tokens;
    private final Embedding positions;
    private final Dropout dropout;
    private final List<TransformerBlock> blocks = new ArrayList<>();
    private final LayerNorm finalNorm;
    // not a child, as it can be replaced: parameters() adds it
    private Linear head;
    private Lora headLora;

    GptModel(GptConfig config, long seed) {
        SplittableRandom seeds = new SplittableRandom(seed);
        this.config = config;
        this.tokens = child(new Embedding(config.vocab(), config.dim(), seeds.nextLong()));
        this.positions = child(new Embedding(config.context(), config.dim(), seeds.nextLong()));
        this.dropout = child(new Dropout(config.dropout(), seeds.nextLong()));
        Tensor mask = buffer(MultiHeadAttention.causalMask(config.context()));
        for (int i = 0; i < config.layers(); i++) {
            blocks.add(child(new TransformerBlock(config, mask, seeds)));
        }
        this.finalNorm = child(new LayerNorm(config.dim()));
        this.head = new Linear(config.dim(), config.vocab(), false, seeds.nextLong());
    }

    /** Scores [b, t, vocab] of the token that follows each of the INT32 tokens [b, t]. */
    @Override
    public Tensor forward(Tensor ids) {
        return head(features(ids));
    }

    /** What the blocks make of the tokens [b, t]: [b, t, dim]. */
    Tensor features(Tensor ids) {
        int[] position = new int[ids.dim(1)];
        Arrays.setAll(position, i -> i);
        Tensor x = dropout.forward(tokens.forward(ids).add(positions.forward(Tensor.of(position, position.length))));
        for (TransformerBlock block : blocks) {
            x = block.forward(x);
        }
        return finalNorm.forward(x);
    }

    /** The head's scores for features [..., dim]. */
    Tensor head(Tensor features) {
        return Lora.apply(head, headLora, features);
    }

    GptConfig config() {
        return config;
    }

    @Override
    public List<Tensor> parameters() {
        List<Tensor> all = new ArrayList<>(super.parameters());
        all.addAll(head.parameters());
        return Collections.unmodifiableList(all);
    }

    /** The parameters that training changes. */
    List<Tensor> trainable() {
        return parameters().stream().filter(Tensor::requiresGrad).toList();
    }

    /** The number of values that training changes. */
    long trainableCount() {
        return trainable().stream().mapToLong(Tensor::numel).sum();
    }

    /** Turns training of every parameter off. */
    void freeze() {
        parameters().forEach(p -> p.requiresGrad(false));
    }

    /** Turns training of the last transformer block and the final LayerNorm back on. */
    void unfreezeLastBlock() {
        blocks.getLast().parameters().forEach(p -> p.requiresGrad(true));
        finalNorm.parameters().forEach(p -> p.requiresGrad(true));
    }

    /** Replaces the head with a new one that scores {@code classes} classes. */
    void replaceHead(int classes, long seed) {
        head.close();
        head = new Linear(config.dim(), classes, seed);
    }

    /** Freezes the model and adds a trainable low-rank update to every linear layer, the head's included. */
    void addLora(int rank, float alpha, long seed) {
        SplittableRandom seeds = new SplittableRandom(seed);
        freeze();
        for (TransformerBlock block : blocks) {
            block.attention.addLora(rank, alpha, seeds);
            block.feedForward.addLora(rank, alpha, seeds);
        }
        headLora = child(new Lora(head, rank, alpha, seeds.nextLong()));
    }

    /** The directory of OpenAI's GPT-2 in size small, medium, large or xl, downloaded from Hugging Face on first use. */
    static Path download(String size) throws IOException {
        String repo = switch (size) {
            case "small" -> "gpt2";
            case "medium", "large", "xl" -> "gpt2-" + size;
            default -> throw new IllegalArgumentException("GPT-2 comes in small, medium, large and xl, not " + size);
        };
        return Examples.huggingFace(repo, "config.json", "model.safetensors", "tokenizer.json");
    }

    /** OpenAI's weights from a directory of {@link #download}. */
    static GptModel pretrained(Path dir) throws IOException {
        HfCheckpoint w = HfCheckpoint.open(dir);
        GptConfig c = new GptConfig(w.configInt("vocab_size"), w.configInt("n_positions", "n_ctx"), w.configInt("n_embd"), w.configInt("n_head"),
                w.configInt("n_layer"), 0, true);
        GptModel m = new GptModel(c, 0);
        w.load(m.tokens.weight(), "wte.weight");
        w.load(m.positions.weight(), "wpe.weight");
        for (int i = 0; i < c.layers(); i++) {
            TransformerBlock block = m.blocks.get(i);
            String h = "h." + i + ".";
            w.load(block.norm1.scale, h + "ln_1.weight");
            w.load(block.norm1.shift, h + "ln_1.bias");
            loadAttention(w, block.attention, h + "attn.", c.dim());
            w.load(block.norm2.scale, h + "ln_2.weight");
            w.load(block.norm2.shift, h + "ln_2.bias");
            loadLinear(w, block.feedForward.expand, h + "mlp.c_fc");
            loadLinear(w, block.feedForward.contract, h + "mlp.c_proj");
        }
        w.load(m.finalNorm.scale, "ln_f.weight");
        w.load(m.finalNorm.shift, "ln_f.bias");
        // GPT-2 scores tokens with its token embedding
        w.load(m.head.weight(), "wte.weight");
        return m;
    }

    private static void loadLinear(HfCheckpoint w, Linear linear, String name) {
        w.loadTransposed(linear.weight(), name + ".weight");
        w.load(linear.bias(), name + ".bias");
    }

    /** GPT-2 keeps the query, key and value projections side by side in one [dim, 3 dim] matrix. */
    private static void loadAttention(HfCheckpoint w, MultiHeadAttention attention, String name, int dim) {
        float[] weight = w.floats(name + "c_attn.weight", dim, 3 * dim);
        float[] bias = w.floats(name + "c_attn.bias", 3 * dim);
        Linear[] projections = { attention.query(), attention.key(), attention.value() };
        for (int p = 0; p < 3; p++) {
            float[] part = new float[dim * dim];
            for (int in = 0; in < dim; in++) {
                for (int out = 0; out < dim; out++) {
                    part[out * dim + in] = weight[in * 3 * dim + p * dim + out];
                }
            }
            projections[p].weight().copyFrom(part);
            projections[p].bias().copyFrom(Arrays.copyOfRange(bias, p * dim, (p + 1) * dim));
        }
        loadLinear(w, attention.out(), name + "c_proj");
    }
}
