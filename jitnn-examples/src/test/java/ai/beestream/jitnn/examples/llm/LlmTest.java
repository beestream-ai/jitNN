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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.Collectors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.StateDict;
import ai.beestream.jitnn.nn.models.GPT2;
import ai.beestream.jitnn.nn.text.Tokenizer;

/** The building blocks of the from-scratch LLM, without downloads: against jitNN's own operators and the book's printed numbers. */
class LlmTest {

    private static final String TEXT = "the cat sat on the mat; the cat ate. It's 2026, na\u00efve caf\u00e9 \ud83d\ude00\n\n  the end";

    private static GptConfig tiny(int vocab) {
        return new GptConfig(vocab, 16, 24, 4, 2, 0, true);
    }

    @Test
    void tokenizerRoundTripsAndMerges() {
        BpeTokenizer t = BpeTokenizer.train(TEXT, 300);
        assertEquals(TEXT, t.decode(t.encode(TEXT)));
        assertEquals(1, t.encode(" the").length);
        assertTrue(t.encode(TEXT).length < TEXT.getBytes(java.nio.charset.StandardCharsets.UTF_8).length);
        String unseen = "zebra \u4f60\u597d<|endoftext|>!";
        int[] ids = t.encode(unseen);
        assertEquals(unseen, t.decode(ids));
        assertEquals(1, Arrays.stream(ids).filter(i -> i == t.endOfText()).count());
    }

    @Test
    void aLoadedTokenizerGivesGpt2sIds(@TempDir Path dir) throws Exception {
        // the start of GPT-2's vocabulary: the printable bytes, the other bytes, the first merges
        Map<String, Integer> vocab = new LinkedHashMap<>();
        for (int b = '!'; b < 256; b++) {
            if (b <= '~' || b >= 0xA1 && b != 0xAD) {
                vocab.put(String.valueOf((char) b), vocab.size());
            }
        }
        for (int c = 256; vocab.size() < 256; c++) {
            vocab.put(String.valueOf((char) c), vocab.size());
        }
        List<List<String>> merges = List.of(List.of("\u0120", "t"), List.of("\u0120", "a"), List.of("h", "e"), List.of("i", "n"), List.of("r", "e"),
                List.of("o", "n"), List.of("\u0120t", "he"), List.of("e", "r"));
        merges.forEach(m -> vocab.put(String.join("", m), vocab.size()));
        vocab.put(BpeTokenizer.END_OF_TEXT, vocab.size());

        String text = "the hen, on the rein: then there" + BpeTokenizer.END_OF_TEXT + TEXT;
        // older files write a merge as "a b", newer ones as ["a", "b"]
        for (boolean pairs : new boolean[] { false, true }) {
            String json = """
                    {"added_tokens": [{"id": 264, "content": "<|endoftext|>", "special": true}],
                     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
                     "model": {"type": "BPE", "vocab": {%s}, "merges": [%s]}}
                    """.formatted(vocab.entrySet().stream().map(e -> quoted(e.getKey()) + ": " + e.getValue()).collect(Collectors.joining(", ")),
                    merges.stream().map(m -> pairs ? "[" + quoted(m.get(0)) + ", " + quoted(m.get(1)) + "]" : quoted(String.join(" ", m)))
                            .collect(Collectors.joining(", ")));
            Files.writeString(dir.resolve("tokenizer.json"), json);
            BpeTokenizer t = BpeTokenizer.load(dir);
            assertEquals(265, t.vocabSize());
            assertEquals(264, t.endOfText());
            assertArrayEquals(new int[] { 83, 258, 262, 77, 264, 0 }, t.encode("the then<|endoftext|>!"));
            // "h e" was learned before "e r"
            assertArrayEquals(new int[] { 258, 81 }, t.encode("her"));
            assertArrayEquals(Tokenizer.load(dir.resolve("tokenizer.json")).tokenize(text), t.encode(text));
            assertEquals(text, t.decode(t.encode(text)));
        }
    }

    private static String quoted(String s) {
        return '"' + s.replace("\\", "\\\\").replace("\"", "\\\"") + '"';
    }

    @Test
    void windowsPredictTheNextToken() {
        int[] tokens = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
        assertEquals(2, Batches.windowCount(tokens, 4, 4));
        assertEquals(1, Batches.windowCount(Arrays.copyOf(tokens, 8), 4, 4));
        assertEquals(0, Batches.windowCount(Arrays.copyOf(tokens, 4), 4, 4));
        Batch b = Batches.evaluation(2, 8, Batches.windows(tokens, 4, 4)).iterator().next();
        assertArrayEquals(new int[] { 0, 1, 2, 3, 4, 5, 6, 7 }, b.inputs());
        assertArrayEquals(new int[] { 1, 2, 3, 4, 5, 6, 7, 8 }, b.targets());
    }

    @Test
    void trainingBatchesCoverTheDataOnceInANewOrder() {
        Batches batches = Batches.training(10, 3, 1, rows -> new Batch(rows, rows, null, rows.length, 1));
        int[] first = flatten(batches);
        int[] second = flatten(batches);
        assertEquals(9, Arrays.stream(first).distinct().count());
        assertTrue(!Arrays.equals(first, second));
    }

    private static int[] flatten(Batches batches) {
        return java.util.stream.StreamSupport.stream(batches.spliterator(), false).flatMapToInt(b -> Arrays.stream(b.inputs())).toArray();
    }

    @Test
    void instructionPaddingCountsOnlyTheFirstEndOfText() {
        BpeTokenizer t = BpeTokenizer.train(TEXT, 300);
        List<Data.Instruction> data = List.of(new Data.Instruction("a", "", "b"), new Data.Instruction("a", "c", "b"));
        int n0 = t.encode(data.get(0).text()).length;
        int n1 = t.encode(data.get(1).text()).length;
        Batch b = Data.instructionBatches(data, t, 1024).apply(new int[] { 0, 1 });
        assertEquals(0, b.length() % 64);
        assertEquals(t.endOfText(), b.targets()[n0 - 1]);
        assertTrue(b.weights()[n0 - 1] > 0);
        assertEquals(0, b.weights()[n0]);
        assertEquals(1.0f / (n0 + n1), b.weights()[0], 1e-7f);

        // a text longer than the context keeps the token that follows the cut as its last target
        Batch cut = Data.instructionBatches(data, t, 64).apply(new int[] { 1 });
        assertEquals(64, cut.length());
        assertEquals(t.encode(data.get(1).text())[64], cut.targets()[63]);

        // a context between two of the rounded lengths is still the limit
        assertEquals(70, Data.instructionBatches(data, t, 70).apply(new int[] { 1 }).length());
    }

    @Test
    void similarityMatchesTheBook() {
        Tensor x = Ch03Attention.words();
        Tensor w = Ch03Attention.similarity(x);
        assertArrayEquals(new float[] { 0.1385f, 0.2379f, 0.2333f, 0.1240f, 0.1082f, 0.1581f }, Arrays.copyOfRange(w.toFloatArray(), 6, 12), 1e-4f);
        assertArrayEquals(new float[] { 0.4419f, 0.6515f, 0.5683f }, Arrays.copyOfRange(w.matmul(x).toFloatArray(), 3, 6), 1e-4f);
    }

    @Test
    void partsMatchTheBuiltInOperators() {
        Tensor x = Tensor.normal(7, 0.5f, 2, 2, 5, 12);
        assertArrayEquals(F.layerNorm(x, Tensor.ones(12), Tensor.zeros(12), 1e-5f).toFloatArray(), new GptModel.LayerNorm(12).forward(x).toFloatArray(), 1e-5f);
        assertArrayEquals(x.geluTanh().toFloatArray(), GptModel.gelu(x).toFloatArray(), 1e-5f);

        MultiHeadAttention a = new MultiHeadAttention(12, 12, 3, 0, true, MultiHeadAttention.causalMask(8), new SplittableRandom(1));
        Tensor q = heads(a.query().forward(x));
        Tensor k = heads(a.key().forward(x));
        Tensor v = heads(a.value().forward(x));
        Tensor expected = a.out().forward(F.scaledDotProductAttention(q, k, v, null, true, -1).transpose(1, 2).reshape(2, 5, 12));
        assertArrayEquals(expected.toFloatArray(), a.forward(x).toFloatArray(), 1e-5f);
    }

    private static Tensor heads(Tensor x) {
        return x.reshape(2, 5, 3, 4).transpose(1, 2);
    }

    @Test
    void laterTokensDoNotChangeEarlierScores() {
        GptModel m = new GptModel(tiny(50), 1);
        float[] a = m.forward(Tensor.of(new int[] { 1, 2, 3, 4 }, 1, 4)).toFloatArray();
        float[] b = m.forward(Tensor.of(new int[] { 1, 2, 3, 9 }, 1, 4)).toFloatArray();
        assertArrayEquals(Arrays.copyOf(a, 150), Arrays.copyOf(b, 150), 1e-6f);
        assertTrue(!Arrays.equals(a, b));
    }

    @Test
    void pretrainedWeightsGiveTheScoresOfTheLibrarysGpt2(@TempDir Path dir) throws Exception {
        int vocab = 50, context = 16, dim = 24, layers = 2;
        Files.writeString(dir.resolve("config.json"), """
                {"model_type": "gpt2", "vocab_size": 50, "n_positions": 16, "n_embd": 24, "n_head": 4, "n_layer": 2, "layer_norm_epsilon": 1e-05}
                """);
        // OpenAI's layout: [in, out] matrices, with query, key and value side by side
        SplittableRandom random = new SplittableRandom(3);
        StateDict w = new StateDict();
        w.put("wte.weight", weights(random, vocab, dim)).put("wpe.weight", weights(random, context, dim));
        for (int i = 0; i < layers; i++) {
            String h = "h." + i + ".";
            w.put(h + "ln_1.weight", weights(random, dim)).put(h + "ln_1.bias", weights(random, dim));
            w.put(h + "attn.c_attn.weight", weights(random, dim, 3 * dim)).put(h + "attn.c_attn.bias", weights(random, 3 * dim));
            w.put(h + "attn.c_proj.weight", weights(random, dim, dim)).put(h + "attn.c_proj.bias", weights(random, dim));
            w.put(h + "ln_2.weight", weights(random, dim)).put(h + "ln_2.bias", weights(random, dim));
            w.put(h + "mlp.c_fc.weight", weights(random, dim, 4 * dim)).put(h + "mlp.c_fc.bias", weights(random, 4 * dim));
            w.put(h + "mlp.c_proj.weight", weights(random, 4 * dim, dim)).put(h + "mlp.c_proj.bias", weights(random, dim));
        }
        w.put("ln_f.weight", weights(random, dim)).put("ln_f.bias", weights(random, dim));
        w.save(dir.resolve("model.safetensors"));

        int[] ids = random.ints(2 * context, 0, vocab).toArray();
        float[] expected = GPT2.fromHuggingFace(dir).forward(Tensor.of(ids, 2, context)).toFloatArray();
        float[] scores = GptModel.pretrained(dir).forward(Tensor.of(ids, 2, context)).toFloatArray();
        assertEquals(2 * context * vocab, scores.length);
        assertArrayEquals(expected, scores, 1e-4f);
    }

    private static Tensor weights(SplittableRandom random, int... shape) {
        float[] values = new float[Arrays.stream(shape).reduce(1, (a, b) -> a * b)];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) random.nextDouble(-1, 1);
        }
        return Tensor.of(values, shape);
    }

    @Test
    void weightedLossIsTheMeanOverCountedTargets() {
        GptModel m = new GptModel(tiny(50), 1);
        int[] x = { 1, 2, 3, 4 };
        int[] y = { 2, 3, 4, 5 };
        float half = Trainer.nextTokenLoss(m, new Batch(x, y, new float[] { 0.5f, 0.5f, 0, 0 }, 1, 4)).item();
        float start = Trainer.nextTokenLoss(m, new Batch(Arrays.copyOf(x, 2), Arrays.copyOf(y, 2), null, 1, 2)).item();
        assertEquals(start, half, 1e-5f);
    }

    @Test
    void trainingLearnsASequenceAndWritesIt() {
        String text = "a b c d e f g h ".repeat(8);
        BpeTokenizer t = BpeTokenizer.train(text, 300);
        int[] tokens = t.encode(text);
        Batches data = Batches.training(Batches.windowCount(tokens, 16, 4), 2, 1, Batches.windows(tokens, 16, 4));
        GptModel m = new GptModel(tiny(t.vocabSize()), 1);
        Trainer trainer = new Trainer(m, Trainer::nextTokenLoss, data, data, 5e-3f, 1000, 1).withSchedule(25, 4, 1e-4, 1e-5);
        float before = trainer.meanLoss(data, 4);
        trainer.fit(25, () -> { });
        float after = trainer.meanLoss(data, 4);
        assertTrue(after < 0.2f && after < before / 5, before + " -> " + after);
        // longer than the context, so the window slides
        assertEquals(" e f g h a b c d e f g h a b c d e f g h".substring(0, 40), TextGenerator.greedy(m, t).complete("a b c d", 20));
    }

    @Test
    void anEmptyPromptStartsANewText() {
        BpeTokenizer t = BpeTokenizer.train(TEXT, 300);
        GptModel m = new GptModel(tiny(t.vocabSize()), 1);
        String fromEndOfText = TextGenerator.greedy(m, t).complete(BpeTokenizer.END_OF_TEXT, 5);
        assertTrue(!fromEndOfText.isEmpty());
        assertEquals(fromEndOfText, TextGenerator.greedy(m, t).complete("", 5));
    }

    @Test
    void loraStartsUnchangedAndTrainsOnlyTheUpdates() {
        GptModel m = new GptModel(tiny(50), 1);
        m.freeze();
        m.replaceHead(2, 5);
        Batch batch = new Batch(new int[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new int[] { 0, 1 }, null, 2, 4);
        float[] before = Trainer.classScores(m, batch).toFloatArray();
        m.addLora(4, 4, 9);
        assertArrayEquals(before, Trainer.classScores(m, batch).toFloatArray(), 1e-6f);
        // per block four 24 x 24 projections and 24 x 96 twice, then the 24 x 2 head
        assertEquals(2 * 4 * (4 * 48 + 2 * 120) + 4 * 26, m.trainableCount());

        float[][] frozen = m.parameters().stream().filter(p -> !p.requiresGrad()).map(Tensor::toFloatArray).toArray(float[][]::new);
        Batches data = Batches.evaluation(1, 1, rows -> batch);
        Trainer trainer = new Trainer(m, Trainer::classLoss, data, data, 1e-2f, 1000, 1);
        float loss = trainer.meanLoss(data, 1);
        trainer.fit(15, () -> { });
        assertTrue(trainer.meanLoss(data, 1) < loss / 2);
        float[][] now = m.parameters().stream().filter(p -> !p.requiresGrad()).map(Tensor::toFloatArray).toArray(float[][]::new);
        for (int i = 0; i < frozen.length; i++) {
            assertArrayEquals(frozen[i], now[i], 0);
        }
    }
}
