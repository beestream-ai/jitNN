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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;

import ai.beestream.jitnn.Buckets;
import ai.beestream.jitnn.examples.Examples;
import ai.beestream.jitnn.io.Json;

/** The texts the chapters train on, downloaded once. */
final class Data {

    private static final String BOOK = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/";

    private Data() {
    }

    /** "The Verdict", a short story by Edith Wharton from 1908. */
    static String theVerdict() throws IOException {
        return Files.readString(Examples.download(BOOK + "ch02/01_main-chapter-code/the-verdict.txt", directory().resolve("the-verdict.txt")));
    }

    /** Where the chapters keep their data. */
    static Path directory() {
        return Examples.dataDir().resolve("llm");
    }

    /** A text message, and whether it is spam. */
    record Message(String text, boolean spam) {
    }

    /** The SMS Spam Collection (UCI), cut down to as many normal messages as there are spam ones, in random order. */
    static List<Message> messages(long seed) throws IOException {
        Path dir = directory().resolve("sms-spam");
        Path file = dir.resolve("SMSSpamCollection");
        if (!Files.exists(file)) {
            Examples.unzip(Examples.download("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", dir.resolve("sms-spam.zip")), dir);
        }
        List<Message> spam = new ArrayList<>();
        List<Message> normal = new ArrayList<>();
        for (String line : Files.readAllLines(file)) {
            String[] labelAndText = line.split("\t", 2);
            boolean isSpam = labelAndText[0].equals("spam");
            (isSpam ? spam : normal).add(new Message(labelAndText[1], isSpam));
        }
        Random random = new Random(seed);
        Collections.shuffle(normal, random);
        List<Message> balanced = new ArrayList<>(normal.subList(0, spam.size()));
        balanced.addAll(spam);
        Collections.shuffle(balanced, random);
        return balanced;
    }

    /** Messages as rows of {@code length} tokens, cut or padded at the end, with class 1 for spam. */
    static Function<int[], Batch> classified(List<Message> messages, BpeTokenizer tokenizer, int length) {
        int[][] encoded = messages.stream().map(m -> tokenizer.encode(m.text())).toArray(int[][]::new);
        return rows -> {
            int[] x = new int[rows.length * length];
            Arrays.fill(x, tokenizer.endOfText());
            int[] y = new int[rows.length];
            for (int r = 0; r < rows.length; r++) {
                int[] text = encoded[rows[r]];
                System.arraycopy(text, 0, x, r * length, Math.min(text.length, length));
                y[r] = messages.get(rows[r]).spam() ? 1 : 0;
            }
            return new Batch(x, y, null, rows.length, length);
        };
    }

    /** A task, what it is about (may be empty), and a good answer. */
    record Instruction(String instruction, String input, String output) {

        /** The task in the Alpaca prompt format, up to where the answer starts. */
        String prompt() {
            return "Below is an instruction that describes a task. Write a response that appropriately completes the request."
                    + "\n\n### Instruction:\n" + instruction
                    + (input.isEmpty() ? "" : "\n\n### Input:\n" + input);
        }

        /** The task and its answer, as the model should learn to write them. */
        String text() {
            return prompt() + "\n\n### Response:\n" + output;
        }
    }

    /** The book's 1,100 instructions with answers. */
    static List<Instruction> instructions() throws IOException {
        Path file = Examples.download(BOOK + "ch07/01_main-chapter-code/instruction-data.json", directory().resolve("instruction-data.json"));
        List<Instruction> out = new ArrayList<>();
        for (Object entry : (List<?>) Json.parse(file)) {
            Map<?, ?> e = (Map<?, ?>) entry;
            out.add(new Instruction((String) e.get("instruction"), (String) e.get("input"), (String) e.get("output")));
        }
        return out;
    }

    /**
     * Instructions as next-token prediction: each text ends with one end-of-text token, which the
     * model has to learn, and is padded with more of them, which count nothing in the loss. Batches
     * are as long as their longest text, rounded up to one of a few lengths that each compile once,
     * and never longer than {@code context}.
     */
    static Function<int[], Batch> instructionBatches(List<Instruction> instructions, BpeTokenizer tokenizer, int context) {
        int[][] encoded = instructions.stream().map(i -> tokenizer.encode(i.text())).toArray(int[][]::new);
        Buckets lengths = Buckets.multiplesOf(64, context);
        return rows -> {
            int longest = Arrays.stream(rows).map(r -> encoded[r].length).max().orElseThrow();
            int length = Math.min(context, lengths.size(Math.min(longest, context)));
            int[] x = new int[rows.length * length];
            int[] y = new int[rows.length * length];
            Arrays.fill(x, tokenizer.endOfText());
            Arrays.fill(y, tokenizer.endOfText());
            float[] weights = new float[rows.length * length];
            int counted = 0;
            for (int r = 0; r < rows.length; r++) {
                int[] text = encoded[rows[r]];
                int n = Math.min(text.length, length);
                System.arraycopy(text, 0, x, r * length, n);
                System.arraycopy(text, 1, y, r * length, Math.min(text.length - 1, length));
                Arrays.fill(weights, r * length, r * length + n, 1);
                counted += n;
            }
            for (int i = 0; i < weights.length; i++) {
                weights[i] /= counted;
            }
            return new Batch(x, y, weights, rows.length, length);
        };
    }
}
