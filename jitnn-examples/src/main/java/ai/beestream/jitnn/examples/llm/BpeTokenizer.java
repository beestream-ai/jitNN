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

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import ai.beestream.jitnn.examples.Examples;
import ai.beestream.jitnn.io.Json;

/**
 * Byte-pair encoding from scratch, as GPT-2 does it: text is split into words, every word into
 * bytes, and the pairs of neighbouring symbols are merged in the order training learned them.
 * {@link #train} learns the merges from a text; {@link #load} reads GPT-2's own.
 */
final class BpeTokenizer {

    static final String END_OF_TEXT = "<|endoftext|>";

    /** GPT-2's words: contractions, letters, digits and other symbols, each with the space before it. */
    private static final Pattern WORDS = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+", Pattern.UNICODE_CHARACTER_CLASS);

    /** A printable character for every byte, so that symbols are ordinary strings (a space is "\u0120"). */
    private static final char[] BYTE_TO_CHAR = new char[256];
    private static final Map<Character, Integer> CHAR_TO_BYTE = new HashMap<>();

    static {
        int next = 256;
        for (int b = 0; b < 256; b++) {
            boolean printable = b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE;
            BYTE_TO_CHAR[b] = (char) (printable ? b : next++);
            CHAR_TO_BYTE.put(BYTE_TO_CHAR[b], b);
        }
    }

    private record Pair(String left, String right) {
    }

    private final Map<String, Integer> ids;
    private final String[] symbols;
    private final Map<Pair, Integer> ranks;
    private final Map<String, int[]> cache = new HashMap<>();

    private BpeTokenizer(Map<String, Integer> ids, List<Pair> merges) {
        this.ids = ids;
        this.symbols = new String[ids.values().stream().mapToInt(Integer::intValue).max().orElse(-1) + 1];
        ids.forEach((symbol, id) -> symbols[id] = symbol);
        this.ranks = new HashMap<>();
        for (Pair merge : merges) {
            ranks.putIfAbsent(merge, ranks.size());
        }
    }

    /** Learns a vocabulary of up to {@code vocabSize} symbols: the 256 bytes, the most frequent merges, and the end-of-text token. */
    static BpeTokenizer train(String text, int vocabSize) {
        if (vocabSize < 257) {
            throw new IllegalArgumentException("a vocabulary needs the 256 bytes and " + END_OF_TEXT + ", not " + vocabSize + " symbols");
        }
        Map<String, Integer> ids = new LinkedHashMap<>();
        for (char c : BYTE_TO_CHAR) {
            ids.put(String.valueOf(c), ids.size());
        }
        // each distinct word once, with how often it occurs
        Map<List<String>, Integer> words = new LinkedHashMap<>();
        for (Matcher m = WORDS.matcher(text); m.find();) {
            words.merge(bytesOf(m.group()), 1, Integer::sum);
        }
        List<Pair> merges = new ArrayList<>();
        while (ids.size() < vocabSize - 1) {
            Map<Pair, Integer> counts = new HashMap<>();
            words.forEach((word, count) -> {
                for (int i = 0; i + 1 < word.size(); i++) {
                    counts.merge(new Pair(word.get(i), word.get(i + 1)), count, Integer::sum);
                }
            });
            // the most frequent pair; ties go to the alphabetically first, so that training is reproducible
            Pair best = null;
            for (Map.Entry<Pair, Integer> e : counts.entrySet()) {
                int byCount = best == null ? 1 : Integer.compare(e.getValue(), counts.get(best));
                if (byCount > 0 || byCount == 0 && (e.getKey().left + " " + e.getKey().right).compareTo(best.left + " " + best.right) < 0) {
                    best = e.getKey();
                }
            }
            if (best == null || counts.get(best) < 2) {
                break;
            }
            merges.add(best);
            ids.putIfAbsent(best.left + best.right, ids.size());
            Map<List<String>, Integer> merged = new LinkedHashMap<>();
            for (Map.Entry<List<String>, Integer> e : words.entrySet()) {
                merged.merge(merge(e.getKey(), best), e.getValue(), Integer::sum);
            }
            words = merged;
        }
        ids.put(END_OF_TEXT, ids.size());
        return new BpeTokenizer(ids, merges);
    }

    /** GPT-2's tokenizer, downloaded from Hugging Face on first use, without the model's weights. */
    static BpeTokenizer gpt2() throws IOException {
        return load(Examples.huggingFace("gpt2", "tokenizer.json"));
    }

    /** GPT-2's vocabulary and merges, from the {@code tokenizer.json} of a Hugging Face model directory. */
    static BpeTokenizer load(Path dir) throws IOException {
        Map<?, ?> model = (Map<?, ?>) ((Map<?, ?>) Json.parse(dir.resolve("tokenizer.json"))).get("model");
        Map<String, Integer> ids = new HashMap<>();
        ((Map<?, ?>) model.get("vocab")).forEach((symbol, id) -> ids.put((String) symbol, ((Number) id).intValue()));
        List<Pair> merges = new ArrayList<>();
        for (Object merge : (List<?>) model.get("merges")) {
            // "a b" in older files, ["a", "b"] in newer ones
            List<?> pair = merge instanceof List<?> l ? l : Arrays.asList(((String) merge).split(" "));
            merges.add(new Pair((String) pair.get(0), (String) pair.get(1)));
        }
        return new BpeTokenizer(ids, merges);
    }

    /** The number of tokens. */
    int vocabSize() {
        return symbols.length;
    }

    /** The id of {@link #END_OF_TEXT}, which also pads. */
    int endOfText() {
        return ids.get(END_OF_TEXT);
    }

    /** The token ids of {@code text}; {@link #END_OF_TEXT} in it becomes the one special token. */
    int[] encode(String text) {
        List<int[]> parts = new ArrayList<>();
        int from = 0;
        for (int at; (at = text.indexOf(END_OF_TEXT, from)) >= 0; from = at + END_OF_TEXT.length()) {
            encodeWords(text.substring(from, at), parts);
            parts.add(new int[] { endOfText() });
        }
        encodeWords(text.substring(from), parts);
        return parts.stream().flatMapToInt(Arrays::stream).toArray();
    }

    /** The text of {@code tokens}. */
    String decode(int... tokens) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int token : tokens) {
            if (token == endOfText()) {
                bytes.writeBytes(END_OF_TEXT.getBytes(StandardCharsets.UTF_8));
                continue;
            }
            for (char c : symbols[token].toCharArray()) {
                bytes.write(CHAR_TO_BYTE.get(c));
            }
        }
        return bytes.toString(StandardCharsets.UTF_8);
    }

    private void encodeWords(String text, List<int[]> out) {
        for (Matcher m = WORDS.matcher(text); m.find();) {
            out.add(cache.computeIfAbsent(m.group(), this::encodeWord));
        }
    }

    /** Applies the merges to one word, the earliest learned first, until none is left. */
    private int[] encodeWord(String text) {
        List<String> word = bytesOf(text);
        while (word.size() > 1) {
            Pair best = null;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i + 1 < word.size(); i++) {
                Pair pair = new Pair(word.get(i), word.get(i + 1));
                int rank = ranks.getOrDefault(pair, Integer.MAX_VALUE);
                if (rank < bestRank) {
                    best = pair;
                    bestRank = rank;
                }
            }
            if (best == null) {
                break;
            }
            word = merge(word, best);
        }
        return word.stream().mapToInt(ids::get).toArray();
    }

    private static List<String> bytesOf(String word) {
        List<String> out = new ArrayList<>();
        for (byte b : word.getBytes(StandardCharsets.UTF_8)) {
            out.add(String.valueOf(BYTE_TO_CHAR[b & 0xFF]));
        }
        return out;
    }

    /** {@code word} with every occurrence of {@code pair} joined into one symbol. */
    private static List<String> merge(List<String> word, Pair pair) {
        List<String> out = new ArrayList<>(word.size());
        for (int i = 0; i < word.size(); i++) {
            if (i + 1 < word.size() && word.get(i).equals(pair.left) && word.get(i + 1).equals(pair.right)) {
                out.add(pair.left + pair.right);
                i++;
            } else {
                out.add(word.get(i));
            }
        }
        return out;
    }
}
