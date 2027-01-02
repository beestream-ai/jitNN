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
import java.util.Iterator;
import java.util.NoSuchElementException;
import java.util.Random;
import java.util.function.Function;

import ai.beestream.jitnn.examples.Examples;

/**
 * A data loader: goes over the examples of a data set in batches, in a new random order on every
 * pass when it shuffles. A training loader shuffles and drops an incomplete last batch.
 */
final class Batches implements Iterable<Batch> {

    private final int examples;
    private final int batchSize;
    private final Random shuffle;
    private final Function<int[], Batch> collate;

    private Batches(int examples, int batchSize, Random shuffle, Function<int[], Batch> collate) {
        this.examples = examples;
        this.batchSize = batchSize;
        this.shuffle = shuffle;
        this.collate = collate;
    }

    /** Shuffled batches of exactly {@code batchSize}; {@code collate} builds a batch from the indices of its examples. */
    static Batches training(int examples, int batchSize, long seed, Function<int[], Batch> collate) {
        return new Batches(examples, batchSize, new Random(seed), collate);
    }

    /** All examples in order; the last batch may be smaller. */
    static Batches evaluation(int examples, int batchSize, Function<int[], Batch> collate) {
        return new Batches(examples, batchSize, null, collate);
    }

    /**
     * Next-token prediction on {@code tokens}: windows of {@code length} tokens starting every
     * {@code stride} tokens, whose targets are the same windows one token further on.
     */
    static Function<int[], Batch> windows(int[] tokens, int length, int stride) {
        return rows -> {
            int[] x = new int[rows.length * length];
            int[] y = new int[rows.length * length];
            for (int r = 0; r < rows.length; r++) {
                System.arraycopy(tokens, rows[r] * stride, x, r * length, length);
                System.arraycopy(tokens, rows[r] * stride + 1, y, r * length, length);
            }
            return new Batch(x, y, null, rows.length, length);
        };
    }

    /** The number of windows {@link #windows} finds in {@code tokens}. */
    static int windowCount(int[] tokens, int length, int stride) {
        return tokens.length <= length ? 0 : (tokens.length - length - 1) / stride + 1;
    }

    /** The number of batches in one pass. */
    int size() {
        return shuffle != null ? examples / batchSize : (examples + batchSize - 1) / batchSize;
    }

    @Override
    public Iterator<Batch> iterator() {
        int[] order = new int[examples];
        Arrays.setAll(order, i -> i);
        int[] rows = shuffle != null ? Examples.permutation(examples, shuffle.nextLong()) : order;
        return new Iterator<>() {
            private int next;

            @Override
            public boolean hasNext() {
                return next < size();
            }

            @Override
            public Batch next() {
                if (!hasNext()) {
                    throw new NoSuchElementException();
                }
                int from = next++ * batchSize;
                return collate.apply(Arrays.copyOfRange(rows, from, Math.min(from + batchSize, examples)));
            }
        };
    }
}
