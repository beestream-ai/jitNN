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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.text.Tokenizer;
import ai.beestream.jitnn.onnx.OnnxModel.ValueInfo;
import ai.beestream.jitnn.onnx.OnnxSession;
import org.jspecify.annotations.Nullable;

/**
 * Embeds texts with an ONNX encoder. Texts of similar length run together, padded to a power of two
 * of texts and of tokens, so that requests of any size share a few compiled plans. A model exported
 * with a fixed batch or sequence length is fed that shape.
 */
final class OnnxEmbedder implements Embedder {

    private static final String IDS = "input_ids";
    private static final String MASK = "attention_mask";
    private static final String TYPES = "token_type_ids";
    /** The pooled output of models exported by sentence-transformers. */
    private static final String SENTENCE_EMBEDDING = "sentence_embedding";
    private static final int MIN_LENGTH = 16;

    private final OnnxSession session;
    private final Tokenizer tokenizer;
    private final String output;
    private final Pooling pooling;
    private final boolean normalize;
    private final boolean typeIds;
    /** The model's fixed batch and sequence length, or -1. */
    private final int fixedBatch;
    private final int fixedLength;
    private final int maxLength;
    private final int batchSize;
    private volatile int dimensions;

    OnnxEmbedder(OnnxSession session, Tokenizer tokenizer, @Nullable String output, Pooling pooling, boolean normalize, int maxLength, int batchSize) {
        this.session = session;
        this.tokenizer = tokenizer;
        this.pooling = pooling;
        this.normalize = normalize;
        List<String> inputs = session.inputNames();
        if (!inputs.contains(IDS) || !inputs.contains(MASK) || !Set.of(IDS, MASK, TYPES).containsAll(inputs)) {
            throw new IllegalArgumentException("not a text embedding model: it takes " + inputs + ", not " + IDS + ", " + MASK + " and optionally " + TYPES);
        }
        this.typeIds = inputs.contains(TYPES);
        List<String> outputs = session.outputNames();
        if (output != null && !outputs.contains(output)) {
            throw new IllegalArgumentException("the model has no output '" + output + "'; it has " + outputs);
        }
        this.output = output != null ? output : outputs.contains(SENTENCE_EMBEDDING) ? SENTENCE_EMBEDDING : outputs.get(0);
        ValueInfo ids = info(session.model().graph().inputs(), IDS);
        this.fixedBatch = fixed(ids, 0);
        this.fixedLength = fixed(ids, 1);
        this.maxLength = fixedLength > 0 ? Math.min(maxLength, fixedLength) : maxLength;
        this.batchSize = fixedBatch > 0 ? fixedBatch : batchSize;
        ValueInfo out = info(session.model().graph().outputs(), this.output);
        this.dimensions = out.dims() == null ? -1 : fixed(out, out.dims().length - 1);
        int batches = fixedBatch > 0 ? 1 : log2(powerOfTwo(batchSize)) + 1;
        int lengths = fixedLength > 0 ? 1 : Math.max(log2(powerOfTwo(this.maxLength)) - log2(MIN_LENGTH), 0) + 1;
        JitnnRuntime.reservePlans(batches * lengths);
    }

    private static ValueInfo info(List<ValueInfo> values, String name) {
        return values.stream().filter(v -> v.name().equals(name)).findFirst().orElseThrow();
    }

    private static int fixed(ValueInfo v, int axis) {
        return v.dims() != null && axis >= 0 && axis < v.dims().length && v.dims()[axis] > 0 ? Math.toIntExact(v.dims()[axis]) : -1;
    }

    private static int powerOfTwo(int n) {
        return n <= 1 ? 1 : Integer.highestOneBit(n - 1) << 1;
    }

    private static int log2(int powerOfTwo) {
        return Integer.numberOfTrailingZeros(powerOfTwo);
    }

    @Override
    public int dimensions() {
        if (dimensions <= 0) {
            dimensions = embed(List.of("dimensions")).vectors().get(0).length;
        }
        return dimensions;
    }

    @Override
    public Result embed(List<String> texts) {
        List<Tokenizer.Encoding> encodings = new ArrayList<>(texts.size());
        List<Integer> order = new ArrayList<>(texts.size());
        int tokens = 0;
        for (String text : texts) {
            Tokenizer.Encoding e = tokenizer.encode(text, null, maxLength);
            order.add(encodings.size());
            encodings.add(e);
            tokens += e.ids().length;
        }
        // texts of similar length together, for little padding
        order.sort(Comparator.comparingInt(i -> encodings.get(i).ids().length));
        float[][] vectors = new float[texts.size()][];
        for (int from = 0; from < order.size(); from += batchSize) {
            List<Integer> rows = order.subList(from, Math.min(from + batchSize, order.size()));
            run(rows, encodings, vectors);
        }
        return new Result(Arrays.asList(vectors), tokens);
    }

    private void run(List<Integer> rows, List<Tokenizer.Encoding> encodings, float[][] vectors) {
        int batch = fixedBatch > 0 ? fixedBatch : powerOfTwo(rows.size());
        int longest = encodings.get(rows.get(rows.size() - 1)).ids().length;
        int length = fixedLength > 0 ? fixedLength : Math.max(longest, Math.min(Math.max(powerOfTwo(longest), MIN_LENGTH), maxLength));
        int[] ids = new int[batch * length];
        int[] mask = new int[batch * length];
        int[] types = new int[batch * length];
        float[] weights = new float[batch * length];
        Arrays.fill(ids, tokenizer.padId());
        for (int r = 0; r < batch; r++) {
            int at = r * length;
            if (r >= rows.size()) {
                // an unused row attends to one token: attention over none can give NaN
                mask[at] = 1;
                continue;
            }
            Tokenizer.Encoding e = encodings.get(rows.get(r));
            int n = e.ids().length;
            System.arraycopy(e.ids(), 0, ids, at, n);
            System.arraycopy(e.typeIds(), 0, types, at, n);
            Arrays.fill(mask, at, at + Math.max(n, 1), 1);
            switch (pooling) {
                case MEAN -> Arrays.fill(weights, at, at + n, 1f / Math.max(n, 1));
                case CLS -> weights[at] = 1f;
                case LAST_TOKEN -> weights[at + Math.max(n - 1, 0)] = 1f;
            }
        }
        Map<String, Tensor> inputs = new HashMap<>();
        inputs.put(IDS, Tensor.of(ids, batch, length));
        inputs.put(MASK, Tensor.of(mask, batch, length));
        if (typeIds) {
            inputs.put(TYPES, Tensor.of(types, batch, length));
        }
        Tensor y = session.run(inputs).get(output);
        if (y.rank() == 3) {
            y = y.mul(Tensor.of(weights, batch, length, 1)).sum(1, false);
        } else if (y.rank() != 2) {
            throw new IllegalStateException("the model's output '" + output + "' has shape " + y.shape() + ", neither [texts, tokens, width] nor [texts, width]");
        }
        int width = y.dim(1);
        float[] all = y.toFloatArray();
        for (int r = 0; r < rows.size(); r++) {
            float[] v = Arrays.copyOfRange(all, r * width, (r + 1) * width);
            if (normalize) {
                normalize(v);
            }
            vectors[rows.get(r)] = v;
        }
    }

    private static void normalize(float[] v) {
        double sum = 0;
        for (float x : v) {
            sum += (double) x * x;
        }
        if (sum > 0) {
            double scale = 1 / Math.sqrt(sum);
            for (int i = 0; i < v.length; i++) {
                v[i] = (float) (v[i] * scale);
            }
        }
    }

    @Override
    public void close() {
        session.close();
    }
}
