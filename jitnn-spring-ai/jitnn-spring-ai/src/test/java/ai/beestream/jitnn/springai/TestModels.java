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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.models.Bert;
import ai.beestream.jitnn.onnx.OnnxExport;
import ai.beestream.jitnn.onnx.OnnxModel;

/** Small models and a tokenizer for the tests. */
final class TestModels {

    static final int VOCAB = 8;
    static final int BERT_WIDTH = 32;

    private TestModels() {
    }

    /** A WordPiece tokenizer.json: [CLS] text [SEP] over a few words. */
    static void writeTokenizer(Path directory) throws IOException {
        Files.writeString(directory.resolve("tokenizer.json"), """
                {"added_tokens":[{"id":0,"content":"[PAD]","special":true},{"id":1,"content":"[UNK]","special":true},
                  {"id":2,"content":"[CLS]","special":true},{"id":3,"content":"[SEP]","special":true}],
                 "normalizer":{"type":"BertNormalizer","lowercase":true},
                 "pre_tokenizer":{"type":"BertPreTokenizer"},
                 "post_processor":{"type":"TemplateProcessing",
                   "single":[{"SpecialToken":{"id":"[CLS]","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"[SEP]","type_id":0}}],
                   "pair":[],
                   "special_tokens":{"[CLS]":{"id":"[CLS]","ids":[2]},"[SEP]":{"id":"[SEP]","ids":[3]}}},
                 "model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"dog":4,"cat":5,"bird":6,"a":7}}}
                """);
    }

    /** A model without fixed sizes whose token vectors are rows of a table: token t is (t, t * t). */
    static OnnxModel table() {
        ByteBuffer raw = ByteBuffer.allocate(VOCAB * 2 * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int t = 0; t < VOCAB; t++) {
            raw.putFloat(t).putFloat(t * t);
        }
        raw.flip();
        long[] any = { -1, -1 };
        String[] names = { "batch", "sequence" };
        return OnnxModel.of(new OnnxModel.Graph("table",
                List.of(new OnnxModel.Node("gather", "Gather", "", List.of("table", "input_ids"), List.of("last_hidden_state"), Map.of())),
                Map.of("table", new OnnxModel.TensorData("table", new long[] { VOCAB, 2 }, OnnxModel.FLOAT, raw)),
                List.of(new OnnxModel.ValueInfo("input_ids", OnnxModel.INT64, any, names), new OnnxModel.ValueInfo("attention_mask", OnnxModel.INT64, any, names)),
                List.of(new OnnxModel.ValueInfo("last_hidden_state", OnnxModel.FLOAT, new long[] { -1, -1, -1 }, new String[] { "batch", "sequence", null }))),
                Map.of("", 17L));
    }

    /** A BERT encoder with random weights, exported for {@code batch} texts of {@code length} tokens. */
    static void writeBert(Path file, int batch, int length) throws IOException {
        Bert bert = new Bert(VOCAB, 32, BERT_WIDTH, 4, 2, 64, 2, true, 13);
        bert.train(false);
        int[] zeros = new int[batch * length];
        OnnxExport.export(file, x -> bert.encode(x[0], x[2], x[1].to(DType.F32).mul(10000f).add(-10000f).reshape(batch, 1, 1, length)),
                new Tensor[] { Tensor.of(zeros, batch, length), Tensor.of(zeros, batch, length), Tensor.of(zeros, batch, length) },
                new String[] { "input_ids", "attention_mask", "token_type_ids" }, "last_hidden_state");
    }
}
