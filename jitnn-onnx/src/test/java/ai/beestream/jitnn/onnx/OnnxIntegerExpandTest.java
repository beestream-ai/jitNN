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
package ai.beestream.jitnn.onnx;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Tensor;
import org.junit.jupiter.api.Test;

/** Expand of an integer input, as Hugging Face's BERT exports broadcast the attention mask. */
class OnnxIntegerExpandTest {

    @Test
    void anIntegerMaskIsBroadcast() {
        ByteBuffer shape = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN).putLong(2).putLong(2).putLong(3).flip();
        OnnxModel model = OnnxModel.of(new OnnxModel.Graph("expand",
                List.of(new OnnxModel.Node("expand", "Expand", "", List.of("mask", "shape"), List.of("y"), Map.of())),
                Map.of("shape", new OnnxModel.TensorData("shape", new long[] { 3 }, OnnxModel.INT64, shape)),
                List.of(new OnnxModel.ValueInfo("mask", OnnxModel.INT64, new long[] { 2, 1, 3 })),
                List.of(new OnnxModel.ValueInfo("y", OnnxModel.INT64, new long[] { 2, 2, 3 }))), Map.of("", 17L));
        try (OnnxSession session = OnnxSession.of(model, false)) {
            Tensor y = session.run(Map.of("mask", Tensor.of(new int[] { 1, 1, 0, 1, 0, 0 }, 2, 1, 3))).get("y");
            assertEquals(DType.I32, y.dtype());
            assertArrayEquals(new int[] { 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0 }, y.toIntArray());
        }
    }
}
