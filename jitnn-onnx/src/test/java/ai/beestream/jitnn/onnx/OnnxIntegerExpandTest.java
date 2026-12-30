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
        try (OnnxSession session = OnnxSession.of(expand(new long[] { 2, 1, 3 }, 2, 2, 3), false)) {
            Tensor y = session.run(Map.of("mask", Tensor.of(new int[] { 1, 1, 0, 1, 0, 0 }, 2, 1, 3))).get("y");
            assertEquals(DType.I32, y.dtype());
            assertArrayEquals(new int[] { 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0 }, y.toIntArray());
        }
    }

    /** 2^24 + 1 is no FP32 value. */
    @Test
    void integersThatAreNotBroadcastKeepTheirValue() {
        int[] big = { 16777217, Integer.MAX_VALUE };
        for (long[] to : new long[][] { { 1, 2 }, { 1, 1 }, { 1, 1, 2 } }) {
            try (OnnxSession session = OnnxSession.of(expand(new long[] { 1, 2 }, to), false)) {
                Tensor y = session.run(Map.of("mask", Tensor.of(big, 1, 2))).get("y");
                assertEquals(DType.I32, y.dtype());
                assertArrayEquals(big, y.toIntArray());
            }
        }
    }

    /** A graph that expands the INT64 input "mask" of shape {@code from} to {@code to}, as "y". */
    private static OnnxModel expand(long[] from, long... to) {
        ByteBuffer shape = ByteBuffer.allocate(8 * to.length).order(ByteOrder.LITTLE_ENDIAN);
        for (long d : to) {
            shape.putLong(d);
        }
        long[] out = to.clone();
        for (int i = 1; i <= from.length; i++) {
            out[to.length - i] = Math.max(out[to.length - i], from[from.length - i]);
        }
        return OnnxModel.of(new OnnxModel.Graph("expand",
                List.of(new OnnxModel.Node("expand", "Expand", "", List.of("mask", "shape"), List.of("y"), Map.of())),
                Map.of("shape", new OnnxModel.TensorData("shape", new long[] { to.length }, OnnxModel.INT64, shape.flip())),
                List.of(new OnnxModel.ValueInfo("mask", OnnxModel.INT64, from)),
                List.of(new OnnxModel.ValueInfo("y", OnnxModel.INT64, out))), Map.of("", 17L));
    }
}
