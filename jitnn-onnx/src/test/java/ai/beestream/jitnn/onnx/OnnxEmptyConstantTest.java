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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxModel.Attribute;
import ai.beestream.jitnn.onnx.OnnxModel.Node;
import ai.beestream.jitnn.onnx.OnnxModel.TensorData;
import ai.beestream.jitnn.onnx.OnnxModel.ValueInfo;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/**
 * Constants of shape [0]: exporters write an unused {@code roi} or {@code scales} of Resize like that.
 * Run on the host backends here and on the accelerator by {@link OnnxEmptyConstantAccelTest}.
 */
class OnnxEmptyConstantTest {

    private static final float[] TWICE = { 1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4 };

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void resizeWithEmptyConstantsOnTheReferenceBackend() {
        check(Backend.REFERENCE);
    }

    @Test
    void resizeWithEmptyConstantsOnTheCpu() {
        check(Backend.CPU);
    }

    static void check(Backend backend) {
        ByteBuffer raw = ByteBuffer.allocateDirect(32).order(ByteOrder.LITTLE_ENDIAN);
        for (long size : new long[] { 1, 1, 4, 4 }) {
            raw.putLong(size);
        }
        TensorData sizes = new TensorData("sizes", new long[] { 4 }, OnnxModel.INT64, raw.flip().order(ByteOrder.LITTLE_ENDIAN));
        JitnnRuntime.with(backend, () -> {
            assertArrayEquals(TWICE, resize(List.of("x", "empty", "scales"), floats("scales", 1, 1, 2, 2)), 0f, "empty roi");
            assertArrayEquals(TWICE, resize(List.of("x", "empty", "empty", "sizes"), sizes), 0f, "empty roi and scales");
            return null;
        });
    }

    private static float[] resize(List<String> inputs, TensorData constant) {
        Map<String, TensorData> init = new LinkedHashMap<>();
        init.put("empty", floats("empty"));
        init.put(constant.name(), constant);
        Node node = new Node("resize", "Resize", "", inputs, List.of("y"), Map.of(
                "mode", text("mode", "nearest"),
                "coordinate_transformation_mode", text("coordinate_transformation_mode", "asymmetric"),
                "nearest_mode", text("nearest_mode", "floor")));
        OnnxModel model = OnnxModel.of(new OnnxModel.Graph("resize", List.of(node), init,
                List.of(new ValueInfo("x", OnnxModel.FLOAT, new long[] { 1, 1, 2, 2 })), List.of(new ValueInfo("y", OnnxModel.FLOAT, null))), Map.of("", 13L));
        try (OnnxSession session = OnnxSession.of(model, false)) {
            return session.run(Map.of("x", Tensor.of(new float[] { 1, 2, 3, 4 }, 1, 1, 2, 2))).get("y").toFloatArray();
        }
    }

    private static TensorData floats(String name, float... values) {
        ByteBuffer raw = ByteBuffer.allocateDirect(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) {
            raw.putFloat(value);
        }
        return new TensorData(name, new long[] { values.length }, OnnxModel.FLOAT, raw.flip().order(ByteOrder.LITTLE_ENDIAN));
    }

    private static Attribute text(String name, String value) {
        return new Attribute(name, 3, 0, 0, value, null, null, null, null);
    }
}
