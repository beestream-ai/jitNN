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
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxModel.Attribute;
import ai.beestream.jitnn.onnx.OnnxModel.Graph;
import ai.beestream.jitnn.onnx.OnnxModel.Node;
import ai.beestream.jitnn.onnx.OnnxModel.TensorData;
import ai.beestream.jitnn.onnx.OnnxModel.ValueInfo;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/**
 * GatherElements with constant and with computed indices. Run on the host backends here and on the
 * accelerator by {@link OnnxGatherElementsAccelTest}.
 */
class OnnxGatherElementsTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void onTheReferenceBackend() {
        check(Backend.REFERENCE);
    }

    @Test
    void onTheCpu() {
        check(Backend.CPU);
    }

    @Test
    void anIndexOutsideTheAxisIsRefused() {
        for (long bad : new long[] { 3, -4 }) {
            assertThrows(RuntimeException.class, () -> constant(0, new long[] { 1, 2 }, 0, bad));
        }
    }

    static void check(Backend backend) {
        JitnnRuntime.with(backend, () -> {
            assertArrayEquals(new float[] { 5, 2, 1, 6 }, constant(0, new long[] { 2, 2 }, 2, 0, 0, 2), 0f, "along the first axis");
            assertArrayEquals(new float[] { 2, 1, 1, 3, 4, 4 }, constant(-1, new long[] { 2, 3 }, -1, 0, -2, 0, 1, -1), 0f, "negative axis and indices, fewer rows than the data");
            assertArrayEquals(new float[] { 13, 14, 11, 12, 21, 22, 25, 26 }, proposals(), 0f, "rows chosen by TopK");
            assertArrayEquals(new float[] { 1, 2, 6, 4 }, fed(new int[] { 0, 1, -1, 0 }, 2, 2), 0f, "negative indices fed at run time");
            assertArrayEquals(new float[] { 3, 1 }, fed(new int[] { -1, -3 }, 1, 2), 0f, "a negative index in the first row");
            assertArrayEquals(new float[] { 3, 1, 6, 4 }, fed(new int[] { 3, -4, Integer.MAX_VALUE, Integer.MIN_VALUE }, 2, 2), 0f, "outside the axis: its nearest end");
            integers();
            return null;
        });
    }

    /** x = [[1, 2], [3, 4], [5, 6]] gathered along {@code axis} at a constant index. */
    private static float[] constant(int axis, long[] shape, long... index) {
        Node node = gather("i", axis);
        return run(new Graph("gather", List.of(node), Map.of("i", longs("i", shape, index)), List.of(input("x", 3, 2)), output()),
                Map.of("x", Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 3, 2)));
    }

    /** x = [[1, 2, 3], [4, 5, 6]] gathered along axis 1 at an index that is a graph input. */
    private static float[] fed(int[] index, int... shape) {
        ValueInfo i = new ValueInfo("i", OnnxModel.INT64, new long[] { shape[0], shape[1] });
        return run(new Graph("fed", List.of(gather("i", 1)), Map.of(), List.of(input("x", 2, 3), i), output()),
                Map.of("x", Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3), "i", Tensor.of(index, shape)));
    }

    /** INT64 data, fed or constant, stays exact above 2^24 and comes back as INT32. */
    private static void integers() {
        Node node = gather("i", 1);
        TensorData index = longs("i", new long[] { 1, 2 }, 2, 0);
        List<ValueInfo> y = List.of(new ValueInfo("y", OnnxModel.INT64, null));
        Graph fed = new Graph("integers", List.of(node), Map.of("i", index), List.of(new ValueInfo("x", OnnxModel.INT64, new long[] { 1, 3 })), y);
        Graph constant = new Graph("constants", List.of(node), Map.of("i", index, "x", longs("x", new long[] { 1, 3 }, 7, 8, 16777217)), List.of(), y);
        for (Graph graph : List.of(fed, constant)) {
            try (OnnxSession session = OnnxSession.of(OnnxModel.of(graph, Map.of("", 16L)), false)) {
                Tensor out = session.run(graph == fed ? Map.of("x", Tensor.of(new int[] { 7, 8, 16777217 }, 1, 3)) : Map.of()).get("y");
                assertEquals(DType.I32, out.dtype(), graph.name());
                assertArrayEquals(new int[] { 16777217, 7 }, out.toIntArray(), graph.name());
            }
        }
    }

    /** The rows of x with the two highest scores, as detectors select their proposals: TopK, Unsqueeze, Expand, GatherElements. */
    private static float[] proposals() {
        List<Node> nodes = List.of(new Node("top", "TopK", "", List.of("s", "k"), List.of("v", "i"), Map.of("axis", integer("axis", 1))),
                new Node("rows", "Unsqueeze", "", List.of("i", "last"), List.of("iu"), Map.of()),
                new Node("columns", "Expand", "", List.of("iu", "shape"), List.of("ie"), Map.of()), gather("ie", 1));
        Map<String, TensorData> init = Map.of("k", longs("k", new long[] { 1 }, 2), "last", longs("last", new long[] { 1 }, -1), "shape", longs("shape", new long[] { 3 }, 1, 1, 2));
        return run(new Graph("proposals", nodes, init, List.of(input("s", 2, 3), input("x", 2, 3, 2)), output()),
                Map.of("s", Tensor.of(new float[] { 0.5f, 0.9f, 0.1f, 0.8f, 0.2f, 0.7f }, 2, 3),
                        "x", Tensor.of(new float[] { 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26 }, 2, 3, 2)));
    }

    private static float[] run(Graph graph, Map<String, Tensor> inputs) {
        try (OnnxSession session = OnnxSession.of(OnnxModel.of(graph, Map.of("", 16L)), false)) {
            return session.run(inputs).get("y").toFloatArray();
        }
    }

    private static Node gather(String index, int axis) {
        return new Node("gather", "GatherElements", "", List.of("x", index), List.of("y"), Map.of("axis", integer("axis", axis)));
    }

    private static ValueInfo input(String name, long... shape) {
        return new ValueInfo(name, OnnxModel.FLOAT, shape);
    }

    private static List<ValueInfo> output() {
        return List.of(new ValueInfo("y", OnnxModel.FLOAT, null));
    }

    private static Attribute integer(String name, long value) {
        return new Attribute(name, 2, 0, value, null, null, null, null, null);
    }

    private static TensorData longs(String name, long[] shape, long... values) {
        ByteBuffer raw = ByteBuffer.allocateDirect(8 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        for (long value : values) {
            raw.putLong(value);
        }
        return new TensorData(name, shape, OnnxModel.INT64, raw.flip().order(ByteOrder.LITTLE_ENDIAN));
    }
}
