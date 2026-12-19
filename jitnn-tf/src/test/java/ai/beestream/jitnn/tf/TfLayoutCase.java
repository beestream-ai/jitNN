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
package ai.beestream.jitnn.tf;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Random;

import ai.beestream.jitnn.Tensor;

/**
 * An Inception-style NHWC frozen graph written in memory (TensorFlow 1 ops as in Inception5h):
 * Conv2D 7x7 stride 2 with uneven SAME padding, BiasAdd, Relu, MaxPool with uneven SAME padding,
 * LRN, three branches (1x1 conv; 3x3 conv with Relu6; average pool then 1x1 conv), a v1 Concat on
 * the channel axis, a residual Add of two NHWC tensors, a global Mean, MatMul and Softmax; outputs
 * the softmax and the concatenation (an NHWC output). Translated with the NCHW copies of
 * {@code jitnn.tf.layout} and without them (a transpose around every convolution, pooling and LRN):
 * the same outputs, and only the transposes an NHWC reader needs.
 */
final class TfLayoutCase {

    private TfLayoutCase() {
    }

    // ---------------------------------------------------------------- a minimal GraphDef writer

    private static final class W {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();

        W varint(int field, long v) {
            tag(field, 0);
            raw(v);
            return this;
        }

        W f32(int field, float v) {
            tag(field, 5);
            int b = Float.floatToRawIntBits(v);
            for (int i = 0; i < 4; i++) {
                out.write((b >>> (8 * i)) & 0xFF);
            }
            return this;
        }

        W bytes(int field, byte[] b) {
            tag(field, 2);
            raw(b.length);
            out.writeBytes(b);
            return this;
        }

        W str(int field, String s) {
            return bytes(field, s.getBytes(StandardCharsets.UTF_8));
        }

        W msg(int field, W m) {
            return bytes(field, m.out.toByteArray());
        }

        private void tag(int field, int wire) {
            raw(((long) field << 3) | wire);
        }

        private void raw(long v) {
            while ((v & ~0x7FL) != 0) {
                out.write((int) ((v & 0x7F) | 0x80));
                v >>>= 7;
            }
            out.write((int) v);
        }
    }

    private static W shape(long... dims) {
        W s = new W();
        for (long d : dims) {
            s.msg(2, new W().varint(1, d));
        }
        return s;
    }

    private static W attr(String key, W value) {
        return new W().str(1, key).msg(2, value);
    }

    private static W ints(long... v) {
        W l = new W();
        for (long x : v) {
            l.varint(3, x);
        }
        return new W().msg(1, l);
    }

    private static W node(String name, String op, String[] inputs, W... attrs) {
        W n = new W().str(1, name).str(2, op);
        for (String i : inputs) {
            n.str(3, i);
        }
        for (W a : attrs) {
            n.msg(5, a);
        }
        return n;
    }

    private static int seed = 11;

    private static W constF(String name, long... dims) {
        int count = 1;
        for (long d : dims) {
            count *= (int) d;
        }
        Random r = new Random(seed++);
        ByteBuffer b = ByteBuffer.allocate(4 * count).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) {
            b.putFloat((r.nextFloat() * 2 - 1) * 0.5f);
        }
        W t = new W().varint(1, 1).msg(2, shape(dims)).bytes(4, b.array());
        return node(name, "Const", new String[0], attr("dtype", new W().varint(6, 1)), attr("value", new W().msg(8, t)));
    }

    private static W constI(String name, int... v) {
        W t = new W().varint(1, 3).msg(2, shape(v.length == 1 ? new long[0] : new long[] { v.length }));
        ByteBuffer b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (int x : v) {
            b.putInt(x);
        }
        t.bytes(4, b.array());
        return node(name, "Const", new String[0], attr("dtype", new W().varint(6, 3)), attr("value", new W().msg(8, t)));
    }

    private static W conv(String name, String x, String w, int stride, String padding) {
        return node(name, "Conv2D", new String[] { x, w }, attr("T", new W().varint(6, 1)), attr("strides", ints(1, stride, stride, 1)), attr("padding", new W().str(2, padding)));
    }

    private static W pool(String name, String op, String x, int k, int stride) {
        return node(name, op, new String[] { x }, attr("T", new W().varint(6, 1)), attr("ksize", ints(1, k, k, 1)), attr("strides", ints(1, stride, stride, 1)),
                attr("padding", new W().str(2, "SAME")));
    }

    private static W unary(String name, String op, String x) {
        return node(name, op, new String[] { x }, attr("T", new W().varint(6, 1)));
    }

    private static W binary(String name, String op, String a, String b) {
        return node(name, op, new String[] { a, b }, attr("T", new W().varint(6, 1)));
    }

    /** Input [1, 12, 12, 3] NHWC; output prob [1, 10] and feat [1, 3, 3, 15] (NHWC). */
    static Path write(Path dir) throws IOException {
        seed = 11;
        W g = new W();
        g.msg(1, node("input", "Placeholder", new String[0], attr("dtype", new W().varint(6, 1)), attr("shape", new W().msg(7, shape(1, 12, 12, 3)))));
        g.msg(1, constF("w1", 7, 7, 3, 8));
        g.msg(1, constF("b1", 8));
        g.msg(1, conv("c1", "input", "w1", 2, "SAME"));
        g.msg(1, binary("c1b", "BiasAdd", "c1", "b1"));
        g.msg(1, unary("r1", "Relu", "c1b"));
        g.msg(1, pool("p1", "MaxPool", "r1", 3, 2));
        g.msg(1, node("l1", "LRN", new String[] { "p1" }, attr("T", new W().varint(6, 1)), attr("depth_radius", new W().varint(3, 2)), attr("bias", new W().f32(4, 1f)),
                attr("alpha", new W().f32(4, 1e-3f)), attr("beta", new W().f32(4, 0.75f))));
        g.msg(1, constF("wa", 1, 1, 8, 4));
        g.msg(1, constF("ba", 4));
        g.msg(1, conv("ca", "l1", "wa", 1, "VALID"));
        g.msg(1, binary("cab", "BiasAdd", "ca", "ba"));
        g.msg(1, unary("ra", "Relu", "cab"));
        g.msg(1, constF("wb", 3, 3, 8, 6));
        g.msg(1, constF("bb", 6));
        g.msg(1, conv("cb", "l1", "wb", 1, "SAME"));
        g.msg(1, binary("cbb", "BiasAdd", "cb", "bb"));
        g.msg(1, unary("rb", "Relu6", "cbb"));
        g.msg(1, pool("pc", "AvgPool", "l1", 3, 1));
        g.msg(1, constF("wc", 1, 1, 8, 5));
        g.msg(1, constF("bc", 5));
        g.msg(1, conv("cc", "pc", "wc", 1, "VALID"));
        g.msg(1, binary("ccb", "BiasAdd", "cc", "bc"));
        g.msg(1, unary("rc", "Relu", "ccb"));
        g.msg(1, constI("axis", 3));
        g.msg(1, node("cat", "Concat", new String[] { "axis", "ra", "rb", "rc" }, attr("N", new W().varint(3, 3)), attr("T", new W().varint(6, 1))));
        g.msg(1, unary("feat", "Identity", "cat"));
        g.msg(1, constF("wd", 1, 1, 15, 15));
        g.msg(1, conv("cd", "cat", "wd", 1, "VALID"));
        g.msg(1, unary("rd", "Tanh", "cd"));
        g.msg(1, binary("res", "AddV2", "rd", "cat"));
        g.msg(1, constI("axes", 1, 2));
        g.msg(1, node("mean", "Mean", new String[] { "res", "axes" }, attr("T", new W().varint(6, 1)), attr("keep_dims", new W().varint(5, 0))));
        g.msg(1, constF("wf", 15, 10));
        g.msg(1, node("fc", "MatMul", new String[] { "mean", "wf" }, attr("T", new W().varint(6, 1))));
        g.msg(1, unary("prob", "Softmax", "fc"));
        Path file = dir.resolve("inception_block.pb");
        Files.write(file, g.out.toByteArray());
        return file;
    }

    static float[] input() {
        Random r = new Random(5);
        float[] v = new float[12 * 12 * 3];
        for (int i = 0; i < v.length; i++) {
            v[i] = r.nextFloat() * 2 - 1;
        }
        return v;
    }

    static long transposes(TfModel m) {
        return m.session().model().graph().nodes().stream().filter(n -> n.opType().equals("Transpose")).count();
    }

    /** Runs the graph with and without NCHW copies on the current backend and compares (rtol, atol). */
    static void check(Path dir, double tol) throws IOException {
        Path file = write(dir);
        TfModel on = TfModel.loadFrozen(file, true);
        TfModel off = TfModel.loadFrozen(file, false);
        try {
            assertEquals(java.util.Set.of("prob", "feat"), new java.util.HashSet<>(on.outputNames()));
            // the input, the global mean and the NHWC output read NHWC; nothing else transposes
            assertEquals(3, transposes(on), "transposes with jitnn.tf.layout");
            assertTrue(transposes(off) > 10, "transposes without: " + transposes(off));
            for (String o : new String[] { "prob", "feat" }) {
                float[] a = on.run(Map.of("input", Tensor.of(input(), 1, 12, 12, 3))).get(o).toFloatArray();
                float[] b = off.run(Map.of("input", Tensor.of(input(), 1, 12, 12, 3))).get(o).toFloatArray();
                assertEquals(b.length, a.length, o);
                assertEquals(o.equals("prob") ? 10 : 3 * 3 * 15, a.length, o);
                for (int i = 0; i < a.length; i++) {
                    if (!(Math.abs(a[i] - b[i]) <= tol + tol * Math.abs(b[i]))) {
                        throw new AssertionError(o + "[" + i + "]: with copies " + a[i] + ", without " + b[i]);
                    }
                }
            }
        } finally {
            on.close();
            off.close();
        }
    }

    /** Asking for one output prunes the other head's nodes and leaves the values unchanged. */
    static void checkOutputs(Path dir, double tol) throws IOException {
        Path file = write(dir);
        TfModel all = TfModel.loadFrozen(file, true);
        TfModel feat = TfModel.loadFrozen(file, true, "feat");
        try {
            assertEquals(java.util.List.of("feat"), feat.outputNames());
            java.util.Set<String> ops = new java.util.HashSet<>();
            feat.session().model().graph().nodes().forEach(n -> ops.add(n.opType()));
            assertTrue(!ops.contains("MatMul") && !ops.contains("Softmax") && !ops.contains("Tanh"), "prob head nodes remain: " + ops);
            assertTrue(feat.session().model().graph().nodes().size() < all.session().model().graph().nodes().size());
            float[] a = feat.run(Map.of("input", Tensor.of(input(), 1, 12, 12, 3))).get("feat").toFloatArray();
            float[] b = all.run(Map.of("input", Tensor.of(input(), 1, 12, 12, 3))).get("feat").toFloatArray();
            assertEquals(b.length, a.length);
            for (int i = 0; i < a.length; i++) {
                assertTrue(Math.abs(a[i] - b[i]) <= tol + tol * Math.abs(b[i]), "feat[" + i + "]: " + a[i] + " vs " + b[i]);
            }
            org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> TfModel.loadFrozen(file, true, "nope"));
        } finally {
            all.close();
            feat.close();
        }
    }
}
