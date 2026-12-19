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
package ai.beestream.jitnn.engine;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.Function;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.ops.Fusion;
import ai.beestream.jitnn.ops.Pool2d;

/**
 * Inference traces of convolutions as an NHWC graph kept in NCHW gives them (TensorFlow's Conv2D,
 * BiasAdd, Relu at batch one): the convolution takes a per-channel bias add and its ReLU into its
 * epilogue ({@link Fusion#rewrite}), and uneven (SAME) padding runs on the 2-D kernels. Each case's
 * rewritten nodes, and its values on a backend against the reference, which runs the recorded
 * operators unfused, or against the padded copy for uneven padding.
 */
final class ConvEpilogueCases {

    private ConvEpilogueCases() {
    }

    /** A case: from its operands, the traced result; {@code expected} computes the same another way (null: the trace itself on the reference). */
    record Case(String name, int[] shape, Function<Tensor[], Tensor> trace, Function<Tensor[], Tensor> expected) {
    }

    private static float[] values(long seed, int n) {
        Random r = new Random(seed);
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = r.nextFloat() * 2 - 1;
        }
        return v;
    }

    /** shape = {cin, h, w, cout, k}: input x [1, cin, h, w] (internal), weight, bias [cout, 1, 1], bias [1, cout, 1, 1], a full addend, a [w] vector. */
    private static Tensor[] operands(int[] s) {
        int cin = s[0], h = s[1], w = s[2], cout = s[3], k = s[4];
        return new Tensor[] { Tensor.of(values(1, cin * h * w), 1, cin, h, w), Tensor.persistent(Tensor.of(values(2, cout * cin * k * k), cout, cin, k, k)),
                Tensor.persistent(Tensor.of(values(3, cout), cout, 1, 1)), Tensor.persistent(Tensor.of(values(4, cout), 1, cout, 1, 1)),
                Tensor.of(values(5, cout * h * w), 1, cout, h, w), Tensor.persistent(Tensor.of(values(6, w), w)), Tensor.persistent(Tensor.of(values(7, cout), cout)) };
    }

    private static Tensor conv(Tensor[] o, int pad) {
        return F.conv2d(o[0], o[1], null, 1, pad, 1, 1);
    }

    static List<Node> rewritten(Backend backend, Case c, float[][] result) {
        return JitnnRuntime.with(backend, () -> {
            try (AutoCloseable scope = Storage.internalScope()) {
                Tensor y = c.trace().apply(operands(c.shape()));
                List<Node> nodes = new ArrayList<>(Trace.pending());
                List<Node> out = Fusion.rewrite(nodes, new Tensor[] { y });
                result[0] = y.toFloatArray();
                return out;
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        });
    }

    static float[] reference(Case c) {
        return JitnnRuntime.with(Backend.REFERENCE, () -> {
            try (AutoCloseable scope = Storage.internalScope()) {
                return (c.expected() != null ? c.expected() : c.trace()).apply(operands(c.shape())).toFloatArray();
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        });
    }

    static void close(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        for (int i = 0; i < expected.length; i++) {
            double tol = 1e-4 + 1e-4 * Math.abs(expected[i]);
            if (!(Math.abs(expected[i] - actual[i]) <= tol)) {
                throw new AssertionError(what + ": element " + i + " is " + actual[i] + ", expected " + expected[i]);
            }
        }
    }

    static List<String> names(List<Node> nodes) {
        return nodes.stream().map(n -> n.op.name()).toList();
    }

    static Node only(List<Node> nodes, String op) {
        List<Node> found = nodes.stream().filter(n -> n.op.name().equals(op)).toList();
        assertEquals(1, found.size(), op + " nodes in " + names(nodes));
        return found.get(0);
    }

    // ---------------------------------------------------------------- the cases

    /** 3x3 on 9x9, 5 -> 7 channels: the direct implicit-GEMM kernel. */
    static final int[] SMALL = { 5, 9, 9, 7, 3 };
    /** 3x3 on 7x7, 64 -> 24 channels: few output tiles, a long reduction: split-K with the epilogue in the sum. */
    static final int[] SPLIT = { 64, 7, 7, 24, 3 };
    /** 3x3 on 24x24, 16 -> 16 channels: Winograd on the device. */
    static final int[] WINOGRAD = { 16, 24, 24, 16, 3 };
    /** 1x1 on 64x64, 8 -> 128 channels: the pointwise GEMM on the device. */
    static final int[] POINTWISE = { 8, 64, 64, 128, 1 };
    /** 7x7 on 12x12, 3 -> 8 channels, stride 2: padding 2 before and 3 after (TensorFlow SAME). */
    static final int[] UNEVEN = { 3, 12, 12, 8, 7 };

    static final Case BIAS_RELU = new Case("conv, add [C,1,1], relu", SMALL, o -> conv(o, 1).add(o[2]).relu(), null);
    static final Case BIAS4 = new Case("conv, add [1,C,1,1]", SMALL, o -> conv(o, 1).add(o[3]), null);
    static final Case RELU = new Case("conv, relu", SMALL, o -> conv(o, 1).relu(), null);
    static final Case BIAS_FIRST = new Case("add [C,1,1] + conv, relu", SMALL, o -> o[2].add(conv(o, 1)).relu(), null);
    static final Case SPLIT_BIAS_RELU = new Case("split-K conv, add, relu", SPLIT, o -> conv(o, 1).add(o[2]).relu(), null);
    static final Case WINOGRAD_BIAS_RELU = new Case("winograd conv, add, relu", WINOGRAD, o -> conv(o, 1).add(o[2]).relu(), null);
    static final Case POINTWISE_BIAS_RELU = new Case("pointwise conv, add, relu", POINTWISE, o -> conv(o, 0).add(o[2]).relu(), null);
    static final Case BIASED = new Case("conv with bias, add [C,1,1]", SMALL, o -> F.conv2d(o[0], o[1], o[6], 1, 1, 1, 1).add(o[2]), null);
    static final Case FULL = new Case("conv, add [1,C,H,W]", SMALL, o -> conv(o, 1).add(o[4]).relu(), null);
    static final Case ROW = new Case("conv, add [W] (not per channel)", SMALL, o -> conv(o, 1).add(o[5]), null);
    static final Case UNEVEN_CONV = new Case("uneven SAME conv, add, relu", UNEVEN,
            o -> F.conv(o[0], o[1], null, new int[] { 2, 2 }, new int[] { 2, 2, 3, 3 }, new int[] { 1, 1 }, 1).add(o[2]).relu(),
            o -> F.conv2d(F.pad(o[0], new int[] { 2, 2 }, new int[] { 3, 3 }, F.PadMode.CONSTANT, 0f), o[1], null, 2, 0, 1, 1).add(o[2]).relu());
    static final Case UNEVEN_POOL = new Case("uneven SAME max pool", SMALL,
            o -> F.pool(o[0], F.PoolMode.MAX, new int[] { 3, 3 }, new int[] { 2, 2 }, new int[] { 0, 0, 1, 1 }, new int[] { 1, 1 }, false, false, 0f),
            o -> Pool2d.max(F.pad(o[0], new int[] { 0, 0 }, new int[] { 1, 1 }, F.PadMode.CONSTANT, -3.4028235e38f), 3, 2, 0));
    static final Case POOL_CEIL = new Case("max pool, ceil mode, padding 1 after", SMALL,
            o -> F.pool(o[0], F.PoolMode.MAX, new int[] { 2, 2 }, new int[] { 2, 2 }, new int[] { 0, 0, 1, 1 }, new int[] { 1, 1 }, true, false, 0f),
            o -> Pool2d.max(F.pad(o[0], new int[] { 0, 0 }, new int[] { 1, 1 }, F.PadMode.CONSTANT, -3.4028235e38f), 2, 2, 0));

    static final Case[] ALL = { BIAS_RELU, BIAS4, RELU, BIAS_FIRST, SPLIT_BIAS_RELU, WINOGRAD_BIAS_RELU, POINTWISE_BIAS_RELU, BIASED, FULL, ROW, UNEVEN_CONV, UNEVEN_POOL, POOL_CEIL };

    /** Checks the rewrite of every case and its values on {@code backend}. */
    static void check(Backend backend) {
        for (Case c : ALL) {
            float[][] got = new float[1][];
            List<Node> nodes;
            try {
                nodes = rewritten(backend, c, got);
            } catch (RuntimeException e) {
                throw new IllegalStateException(c.name() + " on " + backend, e);
            }
            close(reference(c), got[0], c.name() + " on " + backend);
            structure(c, nodes);
        }
    }

    private static void structure(Case c, List<Node> nodes) {
        String what = c.name() + ": " + names(nodes);
        if (c == UNEVEN_POOL || c == POOL_CEIL) {
            assertEquals(1, nodes.size(), what);
            only(nodes, "pool2d");
            return;
        }
        if (c == FULL || c == ROW || c == BIASED) {
            // the add stays (with FULL its ReLU: add + ReLU in one element-wise kernel)
            assertEquals(2, nodes.size(), what);
            assertEquals(c == BIASED ? 1 : 0, only(nodes, "conv2d").iattr[12], what);
            return;
        }
        assertEquals(1, nodes.size(), what);
        Node conv = only(nodes, "conv2d");
        boolean bias = c != RELU;
        boolean relu = c != BIAS4;
        assertEquals(bias ? 1 : 0, conv.iattr[12], "bias in the epilogue: " + what);
        assertEquals(relu ? 1 : 0, conv.iattr[13], "ReLU in the epilogue: " + what);
        assertEquals(bias ? 3 : 2, conv.inputs.length, what);
    }
}
