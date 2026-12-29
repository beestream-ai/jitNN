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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.Function;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.ops.Fusion;
import ai.beestream.jitnn.ops.Linear;

/**
 * Transformer-shaped inference traces around linear layers (ONNX DistilBERT at batch one): each
 * case's rewritten nodes ({@link Fusion#rewrite}) and its values on a backend against the
 * reference, which runs the recorded operators unfused.
 */
final class LinearChainCases {

    /** Rows (tokens), heads, head size, inputs: the layer has HEADS * HEAD outputs. */
    static final int S = 5;
    static final int HEADS = 3;
    static final int HEAD = 4;
    static final int N = HEADS * HEAD;
    static final int K = 8;

    private LinearChainCases() {
    }

    /** A case: from the layer's input x, weight and bias, the traced result. */
    record Case(String name, Function<Tensor[], Tensor> trace) {
    }

    private static float[] values(long seed, int n) {
        Random r = new Random(seed);
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = r.nextFloat() * 2 - 1;
        }
        return v;
    }

    /** The layer's operands, created as an inference forward pass creates its intermediates (internal). */
    private static Tensor[] operands() {
        return new Tensor[] { Tensor.of(values(1, S * K), S, K), Tensor.persistent(Tensor.of(values(2, N * K), N, K)), Tensor.persistent(Tensor.of(values(3, N), N)),
                Tensor.of(values(4, S * N), 1, S, N), Tensor.of(values(5, HEADS * S * HEAD), 1, HEADS, S, HEAD), Tensor.of(values(6, S * N), 1, S, N),
                Tensor.of(values(7, S * N), 1, S, N), Tensor.of(values(8, S * N), 1, S, N), Tensor.persistent(Tensor.of(values(9, K), 1, K)),
                Tensor.persistent(Tensor.of(values(10, 1), 1)), Tensor.persistentHalf(values(11, N * K), N, K), half(values(12, S * K), S, K) };
    }

    private static Tensor half(float[] v, int... dims) {
        uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray h = new uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray(v.length);
        for (int i = 0; i < v.length; i++) {
            h.set(i, new uk.ac.manchester.tornado.api.types.HalfFloat(v[i]));
        }
        return Tensor.of(h, dims);
    }

    static Tensor linear(Tensor[] o) {
        return Linear.apply(o[0], o[1], o[2], false);
    }

    /** The rewritten nodes of the case's trace (recorded, not run) on {@code backend}, and the values it computes there. */
    static List<Node> rewritten(Backend backend, Case c, float[][] result) {
        return JitnnRuntime.with(backend, () -> {
            try (AutoCloseable scope = Storage.internalScope()) {
                Tensor y = c.trace().apply(operands());
                List<Node> nodes = new ArrayList<>(Trace.pending());
                List<Node> out = Fusion.rewrite(nodes, new Tensor[] { y });
                result[0] = y.toFloatArray();
                return out;
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        });
    }

    /** The case's values on the reference (operators one by one, unfused). */
    static float[] reference(Case c) {
        return JitnnRuntime.with(Backend.REFERENCE, () -> {
            try (AutoCloseable scope = Storage.internalScope()) {
                return c.trace().apply(operands()).toFloatArray();
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        });
    }

    static void close(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        for (int i = 0; i < expected.length; i++) {
            double tol = 1e-5 + 1e-5 * Math.abs(expected[i]);
            if (!(Math.abs(expected[i] - actual[i]) <= tol)) {
                throw new AssertionError(what + ": element " + i + " is " + actual[i] + ", expected " + expected[i]);
            }
        }
    }

    static long count(List<Node> nodes, String op) {
        return nodes.stream().filter(n -> n.op.name().equals(op)).count();
    }

    static Node only(List<Node> nodes, String op) {
        List<Node> found = nodes.stream().filter(n -> n.op.name().equals(op)).toList();
        assertEquals(1, found.size(), op + " nodes in " + names(nodes));
        return found.get(0);
    }

    static List<String> names(List<Node> nodes) {
        return nodes.stream().map(n -> n.op.name()).toList();
    }

    // ---------------------------------------------------------------- the cases

    /** FFN: GELU reads the [s, n] product as [1, s, n]: in the layer's epilogue. */
    static final Case GELU_VIEW = new Case("linear, GELU on a view", o -> linear(o).reshape(1, S, N).gelu());
    /** Classifier head: ReLU in the layer's epilogue. */
    static final Case RELU = new Case("linear, ReLU", o -> linear(o).relu());
    /** Output projection: the bias joins the residual add. */
    static final Case RESIDUAL = new Case("linear, residual add", o -> linear(o).reshape(1, S, N).add(o[3]));
    /** Query: the bias, the split into heads and the scaling in one chain. */
    static final Case QUERY = new Case("linear, heads, scale", o -> linear(o).reshape(1, S, HEADS, HEAD).permute(0, 2, 1, 3).div(Tensor.scalar(8f)));
    /** Key: the bias and the transposed split into heads in one chain, read by the scores product. */
    static final Case KEY = new Case("linear, transposed heads, scores", o -> o[4].matmul(linear(o).reshape(1, S, HEADS, HEAD).permute(0, 2, 3, 1)));
    /** A permutation between element-wise operators joins their chain. */
    static final Case PERMUTED_CHAIN = new Case("exp, permute, add", o -> o[3].reshape(1, S, HEADS, HEAD).exp().permute(0, 2, 1, 3).add(o[4]));
    /** The layer's output is read twice: it keeps its bias. */
    static final Case TWO_READERS = new Case("linear read twice", o -> {
        Tensor y = linear(o).reshape(1, S, N);
        return y.add(o[3]).mul(y);
    });
    /** A batched matrix transpose keeps its transpose kernel. */
    static final Case LAST_TWO = new Case("linear, last two axes swapped", o -> linear(o).reshape(1, S, HEADS, HEAD).permute(0, 1, 3, 2).exp());
    /**
     * A permutation whose producer's output is read again later: the producer is not merged into it
     * (the chain would store that output permuted); the add's chain reads it at permuted strides.
     */
    static final Case PERMUTE_KEEPS = new Case("exp read by a permutation and later", o -> {
        Tensor e = o[3].exp();
        Tensor p = e.reshape(1, S, HEADS, HEAD).permute(0, 2, 1, 3).add(o[4]);
        return p.sum().add(e.sum());
    });

    /** Four chain inputs without the bias, five with it: the layer keeps its bias (rebuild without absorbing). */
    static final Case TOO_MANY_INPUTS = new Case("linear, chain of 5 inputs", o -> o[3].add(o[5]).add(o[6]).add(linear(o).reshape(1, S, N)));
    /** A view whose trailing dimensions do not multiply to n at any split: no bias move. */
    static final Case NO_SPLIT = new Case("linear, view [S*HEADS, HEAD]", o -> linear(o).reshape(S * HEADS, HEAD).exp());
    /** One output: a one-element bias. */
    static final Case ONE_OUTPUT = new Case("linear with n = 1, exp", o -> Linear.apply(o[0], o[8], o[9], false).reshape(1, S, 1).exp());
    /** ReLU epilogue, FP32 input with an FP16 weight. */
    static final Case RELU_F16_WEIGHT = new Case("linear F16 weight, ReLU", o -> Linear.apply(o[0], o[10], o[2], false).relu());
    /** ReLU epilogue, FP16 input with an FP16 weight. */
    static final Case RELU_F16_BOTH = new Case("linear F16 input and weight, ReLU", o -> Linear.apply(o[11], o[10], o[2], false).relu());

    /**
     * An operator writing its output in place (no reads of it): the host sets every element to 2.
     * Host-only (no device code), so the cases using it run on the reference and cpu backends.
     */
    static final class Overwrite implements Op {
        static final Overwrite OP = new Overwrite();

        @Override
        public String name() {
            return "overwrite";
        }

        @Override
        public void emit(Emitter e, Node node) {
            throw new UnsupportedOperationException("host-only test operator");
        }

        @Override
        public void reference(Node node) {
            uk.ac.manchester.tornado.api.types.arrays.FloatArray a = (uk.ac.manchester.tornado.api.types.arrays.FloatArray) node.out(0).storage().host();
            for (int i = 0; i < node.out(0).numel(); i++) {
                a.set(i, 2f);
            }
        }
    }

    /** The layer's output rewritten in place by another node before it is read: the bias must stay in the layer (no bias move). */
    static final Case OTHER_WRITER = new Case("linear output overwritten, then added", o -> {
        Tensor y = linear(o);
        Tensor.record(Overwrite.OP, new Tensor[] { o[0] }, new Tensor[] { y }, new int[0], null, true);
        return y.reshape(1, S, N).add(o[3]);
    });

    static final Case[] ALL = { GELU_VIEW, RELU, RESIDUAL, QUERY, KEY, PERMUTED_CHAIN, TWO_READERS, LAST_TWO, PERMUTE_KEEPS, TOO_MANY_INPUTS, NO_SPLIT, ONE_OUTPUT, RELU_F16_WEIGHT,
            RELU_F16_BOTH };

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
            structure(c, nodes, JitnnRuntime.with(backend, Native::kernelAddsBias));
        }
    }

    /** The in-place writer case, on a host backend: nothing moves, values match the unfused run. */
    static void checkOtherWriter(Backend backend) {
        float[][] got = new float[1][];
        List<Node> nodes = rewritten(backend, OTHER_WRITER, got);
        close(reference(OTHER_WRITER), got[0], OTHER_WRITER.name() + " on " + backend);
        assertEquals(1, only(nodes, "linear").iattr[3], "bias kept: " + names(nodes));
        assertEquals(0, count(nodes, "fused"), names(nodes).toString());
    }

    /** @param kernelBias whether the layer's GEMM kernel adds the bias, so that no chain does */
    private static void structure(Case c, List<Node> nodes, boolean kernelBias) {
        String what = c.name() + ": " + names(nodes);
        if (c == GELU_VIEW || c == RELU) {
            assertEquals(1, nodes.size(), what);
            Node l = only(nodes, "linear");
            assertEquals(c == RELU ? 1 : 2, l.iattr[4], what);
            assertEquals(1, l.iattr[3], what);
        } else if (c == RESIDUAL || c == QUERY || c == KEY) {
            assertEquals(kernelBias ? 1 : 0, only(nodes, "linear").iattr[3], "bias: " + what);
            if (kernelBias && c == RESIDUAL) {
                only(nodes, "binary");
            } else if (!kernelBias || c == QUERY) {
                assertTrue(only(nodes, "fused").inputs.length <= 3, what);
                assertEquals(0, count(nodes, "permute"), what);
                assertEquals(0, count(nodes, "binary"), what);
            }
            assertEquals(c == KEY ? 3 : 2, nodes.size(), what);
        } else if (c == PERMUTED_CHAIN) {
            assertEquals(1, nodes.size(), what);
            only(nodes, "fused");
        } else if (c == TWO_READERS) {
            assertEquals(1, only(nodes, "linear").iattr[3], "bias kept: " + what);
        } else if (c == LAST_TWO) {
            assertEquals(1, only(nodes, "linear").iattr[3], what);
            only(nodes, "permute");
        } else if (c == TOO_MANY_INPUTS || c == NO_SPLIT) {
            assertEquals(1, only(nodes, "linear").iattr[3], "bias kept: " + what);
        } else if (c == ONE_OUTPUT) {
            assertEquals(kernelBias ? 1 : 0, only(nodes, "linear").iattr[3], "bias: " + what);
        } else if (c == RELU_F16_WEIGHT || c == RELU_F16_BOTH) {
            assertEquals(1, nodes.size(), what);
            assertEquals(1, only(nodes, "linear").iattr[4], what);
        } else if (c == PERMUTE_KEEPS) {
            // exp stays a kernel of its own (the sum reads it too); the add's chain reads it permuted
            assertEquals(1, only(nodes, "unary").iattr[0], what);
            assertEquals(0, count(nodes, "permute"), what);
            assertFalse(names(nodes).isEmpty(), what);
        }
    }
}
