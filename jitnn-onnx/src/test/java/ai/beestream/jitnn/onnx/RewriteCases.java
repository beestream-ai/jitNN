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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.natives.Libs;
import ai.beestream.jitnn.onnx.OnnxModel.Attribute;
import ai.beestream.jitnn.onnx.OnnxModel.Node;
import ai.beestream.jitnn.onnx.OnnxModel.TensorData;
import ai.beestream.jitnn.onnx.OnnxModel.ValueInfo;

/**
 * DistilBERT-shaped encoder blocks as Hugging Face exports them before opset 17: LayerNorm written
 * out, attention with the head permutations, a q divided by sqrt(d) and a padding mask as
 * Where(Cast(Expand(Reshape(Equal(mask, 0)), Shape(scores))), finfo.min, scores). Each case runs the
 * graph once as it is (rewritten at load) and once with the rewritten intermediates also requested
 * as graph outputs (so nothing is rewritten), and compares the outputs. Run on the host backends by
 * {@link OnnxRewriteTest} and on the device by {@link OnnxRewriteAccelTest}.
 */
final class RewriteCases {

    private RewriteCases() {
    }

    /** One encoder block's shape and the pattern variations. */
    record Block(String name, int batch, int tokens, int heads, int headDim, float maskConst, long softmaxAxis, boolean headLayout, boolean normBias, int weightSize,
            float[] mask, boolean fused, boolean normsFused, int maskRank) {
        Block(String name, int batch, int tokens, int heads, int headDim, float maskConst, long softmaxAxis, boolean headLayout, boolean normBias, int weightSize, float[] mask,
                boolean fused, boolean normsFused) {
            this(name, batch, tokens, heads, headDim, maskConst, softmaxAxis, headLayout, normBias, weightSize, mask, fused, normsFused, 4);
        }
    }

    static List<Block> blocks() {
        float min = -Float.MAX_VALUE;
        List<Block> all = new ArrayList<>();
        all.add(new Block("[B, T, H, d] attention, padded keys, axis 3", 1, 6, 4, 4, min, 3, true, true, 0, new float[] { 1, 1, 1, 1, 0, 0 }, true, true));
        all.add(new Block("every key masked", 1, 5, 4, 4, min, 3, true, true, 0, new float[] { 0, 0, 0, 0, 0 }, true, true));
        // [B, T, H, d] layout: B x H = 36 above the fused limit of 32 while B x T = 15 is below (the permute fallback)
        all.add(new Block("[B, T, H, d] batch x heads above the fused limit", 3, 5, 12, 4, min, -1, true, true, 0,
                new float[] { 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1 }, true, true));
        // B x T = 40 above 32 while B x H = 4 is below: stays fused
        float[] longMask = new float[40];
        java.util.Arrays.fill(longMask, 1f);
        longMask[3] = 0f;
        longMask[27] = 0f;
        all.add(new Block("[B, T, H, d] many tokens, few heads", 2, 20, 2, 4, min, -1, true, true, 0, longMask, true, true));
        all.add(new Block("[B, H, T, d] batch x heads above the fused limit", 3, 5, 12, 4, min, -1, false, true, 0,
                new float[] { 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1 }, true, true));
        all.add(new Block("rank-5 mask: axis 3 is not the last, attention kept", 1, 6, 4, 4, min, 3, true, true, 0, new float[] { 1, 1, 1, 1, 0, 0 }, false, true, 5));
        all.add(new Block("[B, H, T, d] attention, axis -1", 2, 7, 2, 8, min, -1, false, true, 0, new float[] { 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1 }, true, true));
        all.add(new Block("mask constant not large: attention kept", 1, 6, 4, 4, -100f, 3, true, true, 0, new float[] { 1, 1, 1, 0, 1, 0 }, false, true));
        all.add(new Block("axis 3 without the head permutations: attention kept", 1, 6, 4, 4, min, 3, false, true, 0, new float[] { 1, 1, 0, 1, 1, 1 }, false, true));
        all.add(new Block("norm without bias, weight of one element", 1, 4, 2, 4, min, -1, true, false, 1, new float[] { 1, 1, 1, 0 }, true, true));
        return all;
    }

    /** Runs every block on {@code backend}: rewritten against not rewritten, within {@code tol}. */
    static void check(Backend backend, double tol) {
        for (Block b : blocks()) {
            JitnnRuntime.with(backend, () -> {
                OnnxSession rewritten = OnnxSession.of(model(b, false), false);
                OnnxSession plain = OnnxSession.of(model(b, true), false);
                List<String> ops = new ArrayList<>();
                rewritten.rewrittenNodes().forEach(n -> ops.add(n.opType()));
                List<String> plainOps = new ArrayList<>();
                plain.rewrittenNodes().forEach(n -> plainOps.add(n.opType()));
                assertEquals(b.fused() ? 1 : 0, count(ops, Rewrites.ATTENTION), b.name() + ": attention nodes " + ops);
                assertEquals(b.fused() ? 1 : 0, count(ops, Rewrites.ATTENTION_MASK), b.name() + ": mask nodes " + ops);
                assertEquals(b.fused() ? 0 : 1, count(ops, "Where"), b.name() + ": Where nodes " + ops);
                assertEquals(b.normsFused() ? 2 : 0, count(ops, Rewrites.LAYER_NORM), b.name() + ": layer norms " + ops);
                assertEquals(0, count(plainOps, Rewrites.ATTENTION) + count(plainOps, Rewrites.LAYER_NORM), b.name() + ": the reference graph is not rewritten " + plainOps);
                if (b.fused()) {
                    Node att = rewritten.rewrittenNodes().stream().filter(n -> n.opType().equals(Rewrites.ATTENTION)).findFirst().orElseThrow();
                    assertEquals(b.headLayout() ? Rewrites.BTHD : 0, att.attrInt("layout", -1), b.name() + ": layout");
                    assertEquals(b.headLayout() ? 0 : 4, count(ops, "Transpose"), b.name() + ": transposes left " + ops);
                }
                if (b.maskRank() == 5) {
                    // structural only: the engine cannot run the rank-5 graph as written either
                    return null;
                }
                Map<String, Tensor> in = inputs(b);
                float[] want = plain.run(in).get("y").toFloatArray();
                float[] got = rewritten.run(in).get("y").toFloatArray();
                assertEquals(want.length, got.length);
                for (int i = 0; i < want.length; i++) {
                    assertTrue(Float.isFinite(got[i]) && Math.abs(want[i] - got[i]) <= tol * Math.max(1, Math.abs(want[i])),
                            b.name() + " on " + backend + ": element " + i + " expected " + want[i] + " got " + got[i]);
                }
                return null;
            });
        }
        checkSharedScale(backend, tol);
        checkWideValues(backend, tol);
        checkFullyMaskedMean(backend, tol);
    }

    /** Gemm by a constant [K, N] weight: which forms become a linear layer, and that the output is x W * alpha + beta c either way. */
    static void checkGemm(Backend backend, double tol) {
        for (boolean half : new boolean[] { false, true }) {
            double t = half ? Math.max(tol, 5e-3) : tol;
            gemm(backend, t, half, "bias [N]", true, 1f, 1f, false, new long[] { 7 }, true);
            gemm(backend, t, half, "no bias", true, 1f, 1f, false, null, true);
            gemm(backend, t, half, "weight stored [N, K]", true, 1f, 1f, true, new long[] { 7 }, false);
            gemm(backend, t, half, "alpha", true, 0.5f, 1f, false, new long[] { 7 }, false);
            gemm(backend, t, half, "beta", true, 1f, 2f, false, new long[] { 7 }, false);
            gemm(backend, t, half, "bias [1]", true, 1f, 1f, false, new long[] { 1 }, false);
            gemm(backend, t, half, "bias [M, N]", true, 1f, 1f, false, new long[] { 3, 7 }, false);
            gemm(backend, t, half, "weight from an input", false, 1f, 1f, false, new long[] { 7 }, false);
        }
    }

    private static void gemm(Backend backend, double tol, boolean half, String name, boolean constant, float alpha, float beta, boolean transB, long[] biasDims, boolean linear) {
        JitnnRuntime.with(backend, () -> {
            int m = 3;
            int k = 5;
            int n = 7;
            Random r = new Random(11);
            float[] x = random(r, m * k, 1.0);
            float[] w = random(r, k * n, 1.0);
            float[] c = biasDims == null ? null : random(r, (int) java.util.Arrays.stream(biasDims).reduce(1, (a, b) -> a * b), 1.0);
            long[] wd = transB ? new long[] { n, k } : new long[] { k, n };
            Map<String, TensorData> init = new LinkedHashMap<>();
            List<ValueInfo> ins = new ArrayList<>(List.of(new ValueInfo("x", OnnxModel.FLOAT, new long[] { m, k })));
            Map<String, Tensor> in = new LinkedHashMap<>(Map.of("x", Tensor.of(x, m, k)));
            if (constant) {
                floats(init, "w", wd, w);
            } else {
                ins.add(new ValueInfo("w", OnnxModel.FLOAT, wd));
                in.put("w", Tensor.of(w, (int) wd[0], (int) wd[1]));
            }
            if (c != null) {
                floats(init, "c", biasDims, c);
            }
            List<Node> nodes = new ArrayList<>();
            node(nodes, "Gemm", c == null ? List.of("x", "w") : List.of("x", "w", "c"), "z",
                    Map.of("alpha", new Attribute("alpha", 1, alpha, 0, null, null, null, null, null), "beta", new Attribute("beta", 1, beta, 0, null, null, null, null, null), "transB",
                            new Attribute("transB", 2, 0, transB ? 1 : 0, null, null, null, null, null)));
            node(nodes, "Relu", List.of("z"), "y");
            OnnxSession s = OnnxSession.of(OnnxModel.of(new OnnxModel.Graph("gemm", nodes, init, ins, List.of(new ValueInfo("y", OnnxModel.FLOAT, null))), Map.of("", 11L)), half);
            List<String> ops = new ArrayList<>();
            s.rewrittenNodes().forEach(o -> ops.add(o.opType()));
            assertEquals(linear && (half || !Libs.keepsWeightLayout()) ? 1 : 0, count(ops, Rewrites.LINEAR), "Gemm, " + name + ": " + ops);
            float[] y = s.run(in).get("y").toFloatArray();
            assertEquals(m * n, y.length);
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double want = 0;
                    for (int q = 0; q < k; q++) {
                        want += (double) x[i * k + q] * (transB ? w[j * k + q] : w[q * n + j]);
                    }
                    want = alpha * want + (c == null ? 0 : beta * c[c.length == 1 ? 0 : c.length == n ? j : i * n + j]);
                    want = Math.max(want, 0);
                    float got = y[i * n + j];
                    assertTrue(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)),
                            "Gemm, " + name + (half ? ", half" : "") + " on " + backend + ": [" + i + ", " + j + "] expected " + want + " got " + got);
                }
            }
            return null;
        });
    }

    /** Where-masked attention with every key of every row masked: the rewritten graph returns mean(v) over the keys. */
    static void checkFullyMaskedMean(Backend backend, double tol) {
        JitnnRuntime.with(backend, () -> {
            Map<String, TensorData> init = new LinkedHashMap<>();
            List<Node> nodes = new ArrayList<>();
            floats(init, "zero", new long[0], 0f);
            floats(init, "maskmin", new long[0], -Float.MAX_VALUE);
            longs(init, "maskshape", new long[] { 4 }, 0, 1, 1, -1);
            node(nodes, "MatMul", List.of("q", "kt"), "scores");
            node(nodes, "Equal", List.of("mask", "zero"), "eq");
            node(nodes, "Reshape", List.of("eq", "maskshape"), "eq_r");
            node(nodes, "Shape", List.of("scores"), "scores_shape");
            node(nodes, "Expand", List.of("eq_r", "scores_shape"), "eq_e");
            node(nodes, "Cast", List.of("eq_e"), "eq_b", Map.of("to", new Attribute("to", 2, 0, OnnxModel.BOOL, null, null, null, null, null)));
            node(nodes, "Where", List.of("eq_b", "maskmin", "scores"), "masked");
            node(nodes, "Softmax", List.of("masked"), "probs", Map.of("axis", new Attribute("axis", 2, 0, -1, null, null, null, null, null)));
            node(nodes, "MatMul", List.of("probs", "v"), "y");
            List<ValueInfo> ins = List.of(new ValueInfo("q", OnnxModel.FLOAT, new long[] { 1, 2, 3, 4 }), new ValueInfo("kt", OnnxModel.FLOAT, new long[] { 1, 2, 4, 5 }),
                    new ValueInfo("v", OnnxModel.FLOAT, new long[] { 1, 2, 5, 4 }), new ValueInfo("mask", OnnxModel.FLOAT, new long[] { 1, 5 }));
            OnnxSession s = OnnxSession.of(OnnxModel.of(new OnnxModel.Graph("masked", nodes, init, ins, List.of(new ValueInfo("y", OnnxModel.FLOAT, null))), Map.of("", 11L)), false);
            List<String> ops = new ArrayList<>();
            s.rewrittenNodes().forEach(n -> ops.add(n.opType()));
            assertEquals(1, count(ops, Rewrites.ATTENTION_MASK), "fully masked: " + ops);
            Random r = new Random(3);
            float[] q = random(r, 24, 1.0);
            float[] kt = random(r, 40, 1.0);
            float[] v = random(r, 40, 1.0);
            float[] y = s.run(Map.of("q", Tensor.of(q, 1, 2, 3, 4), "kt", Tensor.of(kt, 1, 2, 4, 5), "v", Tensor.of(v, 1, 2, 5, 4), "mask", Tensor.of(new float[5], 1, 5))).get("y")
                    .toFloatArray();
            for (int h = 0; h < 2; h++) {
                for (int t = 0; t < 3; t++) {
                    for (int c = 0; c < 4; c++) {
                        float mean = 0;
                        for (int j = 0; j < 5; j++) {
                            mean += v[(h * 5 + j) * 4 + c] / 5;
                        }
                        float got = y[(h * 3 + t) * 4 + c];
                        assertTrue(Math.abs(got - mean) <= tol * Math.max(1, Math.abs(mean)), "fully masked on " + backend + ": head " + h + " row " + t + " col " + c + " expected " + mean + " got " + got);
                    }
                }
            }
            return null;
        });
    }

    /**
     * A half-precision session on the non-fused path (batch x heads = 34 above the fused limit of 32)
     * with Where-masked attention: batch 0 has every key masked, so its rows return mean(v) over the
     * keys; batch 1 masks keys 1 and 3, so its rows are softmax over the other keys times v. The mask
     * value must not overflow to -inf in FP16 (that gives NaN for the fully masked rows).
     */
    static void checkHalfFallbackMasked(Backend backend, double tol) {
        JitnnRuntime.with(backend, () -> {
            int b = 2;
            int h = 17;
            int t = 3;
            int s = 5;
            int d = 4;
            Map<String, TensorData> init = new LinkedHashMap<>();
            List<Node> nodes = new ArrayList<>();
            floats(init, "zero", new long[0], 0f);
            floats(init, "maskmin", new long[0], -Float.MAX_VALUE);
            longs(init, "maskshape", new long[] { 4 }, 0, 1, 1, -1);
            // q and k through linear layers (identity weight), FP16 in a half session as a model's projections are
            float[] eye = new float[d * d];
            for (int i = 0; i < d; i++) {
                eye[i * d + i] = 1f;
            }
            floats(init, "wq", new long[] { d, d }, eye);
            node(nodes, "MatMul", List.of("x", "wq"), "q");
            node(nodes, "MatMul", List.of("xk", "wq"), "k");
            node(nodes, "Transpose", List.of("k"), "kt", ints("perm", 0, 1, 3, 2));
            node(nodes, "MatMul", List.of("q", "kt"), "scores");
            node(nodes, "Equal", List.of("mask", "zero"), "eq");
            node(nodes, "Reshape", List.of("eq", "maskshape"), "eq_r");
            node(nodes, "Shape", List.of("scores"), "scores_shape");
            node(nodes, "Expand", List.of("eq_r", "scores_shape"), "eq_e");
            node(nodes, "Cast", List.of("eq_e"), "eq_b", Map.of("to", new Attribute("to", 2, 0, OnnxModel.BOOL, null, null, null, null, null)));
            node(nodes, "Where", List.of("eq_b", "maskmin", "scores"), "masked");
            node(nodes, "Softmax", List.of("masked"), "probs", Map.of("axis", new Attribute("axis", 2, 0, -1, null, null, null, null, null)));
            node(nodes, "MatMul", List.of("probs", "v"), "y");
            List<ValueInfo> ins = List.of(new ValueInfo("x", OnnxModel.FLOAT, new long[] { b, h, t, d }), new ValueInfo("xk", OnnxModel.FLOAT, new long[] { b, h, s, d }),
                    new ValueInfo("v", OnnxModel.FLOAT, new long[] { b, h, s, d }), new ValueInfo("mask", OnnxModel.FLOAT, new long[] { b, s }));
            OnnxSession rewritten = OnnxSession.of(OnnxModel.of(new OnnxModel.Graph("masked", nodes, init, ins, List.of(new ValueInfo("y", OnnxModel.FLOAT, null))), Map.of("", 11L)), true);
            // the Where and the scores requested as outputs: the attention is not rewritten (jitNN's plain graph)
            OnnxSession plain = OnnxSession.of(OnnxModel.of(new OnnxModel.Graph("masked", nodes, init, ins,
                    List.of(new ValueInfo("y", OnnxModel.FLOAT, null), new ValueInfo("scores", OnnxModel.FLOAT, null), new ValueInfo("masked", OnnxModel.FLOAT, null))), Map.of("", 11L)), true);
            List<String> ops = new ArrayList<>();
            rewritten.rewrittenNodes().forEach(n -> ops.add(n.opType()));
            assertEquals(1, count(ops, Rewrites.ATTENTION), "half fallback: " + ops);
            assertEquals(1, count(ops, Rewrites.ATTENTION_MASK), "half fallback: " + ops);
            assertEquals(2, count(ops, Rewrites.LINEAR), "half fallback: " + ops);
            List<String> plainOps = new ArrayList<>();
            plain.rewrittenNodes().forEach(n -> plainOps.add(n.opType()));
            assertEquals(0, count(plainOps, Rewrites.ATTENTION), "half plain: " + plainOps);
            Random r = new Random(7);
            float[] q = random(r, b * h * t * d, 1.0);
            float[] k = random(r, b * h * s * d, 1.0);
            float[] v = random(r, b * h * s * d, 1.0);
            float[] mask = { 0, 0, 0, 0, 0, 1, 0, 1, 0, 1 };
            Map<String, Tensor> in = Map.of("x", Tensor.of(q, b, h, t, d), "xk", Tensor.of(k, b, h, s, d), "v", Tensor.of(v, b, h, s, d), "mask", Tensor.of(mask, b, s));
            for (OnnxSession session : List.of(rewritten, plain)) {
                String which = session == rewritten ? "rewritten" : "plain";
                float[] y = session.run(in).get("y").toFloatArray();
                for (int bi = 0; bi < b; bi++) {
                    boolean all = true;
                    for (int j = 0; j < s; j++) {
                        all &= mask[bi * s + j] == 0;
                    }
                    for (int hi = 0; hi < h; hi++) {
                        int bh = bi * h + hi;
                        for (int ti = 0; ti < t; ti++) {
                            double[] p = new double[s];
                            double max = Double.NEGATIVE_INFINITY;
                            for (int j = 0; j < s; j++) {
                                double sc = 0;
                                for (int c = 0; c < d; c++) {
                                    sc += (double) q[(bh * t + ti) * d + c] * k[(bh * s + j) * d + c];
                                }
                                p[j] = all ? 0 : mask[bi * s + j] == 0 ? Double.NEGATIVE_INFINITY : sc;
                                max = Math.max(max, p[j]);
                            }
                            double sum = 0;
                            for (int j = 0; j < s; j++) {
                                p[j] = Math.exp(p[j] - max);
                                sum += p[j];
                            }
                            for (int c = 0; c < d; c++) {
                                double want = 0;
                                for (int j = 0; j < s; j++) {
                                    want += p[j] / sum * v[(bh * s + j) * d + c];
                                }
                                float got = y[(bh * t + ti) * d + c];
                                assertTrue(Float.isFinite(got) && Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), "half " + which + " on " + backend + ": batch " + bi + " head " + hi
                                        + " row " + ti + " col " + c + (all ? " (fully masked)" : " (partially masked)") + " expected " + want + " got " + got);
                            }
                        }
                    }
                }
            }
            return null;
        });
    }

    /**
     * LayerNorm with a one-element weight and no bias whose Mul output feeds the scores MatMul: the
     * attention rewrite must not take that Mul as a scale and read the Div the layer norm removed.
     */
    static void checkSharedScale(Backend backend, double tol) {
        JitnnRuntime.with(backend, () -> {
            OnnxSession rewritten = OnnxSession.of(sharedScaleModel(false), false);
            OnnxSession plain = OnnxSession.of(sharedScaleModel(true), false);
            List<String> ops = new ArrayList<>();
            rewritten.rewrittenNodes().forEach(n -> ops.add(n.opType()));
            assertEquals(1, count(ops, Rewrites.LAYER_NORM), "shared scale: layer norms " + ops);
            assertEquals(1, count(ops, Rewrites.ATTENTION), "shared scale: attention " + ops);
            Random r = new Random(5);
            float[] x = new float[16];
            for (int i = 0; i < x.length; i++) {
                x[i] = (float) r.nextGaussian();
            }
            Map<String, Tensor> in = Map.of("x", Tensor.of(x, 1, 4, 4));
            float[] want = plain.run(in).get("y").toFloatArray();
            float[] got = rewritten.run(in).get("y").toFloatArray();
            for (int i = 0; i < want.length; i++) {
                assertTrue(Float.isFinite(got[i]) && Math.abs(want[i] - got[i]) <= tol * Math.max(1, Math.abs(want[i])), "shared scale on " + backend + ": element " + i + " expected "
                        + want[i] + " got " + got[i]);
            }
            return null;
        });
    }

    private static OnnxModel sharedScaleModel(boolean plain) {
        Map<String, TensorData> init = new LinkedHashMap<>();
        List<Node> nodes = new ArrayList<>();
        List<ValueInfo> outs = new ArrayList<>(List.of(new ValueInfo("y", OnnxModel.FLOAT, null)));
        floats(init, "two", new long[0], 2f);
        floats(init, "eps", new long[0], 1e-12f);
        floats(init, "lnw", new long[] { 1 }, 0.7f);
        List<ValueInfo> ins = List.of(new ValueInfo("x", OnnxModel.FLOAT, new long[] { 1, 4, 4 }));
        node(nodes, "ReduceMean", List.of("x"), "ln_mean", ints("axes", -1));
        node(nodes, "Sub", List.of("x", "ln_mean"), "ln_d");
        node(nodes, "Pow", List.of("ln_d", "two"), "ln_sq");
        node(nodes, "ReduceMean", List.of("ln_sq"), "ln_var", ints("axes", -1));
        node(nodes, "Add", List.of("ln_var", "eps"), "ln_ve");
        node(nodes, "Sqrt", List.of("ln_ve"), "ln_std");
        node(nodes, "Div", List.of("ln_d", "ln_std"), "ln_norm");
        node(nodes, "Mul", List.of("ln_norm", "lnw"), "z");
        node(nodes, "Transpose", List.of("x"), "xt", ints("perm", 0, 2, 1));
        node(nodes, "MatMul", List.of("z", "xt"), "scores");
        node(nodes, "Softmax", List.of("scores"), "probs", Map.of("axis", new Attribute("axis", 2, 0, -1, null, null, null, null, null)));
        node(nodes, "MatMul", List.of("probs", "x"), "y");
        if (plain) {
            outs.add(new ValueInfo("ln_d", OnnxModel.FLOAT, null));
            outs.add(new ValueInfo("scores", OnnxModel.FLOAT, null));
        }
        return OnnxModel.of(new OnnxModel.Graph("shared", nodes, init, ins, outs), Map.of("", 11L));
    }

    /** Values of another head size than the keys, all read through the head transposes: q, k [1, 5, 2, 4], v [1, 5, 2, 6]. */
    static void checkWideValues(Backend backend, double tol) {
        JitnnRuntime.with(backend, () -> {
            Random r = new Random(9);
            Map<String, Tensor> in = Map.of("q", Tensor.of(random(r, 40, 1.0), 1, 5, 2, 4), "k", Tensor.of(random(r, 40, 1.0), 1, 5, 2, 4), "v", Tensor.of(random(r, 60, 1.0), 1, 5, 2, 6));
            OnnxSession rewritten = OnnxSession.of(wideValuesModel(false), false);
            Node att = rewritten.rewrittenNodes().stream().filter(n -> n.opType().equals(Rewrites.ATTENTION)).findFirst().orElseThrow();
            assertEquals(Rewrites.BTHD, att.attrInt("layout", -1), "wide values: layout");
            Tensor y = rewritten.run(in).get("y");
            assertEquals(List.of(1, 5, 2, 6), java.util.Arrays.stream(y.shape().dims()).boxed().toList());
            float[] want = OnnxSession.of(wideValuesModel(true), false).run(in).get("y").toFloatArray();
            float[] got = y.toFloatArray();
            for (int i = 0; i < want.length; i++) {
                assertTrue(Math.abs(want[i] - got[i]) <= tol * Math.max(1, Math.abs(want[i])), "wide values on " + backend + ": element " + i + " expected " + want[i] + " got " + got[i]);
            }
            return null;
        });
    }

    private static OnnxModel wideValuesModel(boolean plain) {
        List<Node> nodes = new ArrayList<>();
        node(nodes, "Transpose", List.of("q"), "q_t", ints("perm", 0, 2, 1, 3));
        node(nodes, "Transpose", List.of("k"), "k_t", ints("perm", 0, 2, 3, 1));
        node(nodes, "Transpose", List.of("v"), "v_t", ints("perm", 0, 2, 1, 3));
        node(nodes, "MatMul", List.of("q_t", "k_t"), "scores");
        node(nodes, "Softmax", List.of("scores"), "probs", Map.of("axis", new Attribute("axis", 2, 0, -1, null, null, null, null, null)));
        node(nodes, "MatMul", List.of("probs", "v_t"), "ctx");
        node(nodes, "Transpose", List.of("ctx"), "y", ints("perm", 0, 2, 1, 3));
        List<ValueInfo> outs = new ArrayList<>(List.of(new ValueInfo("y", OnnxModel.FLOAT, null)));
        if (plain) {
            outs.add(new ValueInfo("scores", OnnxModel.FLOAT, null));
        }
        List<ValueInfo> ins = List.of(new ValueInfo("q", OnnxModel.FLOAT, new long[] { 1, 5, 2, 4 }), new ValueInfo("k", OnnxModel.FLOAT, new long[] { 1, 5, 2, 4 }),
                new ValueInfo("v", OnnxModel.FLOAT, new long[] { 1, 5, 2, 6 }));
        return OnnxModel.of(new OnnxModel.Graph("wide", nodes, new LinkedHashMap<>(), ins, outs), Map.of("", 13L));
    }

    private static int count(List<String> ops, String op) {
        int c = 0;
        for (String o : ops) {
            c += o.equals(op) ? 1 : 0;
        }
        return c;
    }

    private static Map<String, Tensor> inputs(Block b) {
        int dim = b.heads() * b.headDim();
        Random r = new Random(7);
        float[] x = new float[b.batch() * b.tokens() * dim];
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) r.nextGaussian();
        }
        return Map.of("x", Tensor.of(x, b.batch(), b.tokens(), dim), "mask", Tensor.of(b.mask(), b.batch(), b.tokens()));
    }

    /** The block's graph; {@code plain}: the intermediates the rewrites remove are graph outputs too, so none is rewritten. */
    static OnnxModel model(Block b, boolean plain) {
        int t = b.tokens();
        int h = b.heads();
        int d = b.headDim();
        int dim = h * d;
        Random r = new Random(11);
        Map<String, TensorData> init = new LinkedHashMap<>();
        List<Node> nodes = new ArrayList<>();
        List<ValueInfo> outs = new ArrayList<>(List.of(new ValueInfo("y", OnnxModel.FLOAT, null)));
        floats(init, "zero", new long[0], 0f);
        floats(init, "two", new long[0], 2f);
        floats(init, "eps", new long[0], 1e-12f);
        floats(init, "sqrtd", new long[0], (float) Math.sqrt(d));
        floats(init, "maskmin", new long[0], b.maskConst());
        longs(init, "heads", new long[] { 4 }, 0, -1, h, d);
        longs(init, "merged", new long[] { 3 }, 0, -1, dim);
        longs(init, "maskshape", new long[] { b.maskRank() }, b.maskRank() == 5 ? new long[] { 0, 1, 1, 1, -1 } : new long[] { 0, 1, 1, -1 });
        for (String w : new String[] { "wq", "wk", "wv", "wo" }) {
            floats(init, w, new long[] { dim, dim }, random(r, dim * dim, 0.3));
            floats(init, w + "b", new long[] { dim }, random(r, dim, 0.1));
        }
        int ws = b.weightSize() > 0 ? b.weightSize() : dim;
        for (String n : new String[] { "ln1", "ln2" }) {
            floats(init, n + "w", new long[] { ws }, random(r, ws, 1.0));
            floats(init, n + "b", new long[] { dim }, random(r, dim, 0.1));
        }
        norm(nodes, "ln1", "x", "h", b.normBias(), plain, outs);
        for (String p : new String[] { "q", "k", "v" }) {
            node(nodes, "MatMul", List.of("h", "w" + p), p + "_mm");
            node(nodes, "Add", List.of("w" + p + "b", p + "_mm"), p + "_lin");
            node(nodes, "Reshape", List.of(p + "_lin", "heads"), p + "_r");
        }
        node(nodes, "Transpose", List.of("q_r"), "q_t", ints("perm", 0, 2, 1, 3));
        node(nodes, "Div", List.of("q_t", "sqrtd"), "q_s");
        node(nodes, "Transpose", List.of("k_r"), "k_t", ints("perm", 0, 2, 3, 1));
        node(nodes, "Transpose", List.of("v_r"), "v_t", ints("perm", 0, 2, 1, 3));
        node(nodes, "MatMul", List.of("q_s", "k_t"), "scores");
        node(nodes, "Equal", List.of("mask", "zero"), "eq");
        node(nodes, "Reshape", List.of("eq", "maskshape"), "eq_r");
        node(nodes, "Shape", List.of("scores"), "scores_shape");
        node(nodes, "Expand", List.of("eq_r", "scores_shape"), "eq_e");
        node(nodes, "Cast", List.of("eq_e"), "eq_b", Map.of("to", new Attribute("to", 2, 0, OnnxModel.BOOL, null, null, null, null, null)));
        node(nodes, "Where", List.of("eq_b", "maskmin", "scores"), "masked");
        node(nodes, "Softmax", List.of("masked"), "probs", Map.of("axis", new Attribute("axis", 2, 0, b.softmaxAxis(), null, null, null, null, null)));
        node(nodes, "MatMul", List.of("probs", "v_t"), "ctx");
        node(nodes, "Transpose", List.of("ctx"), "ctx_t", b.headLayout() ? ints("perm", 0, 2, 1, 3) : ints("perm", 0, 1, 2, 3));
        node(nodes, "Reshape", List.of("ctx_t", "merged"), "ctx_m");
        node(nodes, "MatMul", List.of("ctx_m", "wo"), "o_mm");
        node(nodes, "Add", List.of("wob", "o_mm"), "o_lin");
        node(nodes, "Add", List.of("o_lin", "h"), "res");
        norm(nodes, "ln2", "res", "y", b.normBias(), plain, outs);
        if (plain) {
            outs.add(new ValueInfo("masked", OnnxModel.FLOAT, null));
        }
        List<ValueInfo> ins = List.of(new ValueInfo("x", OnnxModel.FLOAT, new long[] { b.batch(), t, dim }),
                new ValueInfo("mask", OnnxModel.FLOAT, new long[] { b.batch(), t }));
        return OnnxModel.of(new OnnxModel.Graph("block", nodes, init, ins, outs), Map.of("", 11L));
    }

    /** LayerNorm written out over the last axis, x to y. */
    private static void norm(List<Node> nodes, String n, String x, String y, boolean bias, boolean plain, List<ValueInfo> outs) {
        node(nodes, "ReduceMean", List.of(x), n + "_mean", ints("axes", -1));
        node(nodes, "Sub", List.of(x, n + "_mean"), n + "_d");
        node(nodes, "Pow", List.of(n + "_d", "two"), n + "_sq");
        node(nodes, "ReduceMean", List.of(n + "_sq"), n + "_var", ints("axes", -1));
        node(nodes, "Add", List.of(n + "_var", "eps"), n + "_ve");
        node(nodes, "Sqrt", List.of(n + "_ve"), n + "_std");
        node(nodes, "Div", List.of(n + "_d", n + "_std"), n + "_norm");
        node(nodes, "Mul", List.of(n + "_norm", n + "w"), bias ? n + "_scaled" : y);
        if (bias) {
            node(nodes, "Add", List.of(n + "_scaled", n + "b"), y);
        }
        if (plain) {
            outs.add(new ValueInfo(n + "_d", OnnxModel.FLOAT, null));
        }
    }

    private static Map<String, Attribute> ints(String name, long... v) {
        return Map.of(name, new Attribute(name, 7, 0, 0, null, null, null, v, null));
    }

    private static void node(List<Node> nodes, String op, List<String> in, String out) {
        node(nodes, op, in, out, Map.of());
    }

    private static void node(List<Node> nodes, String op, List<String> in, String out, Map<String, Attribute> attrs) {
        nodes.add(new Node(out + "_node", op, "", in, List.of(out), attrs));
    }

    private static float[] random(Random r, int n, double scale) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) {
            v[i] = (float) (r.nextGaussian() * scale);
        }
        return v;
    }

    private static void floats(Map<String, TensorData> init, String name, long[] dims, float... v) {
        ByteBuffer b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float f : v) {
            b.putFloat(f);
        }
        b.flip();
        init.put(name, new TensorData(name, dims, OnnxModel.FLOAT, b));
    }

    private static void longs(Map<String, TensorData> init, String name, long[] dims, long... v) {
        ByteBuffer b = ByteBuffer.allocate(8 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (long l : v) {
            b.putLong(l);
        }
        b.flip();
        init.put(name, new TensorData(name, dims, OnnxModel.INT64, b));
    }
}
