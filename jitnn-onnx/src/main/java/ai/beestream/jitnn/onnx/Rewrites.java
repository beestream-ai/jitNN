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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.natives.Libs;
import ai.beestream.jitnn.onnx.OnnxModel.Node;

/**
 * Load-time rewrites of exported graphs into the forms jitNN's fused kernels serve:
 * <ul>
 * <li>MatMul by a constant matrix W [K, N] (and an Add of a constant bias [N]) becomes one linear
 * layer with the weight stored transposed, [N, K], as F.linear takes it (one GEMM with the bias in
 * its epilogue, where jitNN's inference fusions can also fold an activation). So does a Gemm by such
 * a W (transA = transB = 0, alpha = beta = 1) with no bias or a constant bias [N]; a Gemm with
 * transB = 1 already has its weight in that form. In FP32 on cuBLAS without TF32 a Gemm stays as it
 * is, which is faster there ({@link Libs#keepsWeightLayout}).
 * <li>The erf form of GELU that exporters write, x * 0.5 * (1 + erf(x / sqrt 2)), becomes one GELU.
 * <li>Attention written as MatMul(q, k^T) [+ mask] -> Softmax(last axis) -> MatMul(., v) becomes
 * one call to F.scaledDotProductAttention (jitNN's fused attention), with constant scalings of q
 * and k^T folded into its scale and the exporter's Reshape-Transpose-Reshape of k undone. A
 * padding mask written as Where(cond, c, scores) with a large negative constant c (as Hugging Face
 * exports write it) becomes an additive mask, and q, k, v and the output read through the
 * exporter's head permutations [0, 2, 1, 3] are read in place ([B, T, H, d], no permute).
 * <li>LayerNorm written out as ReduceMean, Sub, Pow 2, ReduceMean, Add eps, Sqrt, Div, Mul weight
 * [, Add bias] over the last axis (exports before opset 17) becomes one layer norm.
 * </ul>
 * With {@code half}, the linear layers' weights are stored in FP16.
 * Only nodes whose intermediate results have no other consumer are rewritten.
 */
final class Rewrites {

    static final String LINEAR = "jitnn.Linear";
    static final String ATTENTION = "jitnn.Attention";
    static final String LAYER_NORM = "jitnn.LayerNorm";
    static final String ATTENTION_MASK = "jitnn.AttentionMask";
    /** Attention attribute "layout": q [B, T, H, d], k and v [B, S, H, d], output [B, T, H, d]. */
    static final int BTHD = 2;
    /**
     * Additive value of a masked key: Where(cond, c, scores) for c at most {@link #MASK_LIMIT} becomes
     * scores + (cond ? MASK_VALUE : -0). Above the fused kernels' cut-off for an excluded key, so a
     * row with every key masked averages v (as the softmax of equal scores does); a key that is
     * masked in a row with any unmasked key gets weight exp(MASK_VALUE + s - max) = 0, as exp(c - max)
     * = 0 in the original. Must stay above every Flash kernel's masked-key cut-off, the highest being
     * FlashMma's -1e38 (the others use -3e38), so that scores * scale + MASK_VALUE (|score * scale| < 1e37
     * keeps it above -1e38 and rounds to MASK_VALUE) is not dropped in a fully masked row.
     */
    static final float MASK_VALUE = -5.0e37f;
    static final float MASK_LIMIT = -1.0e30f;

    private Rewrites() {
    }

    static List<Node> apply(List<Node> nodes, Map<String, Value> constants, Set<String> graphOutputs, Map<String, Integer> inputRanks, boolean half) {
        Map<String, Integer> uses = new HashMap<>();
        Map<String, Node> producer = new HashMap<>();
        for (Node n : nodes) {
            for (String i : n.inputs()) {
                uses.merge(i, 1, Integer::sum);
            }
            for (String o : n.outputs()) {
                producer.put(o, n);
            }
        }
        graphOutputs.forEach(o -> uses.merge(o, 1, Integer::sum));
        Map<String, Node> consumer = new HashMap<>();
        Map<String, List<Node>> readers = new HashMap<>();
        for (Node n : nodes) {
            for (String i : n.inputs()) {
                if (uses.getOrDefault(i, 0) == 1) {
                    consumer.put(i, n);
                }
                readers.computeIfAbsent(i, x -> new ArrayList<>()).add(n);
            }
        }
        Set<Node> dropped = new HashSet<>();
        Map<Node, Node> replaced = new HashMap<>();
        for (Node n : nodes) {
            if (n.opType().equals("MatMul") && n.inputs().size() == 2 || plainGemm(n, constants) && (half || !Libs.keepsWeightLayout())) {
                Value w = constants.get(n.input(1));
                if (w == null || w.tensor == null || w.rank() != 2) {
                    continue;
                }
                String out = n.outputs().get(0);
                // a Gemm's own bias; without one, an Add that follows is the bias, as for a MatMul
                String own = n.input(2);
                String bias = own.isEmpty() ? null : own;
                Node add = bias == null ? consumer.get(out) : null;
                if (add != null && add.opType().equals("Add")) {
                    String other = add.input(0).equals(out) ? add.input(1) : add.input(0);
                    Value b = constants.get(other);
                    if (b != null && b.tensor != null && b.rank() == 1 && b.dims[0] == w.dims[1]) {
                        bias = other;
                    }
                }
                String wt = n.input(1) + "#transposed";
                if (!constants.containsKey(wt)) {
                    Tensor t = w.tensor.transpose(0, 1).mul(1.0f);
                    constants.put(wt, Value.of(half ? Tensor.persistentHalf(t.toFloatArray(), t.shape().dims()) : Tensor.persistent(t)));
                }
                List<String> ins = bias == null ? List.of(n.input(0), wt) : List.of(n.input(0), wt, bias);
                boolean folded = bias != null && own.isEmpty();
                List<String> outs = folded ? add.outputs() : n.outputs();
                replaced.put(n, new Node(n.name(), LINEAR, "", ins, outs, Map.of()));
                if (folded) {
                    dropped.add(add);
                }
            }
            if (n.opType().equals("Softmax") && !replaced.containsKey(n)) {
                attention(n, producer, consumer, uses, constants, inputRanks, dropped, replaced);
            }
            if (n.opType().equals("ReduceMean") && !dropped.contains(n) && !replaced.containsKey(n)) {
                layerNorm(n, consumer, readers, uses, constants, dropped, replaced);
            }
            if (n.opType().equals("Erf")) {
                Node gelu = geluRoot(n, producer, consumer, constants, dropped);
                if (gelu != null) {
                    replaced.put(n, gelu);
                }
            }
        }
        // a node both dropped and replaced keeps its replacement; dropped producers that some other
        // node still reads are kept (the matcher only removes single-use intermediates)
        List<Node> out = new ArrayList<>();
        for (Node n : nodes) {
            if (dropped.contains(n) && !replaced.containsKey(n)) {
                continue;
            }
            out.add(replaced.getOrDefault(n, n));
        }
        return out;
    }

    /** A Gemm that computes x W + c for an FP32 constant W [K, N] and no c, or an FP32 constant c [N]. */
    private static boolean plainGemm(Node n, Map<String, Value> constants) {
        if (!n.opType().equals("Gemm") || n.attrInt("transA", 0) != 0 || n.attrInt("transB", 0) != 0 || n.attrFloat("alpha", 1.0f) != 1.0f) {
            return false;
        }
        Value w = constants.get(n.input(1));
        if (w == null || w.tensor == null || w.rank() != 2 || w.tensor.dtype() != DType.F32) {
            return false;
        }
        if (n.input(2).isEmpty()) {
            return true;
        }
        Value c = constants.get(n.input(2));
        return n.attrFloat("beta", 1.0f) == 1.0f && c != null && c.tensor != null && c.tensor.dtype() == DType.F32 && c.rank() == 1 && c.dims[0] == w.dims[1];
    }

    private static float scalarConst(Map<String, Value> constants, String name) {
        Value v = constants.get(name);
        float[] f = v == null ? null : v.hostFloats();
        return f != null && f.length == 1 ? f[0] : Float.NaN;
    }

    /**
     * x when {@code name} is Mul(x, c) or Div(x, c) with a constant scalar c (single use): [x, c] or
     * [x, 1 / c]; else [name, 1].
     */
    private static Object[] unscale(String name, Map<String, Node> producer, Map<String, Node> consumer, Map<String, Value> constants, List<Node> used,
            Set<Node> dropped, Map<Node, Node> replaced) {
        Node m = producer.get(name);
        if (m != null && (dropped.contains(m) || replaced.containsKey(m))) {
            // another rewrite (the layer norm) owns this node: its operands may be gone
            return new Object[] { name, 1.0f };
        }
        if (m != null && m.opType().equals("Mul") && consumer.containsKey(name)) {
            float c1 = scalarConst(constants, m.input(1));
            float c0 = scalarConst(constants, m.input(0));
            if (!Float.isNaN(c1)) {
                used.add(m);
                return new Object[] { m.input(0), c1 };
            }
            if (!Float.isNaN(c0)) {
                used.add(m);
                return new Object[] { m.input(1), c0 };
            }
        }
        if (m != null && m.opType().equals("Div") && consumer.containsKey(name)) {
            float c = scalarConst(constants, m.input(1));
            if (Float.isFinite(c) && c != 0 && Float.isFinite(1.0f / c)) {
                used.add(m);
                return new Object[] { m.input(0), 1.0f / c };
            }
        }
        return new Object[] { name, 1.0f };
    }

    /**
     * Matches MatMul(a, b) [-> Add(mask) | -> Where(cond, c, .)] -> Softmax(last axis) -> MatMul(p, v),
     * every intermediate single-use; a = q [* c | / c], b = k^T [* c | / c]. k^T written as
     * Reshape(Transpose(Reshape(k), [0, 2, 1])) is traced back to k (form 1), else b is used
     * transposed (form 0). When q, k^T and v are Transposes of [B, T, H, d] tensors by [0, 2, 1, 3],
     * [0, 2, 3, 1] and [0, 2, 1, 3] and the output's only reader is a Transpose by [0, 2, 1, 3], the
     * attention reads and writes [B, T, H, d] in place (layout {@link #BTHD}) and the four Transposes go;
     * there the Softmax may also name the last axis as 3.
     * A Where mask needs a constant c of at most {@link #MASK_LIMIT}; its condition is read before a
     * Cast to BOOL and an Expand to the scores' Shape (those nodes go when nothing else reads them).
     * The attention node (attributes scale, form, layout) takes the second MatMul's place, so v is
     * available there; an {@link #ATTENTION_MASK} node takes the Where's.
     */
    private static void attention(Node softmax, Map<String, Node> producer, Map<String, Node> consumer, Map<String, Integer> uses, Map<String, Value> constants,
            Map<String, Integer> inputRanks, Set<Node> dropped, Map<Node, Node> replaced) {
        // axis 3 is the last axis only for a rank-4 Softmax input (scores, mask and condition included)
        long axis = softmax.attrInt("axis", -1);
        if (axis != -1 && axis != 3) {
            return;
        }
        if (axis == 3 && rank(softmax.input(0), producer, constants, inputRanks, 0) != 4) {
            return;
        }
        String sIn = softmax.input(0);
        if (consumer.get(sIn) != softmax) {
            return;
        }
        Node before = producer.get(sIn);
        String mask = null;
        Node add = null;
        Node where = null;
        List<Node> maskUsed = new ArrayList<>();
        if (before != null && before.opType().equals("Add")) {
            add = before;
            Node l = producer.get(before.input(0));
            Node r = producer.get(before.input(1));
            if (l != null && l.opType().equals("MatMul") && consumer.get(before.input(0)) == before) {
                mask = before.input(1);
                before = l;
            } else if (r != null && r.opType().equals("MatMul") && consumer.get(before.input(1)) == before) {
                mask = before.input(0);
                before = r;
            } else {
                return;
            }
        } else if (before != null && before.opType().equals("Where") && before.inputs().size() == 3) {
            float c = scalarConst(constants, before.input(1));
            String scores = before.input(2);
            Node mm = producer.get(scores);
            if (!(c <= MASK_LIMIT) || Float.isInfinite(c) || mm == null || !mm.opType().equals("MatMul")) {
                return;
            }
            String cond = before.input(0);
            Node cast = producer.get(cond);
            if (cast != null && cast.opType().equals("Cast") && cast.attrInt("to", 0) == OnnxModel.BOOL && consumer.get(cond) == before) {
                maskUsed.add(cast);
                cond = cast.input(0);
            }
            Node expand = producer.get(cond);
            Node shape = expand != null && expand.opType().equals("Expand") ? producer.get(expand.input(1)) : null;
            boolean scoresShape = shape != null && shape.opType().equals("Shape") && shape.inputs().size() == 1 && shape.input(0).equals(scores)
                    && shape.attributes().isEmpty() && consumer.get(expand.input(1)) == expand && consumer.get(cond) != null;
            if (scoresShape) {
                maskUsed.add(expand);
                maskUsed.add(shape);
                cond = expand.input(0);
            }
            // the scores' other reader may only be that Shape, which goes with the MatMul
            int scoreUses = uses.getOrDefault(scores, 0);
            if (!(scoreUses == 1 || scoreUses == 2 && scoresShape)) {
                return;
            }
            where = before;
            Map<String, OnnxModel.Attribute> ma = new java.util.LinkedHashMap<>();
            ma.put("value", new OnnxModel.Attribute("value", 1, MASK_VALUE, 0, null, null, null, null, null));
            mask = where.outputs().get(0) + "#additive";
            replaced.put(where, new Node(where.name() + "#additive", ATTENTION_MASK, "", List.of(cond), List.of(mask), ma));
            before = mm;
        }
        if (before == null || !before.opType().equals("MatMul") || replaced.containsKey(before)) {
            if (where != null) {
                replaced.remove(where);
            }
            return;
        }
        Node pv = consumer.get(softmax.outputs().get(0));
        if (pv == null || !pv.opType().equals("MatMul") || !pv.input(0).equals(softmax.outputs().get(0))) {
            if (where != null) {
                replaced.remove(where);
            }
            return;
        }
        List<Node> used = new ArrayList<>();
        Object[] qa = unscale(before.input(0), producer, consumer, constants, used, dropped, replaced);
        Object[] kb = unscale(before.input(1), producer, consumer, constants, used, dropped, replaced);
        float scale = (float) qa[1] * (float) kb[1];
        String q = (String) qa[0];
        String kt = (String) kb[0];
        String k = kt;
        String v = pv.input(1);
        List<String> outs = pv.outputs();
        int form = 0;
        int layout = 0;
        Node tq = transposeOnly(q, new long[] { 0, 2, 1, 3 }, producer, consumer);
        Node tk = transposeOnly(kt, new long[] { 0, 2, 3, 1 }, producer, consumer);
        Node tv = transposeOnly(v, new long[] { 0, 2, 1, 3 }, producer, consumer);
        Node to = consumer.get(pv.outputs().get(0));
        if (tq != null && tk != null && tv != null && to != null && to.opType().equals("Transpose")
                && java.util.Arrays.equals(to.attrInts("perm", null), new long[] { 0, 2, 1, 3 })) {
            q = tq.input(0);
            k = tk.input(0);
            v = tv.input(0);
            form = 1;
            layout = BTHD;
            outs = to.outputs();
            used.add(tq);
            used.add(tk);
            used.add(tv);
            used.add(to);
        } else if (axis != -1) {
            if (where != null) {
                replaced.remove(where);
            }
            return;
        } else {
            Node r2 = producer.get(kt);
            if (r2 != null && r2.opType().equals("Reshape") && consumer.get(kt) != null) {
                Node tr = producer.get(r2.input(0));
                if (tr != null && tr.opType().equals("Transpose") && java.util.Arrays.equals(tr.attrInts("perm", null), new long[] { 0, 2, 1 })) {
                    Node r1 = producer.get(tr.input(0));
                    if (r1 != null && r1.opType().equals("Reshape")) {
                        k = r1.input(0);
                        form = 1;
                        used.add(r2);
                        used.add(tr);
                        used.add(r1);
                    }
                }
            }
        }
        for (String in : new String[] { q, k, v, mask }) {
            Node p = in == null ? null : producer.get(in);
            if (p != null && dropped.contains(p) && !replaced.containsKey(p)) {
                // a value another rewrite removed
                if (where != null) {
                    replaced.remove(where);
                }
                return;
            }
        }
        dropped.add(before);
        dropped.add(softmax);
        if (add != null) {
            dropped.add(add);
        }
        for (Node u : used) {
            dropped.add(u);
        }
        for (Node u : maskUsed) {
            dropped.add(u);
        }
        Map<String, OnnxModel.Attribute> attrs = new java.util.LinkedHashMap<>();
        attrs.put("scale", new OnnxModel.Attribute("scale", 1, scale, 0, null, null, null, null, null));
        attrs.put("form", new OnnxModel.Attribute("form", 2, 0, form, null, null, null, null, null));
        attrs.put("layout", new OnnxModel.Attribute("layout", 2, 0, layout, null, null, null, null, null));
        List<String> ins = new ArrayList<>(List.of(q, k, v));
        if (mask != null) {
            ins.add(mask);
        }
        replaced.put(pv, new Node(softmax.name(), ATTENTION, "", ins, outs, attrs));
    }

    private static final java.util.Set<String> BROADCAST = java.util.Set.of("Add", "Sub", "Mul", "Div", "Pow", "Equal", "And", "Or", "Max", "Min", "Where");
    private static final java.util.Set<String> UNARY = java.util.Set.of("Cast", "Not", "Identity", "Neg", "Sqrt", "Exp", "Erf", "Softmax");

    /** The rank of {@code name} when the graph fixes it (inputs, constants, shape-preserving and broadcasting ops), else -1. */
    private static int rank(String name, Map<String, Node> producer, Map<String, Value> constants, Map<String, Integer> inputRanks, int depth) {
        Integer known = inputRanks.get(name);
        if (known != null) {
            return known;
        }
        Value c = constants.get(name);
        if (c != null) {
            return c.dims == null ? -1 : c.dims.length;
        }
        Node n = producer.get(name);
        if (n == null || depth > 64) {
            return -1;
        }
        String op = n.opType();
        if (op.equals("Transpose")) {
            long[] perm = n.attrInts("perm", null);
            return perm != null ? perm.length : rank(n.input(0), producer, constants, inputRanks, depth + 1);
        }
        if (op.equals("Reshape") && n.inputs().size() == 2) {
            Value s = constants.get(n.input(1));
            return s == null || s.dims == null || s.dims.length != 1 ? -1 : (int) s.dims[0];
        }
        if (op.equals("Expand") && n.inputs().size() == 2) {
            int a = rank(n.input(0), producer, constants, inputRanks, depth + 1);
            Node sh = producer.get(n.input(1));
            int b;
            if (sh != null && sh.opType().equals("Shape") && sh.inputs().size() == 1 && sh.attributes().isEmpty()) {
                b = rank(sh.input(0), producer, constants, inputRanks, depth + 1);
            } else {
                Value s = constants.get(n.input(1));
                b = s == null || s.dims == null || s.dims.length != 1 ? -1 : (int) s.dims[0];
            }
            return a < 0 || b < 0 ? -1 : Math.max(a, b);
        }
        if (UNARY.contains(op) && !n.inputs().isEmpty()) {
            return rank(n.input(0), producer, constants, inputRanks, depth + 1);
        }
        boolean matmul = op.equals("MatMul");
        if (matmul || BROADCAST.contains(op)) {
            int r = 0;
            for (String in : n.inputs()) {
                int x = rank(in, producer, constants, inputRanks, depth + 1);
                if (x < 0 || matmul && x < 2) {
                    return -1;
                }
                r = Math.max(r, x);
            }
            return r;
        }
        return -1;
    }

    /** The Transpose by {@code perm} that produces {@code name} when {@code name} has no other reader, else null. */
    private static Node transposeOnly(String name, long[] perm, Map<String, Node> producer, Map<String, Node> consumer) {
        Node t = producer.get(name);
        if (t == null || !t.opType().equals("Transpose") || consumer.get(name) == null || !java.util.Arrays.equals(t.attrInts("perm", null), perm)) {
            return null;
        }
        return t;
    }

    /** True when {@code name} is a constant scalar equal to {@code value}. */
    private static boolean constEquals(Map<String, Value> constants, String name, float value) {
        return scalarConst(constants, name) == value;
    }

    /** The axes of a ReduceMean: its attribute, or its second input (opset 18) when constant; null if neither. */
    private static long[] reduceAxes(Node n, Map<String, Value> constants) {
        long[] axes = n.attrInts("axes", null);
        if (axes == null && n.inputs().size() > 1) {
            float[] f = constants.get(n.input(1)) == null ? null : constants.get(n.input(1)).hostFloats();
            if (f != null) {
                axes = new long[f.length];
                for (int i = 0; i < f.length; i++) {
                    axes[i] = (long) f[i];
                }
            }
        }
        return axes;
    }

    /** ReduceMean over the last axis, keeping it (the form of a written-out LayerNorm). */
    private static boolean meanOverLast(Node n, Map<String, Value> constants) {
        return n != null && n.opType().equals("ReduceMean") && n.attrInt("keepdims", 1) == 1 && java.util.Arrays.equals(reduceAxes(n, constants), new long[] { -1 });
    }

    /**
     * Matches LayerNorm written out over the last axis: m = ReduceMean(x), d = Sub(x, m) (read by the
     * Pow and the Div only), Pow(d, 2), ReduceMean, Add eps, Sqrt, Div(d, .), Mul by a constant weight
     * [n] [, Add a constant bias [n]], every other intermediate single-use. The last node's place goes
     * to one {@link #LAYER_NORM} node (inputs x, weight [, bias]; attribute epsilon).
     */
    private static void layerNorm(Node mean, Map<String, Node> consumer, Map<String, List<Node>> readers, Map<String, Integer> uses, Map<String, Value> constants,
            Set<Node> dropped, Map<Node, Node> replaced) {
        if (!meanOverLast(mean, constants)) {
            return;
        }
        String x = mean.input(0);
        Node sub = consumer.get(mean.outputs().get(0));
        if (sub == null || !sub.opType().equals("Sub") || !sub.input(0).equals(x) || !sub.input(1).equals(mean.outputs().get(0))) {
            return;
        }
        String d = sub.outputs().get(0);
        List<Node> dr = readers.getOrDefault(d, List.of());
        if (uses.getOrDefault(d, 0) != 2 || dr.size() != 2) {
            return;
        }
        Node pow = dr.get(0).opType().equals("Pow") ? dr.get(0) : dr.get(1);
        Node div = pow == dr.get(0) ? dr.get(1) : dr.get(0);
        if (!pow.opType().equals("Pow") || !pow.input(0).equals(d) || !constEquals(constants, pow.input(1), 2.0f) || !div.opType().equals("Div") || !div.input(0).equals(d)) {
            return;
        }
        Node var = consumer.get(pow.outputs().get(0));
        if (!meanOverLast(var, constants) || !var.input(0).equals(pow.outputs().get(0))) {
            return;
        }
        Node addEps = consumer.get(var.outputs().get(0));
        if (addEps == null || !addEps.opType().equals("Add")) {
            return;
        }
        float eps = scalarConst(constants, other(addEps, var.outputs().get(0)));
        if (!Float.isFinite(eps) || eps < 0) {
            return;
        }
        Node sqrt = consumer.get(addEps.outputs().get(0));
        if (sqrt == null || !sqrt.opType().equals("Sqrt") || consumer.get(sqrt.outputs().get(0)) != div || !div.input(1).equals(sqrt.outputs().get(0))) {
            return;
        }
        Node mul = consumer.get(div.outputs().get(0));
        if (mul == null || !mul.opType().equals("Mul")) {
            return;
        }
        String w = other(mul, div.outputs().get(0));
        Value wv = constants.get(w);
        if (wv == null || wv.tensor == null || wv.rank() != 1) {
            return;
        }
        Node last = mul;
        String b = null;
        Node addB = consumer.get(mul.outputs().get(0));
        if (addB != null && addB.opType().equals("Add")) {
            String o = other(addB, mul.outputs().get(0));
            Value bv = constants.get(o);
            if (bv != null && bv.tensor != null && bv.rank() == 1 && bv.dims[0] == wv.dims[0]) {
                b = o;
                last = addB;
            }
        }
        for (Node n : new Node[] { mean, sub, pow, var, addEps, sqrt, div, mul, last }) {
            if (dropped.contains(n) || replaced.containsKey(n)) {
                return;
            }
        }
        for (Node n : new Node[] { mean, sub, pow, var, addEps, sqrt, div, mul }) {
            if (n != last) {
                dropped.add(n);
            }
        }
        Map<String, OnnxModel.Attribute> attrs = new java.util.LinkedHashMap<>();
        attrs.put("epsilon", new OnnxModel.Attribute("epsilon", 1, eps, 0, null, null, null, null, null));
        List<String> ins = b == null ? List.of(x, w) : List.of(x, w, b);
        replaced.put(last, new Node(mean.name() + "#layernorm", LAYER_NORM, "", ins, last.outputs(), attrs));
    }

    private static boolean isConst(Map<String, Value> constants, String name, double value) {
        Value v = constants.get(name);
        if (v == null) {
            return false;
        }
        float[] f = v.hostFloats();
        return f != null && f.length == 1 && Math.abs(f[0] - value) < 1e-6 * Math.max(1, Math.abs(value));
    }

    private static String other(Node n, String name) {
        return n.input(0).equals(name) ? n.input(1) : n.input(0);
    }

    /**
     * Matches Div(x, sqrt2) | Mul(x, 1/sqrt2) -> Erf -> Add(1) -> Mul(0.5) -> Mul(x) (the two Muls in
     * either order); returns a Gelu node producing the last Mul's output, dropping the others.
     */
    private static Node geluRoot(Node erf, Map<String, Node> producer, Map<String, Node> consumer, Map<String, Value> constants, Set<Node> dropped) {
        Node scale = producer.get(erf.input(0));
        if (scale == null || consumer.get(erf.input(0)) != erf) {
            return null;
        }
        String x;
        if (scale.opType().equals("Div") && isConst(constants, scale.input(1), Math.sqrt(2))) {
            x = scale.input(0);
        } else if (scale.opType().equals("Mul") && (isConst(constants, scale.input(1), 1 / Math.sqrt(2)) || isConst(constants, scale.input(0), 1 / Math.sqrt(2)))) {
            x = isConst(constants, scale.input(1), 1 / Math.sqrt(2)) ? scale.input(0) : scale.input(1);
        } else {
            return null;
        }
        Node add = consumer.get(erf.outputs().get(0));
        if (add == null || !add.opType().equals("Add") || !isConst(constants, other(add, erf.outputs().get(0)), 1.0)) {
            return null;
        }
        Node m1 = consumer.get(add.outputs().get(0));
        if (m1 == null || !m1.opType().equals("Mul")) {
            return null;
        }
        String o1 = other(m1, add.outputs().get(0));
        Node m2 = consumer.get(m1.outputs().get(0));
        if (m2 == null || !m2.opType().equals("Mul")) {
            return null;
        }
        String o2 = other(m2, m1.outputs().get(0));
        boolean half1 = isConst(constants, o1, 0.5);
        boolean half2 = isConst(constants, o2, 0.5);
        if (!((half1 && o2.equals(x)) || (half2 && o1.equals(x)))) {
            return null;
        }
        dropped.add(scale);
        dropped.add(add);
        dropped.add(m1);
        dropped.add(m2);
        return new Node(erf.name(), "Gelu", "", List.of(x), m2.outputs(), Map.of());
    }
}
