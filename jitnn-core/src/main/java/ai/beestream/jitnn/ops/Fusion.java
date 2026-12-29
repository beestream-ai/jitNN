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
package ai.beestream.jitnn.ops;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.engine.Native;
import ai.beestream.jitnn.engine.Node;
import ai.beestream.jitnn.engine.Op;
import ai.beestream.jitnn.engine.Storage;
import ai.beestream.jitnn.kernels.FoldKernels;
import ai.beestream.jitnn.kernels.FusedKernels;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Rewrites a recorded trace before it is compiled, fusing a producer into its only consumer:
 * <ul>
 * <li>convolution, then BatchNorm with running statistics (and its ReLU): one convolution on
 * folded weights, with bias and ReLU in its epilogue;</li>
 * <li>linear, then exact GELU (or FP32 ReLU), also on a reshaped view of its output: the
 * activation in the GEMM epilogue;</li>
 * <li>add, then ReLU: one element-wise kernel.</li>
 * </ul>
 * Only intermediates nobody else can read are fused away: internal storages (created inside
 * {@code Grad.inference} or by autograd), consumed once, and not requested at this sync. The
 * folded weights are cached as persistent tensors and recomputed, inside the trace that needs
 * them, only when a source parameter or statistic has changed since (storage versions), so a
 * replayed inference step runs no folding kernel. {@code -Djitnn.fuse=false} turns it off.
 */
public final class Fusion {

    private static final boolean ENABLED = JitnnConfig.current().get(JitnnConfig.FUSE);

    static final FoldBatchNorm FOLD_BN = new FoldBatchNorm();

    /**
     * Folded weights by the identity of their sources, per convolution weight (held weakly: a
     * model's folded weights go with the model). Synchronised: the CPU executor rewrites traces
     * without the TornadoVM executor's lock.
     */
    private static final Map<Storage, Map<List<Long>, Folded>> FOLDED = java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    static {
        // a released weight's folded copies go with it
        Storage.onRelease(s -> {
            Map<List<Long>, Folded> derived = FOLDED.remove(s);
            if (derived != null) {
                for (Folded f : derived.values()) {
                    f.w().release();
                    f.b().release();
                }
            }
        });
    }

    private Fusion() {
    }

    /** Folded weights and the versions of the weights they were folded from (held weakly: the map's key is one of them). */
    private record Folded(Tensor w, Tensor b, java.lang.ref.WeakReference<Storage>[] sources, long[] versions) {

        boolean current() {
            for (int i = 0; i < sources.length; i++) {
                Storage s = sources[i] == null ? null : sources[i].get();
                if (s == null || s.version() != versions[i]) {
                    return false;
                }
            }
            return true;
        }
    }

    /** Registers the fusion pass with the engine ({@code META-INF/services}). */
    public static final class Pass implements ai.beestream.jitnn.engine.TracePass {
        @Override
        public List<Node> rewrite(List<Node> nodes, Tensor[] wanted) {
            return Fusion.rewrite(nodes, wanted);
        }
    }

    public static List<Node> rewrite(List<Node> nodes, Tensor[] wanted) {
        if (!ENABLED) {
            return nodes;
        }
        Set<Storage> wantedSet = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Tensor t : wanted) {
            wantedSet.add(t.storage());
        }
        IdentityHashMap<Storage, Integer> uses = new IdentityHashMap<>();
        IdentityHashMap<Storage, Integer> producer = new IdentityHashMap<>();
        for (int i = 0; i < nodes.size(); i++) {
            for (Tensor t : nodes.get(i).inputs) {
                uses.merge(t.storage(), 1, Integer::sum);
            }
            for (Tensor t : nodes.get(i).outputs) {
                producer.put(t.storage(), i);
            }
        }
        // Fused nodes take the producer's place (their inputs are the producer's, plus constants);
        // folding nodes read only parameters this trace does not write, so they run first.
        List<Node> out = new ArrayList<>(nodes);
        List<Node> folds = new ArrayList<>();
        boolean changed = false;
        for (int i = 0; i < out.size(); i++) {
            Node c = out.get(i);
            if (c == null) {
                continue;
            }
            for (Tensor in : c.inputs) {
                Integer p = producer.get(in.storage());
                if (p == null || p >= i || out.get(p) == null || !fusable(in, uses, wantedSet)) {
                    continue;
                }
                Node fused = fuse(out.get(p), c, producer, folds);
                if (fused != null) {
                    out.set(p, fused);
                    out.set(i, null);
                    in.storage().markFused();
                    for (Tensor t : fused.outputs) {
                        producer.put(t.storage(), p);
                    }
                    changed = true;
                    break;
                }
            }
        }
        List<Node> result = new ArrayList<>(folds);
        for (Node n : out) {
            if (n != null) {
                result.add(n);
            }
        }
        // a projection's bias added by the gather of the attention that reads it (MLX on Metal)
        List<Node> biased = FlashAttention.foldQkvBias(result, wantedSet);
        if (biased != result) {
            result = biased;
            changed = true;
        }
        // a linear layer's bias added by the norm that reads it through a residual add (MLX on Metal)
        List<Node> normed = RowNorm.foldResidualBias(result, wantedSet);
        if (normed != result) {
            result = normed;
            changed = true;
        }
        // channels-last storage around library convolutions (MLX on Metal), after BatchNorm folding
        List<Node> layout = ChannelsLast.rewrite(result, wantedSet);
        if (layout != result) {
            result = layout;
            changed = true;
        }
        if (ELEMENTWISE) {
            List<Node> chained = fuseElementwise(result, wantedSet);
            if (chained != null) {
                return chained;
            }
        }
        return changed ? result : nodes;
    }

    /** Element-wise chains into one kernel unless {@code -Djitnn.fuse.elementwise=false}. */
    private static final boolean ELEMENTWISE = JitnnConfig.current().get(JitnnConfig.FUSE_ELEMENTWISE);

    private static boolean elementwise(Node n) {
        if (n.op != Unary.OP && n.op != Binary.OP) {
            return false;
        }
        for (Tensor t : n.inputs) {
            if (t.dtype() != DType.F32) {
                return false;
            }
        }
        return n.out(0).dtype() == DType.F32 && n.out(0).rank() <= 6;
    }

    /**
     * A permutation a chain reads through (its input at permuted strides): FP32, not a batched
     * matrix transpose, which keeps its tiled transpose kernel.
     */
    private static boolean permutes(Node n) {
        return n.op == Permute.OP && n.in(0).dtype() == DType.F32 && n.out(0).dtype() == DType.F32 && n.out(0).rank() <= 6 && !Permute.isLastTwoSwap(n.iattr);
    }

    /** An FP32 linear layer with a bias and no activation: a chain reading only its output may add the bias instead. */
    private static boolean biasLinear(Node n) {
        return n.op == Linear.OP && n.inputs.length == 3 && n.iattr[3] != 0 && n.iattr[4] == Linear.NONE && (n.iattr.length < 6 || n.iattr[5] == 0) && n.in(0).dtype() == DType.F32
                && n.in(1).dtype() == DType.F32 && n.in(2).dtype() == DType.F32 && n.out(0).dtype() == DType.F32;
    }

    /** A chain being built: its external inputs, its instructions, and the order of the nodes it absorbed. */
    private static final class Chain {
        final List<Tensor> inputs = new ArrayList<>();
        /** Per input: its element strides over the chain's output dimensions. */
        final List<int[]> strides = new ArrayList<>();
        /** Per instruction: kind, op code, operand a, operand b, as values (input index, or -1 - instruction index). */
        final List<int[]> instructions = new ArrayList<>();
        final List<float[]> params = new ArrayList<>();
        /** The producer chains this one absorbed. */
        final List<Chain> absorbed = new ArrayList<>();
        /** Intermediates the chain also stores (other operators read them): instruction index and tensor. */
        final List<Integer> storeInstr = new ArrayList<>();
        final List<Tensor> stores = new ArrayList<>();
        Tensor output;
        /** For the bias of a linear layer (see {@link #biasChain}): that layer, which then runs without it. */
        Node linear;
    }

    /**
     * Merges unary and binary element-wise operators into {@link ElementwiseFused} chains: a
     * producer joins its consumer when its output has the consumer's shape and only that
     * consumer reads it (internal, not requested), and the chain keeps at most
     * {@link FusedKernels#MAX_INPUTS} inputs and {@link FusedKernels#MAX_INSTRUCTIONS}
     * instructions. A chain runs where its last operator stood, so producers that read persistent
     * storage some operator of the trace writes are not delayed. Two more producers join a chain
     * that is their only reader: a permutation (the chain reads its input at permuted strides, see
     * {@link #permutes}), and the bias of an FP32 linear layer without activation, which the chain
     * adds while the layer runs without it (a library GEMM's separate epilogue kernel is then gone).
     * A layer whose GEMM kernel adds the bias itself keeps it: there it costs less than another input
     * of the chain ({@link Native#kernelAddsBias}). The FP32 operations and their order do not change.
     * Returns null when nothing changed.
     */
    private static List<Node> fuseElementwise(List<Node> nodes, Set<Storage> wanted) {
        IdentityHashMap<Storage, Integer> uses = new IdentityHashMap<>();
        Set<Storage> writtenPersistent = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Node n : nodes) {
            for (Tensor t : n.inputs) {
                uses.merge(t.storage(), 1, Integer::sum);
            }
            for (Tensor t : n.outputs) {
                if (t.storage().isPersistent()) {
                    writtenPersistent.add(t.storage());
                }
            }
        }
        IdentityHashMap<Storage, List<Integer>> readers = new IdentityHashMap<>();
        IdentityHashMap<Storage, Integer> writers = new IdentityHashMap<>();
        for (int i = 0; i < nodes.size(); i++) {
            for (Tensor t : nodes.get(i).inputs) {
                readers.computeIfAbsent(t.storage(), k -> new ArrayList<>()).add(i);
            }
            for (Tensor t : nodes.get(i).outputs) {
                writers.merge(t.storage(), 1, Integer::sum);
            }
        }
        IdentityHashMap<Storage, Chain> chainOf = new IdentityHashMap<>();
        IdentityHashMap<Chain, Integer> slot = new IdentityHashMap<>();
        // linear layers whose bias a chain may add, by output, and their place in the order
        IdentityHashMap<Storage, Node> linears = new IdentityHashMap<>();
        IdentityHashMap<Storage, Integer> linearSlot = new IdentityHashMap<>();
        boolean moveBias = !Native.kernelAddsBias();
        List<Object> order = new ArrayList<>();
        boolean any = false;
        for (int pos = 0; pos < nodes.size(); pos++) {
            Node n = nodes.get(pos);
            if (!chainable(n)) {
                // a layer's output another node also writes (in place) is not given a bias move: the chain would add it to that value
                if (moveBias && biasLinear(n) && writers.get(n.out(0).storage()) == 1) {
                    linears.put(n.out(0).storage(), n);
                    linearSlot.put(n.out(0).storage(), order.size());
                }
                order.add(n);
                continue;
            }
            Chain c = build(n, pos, chainOf, linears, uses, readers, wanted, writtenPersistent, true);
            if (c.inputs.size() > FusedKernels.MAX_INPUTS) {
                // absorbing producers left too many inputs: this operator starts its own chain
                c = build(n, pos, chainOf, linears, uses, readers, wanted, writtenPersistent, false);
            }
            for (Chain prev : c.absorbed) {
                if (prev.linear != null) {
                    // the layer's output is still computed, without the bias the chain now adds
                    Storage y = prev.linear.out(0).storage();
                    int[] la = prev.linear.iattr.clone();
                    la[3] = 0;
                    order.set(linearSlot.get(y), new Node(Linear.OP, new Tensor[] { prev.linear.in(0), prev.linear.in(1) }, prev.linear.outputs, la, prev.linear.fattr, true));
                    linears.remove(y);
                    any = true;
                    continue;
                }
                order.set(slot.get(prev), null);
                chainOf.remove(prev.output.storage());
                if (!c.stores.contains(prev.output)) {
                    prev.output.storage().markFused();
                }
                any = true;
            }
            c.output = n.out(0);
            chainOf.put(n.out(0).storage(), c);
            slot.put(c, order.size());
            order.add(c);
        }
        if (!any) {
            return null;
        }
        List<Node> out = new ArrayList<>();
        IdentityHashMap<Chain, Node> single = new IdentityHashMap<>();
        for (Node n : nodes) {
            if (chainable(n)) {
                single.put(chainOf.get(n.out(0).storage()), n);
            }
        }
        for (Object o : order) {
            if (o instanceof Node n) {
                out.add(n);
            } else if (o instanceof Chain c) {
                out.add(c.instructions.size() == 1 ? single.get(c) : chainNode(c));
            }
        }
        return out;
    }

    private static boolean chainable(Node n) {
        return elementwise(n) || permutes(n);
    }

    /** Whether every reader of s other than the node at {@code pos} comes after it. */
    private static boolean readLater(Storage s, int pos, IdentityHashMap<Storage, List<Integer>> readers) {
        for (int r : readers.getOrDefault(s, List.of())) {
            if (r < pos) {
                return false;
            }
        }
        return true;
    }

    /** The index space of a chain whose output is t (a scalar is one element). */
    private static Shape space(Tensor t) {
        return t.rank() == 0 ? Shape.of(1) : t.shape();
    }

    /** t's strides over the dimensions of {@code out}, broadcasting. */
    private static int[] strides(Tensor t, Shape out) {
        return t.rank() == 0 ? new int[out.rank()] : t.shape().broadcastStrides(out);
    }

    /** Strides over a permutation's input dimensions as strides over its output's: output axis i is input axis order[i]. */
    private static int[] permuted(int[] strides, int[] order) {
        int[] s = new int[order.length];
        for (int i = 0; i < order.length; i++) {
            s[i] = strides[order[i]];
        }
        return s;
    }

    /**
     * The chain adding the bias of the linear layer that produced {@code in} (read under the shape
     * of {@code in}: its last dimensions hold the layer's n outputs), when only this read sees that
     * output; else null.
     */
    private static Chain biasChain(Tensor in, IdentityHashMap<Storage, Node> linears, IdentityHashMap<Storage, Integer> uses, Set<Storage> wanted) {
        Node l = linears.get(in.storage());
        if (l == null || in.rank() == 0 || in.numel() != l.out(0).numel() || !fusable(in, uses, wanted)) {
            return null;
        }
        int n = l.iattr[1];
        int[] dims = in.shape().dims();
        int d = dims.length;
        long product = 1;
        while (d > 0 && product < n) {
            product *= dims[--d];
        }
        if (product != n) {
            return null;
        }
        Tensor bias = Tensor.alias(l.in(2), Shape.of(java.util.Arrays.copyOfRange(dims, d, dims.length)));
        Chain c = new Chain();
        Shape space = space(in);
        c.inputs.add(in);
        c.strides.add(strides(in, space));
        c.inputs.add(bias);
        c.strides.add(strides(bias, space));
        c.instructions.add(new int[] { FusedKernels.BINARY, Binary.Kind.ADD.code, 0, 1 });
        c.params.add(new float[] { 0f, 0f });
        c.output = in;
        c.linear = l;
        return c;
    }

    /** The chain of node n, absorbing its producers' chains when {@code absorb} and they qualify. */
    private static Chain build(Node n, int pos, IdentityHashMap<Storage, Chain> chainOf, IdentityHashMap<Storage, Node> linears, IdentityHashMap<Storage, Integer> uses,
            IdentityHashMap<Storage, List<Integer>> readers, Set<Storage> wanted, Set<Storage> writtenPersistent, boolean absorb) {
        Chain c = new Chain();
        boolean permute = n.op == Permute.OP;
        Shape space = space(n.out(0));
        int[] operands = new int[n.inputs.length];
        for (int k = 0; k < n.inputs.length; k++) {
            Tensor in = n.inputs[k];
            Chain prev = absorb ? chainOf.get(in.storage()) : null;
            if (prev == null && absorb) {
                prev = biasChain(in, linears, uses, wanted);
            }
            // dropped: nobody else reads it; stored: others read it, all after this operator, where the chain runs.
            // A permutation's chain computes in its output's order, so it stores nothing of its producer's.
            boolean drop = prev != null && fusable(in, uses, wanted);
            boolean keep = prev != null && !drop && prev.linear == null && !permute && !in.storage().isPersistent() && readLater(in.storage(), pos, readers);
            if (prev != null) {
                for (Tensor st : prev.stores) {
                    keep &= readLater(st.storage(), pos, readers);
                    drop &= readLater(st.storage(), pos, readers) && !permute;
                }
            }
            int outputs = c.stores.size() + (prev == null ? 0 : prev.stores.size()) + (keep ? 1 : 0) + 1;
            // the producer's own output shape must be the one read: the consumer's (not a reshaped alias of
            // it), or for a permutation its input's, whose strides the permutation reorders
            boolean shapes = prev != null && (permute ? prev.output.shape().equals(in.shape()) : prev.output.shape().equals(n.out(0).shape()) && in.shape().equals(n.out(0).shape()));
            List<int[]> prevStrides = shapes ? prev.strides : null;
            if (shapes && permute) {
                prevStrides = new ArrayList<>();
                for (int[] s : prev.strides) {
                    prevStrides.add(permuted(s, n.iattr));
                }
            }
            if ((drop || keep) && shapes && outputs <= FusedKernels.MAX_OUTPUTS && !readsWritten(prev, writtenPersistent) && merged(c, prev, prevStrides) <= FusedKernels.MAX_INPUTS
                    && c.instructions.size() + prev.instructions.size() + 1 <= FusedKernels.MAX_INSTRUCTIONS) {
                    // absorb the producer's chain: its inputs and instructions, re-indexed
                    int[] remapIn = new int[prev.inputs.size()];
                    for (int q = 0; q < prev.inputs.size(); q++) {
                        remapIn[q] = inputIndex(c, prev.inputs.get(q), prevStrides.get(q));
                    }
                    int shift = c.instructions.size();
                    for (int q = 0; q < prev.instructions.size(); q++) {
                        int[] ins = prev.instructions.get(q).clone();
                        ins[2] = remap(ins[2], remapIn, shift);
                        ins[3] = remap(ins[3], remapIn, shift);
                        c.instructions.add(ins);
                        c.params.add(prev.params.get(q));
                    }
                    for (int q = 0; q < prev.stores.size(); q++) {
                        c.storeInstr.add(prev.storeInstr.get(q) + shift);
                        c.stores.add(prev.stores.get(q));
                    }
                    if (keep) {
                        c.storeInstr.add(c.instructions.size() - 1);
                        c.stores.add(prev.output);
                    }
                operands[k] = -1 - (c.instructions.size() - 1);
                c.absorbed.add(prev);
            } else {
                operands[k] = inputIndex(c, in, permute ? permuted(in.shape().strides(), n.iattr) : strides(in, space));
            }
        }
        if (permute) {
            // the permutation itself: a copy (FIRST) of its input, read at permuted strides
            c.instructions.add(new int[] { FusedKernels.BINARY, Binary.Kind.FIRST.code, operands[0], operands[0] });
            c.params.add(new float[] { 0f, 0f });
        } else {
            boolean unary = n.op == Unary.OP;
            c.instructions.add(new int[] { unary ? FusedKernels.UNARY : FusedKernels.BINARY, n.iattr[0], operands[0], unary ? operands[0] : operands[1] });
            c.params.add(new float[] { n.fattr[0], n.fattr[1] });
        }
        c.output = n.out(0);
        return c;
    }

    private static boolean readsWritten(Chain c, Set<Storage> written) {
        for (Tensor t : c.inputs) {
            if (written.contains(t.storage())) {
                return true;
            }
        }
        return false;
    }

    /** Inputs of c after absorbing prev, whose inputs have {@code prevStrides} over c's dimensions (shared reads counted once). */
    private static int merged(Chain c, Chain prev, List<int[]> prevStrides) {
        int count = c.inputs.size();
        for (int q = 0; q < prev.inputs.size(); q++) {
            boolean seen = false;
            for (int i = 0; i < c.inputs.size(); i++) {
                seen |= c.inputs.get(i).storage() == prev.inputs.get(q).storage() && java.util.Arrays.equals(c.strides.get(i), prevStrides.get(q));
            }
            count += seen ? 0 : 1;
        }
        return count;
    }

    /** The index of input t read at {@code strides}, added when the chain does not read it that way yet. */
    private static int inputIndex(Chain c, Tensor t, int[] strides) {
        for (int i = 0; i < c.inputs.size(); i++) {
            if (c.inputs.get(i).storage() == t.storage() && java.util.Arrays.equals(c.strides.get(i), strides)) {
                return i;
            }
        }
        c.inputs.add(t);
        c.strides.add(strides);
        return c.inputs.size() - 1;
    }

    private static int remap(int operand, int[] remapIn, int shift) {
        return operand >= 0 ? remapIn[operand] : -1 - ((-1 - operand) + shift);
    }

    private static Node chainNode(Chain c) {
        int inputs = c.inputs.size();
        Shape out = space(c.output);
        int rank = out.rank();
        int[] meta = new int[3 + rank + FusedKernels.MAX_INPUTS * rank + 5 * c.instructions.size()];
        meta[0] = inputs;
        meta[1] = c.instructions.size();
        meta[2] = rank;
        int[] dims = out.dims();
        System.arraycopy(dims, 0, meta, 3, rank);
        for (int k = 0; k < inputs; k++) {
            System.arraycopy(c.strides.get(k), 0, meta, 3 + (1 + k) * rank, rank);
        }
        float[] params = new float[2 * c.instructions.size()];
        int p = 3 + rank + FusedKernels.MAX_INPUTS * rank;
        meta = java.util.Arrays.copyOf(meta, meta.length + 1 + 1 + c.stores.size());
        for (int j = 0; j < c.instructions.size(); j++) {
            int[] ins = c.instructions.get(j);
            meta[p] = ins[0];
            meta[p + 1] = ins[1];
            meta[p + 2] = ins[2] >= 0 ? ins[2] : inputs + (-1 - ins[2]);
            meta[p + 3] = ins[3] >= 0 ? ins[3] : inputs + (-1 - ins[3]);
            meta[p + 4] = inputs + j;
            params[2 * j] = c.params.get(j)[0];
            params[2 * j + 1] = c.params.get(j)[1];
            p += 5;
        }
        // outputs: the chain's result, then the intermediates it stores
        Tensor[] outs = new Tensor[1 + c.stores.size()];
        outs[0] = c.output;
        meta[p] = outs.length;
        meta[p + 1] = inputs + c.instructions.size() - 1;
        for (int k = 0; k < c.stores.size(); k++) {
            outs[1 + k] = c.stores.get(k);
            meta[p + 2 + k] = inputs + c.storeInstr.get(k);
        }
        return new Node(ElementwiseFused.OP, c.inputs.toArray(new Tensor[0]), outs, meta, params, true);
    }

    private static boolean fusable(Tensor t, IdentityHashMap<Storage, Integer> uses, Set<Storage> wanted) {
        Storage s = t.storage();
        return !s.isPersistent() && s.isInternal() && uses.getOrDefault(s, 0) == 1 && !wanted.contains(s) && !t.requiresGrad();
    }

    /** The node replacing producer p and consumer c (adding any folding node to {@code folds}), or null. */
    private static Node fuse(Node p, Node c, IdentityHashMap<Storage, Integer> producer, List<Node> folds) {
        if (p.op == Conv2d.OP && c.op == BatchNorm2d.OP) {
            return convBatchNorm(p, c, producer, folds);
        }
        // A linear layer's activation in its epilogue. The layer writes its [m, n] output by flat index
        // whatever the output's shape, so the activation may read it under any shape of as many
        // elements (a [1, s, 3072] view of the [s, 3072] product, as ONNX transformers do).
        if (p.op == Linear.OP && c.op == Unary.OP && p.iattr[4] == Linear.NONE && sameElements(c, p)) {
            int act = -1;
            if (c.iattr[0] == Unary.Kind.GELU.code && p.out(0).dtype() == c.out(0).dtype()) {
                act = Linear.GELU;
            } else if (c.iattr[0] == Unary.Kind.GELU_TANH.code && p.out(0).dtype() == DType.F16 && c.out(0).dtype() == DType.F16) {
                // tanh GELU in the epilogue of an FP16 linear layer (the FP16 epilogues take it)
                act = Linear.GELU_TANH;
            } else if (c.iattr[0] == Unary.Kind.RELU.code && p.out(0).dtype() == DType.F32 && c.out(0).dtype() == DType.F32) {
                act = Linear.RELU;
            }
            if (act >= 0) {
                int[] a = p.iattr.clone();
                a[4] = act;
                return new Node(Linear.OP, p.inputs, c.outputs, a, p.fattr, true);
            }
            return null;
        }
        // The fusions below give the producer the consumer's outputs. They hold only when the consumer
        // reads the producer's output in its own shape, not a reshaped alias of the same storage (a
        // convolution's bias add on [N, C, H*W] read as [N, C, H, W] by a ReLU).
        if (!sameShape(c, p)) {
            return null;
        }
        if (p.op == Conv2d.OP) {
            return convEpilogue(p, c, producer);
        }
        if (p.op == Binary.OP && p.iattr[0] == Binary.Kind.ADD.code && c.op == RowNorm.OP && p.out(0).dtype() == DType.F16 && c.out(0).dtype() == DType.F16
                && c.iattr.length == 4 && c.in(0).storage() == p.out(0).storage() && p.in(0).dtype() == DType.F16 && p.in(1).dtype() == DType.F16) {
            // half-precision inference: LayerNorm(a + b) reads a and b, the sum never stored
            Tensor[] in = java.util.Arrays.copyOf(c.inputs, c.inputs.length + 1);
            in[0] = p.in(0);
            in[c.inputs.length] = p.in(1);
            int[] a = java.util.Arrays.copyOf(c.iattr, 5);
            a[4] = 1;
            return new Node(RowNorm.OP, in, c.outputs, a, c.fattr, true);
        }
        if (p.op == Binary.OP && p.iattr[0] == Binary.Kind.ADD.code && c.op == Unary.OP && c.iattr[0] == Unary.Kind.RELU.code) {
            int[] a = p.iattr.clone();
            a[0] = Binary.Kind.ADD_RELU.code;
            return new Node(Binary.OP, p.inputs, c.outputs, a, p.fattr, true);
        }
        return null;
    }

    /**
     * An FP32 convolution's per-channel bias add (an add of a [C, 1, 1] or [1, C, 1, 1] tensor, the
     * add + ReLU) or its ReLU, in the convolution's epilogue, or null. The epilogues compute the same
     * FP32 operations in the same order: (sum + bias), then {@code r > 0 ? r : 0}, as the add, the
     * add + ReLU and the ReLU kernels do. The bias must exist before the convolution runs (a
     * constant, or a tensor produced earlier in the trace).
     */
    private static Node convEpilogue(Node p, Node c, IdentityHashMap<Storage, Integer> producer) {
        int[] a = p.iattr;
        // the convolution as recorded (no channels-last or other attributes appended), FP32 out
        boolean half = p.out(0).dtype() == DType.F16 && Conv2d.fragments(a[11]);
        if (a.length != 14 || p.out(0).dtype() != DType.F32 && !half || c.out(0).dtype() != p.out(0).dtype() || a[13] != 0) {
            return null;
        }
        Storage y = p.out(0).storage();
        if (c.op == Unary.OP && c.iattr[0] == Unary.Kind.RELU.code) {
            int[] f = a.clone();
            f[13] = 1;
            return new Node(Conv2d.OP, p.inputs, c.outputs, f, p.fattr, true);
        }
        if (c.op != Binary.OP || a[12] != 0 || (c.iattr[0] != Binary.Kind.ADD.code && c.iattr[0] != Binary.Kind.ADD_RELU.code)) {
            return null;
        }
        Tensor bias = c.in(0).storage() == y ? c.in(1) : c.in(1).storage() == y ? c.in(0) : null;
        if (bias == null || bias.storage() == y || bias.dtype() != DType.F32 || !c.out(0).shape().equals(p.out(0).shape()) || !channelVector(bias, a[4])) {
            return null;
        }
        Integer at = producer.get(y);
        Integer made = producer.get(bias.storage());
        if (at == null || made != null && made >= at) {
            return null;
        }
        int[] f = a.clone();
        f[12] = 1;
        f[13] = c.iattr[0] == Binary.Kind.ADD_RELU.code ? 1 : 0;
        return new Node(Conv2d.OP, new Tensor[] { p.in(0), p.in(1), bias }, c.outputs, f, p.fattr, true);
    }

    /** Whether t holds one value per channel of an [N, C, H, W] tensor: shape [C, 1, 1] or [1, C, 1, 1]. */
    private static boolean channelVector(Tensor t, int channels) {
        int[] d = t.shape().dims();
        if (d.length < 3 || d.length > 4 || t.numel() != channels) {
            return false;
        }
        int r = d.length;
        return d[r - 1] == 1 && d[r - 2] == 1 && d[r - 3] == channels && (r == 3 || d[0] == 1);
    }

    /** Whether every input of c that is p's output has as many elements as p's output (the same shape or a reshaped view of it). */
    private static boolean sameElements(Node c, Node p) {
        for (Tensor in : c.inputs) {
            for (Tensor o : p.outputs) {
                if (in.storage() == o.storage() && in.numel() != o.numel()) {
                    return false;
                }
            }
        }
        return true;
    }

    /** Whether every input of c that is p's output has p's output shape. */
    private static boolean sameShape(Node c, Node p) {
        for (Tensor in : c.inputs) {
            for (Tensor o : p.outputs) {
                if (in.storage() == o.storage() && !java.util.Arrays.equals(in.shape().dims(), o.shape().dims())) {
                    return false;
                }
            }
        }
        return true;
    }

    private static Node convBatchNorm(Node conv, Node bn, IdentityHashMap<Storage, Integer> producer, List<Node> folds) {
        int[] a = conv.iattr;
        // eval-mode BatchNorm on the convolution's whole output, no ReLU between them
        if (bn.iattr[3] != 0 || a[13] != 0 || bn.in(0).storage() != conv.out(0).storage()) {
            return null;
        }
        Tensor w = conv.in(1);
        Tensor bias = a[12] != 0 ? conv.in(2) : null;
        Tensor[] sources = bias == null ? new Tensor[] { w, bn.in(1), bn.in(2), bn.in(3), bn.in(4) } : new Tensor[] { w, bias, bn.in(1), bn.in(2), bn.in(3), bn.in(4) };
        List<Long> key = new ArrayList<>();
        for (Tensor t : sources) {
            Storage s = t.storage();
            // folding needs constants: persistent tensors that this trace does not write
            if (!s.isPersistent() || producer.containsKey(s)) {
                return null;
            }
            key.add(s.id());
        }
        key.add((long) Float.floatToRawIntBits(bn.fattr[0]));
        Map<List<Long>, Folded> forWeight;
        synchronized (FOLDED) {
            forWeight = FOLDED.computeIfAbsent(w.storage(), x -> new HashMap<>());
        }
        Folded f;
        synchronized (forWeight) {
            f = forWeight.get(key);
        }
        if (f == null || !f.current()) {
            if (f == null) {
                // host arrays: nothing may be recorded while the executor runs
                // an FP16 weight (half-precision inference) folds into an FP16 weight
                Tensor wf = w.dtype() == DType.F16 ? Tensor.persistentHalf(new float[w.numel()], w.shape().dims()) : Tensor.persistent(Tensor.of(new float[w.numel()], w.shape().dims()));
                @SuppressWarnings("unchecked")
                java.lang.ref.WeakReference<Storage>[] refs = new java.lang.ref.WeakReference[sources.length];
                f = new Folded(wf, Tensor.persistent(Tensor.of(new float[a[4]], a[4])), refs, new long[sources.length]);
                synchronized (forWeight) {
                    forWeight.put(key, f);
                }
            }
            for (int i = 0; i < sources.length; i++) {
                f.sources()[i] = new java.lang.ref.WeakReference<>(sources[i].storage());
                f.versions()[i] = sources[i].storage().version();
            }
            Tensor[] ins = bias == null ? new Tensor[] { w, bn.in(1), bn.in(2), bn.in(3), bn.in(4) } : new Tensor[] { w, bias, bn.in(1), bn.in(2), bn.in(3), bn.in(4) };
            folds.add(new Node(FOLD_BN, ins, new Tensor[] { f.w(), f.b() }, new int[] { a[4], w.numel() / a[4], bias == null ? 0 : 1 }, new float[] { bn.fattr[0] }, true));
        }
        int[] ca = a.clone();
        ca[12] = 1;
        ca[13] = bn.iattr[4];
        return new Node(Conv2d.OP, new Tensor[] { conv.in(0), f.w(), f.b() }, bn.outputs, ca, conv.fattr, true);
    }

    /** inputs [w, (bias), gamma, beta, mean, var]; outputs [w', b']; iattr [cout, per, hasBias]; fattr [eps]. */
    static final class FoldBatchNorm implements Op {

        @Override
        public String name() {
            return "fold_batch_norm";
        }

        @Override
        public void emit(Emitter e, Node n) {
            int cout = n.iattr[0];
            int per = n.iattr[1];
            int hasBias = n.iattr[2];
            int o = hasBias;
            FloatArray bias = hasBias != 0 ? e.f32(n.in(1)) : e.dummyF32();
            FloatArray gamma = e.f32(n.in(1 + o));
            FloatArray beta = e.f32(n.in(2 + o));
            FloatArray mean = e.f32(n.in(3 + o));
            FloatArray var = e.f32(n.in(4 + o));
            FloatArray bOut = e.f32(n.out(1));
            float eps = n.fattr[0];
            if (n.in(0).dtype() == DType.F16) {
                var wh = e.f16(n.in(0));
                var wOutH = e.f16(n.out(0));
                e.task(Emitter.grid1D(cout * per), (g, id) -> g.task(id, FoldKernels::batchNormHalf, e.context(), wh, bias, gamma, beta, mean, var, wOutH, bOut, cout, per, hasBias, eps));
                return;
            }
            FloatArray w = e.f32(n.in(0));
            FloatArray wOut = e.f32(n.out(0));
            e.task(Emitter.grid1D(cout * per), (g, id) -> g.task(id, FoldKernels::batchNorm, e.context(), w, bias, gamma, beta, mean, var, wOut, bOut, cout, per, hasBias, eps));
        }

        @Override
        public void reference(Node n) {
            int cout = n.iattr[0];
            int per = n.iattr[1];
            int o = n.iattr[2];
            Object w = n.in(0).storage().host();
            FloatArray bias = o != 0 ? (FloatArray) n.in(1).storage().host() : null;
            FloatArray gamma = (FloatArray) n.in(1 + o).storage().host();
            FloatArray beta = (FloatArray) n.in(2 + o).storage().host();
            FloatArray mean = (FloatArray) n.in(3 + o).storage().host();
            FloatArray var = (FloatArray) n.in(4 + o).storage().host();
            Object wOut = n.out(0).storage().host();
            FloatArray bOut = (FloatArray) n.out(1).storage().host();
            for (int co = 0; co < cout; co++) {
                double s = gamma.get(co) / Math.sqrt((double) var.get(co) + n.fattr[0]);
                for (int j = 0; j < per; j++) {
                    HostValues.set(wOut, co * per + j, (float) (HostValues.get(w, co * per + j) * s));
                }
                double b = bias == null ? 0 : bias.get(co);
                bOut.set(co, (float) (beta.get(co) + (b - mean.get(co)) * s));
            }
        }
    }
}
