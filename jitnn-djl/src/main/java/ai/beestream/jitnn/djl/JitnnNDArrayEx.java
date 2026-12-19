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
package ai.beestream.jitnn.djl;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDArrayIndexer;
import ai.djl.ndarray.internal.NDArrayEx;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.types.SparseFormat;
import ai.djl.nn.recurrent.RNN;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.ops.OptimStep;

/**
 * DJL's internal operators (layers, pooling, optimiser updates) on jitNN. Layers use PyTorch's
 * layouts and equations, which DJL's blocks follow; optimisers run jitNN's fused in-place updates
 * on persistent parameters and states. Variants jitNN lacks (non-square windows, ceil mode, LP
 * pooling, image augmentation, multibox) throw {@link UnsupportedOperationException}.
 */
final class JitnnNDArrayEx implements NDArrayEx {

    /** Optimiser states DJL does not pass (jitNN's RMSprop keeps three), per weight. */
    private static final Map<Tensor, Tensor[]> EXTRA_STATES = new WeakHashMap<>();

    private final JitnnNDArray array;

    JitnnNDArrayEx(JitnnNDArray array) {
        this.array = array;
    }

    private Tensor t() {
        return array.tensor();
    }

    private Tensor of(NDArray a) {
        return a == null ? null : array.of(a);
    }

    private JitnnNDArray wrap(Tensor t) {
        return array.wrap(t, DataType.FLOAT32);
    }

    private static UnsupportedOperationException unsupported(String what) {
        return new UnsupportedOperationException("jitNN's DJL engine does not support " + what);
    }

    /** One size for every spatial axis of a DJL shape (jitNN windows are square). */
    private static int square(Shape s, String what) {
        if (s == null || s.dimension() == 0) {
            return 0;
        }
        long v = s.get(0);
        for (int i = 1; i < s.dimension(); i++) {
            if (s.get(i) != v) {
                throw unsupported(what + " " + s + " (jitNN takes the same size on every axis)");
            }
        }
        return (int) v;
    }

    @Override
    public NDArray rdivi(NDArray b) {
        return array.replace(wrap(of(b).div(t())));
    }

    @Override
    public NDArray rmodi(NDArray b) {
        return array.replace(wrap(of(b).remainder(t())));
    }

    @Override
    public NDArray rpowi(Number n) {
        return array.replace(wrap(Tensor.full(n.floatValue(), t().shape().dims()).log().mul(t()).exp()));
    }

    // ---------------------------------------------------------------- activations

    @Override
    public NDArray relu() {
        return wrap(t().relu());
    }

    @Override
    public NDArray sigmoid() {
        return wrap(t().sigmoid());
    }

    @Override
    public NDArray tanh() {
        return wrap(t().tanh());
    }

    @Override
    public NDArray softPlus() {
        return wrap(t().softplus());
    }

    @Override
    public NDArray softSign() {
        return wrap(t().softsign());
    }

    @Override
    public NDArray leakyRelu(float alpha) {
        return wrap(t().leakyRelu(alpha));
    }

    @Override
    public NDArray elu(float alpha) {
        return wrap(t().elu(alpha));
    }

    @Override
    public NDArray selu() {
        return wrap(t().selu());
    }

    @Override
    public NDArray gelu() {
        return wrap(t().gelu());
    }

    @Override
    public NDArray swish(float beta) {
        return beta == 1 ? wrap(t().silu()) : wrap(t().mul(t().mul(beta).sigmoid()));
    }

    @Override
    public NDArray mish() {
        // DJL defines mish with a base-2 softplus: x tanh(log2(1 + e^x))
        return wrap(t().softplus().mul((float) (1 / Math.log(2))).tanh().mul(t()));
    }

    @Override
    public NDArray rsub(Number n) {
        // n - x as -x + n, so equal operands give +0 as in NumPy
        return array.wrap(t().neg().add(n.floatValue()), array.getDataType());
    }

    @Override
    public NDArray rsubi(Number n) {
        return array.replace(array.wrap(t().neg().add(n.floatValue()), array.getDataType()));
    }

    @Override
    public NDArray rsubi(NDArray b) {
        return array.replace(array.wrap(of(b).sub(t()), array.getDataType()));
    }

    // ---------------------------------------------------------------- pooling

    @Override
    public NDArray maxPool(Shape kernelShape, Shape stride, Shape padding, boolean ceilMode) {
        return wrap(pool(F.PoolMode.MAX, kernelShape, stride, padding, ceilMode, true, 0));
    }

    @Override
    public NDArray avgPool(Shape kernelShape, Shape stride, Shape padding, boolean ceilMode, boolean countIncludePad) {
        return wrap(pool(F.PoolMode.AVG, kernelShape, stride, padding, ceilMode, countIncludePad, 0));
    }

    /** Pooling with a size per axis: the 2-D kernels when square and symmetric, else {@link F#pool}. */
    private Tensor pool(F.PoolMode mode, Shape kernelShape, Shape stride, Shape padding, boolean ceilMode, boolean countIncludePad, float p) {
        int r = kernelShape.dimension();
        if (r < 1 || r > 3) {
            throw unsupported("pooling over " + r + " axes");
        }
        int[] k = axes(kernelShape, r, 1);
        int[] s = axes(stride, r, 1);
        int[] pd = axes(padding, r, 0);
        boolean square = uniform(k) && uniform(s) && uniform(pd);
        if (r == 2 && square && !ceilMode && mode != F.PoolMode.LP && (mode == F.PoolMode.MAX || countIncludePad || pd[0] == 0)) {
            return mode == F.PoolMode.MAX ? F.maxPool2d(t(), k[0], s[0], pd[0]) : F.avgPool2d(t(), k[0], s[0], pd[0]);
        }
        int[] pads = new int[2 * r];
        System.arraycopy(pd, 0, pads, 0, r);
        System.arraycopy(pd, 0, pads, r, r);
        int[] dil = new int[r];
        java.util.Arrays.fill(dil, 1);
        return F.pool(t(), mode, k, s, pads, dil, ceilMode, countIncludePad, p);
    }

    /** A shape as one value per axis ({@code otherwise} when absent; one value repeats). */
    private static int[] axes(Shape v, int r, int otherwise) {
        int[] a = new int[r];
        for (int i = 0; i < r; i++) {
            a[i] = v == null || v.dimension() == 0 ? otherwise : (int) v.get(v.dimension() == 1 ? 0 : i);
        }
        return a;
    }

    private static boolean uniform(int[] v) {
        for (int x : v) {
            if (x != v[0]) {
                return false;
            }
        }
        return true;
    }

    /** x [N, C, ...] as [N, C, spatial], reduced over the last axis to [N, C]. */
    private Tensor spatial() {
        return t().reshape(t().dim(0), t().dim(1), -1);
    }

    @Override
    public NDArray globalMaxPool() {
        return wrap(spatial().max(2, false));
    }

    @Override
    public NDArray globalAvgPool() {
        return wrap(spatial().mean(2, false));
    }

    @Override
    public NDArray lpPool(float normType, Shape kernelShape, Shape stride, Shape padding, boolean ceilMode) {
        return wrap(pool(F.PoolMode.LP, kernelShape, stride, padding, ceilMode, true, normType));
    }

    @Override
    public NDArray globalLpPool(float normType) {
        return wrap(spatial().abs().pow(normType).sum(2, false).pow(1 / normType));
    }

    // ---------------------------------------------------------------- optimisers

    /** A DJL array's tensor made persistent in place (optimiser state, running statistics). */
    private Tensor persistent(NDArray a) {
        return ((JitnnNDArray) a).makePersistent();
    }

    private Tensor grad(NDArray g, float rescaleGrad, float clipGrad) {
        Tensor t = of(g);
        if (rescaleGrad != 1) {
            t = t.mul(rescaleGrad);
        }
        if (clipGrad > 0) {
            t = t.clamp(-clipGrad, clipGrad);
        }
        return t;
    }

    private Tensor[] extraStates(Tensor weight, int count) {
        synchronized (EXTRA_STATES) {
            return EXTRA_STATES.computeIfAbsent(weight, w -> {
                Tensor[] s = new Tensor[count];
                for (int i = 0; i < count; i++) {
                    s[i] = Tensor.persistent(Tensor.zeros(w.shape().dims()));
                }
                return s;
            });
        }
    }

    private static void step(OptimStep.Kind kind, Tensor weight, Tensor grad, Tensor[] states, float... hyper) {
        List<List<Tensor>> st = new ArrayList<>();
        for (Tensor s : states) {
            st.add(List.of(s));
        }
        OptimStep.apply(kind, List.of(weight), List.of(grad), st, Tensor.of(hyper, hyper.length), null);
    }

    @Override
    public void adamUpdate(NDList inputs, NDList weights, float learningRate, float learningRateBiasCorrection, float weightDecay, float rescaleGrad, float clipGrad, float beta1,
            float beta2, float epsilon, boolean lazyUpdate, boolean adamw) {
        // DJL folds the bias corrections into the learning rate: lr' m / (sqrt(v) + eps)
        Tensor w = persistent(inputs.get(0));
        // AdamW decays with the plain learning rate; the step scales the decay by the corrected one
        float decay = adamw && learningRateBiasCorrection != 0 ? weightDecay * learningRate / learningRateBiasCorrection : weightDecay;
        step(OptimStep.Kind.ADAM, w, grad(inputs.get(1), rescaleGrad, clipGrad), new Tensor[] { persistent(inputs.get(2)), persistent(inputs.get(3)) }, learningRateBiasCorrection,
                beta1, beta2, epsilon, 1, 1, decay, adamw ? 1 : 0);
    }

    @Override
    public void sgdUpdate(NDList inputs, NDList weights, float learningRate, float weightDecay, float rescaleGrad, float clipGrad, float momentum, boolean lazyUpdate) {
        Tensor w = persistent(inputs.get(0));
        Tensor g = grad(inputs.get(1), rescaleGrad, clipGrad);
        if (momentum == 0 || inputs.size() < 3) {
            step(OptimStep.Kind.SGD, w, g, new Tensor[0], learningRate, 0, weightDecay, 0);
        } else {
            step(OptimStep.Kind.SGD_MOMENTUM, w, g, new Tensor[] { persistent(inputs.get(2)) }, learningRate, momentum, weightDecay, 0);
        }
    }

    @Override
    public void nagUpdate(NDList inputs, NDList weights, float learningRate, float weightDecay, float rescaleGrad, float clipGrad, float momentum) {
        Tensor w = persistent(inputs.get(0));
        step(OptimStep.Kind.SGD_MOMENTUM, w, grad(inputs.get(1), rescaleGrad, clipGrad), new Tensor[] { persistent(inputs.get(2)) }, learningRate, momentum, weightDecay, 1);
    }

    @Override
    public void adagradUpdate(NDList inputs, NDList weights, float learningRate, float weightDecay, float rescaleGrad, float clipGrad, float epsilon) {
        Tensor w = persistent(inputs.get(0));
        step(OptimStep.Kind.ADAGRAD, w, grad(inputs.get(1), rescaleGrad, clipGrad), new Tensor[] { persistent(inputs.get(2)) }, learningRate, epsilon, weightDecay);
    }

    @Override
    public void rmspropUpdate(NDList inputs, NDList weights, float learningRate, float weightDecay, float rescaleGrad, float clipGrad, float rho, float momentum, float epsilon,
            boolean centered) {
        Tensor w = persistent(inputs.get(0));
        Tensor[] extra = extraStates(w, 2);
        Tensor sq = persistent(inputs.get(2));
        Tensor gavg = centered && inputs.size() > 3 ? persistent(inputs.get(3)) : extra[0];
        Tensor buf = centered && inputs.size() > 4 ? persistent(inputs.get(4)) : extra[1];
        // DJL uses momentum only in the centered variant
        step(OptimStep.Kind.RMSPROP, w, grad(inputs.get(1), rescaleGrad, clipGrad), new Tensor[] { sq, buf, gavg }, learningRate, rho, epsilon, weightDecay,
                centered ? momentum : 0, centered ? 1 : 0);
    }

    @Override
    public void adadeltaUpdate(NDList inputs, NDList weights, float weightDecay, float rescaleGrad, float clipGrad, float rho, float epsilon) {
        Tensor w = persistent(inputs.get(0));
        step(OptimStep.Kind.ADADELTA, w, grad(inputs.get(1), rescaleGrad, clipGrad), new Tensor[] { persistent(inputs.get(2)), persistent(inputs.get(3)) }, 1, rho, epsilon,
                weightDecay);
    }

    // ---------------------------------------------------------------- layers

    @Override
    public NDList convolution(NDArray input, NDArray weight, NDArray bias, Shape stride, Shape padding, Shape dilation, int groups) {
        Tensor x = of(input);
        Tensor w = of(weight);
        Tensor b = of(bias);
        int spatial = w.rank() - 2;
        if (spatial < 1 || spatial > 3) {
            throw unsupported(spatial + "-D convolution");
        }
        int[] pd = axes(padding, spatial, 0);
        int[] pads = new int[2 * spatial];
        System.arraycopy(pd, 0, pads, 0, spatial);
        System.arraycopy(pd, 0, pads, spatial, spatial);
        Tensor y = F.conv(x, w, b, axes(stride, spatial, 1), pads, axes(dilation, spatial, 1), groups);
        return new NDList(wrap(y));
    }

    @Override
    public NDList deconvolution(NDArray input, NDArray weight, NDArray bias, Shape stride, Shape padding, Shape outPadding, Shape dilation, int groups) {
        Tensor w = of(weight);
        if (w.rank() == 3) {
            return new NDList(wrap(deconvolution1d(of(input), w, of(bias), (int) stride.get(0), (int) padding.get(0), (int) outPadding.get(0),
                    (int) dilation.get(0), groups)));
        }
        if (w.rank() != 4) {
            throw unsupported((w.rank() - 2) + "-D transposed convolution");
        }
        Tensor y = F.convTranspose2d(of(input), w, of(bias), square(stride, "stride"), square(padding, "padding"), square(outPadding, "output padding"),
                square(dilation, "dilation"), groups);
        return new NDList(wrap(y));
    }

    /**
     * 1-D transposed convolution as a 2-D one over a height of 1: computed without padding, then
     * cut to {@code padding} on each side and extended by {@code outPadding} at the end.
     */
    private static Tensor deconvolution1d(Tensor x, Tensor w, Tensor bias, int stride, int padding, int outPadding, int dilation, int groups) {
        int n = x.dim(0);
        int length = x.dim(2);
        Tensor x4 = x.reshape(n, x.dim(1), 1, length);
        // the 2-D kernel takes square kernels: pad [K] to [K, K] with zero rows below the first;
        // output row 0 then sees only kernel row 0, which is the 1-D transposed convolution
        int k = w.dim(2);
        Tensor w4 = w.reshape(w.dim(0), w.dim(1), 1, k);
        if (k > 1) {
            w4 = Tensor.cat(2, w4, Tensor.zeros(w.dim(0), w.dim(1), k - 1, k));
        }
        Tensor y = F.convTranspose2d(x4, w4, null, stride, 0, 0, dilation, groups).narrow(2, 0, 1);
        int full = y.dim(3);
        int out = (length - 1) * stride - 2 * padding + dilation * (w.dim(2) - 1) + outPadding + 1;
        if (out <= 0) {
            throw new IllegalArgumentException("transposed convolution output length " + out + " is not positive");
        }
        int keep = Math.min(out, full - padding);
        y = y.narrow(3, padding, keep);
        if (keep < out) {
            y = Tensor.cat(3, y, Tensor.zeros(n, y.dim(1), 1, out - keep));
        }
        y = y.reshape(n, y.dim(1), out);
        return bias == null ? y : y.add(bias.reshape(1, bias.dim(0), 1));
    }

    @Override
    public NDList linear(NDArray input, NDArray weight, NDArray bias) {
        Tensor x = of(input);
        boolean vector = x.rank() == 1;
        Tensor y = F.linear(vector ? x.reshape(1, x.dim(0)) : x, of(weight), of(bias));
        if (vector) {
            y = y.reshape(y.dim(-1));
        } else if (x.rank() > 2) {
            int[] d = x.shape().dims().clone();
            d[d.length - 1] = y.dim(-1);
            y = y.reshape(d);
        }
        // the output keeps a floating input's data type (FLOAT64 blocks read doubles back)
        DataType type = input.getDataType().isFloating() ? input.getDataType() : DataType.FLOAT32;
        return new NDList(array.wrap(y, type));
    }

    @Override
    public NDList embedding(NDArray input, NDArray weight, SparseFormat sparse) {
        return new NDList(wrap(F.embedding(JitnnNDArray.ints(of(input)), of(weight))));
    }

    @Override
    public NDList prelu(NDArray input, NDArray alpha) {
        return new NDList(wrap(F.prelu(of(input), of(alpha))));
    }

    @Override
    public NDList dropout(NDArray input, float rate, boolean training) {
        if (!training || rate == 0) {
            return new NDList(input);
        }
        return new NDList(wrap(F.dropout(of(input), rate, Tensor.seed(JitnnEngine.getInstance().nextSeed()), 0)));
    }

    @Override
    public NDList layerNorm(NDArray input, Shape normalizedShape, NDArray gamma, NDArray beta, float eps) {
        Tensor x = of(input);
        int features = Math.toIntExact(normalizedShape.size());
        Tensor g = gamma == null ? Tensor.ones(features) : of(gamma).reshape(features);
        Tensor b = beta == null ? null : of(beta).reshape(features);
        Tensor y = F.layerNorm(x.reshape(-1, features), g, b, eps).reshape(x.shape().dims());
        return new NDList(wrap(y));
    }

    @Override
    public NDList batchNorm(NDArray input, NDArray runningMean, NDArray runningVar, NDArray gamma, NDArray beta, int axis, float momentum, float eps, boolean training) {
        Tensor x = of(input);
        int rank = x.rank();
        int ax = axis < 0 ? axis + rank : axis;
        if (ax != 1) {
            x = x.transpose(1, ax);
        }
        int[] dims = x.shape().dims();
        Tensor x4 = rank == 2 || rank == 4 ? x : x.reshape(dims[0], dims[1], -1, 1);
        int c = dims[1];
        Tensor g = gamma == null ? Tensor.ones(c) : of(gamma);
        Tensor b = beta == null ? Tensor.zeros(c) : of(beta);
        // DJL's momentum keeps the running value (0.9); jitNN's, as PyTorch's, weighs the batch (0.1)
        Tensor y = F.batchNorm(x4, persistent(runningMean), persistent(runningVar), g, b, training, 1 - momentum, eps).reshape(dims);
        if (ax != 1) {
            y = y.transpose(1, ax);
        }
        return new NDList(wrap(y));
    }

    // ---------------------------------------------------------------- recurrent layers

    /** Time first, as jitNN's recurrent operators take it. */
    private static Tensor timeFirst(Tensor x, boolean batchFirst) {
        return batchFirst ? x.transpose(0, 1) : x;
    }

    private interface Layer {
        /** One direction of one layer over x [T, B, I] from the initial states; returns {y, h_n, (c_n)}. */
        Tensor[] run(Tensor x, Tensor wih, Tensor whh, Tensor bih, Tensor bhh, Tensor[] initial);
    }

    /**
     * Stacked, optionally bidirectional recurrence with PyTorch's gate order and state layout
     * ([layers x directions, B, H]), and DJL's parameter order (per layer: w_ih, w_hh of each
     * direction, then b_ih, b_hh of each direction).
     */
    private NDList recurrent(NDArray input, Tensor[] states, NDList params, boolean hasBiases, int numLayers, double dropRate, boolean training, boolean bidirectional,
            boolean batchFirst, Layer layer) {
        Tensor x = timeFirst(of(input), batchFirst);
        int dirs = bidirectional ? 2 : 1;
        int per = hasBiases ? 4 : 2;
        List<List<Tensor>> finals = new ArrayList<>();
        for (int s = 0; s < states.length; s++) {
            finals.add(new ArrayList<>());
        }
        for (int l = 0; l < numLayers; l++) {
            Tensor[] outs = new Tensor[dirs];
            for (int dir = 0; dir < dirs; dir++) {
                // DJL's order within a layer: the weights of every direction, then the biases
                int base = l * per * dirs;
                Tensor wih = of(params.get(base + 2 * dir));
                Tensor whh = of(params.get(base + 2 * dir + 1));
                Tensor bih = hasBiases ? of(params.get(base + 2 * dirs + 2 * dir)) : Tensor.zeros(wih.dim(0));
                Tensor bhh = hasBiases ? of(params.get(base + 2 * dirs + 2 * dir + 1)) : Tensor.zeros(wih.dim(0));
                Tensor[] initial = new Tensor[states.length];
                for (int s = 0; s < states.length; s++) {
                    initial[s] = states[s].narrow(0, l * dirs + dir, 1).squeeze(0);
                }
                Tensor in = dir == 0 ? x : F.flip(x, 0);
                Tensor[] r = layer.run(in, wih, whh, bih, bhh, initial);
                outs[dir] = dir == 0 ? r[0] : F.flip(r[0], 0);
                for (int s = 0; s < states.length; s++) {
                    finals.get(s).add(r[1 + s]);
                }
            }
            x = dirs == 1 ? outs[0] : Tensor.cat(2, outs);
            if (training && dropRate > 0 && l + 1 < numLayers) {
                x = F.dropout(x, (float) dropRate, Tensor.seed(JitnnEngine.getInstance().nextSeed()), 0);
            }
        }
        NDList out = new NDList(wrap(timeFirst(x, batchFirst)));
        for (List<Tensor> f : finals) {
            out.add(wrap(Tensor.stack(0, f.toArray(new Tensor[0]))));
        }
        return out;
    }

    @Override
    public NDList lstm(NDArray input, NDList states, NDList params, boolean hasBiases, int numLayers, double dropRate, boolean training, boolean bidirectional,
            boolean batchFirst) {
        return recurrent(input, new Tensor[] { of(states.get(0)), of(states.get(1)) }, params, hasBiases, numLayers, dropRate, training, bidirectional, batchFirst,
                (x, wih, whh, bih, bhh, init) -> F.lstm(x, wih, whh, bih, bhh, init[0], init[1]));
    }

    @Override
    public NDList gru(NDArray input, NDArray state, NDList params, boolean hasBiases, int numLayers, double dropRate, boolean training, boolean bidirectional,
            boolean batchFirst) {
        return recurrent(input, new Tensor[] { of(state) }, params, hasBiases, numLayers, dropRate, training, bidirectional, batchFirst,
                (x, wih, whh, bih, bhh, init) -> F.gru(x, wih, whh, bih, bhh, init[0]));
    }

    @Override
    public NDList rnn(NDArray input, NDArray state, NDList params, boolean hasBiases, int numLayers, RNN.Activation activation, double dropRate, boolean training,
            boolean bidirectional, boolean batchFirst) {
        boolean relu = activation == RNN.Activation.RELU;
        return recurrent(input, new Tensor[] { of(state) }, params, hasBiases, numLayers, dropRate, training, bidirectional, batchFirst, (x, wih, whh, bih, bhh, init) -> {
            // h_t = act(x_t W_ih^T + b_ih + h_{t-1} W_hh^T + b_hh), unrolled: the input projection for all steps at once
            int steps = x.dim(0);
            Tensor xp = F.linear(x.reshape(-1, x.dim(2)), wih, bih).reshape(steps, x.dim(1), -1);
            Tensor h = init[0];
            Tensor[] ys = new Tensor[steps];
            for (int s = 0; s < steps; s++) {
                Tensor a = xp.narrow(0, s, 1).squeeze(0).add(F.linear(h, whh, bhh));
                h = relu ? a.relu() : a.tanh();
                ys[s] = h;
            }
            return new Tensor[] { Tensor.stack(0, ys), h };
        });
    }

    // ---------------------------------------------------------------- images

    @Override
    public NDArray interpolation(long[] size, int mode, boolean alignCorners) {
        // DJL's modes: 0 nearest, 1 bilinear
        return wrap(F.interpolate(t(), (int) size[0], (int) size[1], mode == 1, alignCorners));
    }

    @Override
    public NDArray resize(int width, int height, int interpolation) {
        if (interpolation == 1) {
            return resizeBilinearLikePyTorch(width, height);
        }
        // DJL images are HWC (or NHWC): resize through NCHW
        Tensor x = t();
        boolean batched = x.rank() == 4;
        Tensor nchw = batched ? x.permute(0, 3, 1, 2) : x.permute(2, 0, 1).unsqueeze(0);
        Tensor y = F.interpolate(nchw, height, width, interpolation != 0, false);
        y = batched ? y.permute(0, 2, 3, 1) : y.squeeze(0).permute(1, 2, 0);
        return array.wrap(y, array.getDataType().isFloating() ? array.getDataType() : DataType.FLOAT32);
    }

    // Images are channels-last, [H, W, C] or [N, H, W, C], as DJL's NDImageUtils expects.

    private java.util.Random random() {
        return new java.util.Random(JitnnEngine.getInstance().nextSeed());
    }

    @Override
    public NDArray randomFlipLeftRight() {
        return random().nextBoolean() ? array.flip(-2) : array.duplicate();
    }

    @Override
    public NDArray randomFlipTopBottom() {
        return random().nextBoolean() ? array.flip(-3) : array.duplicate();
    }

    @Override
    public NDArray randomBrightness(float brightness) {
        return image(brightness(of(array), random(), brightness));
    }

    @Override
    public NDArray randomHue(float hue) {
        return image(hue(of(array), random(), hue));
    }

    @Override
    public NDArray randomColorJitter(float brightness, float contrast, float saturation, float hue) {
        java.util.Random r = random();
        List<Integer> order = new ArrayList<>(List.of(0, 1, 2, 3));
        java.util.Collections.shuffle(order, r);
        Tensor t = of(array);
        for (int k : order) {
            t = switch (k) {
                case 0 -> brightness(t, r, brightness);
                case 1 -> contrast(t, r, contrast);
                case 2 -> saturation(t, r, saturation);
                default -> hue(t, r, hue);
            };
        }
        return image(t);
    }

    /** A colour-adjusted image of the input's type: integer images round and saturate, as in MXNet. */
    private NDArray image(Tensor t) {
        DataType type = array.getDataType();
        if (type.isFloating()) {
            return array.wrap(t, type);
        }
        return switch (type) {
            case UINT8 -> array.wrap(t.clamp(0f, 255f).round(), type);
            case INT8 -> array.wrap(t.clamp(-128f, 127f).round(), type);
            default -> array.wrap(t.round(), type);
        };
    }

    private static float factor(java.util.Random r, float range) {
        return 1f + (range <= 0 ? 0f : (float) ((r.nextDouble() * 2 - 1) * range));
    }

    private static Tensor brightness(Tensor t, java.util.Random r, float range) {
        return t.mul(factor(r, range));
    }

    /** The luma of each pixel, keeping a channel axis of 1. */
    private static Tensor gray(Tensor t) {
        Tensor coef = Tensor.of(new float[] { 0.299f, 0.587f, 0.114f }, 3);
        return t.mul(coef).sum(t.rank() - 1, true);
    }

    private static Tensor contrast(Tensor t, java.util.Random r, float range) {
        float a = factor(r, range);
        // the mean luma of each image: over its last three axes (height, width, channel)
        Tensor mean = gray(t);
        for (int axis = t.rank() - 1; axis >= Math.max(0, t.rank() - 3); axis--) {
            mean = mean.mean(axis, true);
        }
        return t.mul(a).add(mean.mul(1 - a));
    }

    private static Tensor saturation(Tensor t, java.util.Random r, float range) {
        float a = factor(r, range);
        return t.mul(a).add(gray(t).mul(1 - a));
    }

    /** Rotates the hue in YIQ space by a random fraction of a turn in [-range, range]. */
    private static Tensor hue(Tensor t, java.util.Random r, float range) {
        if (range <= 0) {
            return t;
        }
        double theta = (r.nextDouble() * 2 - 1) * range * Math.PI;
        double u = Math.cos(theta);
        double w = Math.sin(theta);
        double[][] toYiq = { { 0.299, 0.587, 0.114 }, { 0.596, -0.274, -0.321 }, { 0.211, -0.523, 0.311 } };
        double[][] fromYiq = { { 1.0, 0.956, 0.621 }, { 1.0, -0.272, -0.647 }, { 1.0, -1.107, 1.705 } };
        double[][] rot = { { 1, 0, 0 }, { 0, u, -w }, { 0, w, u } };
        double[][] m = mul3(fromYiq, mul3(rot, toYiq));
        float[] mt = new float[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                mt[j * 3 + i] = (float) m[i][j]; // transposed: rows of pixels times M^T
            }
        }
        int[] d = t.shape().dims();
        return t.reshape(t.numel() / 3, 3).matmul(Tensor.of(mt, 3, 3)).reshape(d);
    }

    private static double[][] mul3(double[][] a, double[][] b) {
        double[][] c = new double[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    c[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        return c;
    }

    // ---------------------------------------------------------------- misc

    @Override
    public NDArrayIndexer getIndexer(NDManager manager) {
        return new JitnnIndexer((JitnnNDManager) (manager instanceof JitnnNDManager ? manager : array.getManager()));
    }

    @Override
    public NDArray where(NDArray condition, NDArray other) {
        Tensor c = of(condition);
        Tensor x = t();
        Tensor y = of(other);
        Tensor lead = x.rank() >= y.rank() ? x : y;
        if (c.rank() == 1 && lead.rank() > 1 && c.dim(0) == lead.dim(0)) {
            // DJL: a 1-D condition the size of the first axis selects whole rows
            int[] d = new int[lead.rank()];
            java.util.Arrays.fill(d, 1);
            d[0] = c.dim(0);
            c = c.reshape(d);
        }
        return array.wrap(F.where(c, x, y), array.getDataType());
    }

    @Override
    public NDArray stack(NDList arrays, int axis) {
        JitnnNDArray h = HostValues.joined(array, arrays, l -> new JitnnNDArrayEx((JitnnNDArray) l.head()).stack(l.subNDList(1), axis));
        if (h != null) {
            return h;
        }
        Tensor[] parts = new Tensor[arrays.size() + 1];
        parts[0] = t();
        for (int i = 0; i < arrays.size(); i++) {
            parts[i + 1] = of(arrays.get(i));
        }
        int ax = axis < 0 ? axis + t().rank() + 1 : axis;
        Tensor host = joinOnHost(ax, parts, true);
        return array.wrap(host != null ? host : Tensor.stack(ax, parts), array.getDataType());
    }

    @Override
    public NDArray concat(NDList arrays, int axis) {
        JitnnNDArray h = HostValues.joined(array, arrays, l -> new JitnnNDArrayEx((JitnnNDArray) l.head()).concat(l.subNDList(1), axis));
        if (h != null) {
            return h;
        }
        Tensor[] parts = new Tensor[arrays.size() + 1];
        parts[0] = t();
        for (int i = 0; i < arrays.size(); i++) {
            parts[i + 1] = of(arrays.get(i));
        }
        int ax = axis < 0 ? axis + t().rank() : axis;
        Tensor host = joinOnHost(ax, parts, false);
        return array.wrap(host != null ? host : Tensor.cat(ax, parts), array.getDataType());
    }

    /** Joins of host data up to this many elements are done on the host ({@link #joinOnHost}). */
    static final int HOST_JOIN_MAX = 1 << 16;

    /**
     * {@code parts} stacked or concatenated along {@code ax} on the host, or null (trace it) when a part is not plain
     * host data (pending, on a device, persistent, a view, tracking gradients), the shapes do not fit, or the result
     * is large. DJL's batchifiers pad and stack a translator's host inputs (token ids of different lengths) with
     * these operators; traced, the plan's key held every part's length, so each batch compiled and cached a plan of
     * its own (with its TornadoVM task graphs and device buffers), and the model's plan when the trace reached it.
     * On the host the result is host data of one shape: the same values, copied.
     */
    static Tensor joinOnHost(int ax, Tensor[] parts, boolean stack) {
        int[] first = parts[0].shape().dims();
        long total = 0;
        for (Tensor p : parts) {
            ai.beestream.jitnn.engine.Storage s = p.storage();
            if (!s.isHostValid() || s.isPersistent() || s.dtype() != ai.beestream.jitnn.DType.F32 || s.numel() != p.numel() || p.requiresGrad()) {
                return null;
            }
            int[] d = p.shape().dims();
            if (d.length != first.length) {
                return null;
            }
            for (int i = 0; i < d.length; i++) {
                if (d[i] != first[i] && (stack || i != ax)) {
                    return null;
                }
            }
            total += p.numel();
        }
        if (total > HOST_JOIN_MAX || ax < 0 || ax > first.length - (stack ? 0 : 1)) {
            return null;
        }
        int[] dims;
        if (stack) {
            dims = new int[first.length + 1];
            for (int i = 0, j = 0; i < dims.length; i++) {
                dims[i] = i == ax ? parts.length : first[j++];
            }
        } else {
            dims = first.clone();
            dims[ax] = 0;
            for (Tensor p : parts) {
                dims[ax] += p.shape().dims()[ax];
            }
        }
        int outer = 1;
        for (int i = 0; i < ax; i++) {
            outer *= first[i];
        }
        float[][] data = new float[parts.length][];
        for (int k = 0; k < parts.length; k++) {
            int n = parts[k].numel();
            data[k] = n == 0 ? new float[0] : java.util.Arrays.copyOf(((uk.ac.manchester.tornado.api.types.arrays.FloatArray) parts[k].storage().host()).toHeapArray(), n);
        }
        float[] out = new float[(int) total];
        int pos = 0;
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < parts.length; k++) {
                int inner = outer == 0 ? 0 : data[k].length / outer;
                System.arraycopy(data[k], o * inner, out, pos, inner);
                pos += inner;
            }
        }
        return Tensor.of(out, dims);
    }

    // Multibox (SSD) operators, with MXNet's semantics, computed on the host.

    private static final float[] VARIANCES = { 0.1f, 0.1f, 0.2f, 0.2f };

    @Override
    public NDList multiBoxTarget(NDList inputs, float iouThreshold, float ignoreLabel, float negativeMiningRatio, float negativeMiningThreshold, int minNegativeSamples) {
        float[] anchors = of(inputs.get(0)).toFloatArray();
        Tensor labelT = of(inputs.get(1));
        Tensor predT = of(inputs.get(2));
        float[] labels = labelT.toFloatArray();
        float[] preds = predT.toFloatArray();
        int a = anchors.length / 4;
        int n = labelT.dim(0);
        int m = labelT.dim(1);
        int width = labelT.dim(2);
        int classes = predT.dim(1);
        float[] locTarget = new float[n * a * 4];
        float[] locMask = new float[n * a * 4];
        float[] clsTarget = new float[n * a];
        for (int b = 0; b < n; b++) {
            int gts = 0;
            while (gts < m && labels[(b * m + gts) * width] >= 0) {
                gts++;
            }
            float[] iou = new float[a * gts];
            float[] best = new float[a];
            for (int i = 0; i < a; i++) {
                for (int g = 0; g < gts; g++) {
                    iou[i * gts + g] = iou(anchors, i * 4, labels, (b * m + g) * width + 1);
                    best[i] = Math.max(best[i], iou[i * gts + g]);
                }
            }
            int[] match = new int[a];
            java.util.Arrays.fill(match, -1);
            // each ground truth first takes its best free anchor, by decreasing overlap
            boolean[] gtDone = new boolean[gts];
            for (int round = 0; round < gts; round++) {
                int bi = -1;
                int bg = -1;
                float bv = 1e-6f;
                for (int i = 0; i < a; i++) {
                    if (match[i] >= 0) {
                        continue;
                    }
                    for (int g = 0; g < gts; g++) {
                        if (!gtDone[g] && iou[i * gts + g] > bv) {
                            bv = iou[i * gts + g];
                            bi = i;
                            bg = g;
                        }
                    }
                }
                if (bi < 0) {
                    break;
                }
                match[bi] = bg;
                gtDone[bg] = true;
            }
            // then every other anchor takes its best ground truth above the threshold
            for (int i = 0; i < a; i++) {
                if (match[i] >= 0) {
                    continue;
                }
                int bg = -1;
                float bv = iouThreshold;
                for (int g = 0; g < gts; g++) {
                    if (iou[i * gts + g] > bv) {
                        bv = iou[i * gts + g];
                        bg = g;
                    }
                }
                match[i] = bg;
            }
            int positives = 0;
            for (int i = 0; i < a; i++) {
                int o = b * a + i;
                if (match[i] < 0) {
                    clsTarget[o] = negativeMiningRatio > 0 ? ignoreLabel : 0;
                    continue;
                }
                positives++;
                int l = (b * m + match[i]) * width;
                clsTarget[o] = labels[l] + 1;
                float aw = anchors[i * 4 + 2] - anchors[i * 4];
                float ah = anchors[i * 4 + 3] - anchors[i * 4 + 1];
                float ax = (anchors[i * 4] + anchors[i * 4 + 2]) / 2;
                float ay = (anchors[i * 4 + 1] + anchors[i * 4 + 3]) / 2;
                float gw = labels[l + 3] - labels[l + 1];
                float gh = labels[l + 4] - labels[l + 2];
                float gx = (labels[l + 1] + labels[l + 3]) / 2;
                float gy = (labels[l + 2] + labels[l + 4]) / 2;
                locTarget[o * 4] = (gx - ax) / aw / VARIANCES[0];
                locTarget[o * 4 + 1] = (gy - ay) / ah / VARIANCES[1];
                locTarget[o * 4 + 2] = (float) Math.log(gw / aw) / VARIANCES[2];
                locTarget[o * 4 + 3] = (float) Math.log(gh / ah) / VARIANCES[3];
                java.util.Arrays.fill(locMask, o * 4, o * 4 + 4, 1f);
            }
            if (negativeMiningRatio > 0) {
                // hard negatives: unmatched anchors with the lowest background probability
                int want = Math.max(minNegativeSamples, (int) (positives * negativeMiningRatio));
                want = Math.min(want, a - positives);
                List<Integer> candidates = new ArrayList<>();
                float[] background = new float[a];
                for (int i = 0; i < a; i++) {
                    if (match[i] >= 0 || best[i] >= negativeMiningThreshold) {
                        continue;
                    }
                    float max = Float.NEGATIVE_INFINITY;
                    for (int c = 0; c < classes; c++) {
                        max = Math.max(max, preds[(b * classes + c) * a + i]);
                    }
                    double sum = 0;
                    for (int c = 0; c < classes; c++) {
                        sum += Math.exp(preds[(b * classes + c) * a + i] - max);
                    }
                    background[i] = (float) (Math.exp(preds[b * classes * a + i] - max) / sum);
                    candidates.add(i);
                }
                candidates.sort((p, q) -> Float.compare(background[p], background[q]));
                for (int k = 0; k < Math.min(want, candidates.size()); k++) {
                    clsTarget[b * a + candidates.get(k)] = 0;
                }
            }
        }
        return new NDList(wrap(Tensor.of(locTarget, n, a * 4)), wrap(Tensor.of(locMask, n, a * 4)), wrap(Tensor.of(clsTarget, n, a)));
    }

    /** Intersection over union of the corner boxes at {@code p[i..i+3]} and {@code q[j..j+3]}. */
    private static float iou(float[] p, int i, float[] q, int j) {
        float w = Math.min(p[i + 2], q[j + 2]) - Math.max(p[i], q[j]);
        float h = Math.min(p[i + 3], q[j + 3]) - Math.max(p[i + 1], q[j + 1]);
        if (w <= 0 || h <= 0) {
            return 0;
        }
        float inter = w * h;
        float union = (p[i + 2] - p[i]) * (p[i + 3] - p[i + 1]) + (q[j + 2] - q[j]) * (q[j + 3] - q[j + 1]) - inter;
        return union <= 0 ? 0 : inter / union;
    }

    @Override
    public NDList multiBoxPrior(List<Float> sizes, List<Float> ratios, List<Float> steps, List<Float> offsets, boolean clip) {
        Shape s = array.getShape();
        int h = (int) s.get(s.dimension() - 2);
        int w = (int) s.get(s.dimension() - 1);
        float stepY = steps.size() > 0 && steps.get(0) > 0 ? steps.get(0) : 1f / h;
        float stepX = steps.size() > 1 && steps.get(1) > 0 ? steps.get(1) : 1f / w;
        float offY = offsets.size() > 0 ? offsets.get(0) : 0.5f;
        float offX = offsets.size() > 1 ? offsets.get(1) : 0.5f;
        int per = sizes.size() + ratios.size() - 1;
        float[] out = new float[h * w * per * 4];
        int k = 0;
        for (int r = 0; r < h; r++) {
            float cy = (r + offY) * stepY;
            for (int c = 0; c < w; c++) {
                float cx = (c + offX) * stepX;
                for (int i = 0; i < sizes.size(); i++) {
                    float bw = sizes.get(i) * h / w / 2;
                    float bh = sizes.get(i) / 2;
                    k = box(out, k, cx, cy, bw, bh, clip);
                }
                for (int j = 1; j < ratios.size(); j++) {
                    float ratio = (float) Math.sqrt(ratios.get(j));
                    float bw = sizes.get(0) * h / w * ratio / 2;
                    float bh = sizes.get(0) / ratio / 2;
                    k = box(out, k, cx, cy, bw, bh, clip);
                }
            }
        }
        return new NDList(wrap(Tensor.of(out, 1, h * w * per, 4)));
    }

    private static int box(float[] out, int k, float cx, float cy, float bw, float bh, boolean clip) {
        float[] b = { cx - bw, cy - bh, cx + bw, cy + bh };
        for (float v : b) {
            out[k++] = clip ? Math.max(0f, Math.min(1f, v)) : v;
        }
        return k;
    }

    @Override
    public NDList multiBoxDetection(NDList inputs, boolean clip, float threshold, int backgroundId, float nmsThreshold, boolean forceSuppress, int nmsTopK) {
        Tensor probT = of(inputs.get(0));
        float[] probs = probT.toFloatArray();
        float[] offsets = of(inputs.get(1)).toFloatArray();
        float[] anchors = of(inputs.get(2)).toFloatArray();
        int n = probT.dim(0);
        int classes = probT.dim(1);
        int a = probT.dim(2);
        float[] out = new float[n * a * 6];
        for (int b = 0; b < n; b++) {
            float[] rows = new float[a * 6];
            Integer[] order = new Integer[a];
            for (int i = 0; i < a; i++) {
                order[i] = i;
                int id = -1;
                float score = -1;
                for (int c = 0; c < classes; c++) {
                    float p = probs[(b * classes + c) * a + i];
                    if (c != backgroundId && p > score) {
                        score = p;
                        id = c < backgroundId ? c : c - 1;
                    }
                }
                if (score < threshold) {
                    id = -1;
                }
                float aw = anchors[i * 4 + 2] - anchors[i * 4];
                float ah = anchors[i * 4 + 3] - anchors[i * 4 + 1];
                float ax = (anchors[i * 4] + anchors[i * 4 + 2]) / 2;
                float ay = (anchors[i * 4 + 1] + anchors[i * 4 + 3]) / 2;
                int o = (b * a + i) * 4;
                float ox = offsets[o] * VARIANCES[0] * aw + ax;
                float oy = offsets[o + 1] * VARIANCES[1] * ah + ay;
                float ow = (float) Math.exp(offsets[o + 2] * VARIANCES[2]) * aw / 2;
                float oh = (float) Math.exp(offsets[o + 3] * VARIANCES[3]) * ah / 2;
                rows[i * 6] = id;
                rows[i * 6 + 1] = score;
                box(rows, i * 6 + 2, ox, oy, ow, oh, clip);
            }
            // valid detections by decreasing score first, then the rest
            java.util.Arrays.sort(order, (p, q) -> {
                boolean vp = rows[p * 6] >= 0;
                boolean vq = rows[q * 6] >= 0;
                return vp != vq ? (vp ? -1 : 1) : Float.compare(rows[q * 6 + 1], rows[p * 6 + 1]);
            });
            int valid = 0;
            while (valid < a && rows[order[valid] * 6] >= 0) {
                valid++;
            }
            int keep = nmsTopK > 0 ? Math.min(valid, nmsTopK) : valid;
            for (int k = keep; k < valid; k++) {
                rows[order[k] * 6] = -1;
            }
            for (int x = 0; x < keep; x++) {
                int i = order[x];
                if (rows[i * 6] < 0) {
                    continue;
                }
                for (int y = x + 1; y < keep; y++) {
                    int j = order[y];
                    if (rows[j * 6] >= 0 && (forceSuppress || rows[i * 6] == rows[j * 6]) && iou(rows, i * 6 + 2, rows, j * 6 + 2) > nmsThreshold) {
                        rows[j * 6] = -1;
                    }
                }
            }
            for (int x = 0; x < a; x++) {
                System.arraycopy(rows, order[x] * 6, out, (b * a + x) * 6, 6);
            }
        }
        return new NDList(wrap(Tensor.of(out, n, a, 6)));
    }

    @Override
    public NDArray getArray() {
        return array;
    }

    /**
     * DJL's bilinear resize as its PyTorch engine computes it (DJL 0.38, PyTorch 2.7.1): the image goes
     * to float32, is interpolated with PyTorch's antialiased bilinear weights (a triangle filter
     * stretched by the scale when downscaling; plain bilinear with half-pixel centres when upscaling),
     * and is cast back to its own type (uint8 images truncate). Separable, recorded on the device as two
     * matrix products with dense tap matrices: the image as NCHW times the column taps transposed, then
     * the row taps times that. The tap matrices are persistent and cached per (input size, output size).
     */
    private NDArray resizeBilinearLikePyTorch(int width, int height) {
        int[] d = JitnnNDArray.dims(array.getShape());
        boolean batched = d.length == 4;
        Taps columns = taps(d[batched ? 2 : 1], width);
        Taps rows = taps(d[batched ? 1 : 0], height);
        try {
            return resizeBilinearLikePyTorch(width, height, columns.matrix, rows.matrix);
        } finally {
            columns.users.decrementAndGet();
            rows.users.decrementAndGet();
        }
    }

    private NDArray resizeBilinearLikePyTorch(int width, int height, Tensor columnTaps, Tensor rowTaps) {
        Tensor x = t();
        boolean batched = x.rank() == 4;
        int[] d = x.shape().dims();
        int n = batched ? d[0] : 1;
        int h = d[batched ? 1 : 0], w = d[batched ? 2 : 1], c = d[batched ? 3 : 2];
        Tensor nchw = (batched ? x : x.reshape(1, h, w, c)).permute(0, 3, 1, 2);
        // columns: [n*c*h, w] x [width, w]^T -> [n*c*h, width]
        Tensor cols = nchw.reshape(n * c * h, w).matmul(columnTaps, false, true);
        // rows: [height, h] x [n*c, h, width] -> [n*c, height, width]
        Tensor rows = rowTaps.matmul(cols.reshape(n * c, h, width));
        Tensor y = rows.reshape(n, c, height, width).permute(0, 2, 3, 1);
        if (!batched) {
            y = y.reshape(height, width, c);
        }
        DataType type = array.getDataType();
        // the cast back to an integer type truncates
        if (!type.isFloating()) {
            y = y.trunc();
        }
        // Packed unsigned bytes in (an image): the output, a weighted average of them with non-negative taps,
        // truncated, is an integer in [0, 255] too. The plan that reads it (the model) is another plan, which reads it
        // through the host, so the resize packs it four to a word on the device and the output is packed bytes again:
        // a quarter of the bytes each way, the same values.
        JitnnNDArray.Packed in = array.packed();
        boolean pack = in != null && !in.signed() && type == DataType.UINT8 && y.numel() % 4 == 0;
        Tensor words = pack ? JitnnNDArray.pack(y) : null;
        // run the resize now, so the trace that follows (the model) starts from a tensor of the target
        // shape: the source size varies per image and would otherwise give every size its own model plan.
        // The result is fetched, as the next image of this size runs the same plan over the same buffers,
        // and what is recorded for earlier images is left to the model's trace
        ai.beestream.jitnn.engine.Engine.syncApart(pack ? words : y);
        if (pack) {
            return new JitnnNDArray(array.jm(), new JitnnNDArray.Packed(words, y.numel(), false), JitnnNDArray.shapeOf(y), type);
        }
        return array.wrap(y, type);
    }

    /** A cached tap matrix and how many resizes are using it. */
    private static final class Taps {
        final Tensor matrix;
        final java.util.concurrent.atomic.AtomicInteger users = new java.util.concurrent.atomic.AtomicInteger();

        Taps(Tensor matrix) {
            this.matrix = matrix;
        }
    }

    /** Tap matrices kept, and their bytes (the two used last are always kept). The count is not final so that tests can lower it. */
    static volatile int TAPS_MAX = 256;
    private static final long TAPS_BYTES = 64L << 20;

    /** The tap matrices by (input size, output size), the least recently used first; guarded by itself. */
    private static final Map<Long, Taps> AA_MATRICES = new java.util.LinkedHashMap<>(16, 0.75f, true);

    /**
     * The dense [outSize, inSize] matrix of {@link #aaWeights} taps, persistent on the device, cached. The
     * caller gives it back by counting {@code users} down once its resize has run.
     */
    private static Taps taps(int inSize, int outSize) {
        synchronized (AA_MATRICES) {
            // releasing runs what this thread has recorded, so it waits for a resize with nothing recorded
            if (ai.beestream.jitnn.engine.Engine.pending() == 0) {
                evictTaps();
            }
            Taps t = AA_MATRICES.computeIfAbsent(((long) inSize << 32) | outSize, k -> new Taps(aaMatrix(inSize, outSize)));
            t.users.incrementAndGet();
            return t;
        }
    }

    /** Releases the least recently used matrices over the bounds, so that their plans can be bound to new ones when the size comes back. */
    private static void evictTaps() {
        long bytes = 0;
        for (Taps t : AA_MATRICES.values()) {
            bytes += 4L * t.matrix.numel();
        }
        var it = AA_MATRICES.values().iterator();
        for (int left = AA_MATRICES.size(); left > 2 && (left > TAPS_MAX || bytes > TAPS_BYTES) && it.hasNext();) {
            Taps t = it.next();
            if (t.users.get() == 0) {
                it.remove();
                left--;
                bytes -= 4L * t.matrix.numel();
                t.matrix.release();
            }
        }
    }

    private static Tensor aaMatrix(int inSize, int outSize) {
        Object[] taps = aaWeights(inSize, outSize);
        int[] start = (int[]) taps[0], len = (int[]) taps[1];
        double[][] ws = (double[][]) taps[2];
        float[] m = new float[outSize * inSize];
        for (int i = 0; i < outSize; i++) {
            for (int j = 0; j < len[i]; j++) {
                m[i * inSize + start[i] + j] = (float) ws[i][j];
            }
        }
        return Tensor.persistent(Tensor.of(m, outSize, inSize));
    }

    /** PyTorch's antialiased bilinear taps (aten UpSampleKernel, _compute_indices_weights_aa) for one axis. */
    private static Object[] aaWeights(int inSize, int outSize) {
        double scale = (double) inSize / outSize;
        double support = scale >= 1.0 ? scale : 1.0;
        double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
        int[] start = new int[outSize], len = new int[outSize];
        double[][] w = new double[outSize][];
        for (int i = 0; i < outSize; i++) {
            double center = scale * (i + 0.5);
            int xmin = Math.max((int) (center - support + 0.5), 0);
            int xsize = Math.min((int) (center + support + 0.5), inSize) - xmin;
            double[] ws = new double[xsize];
            double total = 0;
            for (int j = 0; j < xsize; j++) {
                double x = Math.abs((j + xmin - center + 0.5) * invscale);
                ws[j] = x < 1.0 ? 1.0 - x : 0.0;
                total += ws[j];
            }
            for (int j = 0; j < xsize; j++) {
                ws[j] = total != 0 ? ws[j] / total : 0;
            }
            start[i] = xmin;
            len[i] = xsize;
            w[i] = ws;
        }
        return new Object[] { start, len, w };
    }
}
