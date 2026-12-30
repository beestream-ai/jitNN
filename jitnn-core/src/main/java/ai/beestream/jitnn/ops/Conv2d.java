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

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.engine.Node;
import ai.beestream.jitnn.engine.Op;
import ai.beestream.jitnn.kernels.ConvKernels;
import ai.beestream.jitnn.kernels.FragmentConvKernels;
import ai.beestream.jitnn.kernels.GemmKernels;
import ai.beestream.jitnn.kernels.LowPrecision;
import ai.beestream.jitnn.kernels.ReduceKernels;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * 2-D convolution, PyTorch semantics and layout: x [N, Cin, H, W], weight [Cout, Cin/groups, K, K],
 * optional bias [Cout], square kernel, symmetric stride, padding and dilation. Bias and ReLU can be
 * fused into the output. iattr = [N, Cin, H, W, Cout, OH, OW, K, stride, pad, dil, groups,
 * hasBias, relu].
 */
public final class Conv2d implements Op {

    static final Conv2d OP = new Conv2d();
    static final BackwardData BACKWARD_DATA = new BackwardData();
    static final BackwardWeight BACKWARD_WEIGHT = new BackwardWeight();

    private static final int N = 0, CIN = 1, H = 2, W = 3, COUT = 4, OH = 5, OW = 6, K = 7, STRIDE = 8, PAD = 9, DIL = 10, GROUPS = 11, BIAS = 12, RELU = 13;

    private Conv2d() {
    }

    public static Tensor apply(Tensor x, Tensor w, Tensor bias, int stride, int pad, int dil, int groups, boolean relu) {
        check(x, w, stride, pad, dil, groups);
        int h = x.dim(2);
        int wd = x.dim(3);
        int k = w.dim(2);
        int oh = (h + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        int ow = (wd + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        return record(x, w, bias, stride, pad, dil, groups, relu, oh, ow, halfPath(x, w, stride, pad, dil, groups));
    }

    private static void check(Tensor x, Tensor w, int stride, int pad, int dil, int groups) {
        Checks.f32(x, w);
        Checks.rank(x, 4);
        Checks.rank(w, 4);
        int cin = x.dim(1);
        int cout = w.dim(0);
        int k = w.dim(2);
        if (w.dim(3) != k) {
            throw new IllegalArgumentException("conv2d: only square kernels are supported, got " + w.shape());
        }
        if (groups < 1 || cin % groups != 0 || cout % groups != 0 || w.dim(1) != cin / groups) {
            throw new IllegalArgumentException("conv2d: input " + x.shape() + ", weight " + w.shape() + " and groups " + groups + " do not match");
        }
        if (stride < 1 || pad < 0 || dil < 1) {
            throw new IllegalArgumentException("conv2d: bad stride/pad/dilation " + stride + "/" + pad + "/" + dil);
        }
    }

    /**
     * An inference convolution padded by {@code pad} before each spatial axis and by as much after it
     * as an {@code oh x ow} output needs (TensorFlow's SAME padding when it is uneven): windows that
     * reach past the input's end read zeros there. FP32, jitNN's implicit-GEMM or depthwise kernels
     * (the library, Winograd and pointwise paths assume even padding).
     */
    public static Tensor apply(Tensor x, Tensor w, Tensor bias, int stride, int pad, int dil, int groups, boolean relu, int oh, int ow) {
        check(x, w, stride, pad, dil, groups);
        if (x.requiresGrad() || w.requiresGrad() || bias != null && bias.requiresGrad()) {
            throw new IllegalArgumentException("conv2d: an explicit output size is for inference only");
        }
        return record(x, w, bias, stride, pad, dil, groups, relu, oh, ow, false);
    }

    private static Tensor record(Tensor x, Tensor w, Tensor bias, int stride, int pad, int dil, int groups, boolean relu, int oh, int ow, boolean half) {
        int n = x.dim(0);
        int cin = x.dim(1);
        int h = x.dim(2);
        int wd = x.dim(3);
        int cout = w.dim(0);
        int k = w.dim(2);
        if (oh < 1 || ow < 1) {
            throw new IllegalArgumentException("conv2d: output would be empty for input " + x.shape());
        }
        if (bias != null) {
            Checks.f32(bias);
            if (bias.numel() != cout) {
                throw new IllegalArgumentException("conv2d: bias " + bias.shape() + " for " + cout + " channels");
            }
        }
        // half-precision inference: FP16 out where cuDNN, MLX or the matrix fragments run the convolution in FP16; otherwise FP32
        if (!half) {
            x = x.dtype() == DType.F16 ? x.to(DType.F32) : x;
            w = w.dtype() == DType.F16 ? w.to(DType.F32) : w;
        }
        Tensor out = Tensor.result(Shape.of(n, cout, oh, ow), half ? DType.F16 : DType.F32);
        int[] a = { n, cin, h, wd, cout, oh, ow, k, stride, pad, dil, groups, bias == null ? 0 : 1, relu ? 1 : 0 };
        Tensor[] in = bias == null ? new Tensor[] { x, w } : new Tensor[] { x, w, bias };
        Tensor.record(OP, in, new Tensor[] { out }, a, null, true);
        return out;
    }

    /**
     * Whether a convolution of x [N, Cin, H, W] by w [Cout, Cin/groups, K, K] recorded now returns FP16:
     * in half-precision inference, when cuDNN's or MLX's FP16 convolution or jitNN's on HIP's matrix
     * fragments covers it. The caller then
     * passes the weight as FP16 ({@link ai.beestream.jitnn.F}).
     */
    public static boolean halfPath(Tensor x, Tensor w, int stride, int pad, int dil, int groups) {
        if (!ai.beestream.jitnn.Autocast.halfActivations() || x.rank() != 4 || w.rank() != 4) {
            return false;
        }
        if (fragments(groups)) {
            return true;
        }
        int k = w.dim(2);
        int oh = (x.dim(2) + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        int ow = (x.dim(3) + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        return ai.beestream.jitnn.natives.Libs.conv2dHalfAvailable(x.dim(0), x.dim(1), x.dim(2), x.dim(3), w.dim(0), k, stride, oh, ow, groups, dil);
    }

    /**
     * Whether FP16 convolutions run on HIP's matrix fragments (WMMA, AMD RDNA3 and RDNA4;
     * {@code -Djitnn.tensorCores=false} disables it): one group, any other attributes.
     */
    static boolean fragments(int groups) {
        return groups == 1 && MatMul.tensorCores() && Emitter.matrixFragments();
    }

    @Override
    public boolean acceptsHalf() {
        return true;
    }

    /**
     * Whether a convolution's output is not the one its padding gives on both sides: padded more
     * after each axis than before it ({@link #apply(Tensor, Tensor, Tensor, int, int, int, int, boolean, int, int)}).
     */
    static boolean uneven(int[] a) {
        int span = a[DIL] * (a[K] - 1) + 1;
        return a[OH] != (a[H] + 2 * a[PAD] - span) / a[STRIDE] + 1 || a[OW] != (a[W] + 2 * a[PAD] - span) / a[STRIDE] + 1;
    }

    static boolean depthwise(int[] a) {
        return a[GROUPS] == a[CIN] && a[CIN] == a[COUT];
    }

    /** The padded, prefetching implicit-GEMM kernels unless {@code -Djitnn.conv=simple}. */
    static final boolean PADDED = "padded".equals(JitnnConfig.current().get(JitnnConfig.CONV));
    /**
     * Winograd for 3x3 stride-1 convolutions unless {@code -Djitnn.winograd=false}; {@code =2}
     * keeps F(2x2, 3x3) everywhere (see {@link #winograd4}).
     */
    static final String WINOGRAD_MODE = JitnnConfig.current().get(JitnnConfig.WINOGRAD);
    static final boolean WINOGRAD = !"false".equals(WINOGRAD_MODE);

    /** 1x1 stride-1 convolutions as one GEMM per image unless {@code -Djitnn.conv1x1=implicit}. */
    static final boolean POINTWISE_GEMM = "gemm".equals(JitnnConfig.current().get(JitnnConfig.CONV1X1));

    /**
     * The batched GEMM of 1x1 convolutions ({@code -Djitnn.conv1x1.gemm}): {@code 64} (64x64 tiles),
     * {@code 128x64}, {@code 64x128}, {@code 128x16} (narrow, for 4x4 planes), or {@code auto}
     * (the default: by output rows and plane size).
     */
    static final String POINTWISE_VARIANT = JitnnConfig.current().get(JitnnConfig.CONV1X1_GEMM);

    /** Whether the 1x1 input gradient runs as one GEMM per image (20-35% faster) unless {@code -Djitnn.conv1x1.backward=implicit}. */
    static final boolean POINTWISE_BACKWARD = "gemm".equals(JitnnConfig.current().get(JitnnConfig.CONV1X1_BACKWARD));

    /**
     * C[z] = op(A[z]) B[z] for z < batch as the chosen batched GEMM: A broadcast (stride 0) or
     * strided, B at z * strideB, C contiguous [m, n] per z.
     */
    static void pointwiseGemm(Emitter e, FloatArray a, FloatArray b, FloatArray c, FloatArray bias, int m, int n, int k, int ta, int ep, int strideA, int strideB, int batch) {
        if (ai.beestream.jitnn.natives.Libs.gemmBatched(e, a, b, c, bias, m, n, k, ta, 0, ep, batch, strideA, strideB)) {
            return;
        }
        // measured per shape on the A10 (ResNet-50 at 32x32): wide planes take 64x128 tiles,
        // many rows on small planes 128x64, the rest 64x64; the narrow 128x16 never wins
        String v = !POINTWISE_VARIANT.equals("auto") ? POINTWISE_VARIANT : n >= 256 && ta == 0 ? "64x128" : m >= 128 ? "128x64" : "64";
        if (POINTWISE_VARIANT.equals("auto")) {
            v = ai.beestream.jitnn.engine.Autotune.choose(e, "conv1x1", m + "x" + n + "x" + k + "t" + ta + "b" + batch, v, "64", "128x64", "64x128", "128x16");
        }
        int bm = v.startsWith("128") ? 128 : 64;
        int bn = v.equals("64x128") ? 128 : v.equals("128x16") ? 16 : 64;
        int tilesY = Emitter.ceilDiv(m, bm);
        uk.ac.manchester.tornado.api.WorkerGrid grid = Emitter.blocks2D(Emitter.ceilDiv(n, bn), tilesY * batch, 16, 16);
        switch (v) {
            case "128x64" -> e.task(grid, (g, id) -> g.task(id, GemmKernels::gemm128x64pdBatched, e.context(), a, b, c, bias, m, n, k, ta, 0, ep, strideA, strideB, tilesY));
            case "64x128" -> e.task(grid, (g, id) -> g.task(id, GemmKernels::gemm64x128pdBatched, e.context(), a, b, c, bias, m, n, k, ta, 0, ep, strideA, strideB, tilesY));
            case "128x16" -> e.task(grid, (g, id) -> g.task(id, GemmKernels::gemm128x16pdBatched, e.context(), a, b, c, bias, m, n, k, ta, 0, ep, strideA, strideB, tilesY));
            default -> e.task(grid, (g, id) -> g.task(id, GemmKernels::gemm64pdBatched, e.context(), a, b, c, bias, m, n, k, ta, 0, ep, strideA, strideB, tilesY));
        }
    }

    /**
     * The filter gradient's split over positions: enough slices to reach about WEIGHT_GROUPS
     * work-groups ({@code -Djitnn.conv.weightGroups}), each of at least WEIGHT_MIN_CHUNK positions
     * ({@code -Djitnn.conv.weightChunk}).
     */
    static final int WEIGHT_GROUPS = JitnnConfig.current().get(JitnnConfig.CONV_WEIGHT_GROUPS);
    static final int WEIGHT_MIN_CHUNK = JitnnConfig.current().get(JitnnConfig.CONV_WEIGHT_CHUNK);

    /**
     * Fewest reduction elements per K slice of a forward convolution's split-K
     * ({@code -Djitnn.conv.splitKChunk}). Batch-one convolutions have few 64x64 output tiles (one to
     * a few dozen work-groups), and each work-group's time grows with the 16-wide K tiles it walks
     * through; smaller slices give more work-groups with fewer K tiles each, at the cost of more
     * partials for {@link ConvKernels#sumSplitK} to read.
     */
    static final int SPLIT_CHUNK = Math.max(16, JitnnConfig.current().get(JitnnConfig.CONV_SPLIT_K_CHUNK));

    /** Fewest output positions per image for a pointwise convolution to run as one GEMM per image. */
    static final int POINTWISE_MIN_PLANE = 256;

    /**
     * Whether a convolution is a pointwise one that runs as a batched GEMM: 1x1, stride 1, no
     * padding, one group, with at least POINTWISE_MIN_PLANE positions per image or a multiple of
     * the 64-wide tile (other small planes leave the GEMM tiles partly empty, where the implicit GEMM
     * packs the whole batch) and
     * at least 128 64x64 output tiles over the batch (fewer leave the GPU idle, and the implicit
     * GEMM's split-K handles them).
     */
    static boolean pointwise(int[] a) {
        int plane = a[OH] * a[OW];
        boolean narrow = "128x16".equals(POINTWISE_VARIANT) && plane % 16 == 0;
        return POINTWISE_GEMM && a[K] == 1 && a[STRIDE] == 1 && a[PAD] == 0 && a[GROUPS] == 1 && (plane >= POINTWISE_MIN_PLANE || plane % GemmKernels.BN == 0 || narrow)
                && a[N] * Emitter.ceilDiv(a[COUT], GemmKernels.BM) * Emitter.ceilDiv(plane, GemmKernels.BN) >= 128;
    }

    /**
     * Winograd F(2x2, 3x3) filter gradient: dw = G^T (sum over tiles of (A dy A^T) (B^T x B)) G. The
     * tiles are cut into slices that one batched GEMM handles as separate products (more work-groups
     * when the channel counts are small); the last transform sums the slices in order.
     */
    static void emitWinogradWeight(Emitter e, FloatArray dy, FloatArray x, FloatArray dw, int n, int cin, int h, int wd, int cout, int oh, int ow, int pad) {
        int th = Emitter.ceilDiv(oh, 2);
        int tw = Emitter.ceilDiv(ow, 2);
        int tiles = n * th * tw;
        int blocks = 16 * Emitter.ceilDiv(cout, GemmKernels.BM) * Emitter.ceilDiv(cin, GemmKernels.BN);
        int slices = Math.max(1, Math.min(Emitter.ceilDiv(512, blocks), tiles / 256));
        int chunk = Emitter.ceilDiv(Emitter.ceilDiv(tiles, slices), 16) * 16;
        int span = slices * chunk;
        FloatArray v = e.scratch(16 * cin * span);
        FloatArray d = e.scratch(16 * cout * span);
        FloatArray du = e.scratch(16 * slices * cout * cin);
        e.task(Emitter.grid1D(cin * span), (g, id) -> g.task(id, ConvKernels::winogradInput, e.context(), x, v, cin, h, wd, pad, th, tw, tiles, slices, chunk));
        e.task(Emitter.grid1D(cout * span), (g, id) -> g.task(id, ConvKernels::winogradGradOut, e.context(), dy, d, cout, oh, ow, th, tw, tiles, slices, chunk));
        // du[z] = d[z] [cout, chunk] v[z]^T [chunk, cin] for z = (e, slice)
        int tilesY = Emitter.ceilDiv(cout, GemmKernels.BM);
        FloatArray none = e.dummyF32();
        if (!ai.beestream.jitnn.natives.Libs.gemmBatched(e, d, v, du, null, cout, cin, chunk, 0, 1, 0, 16 * slices, cout * chunk, cin * chunk)) {
            e.task(Emitter.blocks2D(Emitter.ceilDiv(cin, GemmKernels.BN), tilesY * 16 * slices, 16, 16),
                    (g, id) -> g.task(id, GemmKernels::gemm64pdBatched, e.context(), d, v, du, none, cout, cin, chunk, 0, 1, 0, cout * chunk, cin * chunk, tilesY));
        }
        e.task(Emitter.grid1D(cout * cin), (g, id) -> g.task(id, ConvKernels::winogradGradWeight, e.context(), du, dw, cout, cin, slices));
    }

    /** The input gradient of strided convolutions split into stride phases unless {@code -Djitnn.convPhases=false}. */
    static final boolean PHASES = JitnnConfig.current().get(JitnnConfig.CONV_PHASES);

    /** Largest column buffer (floats) for the input gradient of strided convolutions as a GEMM. */
    static final long COL_MAX_FLOATS = 64L << 20;

    /** Fewest 2x2 output tiles for the Winograd path: below it the batched GEMM leaves the GPU idle. */
    static final int WINOGRAD_MIN_TILES = 128;

    /**
     * Whether a convolution of these attributes takes the Winograd path, producing an oh x ow
     * output per image (the input size for the gradient of the input).
     */
    static boolean winograd(int[] a, int oh, int ow) {
        return WINOGRAD && a[K] == 3 && a[STRIDE] == 1 && a[DIL] == 1 && a[GROUPS] == 1 && a[CIN] >= 16 && a[COUT] >= 16 && a[PAD] <= 2
                && a[N] * Emitter.ceilDiv(oh, 2) * Emitter.ceilDiv(ow, 2) >= WINOGRAD_MIN_TILES;
    }

    /**
     * Winograd F(2x2, 3x3): transforms the input x [n, cin, h, wd] and the filter, multiplies the 16
     * transformed tiles with one batched GEMM, and transforms back into out [n, cout, oh, ow].
     * flip = 1 takes w as [cin, cout, 3, 3] rotated (the gradient of the input).
     */
    /**
     * Whether a Winograd convolution with an oh x ow output uses F(4x4, 3x3): 4x fewer multiplies
     * than direct convolution (F(2x2): 2.25x), on 6x6 tiles, wherever there are at least
     * WINOGRAD_MIN_TILES 4x4 tiles. It wins even where the output is not a whole number of tiles
     * (14x14: 338 to 282 us, 7x7: 418 to 311 us on the A100). {@code -Djitnn.winograd=2} keeps F(2x2).
     */
    static boolean winograd4(int n, int oh, int ow) {
        int tiles = n * Emitter.ceilDiv(oh, 4) * Emitter.ceilDiv(ow, 4);
        return !"2".equals(WINOGRAD_MODE) && tiles >= WINOGRAD_MIN_TILES;
    }

    static void emitWinograd(Emitter e, FloatArray x, FloatArray w, FloatArray out, FloatArray bias, int n, int cin, int h, int wd, int cout, int oh, int ow, int pad, int flip,
            int epilogue) {
        emitWinograd(e, x, w, out, bias, n, cin, h, wd, cout, oh, ow, pad, flip, epilogue, winograd4(n, oh, ow));
    }

    /** {@link #emitWinograd} as F(4x4, 3x3) when {@code f4}, else F(2x2, 3x3). */
    static void emitWinograd(Emitter e, FloatArray x, FloatArray w, FloatArray out, FloatArray bias, int n, int cin, int h, int wd, int cout, int oh, int ow, int pad, int flip,
            int epilogue, boolean f4) {
        if (f4) {
            int th = Emitter.ceilDiv(oh, 4);
            int tw = Emitter.ceilDiv(ow, 4);
            int tiles = n * th * tw;
            FloatArray v = e.scratch(36 * cin * tiles);
            FloatArray u = e.scratch(36 * cout * cin);
            FloatArray mm = e.scratch(36 * cout * tiles);
            e.task(Emitter.grid1D(cin * tiles), (g, id) -> g.task(id, ConvKernels::winograd4Input, e.context(), x, v, cin, h, wd, pad, th, tw, tiles));
            e.task(Emitter.grid1D(cout * cin), (g, id) -> g.task(id, ConvKernels::winograd4Weight, e.context(), w, u, cout, cin, flip));
            int tilesY = Emitter.ceilDiv(cout, GemmKernels.BM);
            FloatArray none = e.dummyF32();
            if (!ai.beestream.jitnn.natives.Libs.gemmBatched(e, u, v, mm, null, cout, tiles, cin, 0, 0, 0, 36, cout * cin, cin * tiles)) {
                e.task(Emitter.blocks2D(Emitter.ceilDiv(tiles, GemmKernels.BN), tilesY * 36, 16, 16),
                        (g, id) -> g.task(id, GemmKernels::gemm64pdBatched, e.context(), u, v, mm, none, cout, tiles, cin, 0, 0, 0, cout * cin, cin * tiles, tilesY));
            }
            e.task(Emitter.grid1D(cout * tiles), (g, id) -> g.task(id, ConvKernels::winograd4Output, e.context(), mm, out, bias, cout, oh, ow, th, tw, tiles, epilogue));
            return;
        }
        int th = Emitter.ceilDiv(oh, 2);
        int tw = Emitter.ceilDiv(ow, 2);
        int tiles = n * th * tw;
        FloatArray v = e.scratch(16 * cin * tiles);
        FloatArray u = e.scratch(16 * cout * cin);
        FloatArray mm = e.scratch(16 * cout * tiles);
        e.task(Emitter.grid1D(cin * tiles), (g, id) -> g.task(id, ConvKernels::winogradInput, e.context(), x, v, cin, h, wd, pad, th, tw, tiles, 1, tiles));
        e.task(Emitter.grid1D(cout * cin), (g, id) -> g.task(id, ConvKernels::winogradWeight, e.context(), w, u, cout, cin, flip));
        int tilesY = Emitter.ceilDiv(cout, GemmKernels.BM);
        FloatArray none = e.dummyF32();
        if (!ai.beestream.jitnn.natives.Libs.gemmBatched(e, u, v, mm, null, cout, tiles, cin, 0, 0, 0, 16, cout * cin, cin * tiles)) {
            e.task(Emitter.blocks2D(Emitter.ceilDiv(tiles, GemmKernels.BN), tilesY * 16, 16, 16),
                    (g, id) -> g.task(id, GemmKernels::gemm64pdBatched, e.context(), u, v, mm, none, cout, tiles, cin, 0, 0, 0, cout * cin, cin * tiles, tilesY));
        }
        e.task(Emitter.grid1D(cout * tiles), (g, id) -> g.task(id, ConvKernels::winogradOutput, e.context(), mm, out, bias, cout, oh, ow, th, tw, tiles, epilogue));
    }

    @Override
    public String name() {
        return "conv2d";
    }

    @Override
    public void emit(Emitter e, Node node) {
        int[] a = node.iattr;
        FloatArray bias = a[BIAS] != 0 ? e.f32(node.in(2)) : e.dummyF32();
        int epilogue = (a[BIAS] != 0 ? GemmKernels.BIAS : 0) | (a[RELU] != 0 ? GemmKernels.RELU : 0);
        if (node.out(0).dtype() == DType.F16) {
            emitHalf(e, node, bias, epilogue);
            return;
        }
        emitF32(e, a, e.f32(node.in(0)), e.f32(node.in(1)), e.f32(node.out(0)), bias, epilogue);
    }

    /**
     * FP16 out: cuDNN's or MLX's FP16 convolution on FP16 operands (an FP32 input, as the first layer's image,
     * is rounded first), jitNN's on HIP's matrix fragments, or, when those are off on this device, the FP32 kernels
     * on converted copies.
     */
    private static void emitHalf(Emitter e, Node node, FloatArray bias, int epilogue) {
        int[] a = node.iattr;
        HalfFloatArray out = e.f16(node.out(0));
        int outSize = a[N] * a[COUT] * a[OH] * a[OW];
        if (ai.beestream.jitnn.natives.Libs.conv2dHalfAvailable(a[N], a[CIN], a[H], a[W], a[COUT], a[K], a[STRIDE], a[OH], a[OW], a[GROUPS], a[DIL])) {
            HalfFloatArray xh = half(e, node.in(0));
            HalfFloatArray wh = half(e, node.in(1));
            if (ai.beestream.jitnn.natives.Libs.conv2dHalf(e, xh, wh, out, a[BIAS] != 0 ? bias : null, a[N], a[CIN], a[H], a[W], a[COUT], a[OH], a[OW], a[K], a[STRIDE], a[PAD],
                    epilogue)) {
                return;
            }
        }
        if (fragments(a[GROUPS])) {
            emitFragments(e, a, half(e, node.in(0)), half(e, node.in(1)), out, bias, epilogue);
            return;
        }
        FloatArray of = e.scratch(outSize);
        emitF32(e, a, single(e, node.in(0)), single(e, node.in(1)), of, bias, epilogue);
        e.task(Emitter.grid1D(outSize), (g, id) -> g.task(id, LowPrecision::f32ToF16, e.context(), of, out, outSize));
    }

    /**
     * An FP16 convolution on HIP's matrix fragments: 128 channel x 128 position tiles, or 64 x 256 when an
     * odd number of 64s of channels would leave half of the last tile empty; split along K when the tiles
     * alone would not fill the GPU.
     */
    private static void emitFragments(Emitter e, int[] a, HalfFloatArray x, HalfFloatArray w, HalfFloatArray out, FloatArray bias, int epilogue) {
        int n = a[N], cin = a[CIN], h = a[H], wd = a[W], cout = a[COUT], oh = a[OH], ow = a[OW], k = a[K], st = a[STRIDE], pd = a[PAD], dl = a[DIL];
        int channels = Emitter.ceilDiv(cout, FragmentConvKernels.GROUP_ROWS);
        int rowGroups = channels % 2 == 0 || channels > 4 ? 2 : 1;
        int tilesC = Emitter.ceilDiv(channels, rowGroups);
        int tilesP = Emitter.ceilDiv(n * oh * ow, 256 / rowGroups);
        int kg = cin * k * k;
        int slices = MatMul.forwardSlicesAtLeast(tilesC * tilesP, kg, 64);
        int total = n * cout * oh * ow;
        FloatArray part = slices > 1 ? e.scratch(slices * total) : e.dummyF32();
        e.task(Emitter.blocks3D(tilesC, tilesP, slices, FragmentConvKernels.GROUPS * 32),
                (g, id) -> g.task(id, FragmentConvKernels::conv2d, e.context(), x, w, out, part, bias, n, cin, h, wd, cout, oh, ow, k, st, pd, dl, rowGroups, slices, epilogue));
        if (slices > 1) {
            int plane = oh * ow;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, FragmentConvKernels::sumSlices, e.context(), part, out, bias, slices, total, cout, plane, epilogue));
        }
    }

    /** t as FP16: its own storage, or an FP16 copy of an FP32 tensor. */
    private static HalfFloatArray half(Emitter e, Tensor t) {
        if (t.dtype() == DType.F16) {
            return e.f16(t);
        }
        FloatArray f = e.f32(t);
        int count = t.numel();
        HalfFloatArray h = e.scratchF16(count);
        e.task(Emitter.grid1D(count), (g, id) -> g.task(id, LowPrecision::f32ToF16, e.context(), f, h, count));
        return h;
    }

    /** t as FP32: its own storage, or an FP32 copy of an FP16 tensor. */
    private static FloatArray single(Emitter e, Tensor t) {
        if (t.dtype() == DType.F32) {
            return e.f32(t);
        }
        HalfFloatArray h = e.f16(t);
        int count = t.numel();
        FloatArray f = e.scratch(count);
        e.task(Emitter.grid1D(count), (g, id) -> g.task(id, LowPrecision::f16ToF32, e.context(), h, f, count));
        return f;
    }

    private static void emitF32(Emitter e, int[] a, FloatArray x, FloatArray w, FloatArray out, FloatArray bias, int epilogue) {
        int cin = a[CIN], h = a[H], wd = a[W], cout = a[COUT], oh = a[OH], ow = a[OW], k = a[K], st = a[STRIDE], pd = a[PAD], dl = a[DIL], gr = a[GROUPS];
        if (depthwise(a)) {
            int total = a[N] * cout * oh * ow;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, ConvKernels::depthwiseForward, e.context(), x, w, out, bias, cout, h, wd, oh, ow, k, st, pd, dl, total, epilogue));
            return;
        }
        boolean uneven = uneven(a);
        if (!uneven && ai.beestream.jitnn.natives.Libs.conv2d(e, x, w, out, a[BIAS] != 0 ? bias : null, a[N], cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, epilogue)) {
            return;
        }
        if (!uneven && pointwise(a)) {
            // out[n] = W [cout, cin] x[n] [cin, OH OW], written straight into NCHW
            int plane = oh * ow;
            int ep = (a[BIAS] != 0 ? GemmKernels.ROW_BIAS : 0) | (a[RELU] != 0 ? GemmKernels.RELU : 0);
            pointwiseGemm(e, w, x, out, bias, cout, plane, cin, 0, ep, 0, cin * h * wd, a[N]);
            return;
        }
        if (!uneven && winograd(a, oh, ow)) {
            String rule = winograd4(a[N], oh, ow) ? "winograd4" : "winograd2";
            String v = ai.beestream.jitnn.engine.Autotune.choose(e, "conv3x3", a[N] + "x" + cin + "x" + h + "x" + wd + "o" + cout + "p" + pd, rule, "winograd4", "winograd2", "implicit");
            if (!v.equals("implicit")) {
                emitWinograd(e, x, w, out, bias, a[N], cin, h, wd, cout, oh, ow, pd, 0, epilogue, v.equals("winograd4"));
                return;
            }
        }
        int m = a[N] * oh * ow;
        int tilesN = Emitter.ceilDiv(cout / gr, 64);
        int tilesM = Emitter.ceilDiv(m, 64);
        int kg = (cin / gr) * k * k;
        int slices = MatMul.forwardSlicesAtLeast(tilesN * gr * tilesM, kg, SPLIT_CHUNK);
        if (slices > 1) {
            // too few output tiles to fill the GPU: split the (ci, kh, kw) reduction, then sum with the epilogue
            int chunk = Emitter.ceilDiv(Emitter.ceilDiv(kg, slices), 16) * 16;
            int sl = Emitter.ceilDiv(kg, chunk);
            int total = m * cout;
            FloatArray part = e.scratch(sl * total);
            e.task(Emitter.blocks2D(tilesN * gr, tilesM * sl, 16, 16),
                    (g, id) -> {
                        if (PADDED) {
                            g.task(id, ConvKernels::conv2dForwardSplitKPd, e.context(), x, w, part, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, tilesN, tilesM, chunk);
                        } else {
                            g.task(id, ConvKernels::conv2dForwardSplitK, e.context(), x, w, part, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, tilesN, tilesM, chunk);
                        }
                    });
            int plane = oh * ow;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, ConvKernels::sumSplitK, e.context(), part, out, bias, sl, total, cout, plane, epilogue));
            return;
        }
        e.task(Emitter.blocks2D(tilesN * gr, tilesM, 16, 16),
                (g, id) -> {
                        if (PADDED) {
                            g.task(id, ConvKernels::conv2dForwardPd, e.context(), x, w, out, bias, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, epilogue, tilesN);
                        } else {
                            g.task(id, ConvKernels::conv2dForward, e.context(), x, w, out, bias, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, epilogue, tilesN);
                        }
                    });
    }

    @Override
    public void reference(Node node) {
        int[] a = node.iattr;
        // FP16 or FP32 storage (half-precision inference)
        Object x = node.in(0).storage().host();
        Object w = node.in(1).storage().host();
        FloatArray b = a[BIAS] != 0 ? (FloatArray) node.in(2).storage().host() : null;
        Object out = node.out(0).storage().host();
        int cg = a[CIN] / a[GROUPS];
        int cog = a[COUT] / a[GROUPS];
        int k = a[K];
        for (int n = 0; n < a[N]; n++) {
            for (int co = 0; co < a[COUT]; co++) {
                int g = co / cog;
                for (int oh = 0; oh < a[OH]; oh++) {
                    for (int ow = 0; ow < a[OW]; ow++) {
                        double acc = b == null ? 0 : b.get(co);
                        for (int ci = 0; ci < cg; ci++) {
                            for (int kh = 0; kh < k; kh++) {
                                int ih = oh * a[STRIDE] - a[PAD] + kh * a[DIL];
                                if (ih < 0 || ih >= a[H]) {
                                    continue;
                                }
                                for (int kw = 0; kw < k; kw++) {
                                    int iw = ow * a[STRIDE] - a[PAD] + kw * a[DIL];
                                    if (iw < 0 || iw >= a[W]) {
                                        continue;
                                    }
                                    acc += (double) HostValues.get(x, ((n * a[CIN] + g * cg + ci) * a[H] + ih) * a[W] + iw) * HostValues.get(w, ((co * cg + ci) * k + kh) * k + kw);
                                }
                            }
                        }
                        HostValues.set(out, ((n * a[COUT] + co) * a[OH] + oh) * a[OW] + ow, (float) (a[RELU] != 0 ? Math.max(acc, 0) : acc));
                    }
                }
            }
        }
    }

    @Override
    public boolean cpu(Node node) {
        int[] a = node.iattr;
        return CpuKernels.conv2d(node.in(0), node.in(1), a[BIAS] != 0 ? node.in(2) : null, node.out(0), a[N], a[CIN], a[H], a[W], a[COUT], a[OH], a[OW], a[K], a[STRIDE], a[PAD],
                a[DIL], a[GROUPS], a[RELU] != 0, uneven(a));
    }

    @Override
    public Tensor[] backward(Node node, Tensor gy) {
        int[] a = node.iattr;
        Tensor x = node.in(0);
        Tensor w = node.in(1);
        Tensor g = a[RELU] != 0 ? Binary.apply(Binary.Kind.RELU_GRAD, node.out(0), gy) : gy;
        Tensor gx = null;
        Tensor gw = null;
        if (x.requiresGrad()) {
            gx = Tensor.result(x.shape(), DType.F32);
            Tensor.record(BACKWARD_DATA, new Tensor[] { g, w }, new Tensor[] { gx }, a.clone(), null, true);
        }
        if (w.requiresGrad()) {
            gw = Tensor.result(w.shape(), DType.F32);
            Tensor.record(BACKWARD_WEIGHT, new Tensor[] { g, x }, new Tensor[] { gw }, a.clone(), null, true);
        }
        if (a[BIAS] == 0) {
            return new Tensor[] { gx, gw };
        }
        Tensor b = node.in(2);
        Tensor gb = b.requiresGrad() ? g.reshape(a[N], a[COUT], a[OH] * a[OW]).sum(2, false).sum(0, false) : null;
        return new Tensor[] { gx, gw, gb };
    }

    /** dx from dy and the weight. */
    static final class BackwardData implements Op {

        @Override
        public String name() {
            return "conv2d_bwd_data";
        }

        @Override
        public void emit(Emitter e, Node node) {
            int[] a = node.iattr;
            FloatArray dy = e.f32(node.in(0));
            FloatArray w = e.f32(node.in(1));
            FloatArray dx = e.f32(node.out(0));
            int cin = a[CIN], h = a[H], wd = a[W], cout = a[COUT], oh = a[OH], ow = a[OW], k = a[K], st = a[STRIDE], pd = a[PAD], dl = a[DIL], gr = a[GROUPS];
            if (ai.beestream.jitnn.natives.Libs.conv2dBackwardData(e, w, dy, dx, a[N], cin, h, wd, cout, oh, ow, k, st, pd, dl, gr)) {
                return;
            }
            if (depthwise(a)) {
                int total = a[N] * cin * h * wd;
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, ConvKernels::depthwiseBackwardData, e.context(), dy, w, dx, cin, h, wd, oh, ow, k, st, pd, dl, total));
                return;
            }
            if (winograd(a, h, wd)) {
                // the input gradient is the 3x3 convolution of dy with the flipped, transposed filter
                emitWinograd(e, dy, w, dx, e.dummyF32(), a[N], cout, oh, ow, cin, h, wd, 2 - pd, 1, 0);
                return;
            }
            if (POINTWISE_BACKWARD && pointwise(a)) {
                // dx[n] = W^T [cin, cout] dy[n] [cout, H W]
                int plane = h * wd;
                pointwiseGemm(e, w, dy, dx, e.dummyF32(), cin, plane, cout, 1, 0, 0, cout * plane, a[N]);
                return;
            }
            long colFloats = (long) cin * k * k * a[N] * oh * ow;
            if (PHASES && st > 1 && gr == 1 && colFloats <= COL_MAX_FLOATS) {
                // col = W^T dy as one GEMM [cin k k, N OH OW] (every product contributes), then gathered into dx
                int n = a[N];
                int plane = oh * ow;
                int cols = n * plane;
                FloatArray dyc = e.scratch(cout * cols);
                FloatArray col = e.scratch((int) colFloats);
                e.task(Emitter.grid1D(cout * cols), (g, id) -> g.task(id, ConvKernels::toChannelMajor, e.context(), dy, dyc, cout, n, plane));
                MatMul.emitGemm(e, w, dyc, col, null, cin * k * k, cols, cout, 1, 0, 0);
                e.task(Emitter.grid1D(n * cin * h * wd), (g, id) -> g.task(id, ConvKernels::col2im, e.context(), col, dx, cin, h, wd, oh, ow, k, st, pd, dl, n));
                return;
            }
            if (PHASES && st > 1 && dl == 1) {
                // one dense implicit GEMM per stride phase of dx: only the taps that reach it
                int tilesN = Emitter.ceilDiv(cin / gr, 64);
                int tilesM = Emitter.ceilDiv(a[N] * Emitter.ceilDiv(h, st) * Emitter.ceilDiv(wd, st), 64);
                int n = a[N];
                e.task(Emitter.blocks2D(tilesN * gr, st * st * tilesM, 16, 16),
                        (g, id) -> g.task(id, ConvKernels::conv2dBackwardDataPhase, e.context(), dy, w, dx, cin, h, wd, cout, oh, ow, k, st, pd, gr, n, tilesN, tilesM));
                return;
            }
            int m = a[N] * h * wd;
            int tilesN = Emitter.ceilDiv(cin / gr, 64);
            e.task(Emitter.blocks2D(tilesN * gr, Emitter.ceilDiv(m, 64), 16, 16),
                    (g, id) -> {
                        if (PADDED) {
                            g.task(id, ConvKernels::conv2dBackwardDataPd, e.context(), dy, w, dx, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, tilesN);
                        } else {
                            g.task(id, ConvKernels::conv2dBackwardData, e.context(), dy, w, dx, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, m, tilesN);
                        }
                    });
        }

        @Override
        public boolean cpu(Node node) {
            int[] a = node.iattr;
            return CpuKernels.conv2dBackwardData(node.in(0), node.in(1), node.out(0), a[N], a[CIN], a[H], a[W], a[COUT], a[OH], a[OW], a[K], a[STRIDE], a[PAD], a[DIL], a[GROUPS]);
        }

        @Override
        public void reference(Node node) {
            int[] a = node.iattr;
            FloatArray dy = (FloatArray) node.in(0).storage().host();
            FloatArray w = (FloatArray) node.in(1).storage().host();
            FloatArray dx = (FloatArray) node.out(0).storage().host();
            int cg = a[CIN] / a[GROUPS];
            int cog = a[COUT] / a[GROUPS];
            int k = a[K];
            double[] acc = new double[node.out(0).numel()];
            for (int n = 0; n < a[N]; n++) {
                for (int co = 0; co < a[COUT]; co++) {
                    int g = co / cog;
                    for (int oh = 0; oh < a[OH]; oh++) {
                        for (int ow = 0; ow < a[OW]; ow++) {
                            double gyv = dy.get(((n * a[COUT] + co) * a[OH] + oh) * a[OW] + ow);
                            for (int ci = 0; ci < cg; ci++) {
                                for (int kh = 0; kh < k; kh++) {
                                    int ih = oh * a[STRIDE] - a[PAD] + kh * a[DIL];
                                    if (ih < 0 || ih >= a[H]) {
                                        continue;
                                    }
                                    for (int kw = 0; kw < k; kw++) {
                                        int iw = ow * a[STRIDE] - a[PAD] + kw * a[DIL];
                                        if (iw < 0 || iw >= a[W]) {
                                            continue;
                                        }
                                        acc[((n * a[CIN] + g * cg + ci) * a[H] + ih) * a[W] + iw] += gyv * w.get(((co * cg + ci) * k + kh) * k + kw);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < acc.length; i++) {
                dx.set(i, (float) acc[i]);
            }
        }
    }

    /** dW from dy and the input; split-K over (n, oh, ow) when there are few output tiles. */
    static final class BackwardWeight implements Op {

        @Override
        public String name() {
            return "conv2d_bwd_weight";
        }

        @Override
        public void emit(Emitter e, Node node) {
            int[] a = node.iattr;
            FloatArray dy = e.f32(node.in(0));
            FloatArray x = e.f32(node.in(1));
            FloatArray dw = e.f32(node.out(0));
            int cin = a[CIN], h = a[H], wd = a[W], cout = a[COUT], oh = a[OH], ow = a[OW], k = a[K], st = a[STRIDE], pd = a[PAD], dl = a[DIL], gr = a[GROUPS];
            int p = a[N] * oh * ow;
            int weights = node.out(0).numel();
            if (ai.beestream.jitnn.natives.Libs.conv2dBackwardFilter(e, x, dy, dw, a[N], cin, h, wd, cout, oh, ow, k, st, pd, dl, gr)) {
                return;
            }
            if (depthwise(a)) {
                int splits = Math.max(1, Math.min(Emitter.ceilDiv(1 << 16, weights), p / 64));
                int chunk = Emitter.ceilDiv(p, splits);
                int sp = Emitter.ceilDiv(p, chunk);
                FloatArray partial = sp > 1 ? e.scratch(weights * sp) : dw;
                e.task(Emitter.grid1D(weights * sp), (g, id) -> g.task(id, ConvKernels::depthwiseBackwardWeight, e.context(), dy, x, partial, cin, h, wd, oh, ow, k, st, pd, dl, p, chunk, sp));
                if (sp > 1) {
                    e.task(Emitter.grid1D(weights), (g, id) -> g.task(id, ReduceKernels::reduceThread, e.context(), partial, dw, 1, sp, weights, ReduceKernels.SUM, 1.0f));
                }
                return;
            }
            if (winograd(a, oh, ow)) {
                emitWinogradWeight(e, dy, x, dw, a[N], cin, h, wd, cout, oh, ow, pd);
                return;
            }
            int cog = cout / gr;
            int kg = (cin / gr) * k * k;
            int tilesN = Emitter.ceilDiv(kg, 64);
            int tilesM = Emitter.ceilDiv(cog, 64);
            int blocks = tilesN * tilesM * gr;
            int splits = Math.max(1, Math.min(Emitter.ceilDiv(WEIGHT_GROUPS, blocks), p / WEIGHT_MIN_CHUNK));
            int chunk = Emitter.ceilDiv(Emitter.ceilDiv(p, splits), 16) * 16;
            int sp = Emitter.ceilDiv(p, chunk);
            FloatArray partial = sp > 1 ? e.scratch(weights * sp) : dw;
            e.task(Emitter.blocks2D(tilesN * gr, tilesM * sp, 16, 16),
                    (g, id) -> {
                        if (PADDED) {
                            g.task(id, ConvKernels::conv2dBackwardWeightPd, e.context(), dy, x, partial, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, p, tilesN, tilesM, chunk);
                        } else {
                            g.task(id, ConvKernels::conv2dBackwardWeight, e.context(), dy, x, partial, cin, h, wd, cout, oh, ow, k, st, pd, dl, gr, p, tilesN, tilesM, chunk);
                        }
                    });
            if (sp > 1) {
                e.task(Emitter.grid1D(weights), (g, id) -> g.task(id, ReduceKernels::reduceThread, e.context(), partial, dw, 1, sp, weights, ReduceKernels.SUM, 1.0f));
            }
        }

        @Override
        public boolean cpu(Node node) {
            int[] a = node.iattr;
            return CpuKernels.conv2dBackwardWeight(node.in(0), node.in(1), node.out(0), a[N], a[CIN], a[H], a[W], a[COUT], a[OH], a[OW], a[K], a[STRIDE], a[PAD], a[DIL], a[GROUPS]);
        }

        @Override
        public void reference(Node node) {
            int[] a = node.iattr;
            FloatArray dy = (FloatArray) node.in(0).storage().host();
            FloatArray x = (FloatArray) node.in(1).storage().host();
            FloatArray dw = (FloatArray) node.out(0).storage().host();
            int cg = a[CIN] / a[GROUPS];
            int cog = a[COUT] / a[GROUPS];
            int k = a[K];
            for (int co = 0; co < a[COUT]; co++) {
                int g = co / cog;
                for (int ci = 0; ci < cg; ci++) {
                    for (int kh = 0; kh < k; kh++) {
                        for (int kw = 0; kw < k; kw++) {
                            double acc = 0;
                            for (int n = 0; n < a[N]; n++) {
                                for (int oh = 0; oh < a[OH]; oh++) {
                                    int ih = oh * a[STRIDE] - a[PAD] + kh * a[DIL];
                                    if (ih < 0 || ih >= a[H]) {
                                        continue;
                                    }
                                    for (int ow = 0; ow < a[OW]; ow++) {
                                        int iw = ow * a[STRIDE] - a[PAD] + kw * a[DIL];
                                        if (iw < 0 || iw >= a[W]) {
                                            continue;
                                        }
                                        acc += (double) dy.get(((n * a[COUT] + co) * a[OH] + oh) * a[OW] + ow) * x.get(((n * a[CIN] + g * cg + ci) * a[H] + ih) * a[W] + iw);
                                    }
                                }
                            }
                            dw.set(((co * cg + ci) * k + kh) * k + kw, (float) acc);
                        }
                    }
                }
            }
        }
    }
}
