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
package ai.beestream.jitnn;

import static ai.beestream.jitnn.Checks.close;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/**
 * FP16 attention on the device (the tensor-core kernels on CUDA) against the FP32 host reference on
 * the same FP16-rounded inputs: head dimensions up to 128, lengths that are not multiples of the
 * tiles, causal and an additive mask. Run with {@code -Paccel-tests}.
 */
class FlashMmaAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    private static float[] attention(Backend backend, int b, int h, int t, int s, int d, boolean causal, boolean masked) {
        return JitnnRuntime.with(backend, () -> Grad.inference(() -> {
            Tensor q = Tensor.uniform(1, -1, 1, b, h, t, d).to(DType.F16);
            Tensor k = Tensor.uniform(2, -1, 1, b, h, s, d).to(DType.F16);
            Tensor v = Tensor.uniform(3, -1, 1, b, h, s, d).to(DType.F16);
            Tensor mask = null;
            if (masked) {
                float[] m = new float[t * s];
                java.util.Random r = new java.util.Random(4);
                for (int i = 0; i < m.length; i++) {
                    m[i] = r.nextInt(5) == 0 ? -1e9f : r.nextFloat() - 0.5f;
                }
                mask = Tensor.of(m, t, s);
            }
            if (backend == Backend.REFERENCE) {
                return F.scaledDotProductAttention(q.to(DType.F32), k.to(DType.F32), v.to(DType.F32), mask, causal, -1);
            }
            try (Grad.Scope ignored = Autocast.enableHalf()) {
                return F.scaledDotProductAttention(q, k, v, mask, causal, -1).to(DType.F32);
            }
        }).toFloatArray());
    }

    /** dq, dk and dv (concatenated) of sum(attention * w), on FP16-rounded inputs. */
    private static float[] gradients(Backend backend, int b, int h, int t, int s, int d, boolean causal, boolean masked) {
        return JitnnRuntime.with(backend, () -> {
            Tensor q = Tensor.uniform(1, -1, 1, b, h, t, d).to(DType.F16).to(DType.F32).requiresGrad(true);
            Tensor k = Tensor.uniform(2, -1, 1, b, h, s, d).to(DType.F16).to(DType.F32).requiresGrad(true);
            Tensor v = Tensor.uniform(3, -1, 1, b, h, s, d).to(DType.F16).to(DType.F32).requiresGrad(true);
            Tensor w = Tensor.uniform(5, -1, 1, b, h, t, d);
            Tensor mask = null;
            if (masked) {
                float[] m = new float[t * s];
                java.util.Random r = new java.util.Random(4);
                for (int i = 0; i < m.length; i++) {
                    m[i] = r.nextInt(5) == 0 ? -1e9f : r.nextFloat() - 0.5f;
                }
                mask = Tensor.of(m, t, s);
            }
            Tensor loss;
            if (backend == Backend.REFERENCE) {
                loss = F.scaledDotProductAttention(q, k, v, mask, causal, -1).mul(w).sum();
            } else {
                try (Grad.Scope ignored = Autocast.enableHalf()) {
                    loss = F.scaledDotProductAttention(q.to(DType.F16), k.to(DType.F16), v.to(DType.F16), mask, causal, -1).to(DType.F32).mul(w).sum();
                }
            }
            loss.backward();
            float[] gq = q.grad().toFloatArray();
            float[] gk = k.grad().toFloatArray();
            float[] gv = v.grad().toFloatArray();
            float[] all = new float[gq.length + gk.length + gv.length];
            System.arraycopy(gq, 0, all, 0, gq.length);
            System.arraycopy(gk, 0, all, gq.length, gk.length);
            System.arraycopy(gv, 0, all, gq.length + gk.length, gv.length);
            return all;
        });
    }

    @Test
    void gradientsMatchReference() {
        int[][] lengths = { { 1, 1 }, { 17, 17 }, { 64, 64 }, { 130, 130 }, { 37, 100 } };
        for (int d : new int[] { 8, 16, 32, 40, 64, 72, 128 }) {
            for (int[] ts : lengths) {
                for (int variant = 0; variant < 3; variant++) {
                    boolean causal = variant == 1;
                    boolean masked = variant == 2;
                    String name = "gradients d " + d + " t " + ts[0] + " s " + ts[1] + (causal ? " causal" : "") + (masked ? " mask" : "");
                    close(gradients(Backend.REFERENCE, 2, 3, ts[0], ts[1], d, causal, masked), gradients(Backend.TORNADO, 2, 3, ts[0], ts[1], d, causal, masked), 2e-2, 2e-2,
                            name);
                }
            }
        }
    }

    @Test
    void matchesReference() {
        int[][] lengths = { { 1, 1 }, { 17, 17 }, { 64, 64 }, { 130, 130 }, { 37, 100 } };
        for (int d : new int[] { 8, 16, 32, 40, 64, 72, 128 }) {
            for (int[] ts : lengths) {
                for (int variant = 0; variant < 3; variant++) {
                    boolean causal = variant == 1;
                    boolean masked = variant == 2;
                    String name = "d " + d + " t " + ts[0] + " s " + ts[1] + (causal ? " causal" : "") + (masked ? " mask" : "");
                    close(attention(Backend.REFERENCE, 2, 3, ts[0], ts[1], d, causal, masked), attention(Backend.TORNADO, 2, 3, ts[0], ts[1], d, causal, masked), 1e-2, 1e-2,
                            name);
                }
            }
        }
    }

    /** FP32 attention with {@code jitnn.tf32Attention=on} (FP16 tensor cores) against the FP32 host reference. */
    private static float[] attentionTf32(Backend backend, int b, int h, int t, int s, int d, boolean causal) {
        return JitnnRuntime.with(backend, () -> Grad.inference(() -> {
            Tensor q = Tensor.uniform(1, -1, 1, b, h, t, d);
            Tensor k = Tensor.uniform(2, -1, 1, b, h, s, d);
            Tensor v = Tensor.uniform(3, -1, 1, b, h, s, d);
            return F.scaledDotProductAttention(q, k, v, null, causal, -1);
        }).toFloatArray());
    }

    @Test
    void tf32MatchesReference() {
        org.junit.jupiter.api.Assumptions.assumeTrue(JitnnRuntime.onCuda(), "the TF32 attention path is the CUDA tensor-core kernel");
        String before = JitnnConfig.current().get(JitnnConfig.TF32_ATTENTION);
        JitnnConfig.change(JitnnConfig.TF32_ATTENTION, "on");
        try {
            JitnnRuntime.reset();
            for (int d : new int[] { 32, 64, 128 }) {
                for (int[] ts : new int[][] { { 17, 17 }, { 130, 130 }, { 37, 100 } }) {
                    for (boolean causal : new boolean[] { false, true }) {
                        String name = "tf32 d " + d + " t " + ts[0] + " s " + ts[1] + (causal ? " causal" : "");
                        // inputs rounded to FP16 (TF32's 10-bit mantissa): about 1e-3 relative
                        close(attentionTf32(Backend.REFERENCE, 2, 3, ts[0], ts[1], d, causal), attentionTf32(Backend.TORNADO, 2, 3, ts[0], ts[1], d, causal), 5e-3, 5e-3, name);
                    }
                }
            }
        } finally {
            JitnnConfig.change(JitnnConfig.TF32_ATTENTION, before);
            JitnnRuntime.reset();
        }
    }

    /**
     * Rows with every key masked at -5e37 (the ONNX attention rewrite's mask value, which must stay above
     * FlashMma's -1e38 cut-off) average v, as the softmax of equal scores does; partly masked rows are unaffected.
     */
    private static float[] maskedRows(Backend backend, boolean tf32Path, int t, int s, int d) {
        return JitnnRuntime.with(backend, () -> Grad.inference(() -> {
            Tensor q = Tensor.uniform(1, -1, 1, 1, 2, t, d);
            Tensor k = Tensor.uniform(2, -1, 1, 1, 2, s, d);
            Tensor v = Tensor.uniform(3, -1, 1, 1, 2, s, d);
            float[] m = new float[t * s];
            for (int i = 0; i < t; i++) {
                for (int j = 0; j < s; j++) {
                    boolean full = i % 3 == 0;
                    m[i * s + j] = full || j % 2 == 1 ? -5.0e37f : 0.0f;
                }
            }
            Tensor mask = Tensor.of(m, t, s);
            if (tf32Path) {
                return F.scaledDotProductAttention(q, k, v, mask, false, 0.3f);
            }
            if (backend == Backend.REFERENCE) {
                return F.scaledDotProductAttention(q.to(DType.F16).to(DType.F32), k.to(DType.F16).to(DType.F32), v.to(DType.F16).to(DType.F32), mask, false, 0.3f);
            }
            try (Grad.Scope ignored = Autocast.enableHalf()) {
                return F.scaledDotProductAttention(q.to(DType.F16), k.to(DType.F16), v.to(DType.F16), mask, false, 0.3f).to(DType.F32);
            }
        }).toFloatArray());
    }

    @Test
    void fullyMaskedRowsAverageV() {
        org.junit.jupiter.api.Assumptions.assumeTrue(JitnnRuntime.onCuda(), "the -1e38 cut-off belongs to the CUDA tensor-core kernel");
        String before = JitnnConfig.current().get(JitnnConfig.TF32_ATTENTION);
        JitnnConfig.change(JitnnConfig.TF32_ATTENTION, "on");
        try {
            JitnnRuntime.reset();
            for (int d : new int[] { 32, 64 }) {
                for (int[] ts : new int[][] { { 17, 17 }, { 37, 100 } }) {
                    String name = " d " + d + " t " + ts[0] + " s " + ts[1];
                    close(maskedRows(Backend.REFERENCE, true, ts[0], ts[1], d), maskedRows(Backend.TORNADO, true, ts[0], ts[1], d), 5e-3, 5e-3, "tf32 masked rows" + name);
                    close(maskedRows(Backend.REFERENCE, false, ts[0], ts[1], d), maskedRows(Backend.TORNADO, false, ts[0], ts[1], d), 1e-2, 1e-2, "half masked rows" + name);
                }
            }
        } finally {
            JitnnConfig.change(JitnnConfig.TF32_ATTENTION, before);
            JitnnRuntime.reset();
        }
    }
}
