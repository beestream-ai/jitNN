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

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/** The written-out LayerNorm and Where-masked attention rewrites ({@link RewriteCases}) on the device: fused attention and row-norm kernels. */
class OnnxRewriteAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void rewrittenBlocksMatchTheWrittenOutGraphOnTheDevice() {
        RewriteCases.check(Backend.TORNADO, 1e-5);
    }

    /** Gemm with its weight stored [K, N] runs as a linear layer, and the forms a linear layer does not cover still run. */
    @Test
    void gemmWithAConstantWeightOnTheDevice() {
        RewriteCases.checkGemm(Backend.TORNADO, 1e-5);
    }

    /** A half session on the non-fused attention path: a fully masked row returns mean(v), partially masked rows softmax over the kept keys. */
    @Test
    void halfFallbackAttentionAveragesVInFullyMaskedRowsOnTheDevice() {
        RewriteCases.checkHalfFallbackMasked(Backend.TORNADO, 1e-2);
    }

    /** The rewrite's MASK_VALUE through the FP16 tensor-core attention kernel (FP32 with {@code jitnn.tf32Attention=on}): a fully masked row still averages v. */
    @Test
    void fullyMaskedRowsAverageVWithTf32Attention() {
        org.junit.jupiter.api.Assumptions.assumeTrue(JitnnRuntime.onCuda(), "the TF32 attention path is the CUDA tensor-core kernel");
        String before = JitnnConfig.current().get(JitnnConfig.TF32_ATTENTION);
        JitnnConfig.change(JitnnConfig.TF32_ATTENTION, "on");
        try {
            JitnnRuntime.reset();
            // q, k and v are rounded to FP16 in that kernel: about 1e-3 relative
            RewriteCases.checkFullyMaskedMean(Backend.TORNADO, 5e-3);
        } finally {
            JitnnConfig.change(JitnnConfig.TF32_ATTENTION, before);
            JitnnRuntime.reset();
        }
    }
}
