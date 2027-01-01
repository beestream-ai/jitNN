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
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

/** The written-out LayerNorm and Where-masked attention rewrites ({@link RewriteCases}) on the host backends. */
class OnnxRewriteTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void rewrittenBlocksMatchTheWrittenOutGraphOnTheReference() {
        RewriteCases.check(Backend.REFERENCE, 1e-5);
    }

    @Test
    void rewrittenBlocksMatchTheWrittenOutGraphOnTheCpu() {
        RewriteCases.check(Backend.CPU, 1e-5);
    }

    /** Gemm with its weight stored [K, N] runs as a linear layer, and the forms a linear layer does not cover still run. */
    @Test
    void gemmWithAConstantWeight() {
        RewriteCases.checkGemm(Backend.REFERENCE, 1e-5);
        RewriteCases.checkGemm(Backend.CPU, 1e-5);
    }

    /** A half session on the non-fused attention path: a fully masked row returns mean(v), partially masked rows softmax over the kept keys. */
    @Test
    void halfFallbackAttentionAveragesVInFullyMaskedRowsOnTheReference() {
        RewriteCases.checkHalfFallbackMasked(Backend.REFERENCE, 1e-2);
    }

    @Test
    void anUnshapedValueInfoHasNoDimsAndAScalarHasEmptyDims() {
        // type {tensor_type {elem_type 1}} has no shape; with an empty shape message it is a scalar
        OnnxModel.ValueInfo none = OnnxModel.valueInfo(new Proto(java.nio.ByteBuffer.wrap(new byte[] { 0x0A, 1, 'x', 0x12, 4, 0x0A, 2, 0x08, 1 })));
        OnnxModel.ValueInfo scalar = OnnxModel.valueInfo(new Proto(java.nio.ByteBuffer.wrap(new byte[] { 0x0A, 1, 'x', 0x12, 6, 0x0A, 4, 0x08, 1, 0x12, 0 })));
        org.junit.jupiter.api.Assertions.assertNull(none.dims());
        org.junit.jupiter.api.Assertions.assertEquals(0, scalar.dims().length);
    }
}
