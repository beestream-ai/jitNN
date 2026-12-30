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

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

/** The FP32 GEMM kernel jitNN picks on Metal for an output shape. */
class MetalGemmTest {

    @Test
    void thinAndSmallOutputsTakeTheSmallTiles() {
        assertEquals("16", MatMul.metalGemm(16, 384, 384));
        assertEquals("16", MatMul.metalGemm(4096, 16, 384));
        assertEquals("16", MatMul.metalGemm(1, 30528, 384));
        assertEquals("16", MatMul.metalGemm(48, 64, 384));
        assertEquals("16", MatMul.metalGemm(512, 512, 8));
    }

    @Test
    void fewBlocksSplitTheReduction() {
        assertEquals("splitK", MatMul.metalGemm(128, 384, 384));
        assertEquals("splitK", MatMul.metalGemm(64, 384, 1536));
        // too short a reduction to split
        assertEquals("gemm64pd", MatMul.metalGemm(128, 384, 64));
    }

    @Test
    void manyBlocksTakeTheSimdgroupUnits() {
        assertEquals("gemm64pd", MatMul.metalGemm(512, 384, 384));
        assertEquals("simdgroup", MatMul.metalGemm(1024, 384, 384));
        assertEquals("simdgroup", MatMul.metalGemm(512, 768, 768));
        // thin, but wide enough to fill the GPU, as a vocabulary head over 24 tokens
        assertEquals("simdgroup", MatMul.metalGemm(24, 30528, 768));
        assertEquals("simdgroup", MatMul.metalGemm(24, 4096, 768));
        assertEquals("simdgroup", MatMul.metalGemm(4096, 24, 768));
        // narrower or thinner ones, or no whole multiple of 8
        assertEquals("16", MatMul.metalGemm(24, 2048, 768));
        assertEquals("16", MatMul.metalGemm(16, 30528, 768));
        assertEquals("16", MatMul.metalGemm(28, 30528, 768));
        // its 8 x 8 matrices need whole multiples of 8
        assertEquals("gemm64pd", MatMul.metalGemm(1023, 384, 384));
    }
}
