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

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** Which FP32 products take the batch-one GEMV kernel (MatMul.gemv). */
class GemvRuleTest {

    @Test
    void oneRowWithBStoredByOutputUnderAuto() {
        assertTrue(MatMul.gemv("auto", 1, 70, 300, 1), "linear layer at batch one");
        assertFalse(MatMul.gemv("auto", 2, 70, 300, 1), "two rows: the GEMM kernels");
        assertFalse(MatMul.gemv("auto", 1, 70, 300, 0), "B stored [K, N]: the GEMM kernels");
        assertFalse(MatMul.gemv("16", 1, 70, 300, 1), "a forced variant is kept");
        assertFalse(MatMul.gemv("gemm64pd", 1, 70, 300, 1), "a forced variant is kept");
        assertFalse(MatMul.gemv("auto", 1, 0, 300, 1), "N = 0: the old path");
        assertFalse(MatMul.gemv("auto", 1, 70, 0, 1), "K = 0: the old path");
        assertFalse(MatMul.gemv("auto", 1, 0, 0, 1), "empty product: the old path");
    }
}
