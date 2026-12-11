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
}
