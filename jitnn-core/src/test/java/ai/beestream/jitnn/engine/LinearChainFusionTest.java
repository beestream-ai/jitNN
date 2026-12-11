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
package ai.beestream.jitnn.engine;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;

/**
 * Linear-layer epilogue and permutation fusion (ops.Fusion) on the cpu backend, which runs the same
 * rewrite: the nodes left for transformer-shaped traces, and their values against the reference.
 */
class LinearChainFusionTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void rewritesAndValuesOnTheCpuBackend() {
        LinearChainCases.check(Backend.CPU);
    }

    @Test
    void anotherWriterOfTheLayerOutputKeepsTheBias() {
        LinearChainCases.checkOtherWriter(Backend.CPU);
    }
}
