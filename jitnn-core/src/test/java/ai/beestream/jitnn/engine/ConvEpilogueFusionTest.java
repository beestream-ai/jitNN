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
 * Convolution bias/ReLU epilogue fusion and uneven SAME padding (ops.Fusion, F.conv, F.pool) on the
 * cpu backend (which records and rewrites traces as the device does): the nodes left and their values against the unfused reference.
 */
class ConvEpilogueFusionTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void rewritesAndValuesOnTheCpuBackend() {
        ConvEpilogueCases.check(Backend.CPU);
    }
}
