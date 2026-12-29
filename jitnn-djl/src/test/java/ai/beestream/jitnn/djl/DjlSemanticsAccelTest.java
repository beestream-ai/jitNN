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

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Nested;

/** The DJL semantics tests (DjlEngineTest, DjlEdgeCaseTest) on a TornadoVM device. */
class DjlSemanticsAccelTest {

    private static Backend before;

    @BeforeAll
    static void onDevice() {
        before = JitnnRuntime.backend();
        JitnnRuntime.setBackend(Backend.TORNADO);
    }

    @AfterAll
    static void restore() {
        JitnnRuntime.reset();
        JitnnRuntime.setBackend(before);
    }

    @Nested
    class Engine extends DjlEngineTest {
    }

    @Nested
    class EdgeCases extends DjlEdgeCaseTest {
    }
}
