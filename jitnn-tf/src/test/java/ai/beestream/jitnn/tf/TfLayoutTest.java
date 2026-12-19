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
package ai.beestream.jitnn.tf;

import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;

/** NCHW copies of NHWC tensors ({@code jitnn.tf.layout}) on the reference and cpu backends: same outputs, fewer transposes. */
class TfLayoutTest {

    @TempDir
    Path dir;

    @Test
    void sameOutputsOnTheReference() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            try {
                TfLayoutCase.check(dir, 1e-5);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
            return null;
        });
    }

    @Test
    void onlyTheRequestedOutput() {
        JitnnRuntime.with(Backend.REFERENCE, () -> {
            try {
                TfLayoutCase.checkOutputs(dir, 1e-5);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
            return null;
        });
    }

    @Test
    void sameOutputsOnTheCpuBackend() {
        JitnnRuntime.with(Backend.CPU, () -> {
            try {
                TfLayoutCase.check(dir, 1e-5);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
            return null;
        });
    }
}
