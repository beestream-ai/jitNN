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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Large host inputs reach the device whole and in time on every run of a plan, however they are uploaded. */
class InputUploadAccelTest {

    /** 4 MiB, one element more, a whole number of upload slots, and a short last chunk. */
    private static final int[] SIZES = { 1 << 20, (1 << 20) + 1, 4 << 20, (4 << 20) + 12_345 };

    @AfterEach
    void release() {
        JitnnRuntime.reset();
    }

    /** A value that differs between runs and between neighbouring elements, exact in FP32. */
    private static float value(int run, int i) {
        return (i & 0xffff) + run * 65_536;
    }

    private static Tensor input(int n, int run, boolean offHeap) {
        if (offHeap) {
            FloatArray a = new FloatArray(n);
            for (int i = 0; i < n; i++) {
                a.set(i, value(run, i));
            }
            return Tensor.of(a, n);
        }
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = value(run, i);
        }
        return Tensor.wrap(a, n);
    }

    private static void check(int n, int run, float[] y) {
        for (int i = 0; i < n; i++) {
            if (y[i] != value(run, i) + 1) {
                assertEquals(value(run, i) + 1, y[i], "element " + i + " of " + n + ", run " + run);
            }
        }
    }

    @Test
    void everyRunSeesItsOwnInput() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            for (int n : SIZES) {
                for (int run = 0; run < 8; run++) {
                    check(n, run, input(n, run, run % 2 == 0).add(1).toFloatArray());
                }
            }
            return null;
        });
    }

    @Test
    void severalLargeInputsOfOnePlan() {
        int n = SIZES[3];
        JitnnRuntime.with(Backend.TORNADO, () -> {
            for (int run = 0; run < 6; run++) {
                float[] y = input(n, run, true).sub(input(n, 2 * run, false)).toFloatArray();
                for (int i = 0; i < n; i++) {
                    if (y[i] != -65_536f * run) {
                        assertEquals(-65_536f * run, y[i], "element " + i + ", run " + run);
                    }
                }
            }
            return null;
        });
    }

    @Test
    void threadsUploadAtOnce() throws Exception {
        int n = SIZES[3];
        try (ExecutorService pool = Executors.newFixedThreadPool(4)) {
            List<Future<?>> done = new ArrayList<>();
            for (int t = 0; t < 4; t++) {
                int first = 10 * t;
                done.add(pool.submit(() -> JitnnRuntime.with(Backend.TORNADO, () -> {
                    for (int run = first; run < first + 10; run++) {
                        check(n, run, input(n, run, true).add(1).toFloatArray());
                    }
                    return null;
                })));
            }
            for (Future<?> f : done) {
                f.get();
            }
        }
    }

    @Test
    void cudaPlansUploadLargeInputsInChunks() {
        int n = SIZES[2];
        JitnnRuntime.with(Backend.TORNADO, () -> {
            Assumptions.assumeTrue(TornadoExecutor.OVERLAP_UPLOAD_BYTES > 0 && Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA);
            check(n, 1, input(n, 1, true).add(1).toFloatArray());
            CompiledTrace ct = PlanRunner.LAST.get().get();
            assertNotNull(ct.uploads, "the plan leaves its input to CudaUpload");
            java.lang.foreign.MemorySegment from = ((FloatArray) input(n, 2, true).storage().array).getSegment();
            long uploaded = java.util.Arrays.stream(ct.uploads).filter(u -> u != null && u.upload(from, 4L * n)).count();
            assertEquals(1, uploaded, "the device address is known after the first run");
            check(n, 3, input(n, 3, true).add(1).toFloatArray());
            return null;
        });
    }
}
