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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/**
 * The TornadoVM executor's parts, through their effects: the plan cache stays within its bound,
 * a closed failed plan leaves its unread outputs readable and its trace compiles again, and a
 * remembered trace sees weights written from the host.
 */
class ExecutorAccelTest {

    @AfterEach
    void release() {
        JitnnRuntime.reset();
    }

    private static float[] ramp(int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = i * 0.5f - 3;
        }
        return a;
    }

    private static int localPlans() {
        Storage.LOCK.lock();
        try {
            return (int) PlanCache.CACHE.values().stream().filter(PlanCache::local).count();
        } finally {
            Storage.LOCK.unlock();
        }
    }

    /** This device's plans that count against {@code jitnn.plan.cache.small} ({@code small}) or {@code jitnn.plan.cache}. */
    private static int localPlans(boolean small) {
        Storage.LOCK.lock();
        try {
            return (int) PlanCache.CACHE.values().stream().filter(c -> PlanCache.local(c) && PlanCache.small(c) == small).count();
        } finally {
            Storage.LOCK.unlock();
        }
    }

    private static void smallPlans(int limit, long bytes) {
        Storage.LOCK.lock();
        try {
            TornadoExecutor.CACHE_SMALL = limit;
            TornadoExecutor.CACHE_SMALL_BYTES = bytes;
        } finally {
            Storage.LOCK.unlock();
        }
    }

    /** Runs {@code count} element-wise traces of new sizes (a new plan each) and checks the bounds after each. */
    private static void newPlans(int count, Runnable check) {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            for (int k = 1; k <= count; k++) {
                int n = 64 * k; // a new size every time: a new plan
                float[] x = ramp(n);
                float[] y = Tensor.of(x, n).mul(2).add(1).toFloatArray();
                for (int i = 0; i < n; i++) {
                    assertEquals(2 * x[i] + 1, y[i], 1e-6f);
                }
                check.run();
            }
            return null;
        });
    }

    @Test
    void planCacheStaysWithinItsBound() {
        // jitnn.plan.cache bounds the plans that are not small. These plans have a few KB of intermediates,
        // so the small plans' threshold is set below zero: every plan counts against jitnn.plan.cache
        int limit = Math.max(TornadoExecutor.CACHE_SIZE, PlanCache.RESERVED.get()) * TornadoExecutor.SLOTS;
        int smallLimit = TornadoExecutor.CACHE_SMALL;
        long smallBytes = TornadoExecutor.CACHE_SMALL_BYTES;
        JitnnRuntime.reset();
        smallPlans(smallLimit, -1);
        try {
            newPlans(3 * TornadoExecutor.CACHE_SIZE, () -> assertTrue(localPlans() <= limit, "plans " + localPlans() + " over the bound " + limit));
        } finally {
            smallPlans(smallLimit, smallBytes);
        }
    }

    @Test
    void smallPlansStayWithinTheirOwnBound() {
        int limit = Math.max(TornadoExecutor.CACHE_SIZE, PlanCache.RESERVED.get()) * TornadoExecutor.SLOTS;
        int smallLimit = TornadoExecutor.CACHE_SMALL;
        long smallBytes = TornadoExecutor.CACHE_SMALL_BYTES;
        // small plans do not count against jitnn.plan.cache: more of them than its bound are kept
        JitnnRuntime.reset();
        newPlans(limit + 1, () -> assertEquals(0, localPlans(false), "no plan here is large"));
        assertTrue(localPlans(true) > limit, "small plans " + localPlans(true) + " were evicted under jitnn.plan.cache " + limit);
        // and they stay within jitnn.plan.cache.small (lowered to 4 so that the test compiles few plans)
        int lowered = 4 * TornadoExecutor.SLOTS;
        JitnnRuntime.reset();
        smallPlans(4, smallBytes);
        try {
            newPlans(3 * lowered, () -> assertTrue(localPlans(true) <= lowered, "small plans " + localPlans(true) + " over the bound " + lowered));
            assertEquals(lowered, localPlans(true), "the small plans' bound was reached");
        } finally {
            smallPlans(smallLimit, smallBytes);
        }
    }

    @Test
    void closingAFailedPlanKeepsItsOutputsAndTheTraceCompilesAgain() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 1000;
            float[] x = ramp(n);
            Tensor y = Tensor.of(x, n).mul(3);
            float sum = y.sum().item(); // runs the plan; y itself is not read yet
            CompiledTrace ct;
            Storage.LOCK.lock();
            try {
                ct = PlanCache.CACHE.values().stream().filter(c -> c.bound != null && java.util.Arrays.asList(c.bound).contains(y.storage())).findFirst().orElseThrow();
                PlanCache.CACHE.remove(ct.key);
                PlanRecovery.closeFailed(ct);
            } finally {
                Storage.LOCK.unlock();
            }
            assertTrue(ct.closed);
            assertTrue(!y.storage().validOn.contains(ct));
            float[] expect = new float[n];
            double s = 0;
            for (int i = 0; i < n; i++) {
                expect[i] = 3 * x[i];
                s += expect[i];
            }
            assertArrayEquals(expect, y.toFloatArray(), 1e-6f); // saved to the host when the plan closed
            assertEquals(s, sum, 1e-3);
            long compiles = Telemetry.compiles;
            float again = Tensor.of(x, n).mul(3).sum().item();
            assertEquals(sum, again, 1e-3);
            assertTrue(Telemetry.compiles > compiles, "the closed plan's trace compiled again");
            return null;
        });
    }

    @Test
    void rememberedTraceSeesHostWrittenWeights() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 256;
            Tensor w = Tensor.persistent(Tensor.of(ramp(n), n));
            float[] x = new float[n];
            java.util.Arrays.fill(x, 1);
            float first = 0;
            for (int i = 0; i < 4; i++) { // the third and later runs replay the remembered plan
                first = Tensor.of(x, n).mul(w).sum().item();
            }
            float[] doubled = ramp(n);
            for (int i = 0; i < n; i++) {
                doubled[i] *= 2;
            }
            w.copyFrom(doubled);
            float second = Tensor.of(x, n).mul(w).sum().item();
            assertEquals(2 * first, second, 1e-2f);
            w.release();
            return null;
        });
    }

    /** The compiled plan with the most tasks (the long trace a test just ran). */
    private static CompiledTrace longest() {
        Storage.LOCK.lock();
        try {
            return PlanCache.CACHE.values().stream().max(java.util.Comparator.comparingInt(c -> c.tasks)).orElseThrow();
        } finally {
            Storage.LOCK.unlock();
        }
    }

    /** {@code steps} products with a cyclic shift matrix (one task each or more): exact in FP32. */
    private static void shiftChain(int steps) {
        int n = 8;
        float[] shift = new float[n * n];
        for (int i = 0; i < n; i++) {
            shift[i * n + (i + 1) % n] = 1;
        }
        float[] x = ramp(n * n);
        Tensor w = Tensor.of(shift, n, n);
        Tensor y = Tensor.of(x, n, n);
        for (int k = 0; k < steps; k++) {
            y = y.matmul(w);
        }
        float[] got = y.toFloatArray();
        // (x S^k)[r][c] = x[r][(c - k) mod n]
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < n; c++) {
                assertEquals(x[r * n + Math.floorMod(c - steps, n)], got[r * n + c], 0f, "row " + r + " column " + c);
            }
        }
    }

    private static boolean cudaGraphs() {
        return !TornadoExecutor.MAX_TASKS_SET && TornadoExecutor.CUDA_GRAPH
                && Devices.backend() == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA;
    }

    @Test
    void traceOverFortyTasksIsOneGraphOnCuda() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            shiftChain(60);
            CompiledTrace ct = longest();
            assertTrue(ct.tasks > TornadoExecutor.MAX_TASKS && ct.tasks <= PlanCompiler.CUDA_GRAPH_TASKS, "tasks " + ct.tasks);
            if (cudaGraphs()) {
                assertEquals(1, ct.graphs, "one CUDA graph launch for " + ct.tasks + " tasks");
            } else {
                assertTrue(ct.graphs >= 2, "a chain of " + TornadoExecutor.MAX_TASKS + "-task graphs: " + ct.graphs);
            }
            return null;
        });
    }

    @Test
    void traceOverTheGraphLimitIsAChainAndStaysCorrect() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            shiftChain(PlanCompiler.CUDA_GRAPH_TASKS + 60);
            CompiledTrace ct = longest();
            assertTrue(ct.tasks > PlanCompiler.CUDA_GRAPH_TASKS, "tasks " + ct.tasks);
            assertTrue(ct.graphs >= 2, "a chain of graphs: " + ct.graphs);
            return null;
        });
    }
}
