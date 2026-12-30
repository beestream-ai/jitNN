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
    void plansWithLargeInputsOrWeightsAreNotSmall() {
        int n = (int) (TornadoExecutor.CACHE_SMALL_BYTES / 4) + 1024;
        for (boolean persistent : new boolean[] { false, true }) {
            JitnnRuntime.reset();
            JitnnRuntime.with(Backend.TORNADO, () -> {
                Tensor x = Tensor.of(ramp(n), n);
                // a scalar result: next to no intermediates
                (persistent ? Tensor.persistent(x) : x).sum().item();
                return null;
            });
            assertEquals(0, localPlans(true), persistent ? "a large weight" : "a large input");
            assertEquals(1, localPlans(false));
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

    /**
     * The output requested at the sync comes back with the plan's execution (jitnn.plan.results): a replay
     * makes no separate fetch for it, its values are right on every replay, and an output that was not
     * requested is still fetched on demand, with its own values.
     */
    @Test
    void requestedOutputComesBackWithTheExecution() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 1000;
            for (int r = 0; r < 4; r++) {
                float[] x = ramp(n);
                x[0] = r;
                Tensor h = Tensor.of(x, n).mul(2);
                Tensor y = h.add(1);
                long[] before = JitnnRuntime.transferStats();
                float[] yv = y.toFloatArray();
                long[] after = JitnnRuntime.transferStats();
                for (int i = 0; i < n; i++) {
                    assertEquals(2 * x[i] + 1, yv[i], 1e-6f, "replay " + r + " y " + i);
                }
                if (TornadoExecutor.RESULTS_IN_PLAN) {
                    assertEquals(before[0], after[0], "replay " + r + ": no separate fetch of the requested output");
                    assertEquals(before[6] + 1, after[6], "replay " + r + ": one output copied by the execution");
                    assertEquals(before[7] + n, after[7], "replay " + r + ": its elements");
                }
                // not requested at the sync: fetched now, from the device copy of this execution
                float[] hv = h.toFloatArray();
                assertEquals(after[0] + 1, JitnnRuntime.transferStats()[0], "replay " + r + ": h fetched on demand");
                for (int i = 0; i < n; i++) {
                    assertEquals(2 * x[i], hv[i], 1e-6f, "replay " + r + " h " + i);
                }
            }
            return null;
        });
    }

    /**
     * In a chain of task graphs, a requested output that a later graph reads again is not copied by the graph
     * that makes it (only an output final at its graph's end is): it is fetched, and both outputs are right.
     */
    @Test
    void requestedOutputOfAnEarlierGraphIsFetched() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 8;
            float[] shift = new float[n * n];
            for (int i = 0; i < n; i++) {
                shift[i * n + (i + 1) % n] = 1;
            }
            Tensor w = Tensor.of(shift, n, n);
            for (int r = 0; r < 2; r++) {
                float[] x = ramp(n * n);
                x[0] = r;
                Tensor first = Tensor.of(x, n, n).mul(2);
                Tensor y = first;
                int steps = PlanCompiler.CUDA_GRAPH_TASKS + 60;
                for (int k = 0; k < steps; k++) {
                    y = y.matmul(w);
                }
                // the last graph reads the first output again
                y = y.add(first);
                JitnnRuntime.sync(first, y);
                float[] fv = first.toFloatArray();
                float[] yv = y.toFloatArray();
                for (int row = 0; row < n; row++) {
                    for (int c = 0; c < n; c++) {
                        assertEquals(2 * x[row * n + c], fv[row * n + c], 0f, "first " + row + "," + c);
                        assertEquals(2 * x[row * n + Math.floorMod(c - steps, n)] + 2 * x[row * n + c], yv[row * n + c], 0f, "last " + row + "," + c);
                    }
                }
                CompiledTrace ct = longest();
                assertTrue(ct.graphs >= 2, "a chain of graphs: " + ct.graphs);
                if (TornadoExecutor.RESULTS_IN_PLAN) {
                    int copied = 0;
                    for (boolean b : ct.toHost) {
                        copied += b ? 1 : 0;
                    }
                    assertEquals(1, copied, "only the last output is copied by the execution");
                }
            }
            return null;
        });
    }

    /**
     * A requested output (copied to the host by its execution) keeps its own values after the next replay
     * of its plan, which writes the plan's host buffer again.
     */
    @Test
    void requestedOutputKeepsItsValuesAfterTheNextReplay() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 1000;
            float[] x1 = ramp(n);
            float[] x2 = ramp(n);
            for (int i = 0; i < n; i++) {
                x2[i] += 100;
            }
            Tensor y1 = Tensor.of(x1, n).mul(2);
            y1.toFloatArray();
            Tensor y2 = Tensor.of(x2, n).mul(2);
            float[] v2 = y2.toFloatArray();
            float[] v1 = y1.toFloatArray();
            for (int i = 0; i < n; i++) {
                assertEquals(2 * x1[i], v1[i], 0f, "y1 " + i);
                assertEquals(2 * x2[i], v2[i], 0f, "y2 " + i);
            }
            return null;
        });
    }

    /**
     * A plan compiled with y requested and replayed with only h requested (the plan key ignores what is
     * requested): y is still copied by the execution, h is fetched, and both are right.
     */
    @Test
    void replayWithAnotherRequestedOutput() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            int n = 1000;
            int plans = 0;
            for (int r = 0; r < 2; r++) {
                float[] x = ramp(n);
                x[0] = r + 7;
                Tensor h = Tensor.of(x, n).mul(2);
                Tensor y = h.add(1);
                float[] hv;
                float[] yv;
                if (r == 0) {
                    yv = y.toFloatArray();
                    hv = h.toFloatArray();
                    plans = localPlans();
                } else {
                    hv = h.toFloatArray();
                    yv = y.toFloatArray();
                    assertEquals(plans, localPlans(), "the same plan replayed");
                }
                for (int i = 0; i < n; i++) {
                    assertEquals(2 * x[i], hv[i], 0f, "replay " + r + " h " + i);
                    assertEquals(2 * x[i] + 1, yv[i], 0f, "replay " + r + " y " + i);
                }
            }
            return null;
        });
    }

    /**
     * Two threads replay one plan: a reader that has taken the host array of its requested output (as
     * Tensor.toFloatArray does just before it copies, without the lock) still finds its own values there
     * after another thread's replay, whose execution copies its output into the plan's host buffer.
     */
    @Test
    void aReaderOfARequestedOutputIsNotOverwrittenByAnotherThreadsReplay() throws Exception {
        int n = 4096;
        float[] x1 = ramp(n);
        float[] x2 = new float[n];
        for (int i = 0; i < n; i++) {
            x2[i] = 1000 + i;
        }
        Tensor[] keep = new Tensor[1];
        uk.ac.manchester.tornado.api.types.arrays.FloatArray held = JitnnRuntime.with(Backend.TORNADO, () -> {
            Tensor y = Tensor.of(x1, n).mul(2);
            keep[0] = y;
            y.toFloatArray();
            // what Tensor.toFloatArray reads from once the output is on the host
            return (uk.ac.manchester.tornado.api.types.arrays.FloatArray) y.storage().host();
        });
        java.util.concurrent.atomic.AtomicReference<Throwable> failure = new java.util.concurrent.atomic.AtomicReference<>();
        float[][] v2 = new float[1][];
        Thread replay = new Thread(() -> {
            try {
                JitnnRuntime.with(Backend.TORNADO, () -> {
                    v2[0] = Tensor.of(x2, n).mul(2).toFloatArray(); // the same plan, on another thread
                    return null;
                });
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });
        replay.start();
        replay.join();
        if (failure.get() != null) {
            throw new AssertionError(failure.get());
        }
        for (int i = 0; i < n; i++) {
            assertEquals(2 * x2[i], v2[0][i], 0f, "replay " + i);
            assertEquals(2 * x1[i], held.get(i), 0f, "the reader's array " + i);
        }
        // y leases the array it holds: collected earlier, the array could go back to the pool and be reused
        java.lang.ref.Reference.reachabilityFence(keep[0]);
    }

    /**
     * Two threads replay one plan with an output that its execution does not copy (h: only y was requested
     * when the plan was compiled), so it is fetched: a reader that has taken h's host array still finds its
     * own values there after another thread's replay fetches its h.
     */
    @Test
    void aReaderOfAFetchedOutputIsNotOverwrittenByAnotherThreadsReplay() throws Exception {
        int n = 4096;
        float[] x1 = ramp(n);
        float[] x2 = new float[n];
        for (int i = 0; i < n; i++) {
            x2[i] = 1000 + i;
        }
        Tensor[] keep = new Tensor[1];
        uk.ac.manchester.tornado.api.types.arrays.FloatArray held = JitnnRuntime.with(Backend.TORNADO, () -> {
            Tensor h = Tensor.of(x1, n).mul(2);
            Tensor y = h.add(1);
            keep[0] = h;
            y.toFloatArray(); // compiles and runs the plan with y requested
            h.toFloatArray(); // fetched
            // what Tensor.toFloatArray reads from once the output is on the host
            return (uk.ac.manchester.tornado.api.types.arrays.FloatArray) h.storage().host();
        });
        java.util.concurrent.atomic.AtomicReference<Throwable> failure = new java.util.concurrent.atomic.AtomicReference<>();
        float[][] v2 = new float[2][];
        Thread replay = new Thread(() -> {
            try {
                JitnnRuntime.with(Backend.TORNADO, () -> {
                    // the same plan, on another thread, and its h fetched as well
                    Tensor h = Tensor.of(x2, n).mul(2);
                    Tensor y = h.add(1);
                    v2[1] = y.toFloatArray();
                    v2[0] = h.toFloatArray();
                    return null;
                });
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });
        replay.start();
        replay.join();
        if (failure.get() != null) {
            throw new AssertionError(failure.get());
        }
        for (int i = 0; i < n; i++) {
            assertEquals(2 * x2[i], v2[0][i], 0f, "replay h " + i);
            assertEquals(2 * x2[i] + 1, v2[1][i], 0f, "replay y " + i);
            assertEquals(2 * x1[i], held.get(i), 0f, "the reader's array " + i);
        }
        java.lang.ref.Reference.reachabilityFence(keep[0]);
    }

    /**
     * A replay of the plan waits for another thread's fetch of the previous execution's output before
     * it rebinds the output's slot: the fetched output is then detached from the plan's buffer, and
     * the replay's data never reaches it. The fetch is held in its copy by a latch.
     */
    @Test
    void aReplayWaitsForAFetchOfThePreviousOutput() throws Exception {
        int n = 4096;
        float[] x1 = ramp(n);
        float[] x2 = new float[n];
        for (int i = 0; i < n; i++) {
            x2[i] = 1000 + i;
        }
        java.util.concurrent.CountDownLatch inFetch = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.atomic.AtomicBoolean once = new java.util.concurrent.atomic.AtomicBoolean();
        java.util.concurrent.atomic.AtomicReference<Throwable> failure = new java.util.concurrent.atomic.AtomicReference<>();
        Tensor y1 = JitnnRuntime.with(Backend.TORNADO, () -> {
            Tensor y = Tensor.of(x1, n).mul(2);
            JitnnRuntime.sync(); // the plan runs; y stays on the device
            return y;
        });
        Storage s1 = y1.storage();
        assertTrue(!s1.hostValid, "the output is on the device only");
        Tensor[] y2 = new Tensor[1];
        PlanRunner.FETCH_HOOK = () -> {
            if (once.compareAndSet(false, true)) {
                inFetch.countDown();
                try {
                    release.await();
                } catch (InterruptedException ex) {
                    Thread.currentThread().interrupt();
                }
            }
        };
        try {
            Thread reader = new Thread(() -> {
                try {
                    PlanRunner.fetch(s1);
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                }
            });
            reader.start();
            assertTrue(inFetch.await(30, java.util.concurrent.TimeUnit.SECONDS), "the fetch started");
            Thread replay = new Thread(() -> {
                try {
                    JitnnRuntime.with(Backend.TORNADO, () -> {
                        y2[0] = Tensor.of(x2, n).mul(2);
                        JitnnRuntime.sync(); // the same plan again
                        return null;
                    });
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                }
            });
            replay.start();
            // the replay waits for the fetch to finish
            long deadline = System.nanoTime() + 30_000_000_000L;
            while (true) {
                Storage.LOCK.lock();
                try {
                    if (Storage.LOCK.hasWaiters(Storage.WRITTEN)) {
                        break;
                    }
                } finally {
                    Storage.LOCK.unlock();
                }
                assertTrue(System.nanoTime() < deadline && replay.isAlive(), "the replay waits for the fetch");
                Thread.sleep(1);
            }
            release.countDown();
            reader.join();
            replay.join();
        } finally {
            release.countDown();
            PlanRunner.FETCH_HOOK = null;
        }
        if (failure.get() != null) {
            throw new AssertionError(failure.get());
        }
        JitnnRuntime.with(Backend.TORNADO, () -> {
            // the replay's output reaches the host through the plan's buffer
            float[] got2 = y2[0].toFloatArray();
            for (int i = 0; i < n; i++) {
                assertEquals(2 * x2[i], got2[i], 0f, "second output " + i);
            }
            // the first output's host copy still holds the first execution's data
            assertTrue(s1.hostValid, "the fetched output is host-valid");
            uk.ac.manchester.tornado.api.types.arrays.FloatArray host = (uk.ac.manchester.tornado.api.types.arrays.FloatArray) s1.array;
            for (int i = 0; i < n; i++) {
                assertEquals(2 * x1[i], host.get(i), 0f, "first output's host copy " + i);
            }
            float[] got1 = y1.toFloatArray();
            for (int i = 0; i < n; i++) {
                assertEquals(2 * x1[i], got1[i], 0f, "first output " + i);
            }
            return null;
        });
    }
}
