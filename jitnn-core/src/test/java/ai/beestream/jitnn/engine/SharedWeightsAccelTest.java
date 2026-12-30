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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/**
 * The plans of all concurrency slots read one device copy of a weight, and always its current
 * contents. Needs {@code -Djitnn.test.extra=-Djitnn.concurrency=4}; the eviction test needs
 * {@code -Djitnn.cudaGraph=false} as well on CUDA.
 */
class SharedWeightsAccelTest {

    private static final int THREADS = 4;
    private static final int N = 512;

    private final ExecutorService pool = Executors.newFixedThreadPool(THREADS);

    @BeforeEach
    void sharing() {
        JitnnRuntime.with(Backend.TORNADO, () -> {
            Assumptions.assumeTrue(TornadoExecutor.SLOTS >= THREADS);
            return null;
        });
    }

    @AfterEach
    void release() {
        pool.shutdownNow();
        JitnnRuntime.reset();
    }

    private static float[] filled(int n, float v) {
        float[] a = new float[n];
        Arrays.fill(a, v);
        return a;
    }

    /** x + w for a constant x: every element is the same, unless the weight changed under the plan. */
    private static float forward(Tensor w, float x) {
        try (Tensor y = Grad.inference(() -> Tensor.of(filled(N * N, x), N, N).add(w))) {
            float[] v = y.toFloatArray();
            for (int i = 1; i < v.length; i++) {
                if (v[i] != v[0]) {
                    assertEquals(v[0], v[i], "element " + i + ": two versions of the weight in one result");
                }
            }
            return v[0];
        }
    }

    private static float plusOne(Tensor w, int n) {
        return Grad.inference(() -> Tensor.of(filled(n * n, 1), n, n).add(w)).toFloatArray()[0];
    }

    private interface Body {
        void run(int thread) throws Exception;
    }

    /** Runs {@code body} on all threads at once, each on a slot of its own. */
    private void together(Body body) throws Exception {
        CyclicBarrier start = new CyclicBarrier(THREADS);
        List<Future<?>> done = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            int thread = t;
            done.add(pool.submit(() -> JitnnRuntime.with(Backend.TORNADO, () -> {
                try {
                    start.await();
                    body.run(thread);
                    return null;
                } catch (Exception e) {
                    throw new IllegalStateException(e);
                }
            })));
        }
        for (Future<?> f : done) {
            f.get();
        }
    }

    /** {plans bound to the weight, device copies of it they use}. */
    private static int[] plans(Tensor w) {
        Storage s = w.storage();
        int all = 0;
        int own = 0;
        java.util.Set<SharedWeights.Holder> holders = new java.util.HashSet<>();
        Storage.LOCK.lock();
        try {
            for (CompiledTrace ct : PlanCache.CACHE.values()) {
                for (int i = 0; i < ct.bound.length; i++) {
                    if (ct.bound[i] == s) {
                        all++;
                        if (SharedWeights.shared(ct, i)) {
                            holders.add(ct.sharedFrom[i]);
                        } else {
                            own++;
                        }
                    }
                }
            }
        } finally {
            Storage.LOCK.unlock();
        }
        return new int[] { all, own + holders.size() };
    }

    @Test
    void firstRequestsAtOnceMakeOneCopy() throws Exception {
        Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 3), N, N));
        together(t -> {
            for (int r = 0; r < 20; r++) {
                assertEquals(3f + 100 * t + r, forward(w, 100 * t + r));
            }
        });
        Assumptions.assumeTrue(JitnnConfig.current().get(JitnnConfig.SHARE_WEIGHTS));
        int[] plans = plans(w);
        assertEquals(THREADS, plans[0], "a plan per slot");
        assertEquals(1, plans[1], "device copies of the weight");
    }

    @Test
    void aModelOfManyWeightsIsShared() throws Exception {
        int weights = 150;
        Tensor[] w = new Tensor[weights];
        for (int k = 0; k < weights; k++) {
            w[k] = Tensor.persistent(Tensor.of(filled(64, k), 64));
        }
        together(t -> {
            for (int r = 0; r < 5; r++) {
                float x = r + t;
                try (Tensor y = Grad.inference(() -> {
                    Tensor sum = Tensor.of(filled(64, x), 64);
                    for (Tensor weight : w) {
                        sum = sum.add(weight);
                    }
                    return sum;
                })) {
                    assertEquals(x + weights * (weights - 1) / 2f, y.toFloatArray()[63]);
                }
            }
        });
        Assumptions.assumeTrue(JitnnConfig.current().get(JitnnConfig.SHARE_WEIGHTS));
        assertEquals(1, plans(w[weights - 1])[1], "device copies of the last weight");
    }

    @Test
    void hostUpdatesBetweenRequestsReachEverySlot() throws Exception {
        Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 0), N, N));
        for (int v = 1; v <= 10; v++) {
            w.copyFrom(filled(N * N, v));
            float version = v;
            together(t -> assertEquals(version + t, forward(w, t)));
        }
    }

    /** One thread's plans write the weight while the others read it: a result never predates an update finished before its request. */
    @Test
    void updatesByAPlanReachEverySlotWhole() throws Exception {
        Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 0), N, N));
        AtomicInteger finished = new AtomicInteger();
        AtomicBoolean stop = new AtomicBoolean();
        int versions = 60;
        together(t -> {
            if (t == 0) {
                try {
                    for (int v = 1; v <= versions; v++) {
                        w.assign(Tensor.of(filled(N * N, v), N, N).mul(1));
                        JitnnRuntime.sync();
                        finished.set(v);
                        Thread.sleep(3);
                    }
                } finally {
                    stop.set(true);
                }
                return;
            }
            while (!stop.get()) {
                int before = finished.get();
                float seen = forward(w, 0);
                assertTrue(seen >= before && seen <= versions, "read version " + seen + " after version " + before + " was written");
            }
        });
        together(t -> assertEquals((float) versions, forward(w, 0)));
    }

    @Test
    void plansOfManyWeightsAreEvictedWhileOthersRun() throws Exception {
        // closing a plan while another thread captures a CUDA graph fails the capture, with or without shared weights
        Assumptions.assumeFalse(TornadoExecutor.CUDA_GRAPH && JitnnRuntime.with(Backend.TORNADO, Devices::backend) == uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA);
        int limit = TornadoExecutor.CACHE_SMALL;
        TornadoExecutor.CACHE_SMALL = 3;
        try {
            int weights = 20;
            Tensor[] w = new Tensor[weights];
            for (int k = 0; k < weights; k++) {
                w[k] = Tensor.persistent(Tensor.of(filled(16 + k, k), 16 + k));
            }
            together(t -> {
                for (int r = 0; r < 60; r++) {
                    int k = (r * (2 * t + 1) + t) % weights;
                    try (Tensor y = Grad.inference(() -> Tensor.of(filled(16 + k, 0.5f), 16 + k).add(w[k]))) {
                        assertEquals(k + 0.5f, y.toFloatArray()[15 + k]);
                    }
                }
            });
        } finally {
            TornadoExecutor.CACHE_SMALL = limit;
        }
    }

    @Test
    void aPlanThatCarriesValuesOutlivesTheOneItReplaces() {
        Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 2), N, N));
        JitnnRuntime.with(Backend.TORNADO, () -> {
            long compiles = JitnnRuntime.planStats()[0];
            Tensor acc = Tensor.of(filled(N * N, 1), N, N);
            for (int r = 0; r < 12; r++) {
                acc = acc.add(w);
                JitnnRuntime.sync();
            }
            assertEquals(25f, acc.toFloatArray()[N * N - 1]);
            assertEquals(2, JitnnRuntime.planStats()[0] - compiles, "plans compiled: the first one and the one that carries the sum");
            return null;
        });
    }

    @Test
    void plansOfReleasedWeightsServeTheNextOnes() throws Exception {
        Tensor first = Tensor.persistent(Tensor.of(filled(N * N, 5), N, N));
        together(t -> assertEquals(5f + t, forward(first, t)));
        long compiles = JitnnRuntime.planStats()[0];
        Tensor previous = first;
        for (int model = 1; model <= 5; model++) {
            previous.storage().release();
            Tensor next = Tensor.persistent(Tensor.of(filled(N * N, 5 + 10 * model), N, N));
            float weight = 5 + 10 * model;
            together(t -> {
                for (int r = 0; r < 5; r++) {
                    assertEquals(weight + t + r, forward(next, t + r));
                }
            });
            previous = next;
        }
        assertEquals(compiles, JitnnRuntime.planStats()[0], "plans compiled for the later weights");
    }

    @Test
    void resetClosesPlansAndTheirWeights() throws Exception {
        Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 7), N, N));
        for (int round = 0; round < 3; round++) {
            together(t -> assertEquals(7f + t, forward(w, t)));
            JitnnRuntime.reset();
            assertEquals(0, plans(w)[0]);
            assertTrue(w.storage().deviceCopies == null || w.storage().deviceCopies.isEmpty(), "the device copy is freed with the last plan that reads it");
        }
    }

    /** A plan is replaced by one that carries values, while other slots start plans that read the same weights. */
    @Test
    void requestsGoOnWhileAPlanIsReplaced() throws Exception {
        for (int round = 0; round < 15; round++) {
            Tensor w = Tensor.persistent(Tensor.of(filled(N * N, 2), N, N));
            CountDownLatch first = new CountDownLatch(1);
            CountDownLatch served = new CountDownLatch(THREADS - 1);
            AtomicBoolean stop = new AtomicBoolean();
            together(t -> {
                if (t == 0) {
                    try {
                        Tensor acc = Tensor.of(filled(N * N, 1), N, N).add(w);
                        JitnnRuntime.sync();
                        first.countDown();
                        served.await(20, TimeUnit.SECONDS);
                        for (int r = 0; r < 8; r++) {
                            acc = acc.add(w);
                            JitnnRuntime.sync();
                        }
                        assertEquals(19f, acc.toFloatArray()[0]);
                    } finally {
                        first.countDown();
                        stop.set(true);
                    }
                    return;
                }
                first.await();
                do {
                    float[] y = Grad.inference(() -> Tensor.of(filled(N * N, t), N, N).matmul(w)).toFloatArray();
                    assertEquals(t * 2f * N, y[0]);
                    served.countDown();
                } while (!stop.get());
            });
            JitnnRuntime.reset();
        }
    }

    /** Updates of one weight go through while other slots keep reading another weight of the same holder. */
    @Test
    void anUpdateIsNotKeptWaitingByReadersOfOtherWeights() throws Exception {
        // the readers do next to no work on the host, so that on a fast GPU too one of them is always running
        int n = 2048;
        Tensor a = Tensor.persistent(Tensor.of(filled(n * n, 1), n, n));
        Tensor b = Tensor.persistent(Tensor.of(filled(n * n, 1), n, n));
        // the first plan reads both, so one holder has both
        JitnnRuntime.with(Backend.TORNADO, () -> Grad.inference(() -> Tensor.of(filled(n * n, 1), n, n).add(a).add(b)).toFloatArray());
        CyclicBarrier warm = new CyclicBarrier(THREADS);
        AtomicBoolean updated = new AtomicBoolean();
        AtomicInteger gaveUp = new AtomicInteger();
        together(t -> {
            if (t == 0) {
                assertEquals(2f, plusOne(a, n));
                warm.await();
                Thread.sleep(100);
                for (int v = 2; v <= 6 && gaveUp.get() == 0; v++) {
                    a.copyFrom(filled(n * n, v));
                    assertEquals(v + 1f, plusOne(a, n));
                }
                updated.set(true);
                return;
            }
            long end = 0;
            while (!updated.get()) {
                Grad.inference(() -> {
                    Tensor x = b;
                    for (int i = 0; i < 12; i++) {
                        x = x.matmul(b).mul(1f / n);
                    }
                    return x.sum();
                }).toFloatArray();
                if (end == 0) {
                    warm.await();
                    end = System.nanoTime() + 10_000_000_000L;
                } else if (System.nanoTime() > end) {
                    gaveUp.incrementAndGet();
                    return;
                }
            }
        });
        assertEquals(0, gaveUp.get(), "the update waited until the other requests stopped");
    }

    /** Two slots keep updating a weight each while the others read a third one of the same holder: all of them go on. */
    @Test
    void readersGoOnWhileOtherWeightsAreUpdated() throws Exception {
        Tensor a = Tensor.persistent(Tensor.of(filled(N * N, 0), N, N));
        Tensor b = Tensor.persistent(Tensor.of(filled(N * N, 0), N, N));
        Tensor c = Tensor.persistent(Tensor.of(filled(N * N, 5), N, N));
        JitnnRuntime.with(Backend.TORNADO, () -> Grad.inference(() -> Tensor.of(filled(N * N, 1), N, N).add(a).add(b).add(c)).toFloatArray());
        CountDownLatch done = new CountDownLatch(THREADS);
        long end = System.nanoTime() + 60_000_000_000L;
        together(t -> {
            Tensor w = t == 0 ? a : t == 1 ? b : c;
            for (int r = 1; done.getCount() > 0; r++) {
                if (t < 2) {
                    w.copyFrom(filled(N * N, r));
                }
                assertEquals(t < 2 ? r + 1f : 6f, forward(w, 1));
                if (r == 50) {
                    done.countDown();
                }
                assertTrue(System.nanoTime() < end, "thread " + t + " ran " + r + " requests; " + done.getCount() + " threads did not run 50");
            }
        });
    }
}
