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
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Threads that run requests while another overwrites the weight they read ({@link Tensor#copyFrom}). */
final class HostUpdates {

    private static final int THREADS = 4;
    private static final int N = 1024;

    private HostUpdates() {
    }

    private static float[] filled(float v) {
        float[] a = new float[N * N];
        Arrays.fill(a, v);
        return a;
    }

    /** x + w for x = 0: every element is the weight's, so all are the same. */
    private static float forward(Tensor w) {
        try (Tensor y = Grad.inference(() -> Tensor.of(filled(0), N, N).add(w))) {
            float[] v = y.toFloatArray();
            for (int i = 1; i < v.length; i++) {
                if (v[i] != v[0]) {
                    assertEquals(v[0], v[i], "element " + i + ": two versions of the weight in one result");
                }
            }
            return v[0];
        }
    }

    /**
     * A request sees one version of the weight, no older than the last update finished before it
     * began; {@code rounds} times with a new weight, so with plans on their first run too. Updates go
     * on until every other thread has run {@code requests} requests.
     */
    static void check(Backend backend, int rounds, int requests) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(THREADS);
        try {
            for (int round = 0; round < rounds; round++) {
                Tensor w = JitnnRuntime.with(backend, () -> Tensor.persistent(Tensor.of(filled(0), N, N)));
                AtomicInteger finished = new AtomicInteger();
                AtomicInteger begun = new AtomicInteger();
                AtomicBoolean failed = new AtomicBoolean();
                CountDownLatch reading = new CountDownLatch(THREADS - 1);
                CyclicBarrier start = new CyclicBarrier(THREADS);
                List<Future<?>> done = new ArrayList<>();
                for (int t = 0; t < THREADS; t++) {
                    boolean writer = t == 0;
                    done.add(pool.submit(() -> JitnnRuntime.with(backend, () -> {
                        try {
                            start.await();
                            if (writer) {
                                while (reading.getCount() > 0 && !failed.get()) {
                                    float[] next = filled(begun.incrementAndGet());
                                    w.copyFrom(next);
                                    finished.incrementAndGet();
                                }
                                return null;
                            }
                            for (int r = 0; r < requests; r++) {
                                int before = finished.get();
                                float seen = forward(w);
                                int after = begun.get();
                                assertTrue(seen >= before && seen <= after, "read version " + seen + ", not one of " + before + " to " + after);
                            }
                            return null;
                        } catch (Throwable e) {
                            failed.set(true);
                            throw new IllegalStateException(e);
                        } finally {
                            reading.countDown();
                        }
                    })));
                }
                for (Future<?> f : done) {
                    f.get();
                }
                for (int t = 0; t < THREADS; t++) {
                    pool.submit(() -> JitnnRuntime.with(backend, () -> {
                        assertEquals((float) finished.get(), forward(w), "the last update");
                        return null;
                    })).get();
                }
            }
        } finally {
            pool.shutdownNow();
            JitnnRuntime.reset();
        }
    }
}
