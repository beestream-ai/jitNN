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
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

class RunningPlansTest {

    @Test
    void oneSlotUploadsWithThreeToFiveSlots() {
        assertEquals(0, RunningPlans.limit(null, 1));
        assertEquals(0, RunningPlans.limit(null, 2));
        assertEquals(2, RunningPlans.limit(null, 3));
        assertEquals(3, RunningPlans.limit(null, 4));
        assertEquals(4, RunningPlans.limit(null, 5));
        assertEquals(0, RunningPlans.limit(null, 6));
    }

    @Test
    void aSetLimitWins() {
        assertEquals(0, RunningPlans.limit(0, 4));
        assertEquals(1, RunningPlans.limit(1, 2));
        assertEquals(2, RunningPlans.limit(2, 4));
        assertEquals(0, RunningPlans.limit(-1, 4), "no limit");
        assertEquals(0, RunningPlans.limit(4, 4), "as many as slots is no limit");
    }

    @Test
    void neverMoreThanTheLimitAndAsManyAsTheLimit() throws Exception {
        RunningPlans plans = new RunningPlans(3);
        AtomicInteger running = new AtomicInteger();
        AtomicInteger most = new AtomicInteger();
        CountDownLatch three = new CountDownLatch(3);
        try (ExecutorService pool = Executors.newFixedThreadPool(8)) {
            List<Future<?>> done = new ArrayList<>();
            for (int t = 0; t < 8; t++) {
                done.add(pool.submit(() -> {
                    for (int i = 0; i < 200; i++) {
                        plans.run("gpu", () -> {
                            most.accumulateAndGet(running.incrementAndGet(), Math::max);
                            three.countDown();
                            try {
                                // the first ones stay until three are running
                                three.await();
                            } catch (InterruptedException e) {
                                throw new IllegalStateException(e);
                            }
                            Thread.yield();
                            return running.decrementAndGet();
                        });
                    }
                }));
            }
            for (Future<?> f : done) {
                f.get();
            }
        }
        assertEquals(3, most.get());
    }

    /** Ranks on different devices wait for each other inside their plans. */
    @Test
    void devicesDoNotWaitForEachOther() {
        RunningPlans plans = new RunningPlans(1);
        CyclicBarrier both = new CyclicBarrier(2);
        assertTimeoutPreemptively(Duration.ofSeconds(20), () -> {
            try (ExecutorService pool = Executors.newFixedThreadPool(2)) {
                List<Future<Integer>> done = new ArrayList<>();
                for (String device : List.of("0:0", "0:1")) {
                    done.add(pool.submit(() -> plans.run(device, () -> {
                        try {
                            return both.await();
                        } catch (Exception e) {
                            throw new IllegalStateException(e);
                        }
                    })));
                }
                for (Future<Integer> f : done) {
                    f.get();
                }
            }
        });
    }

    @Test
    void aFailedPlanMakesRoomForTheNext() {
        RunningPlans plans = new RunningPlans(1);
        for (int i = 0; i < 3; i++) {
            assertThrows(IllegalStateException.class, () -> plans.run("gpu", () -> {
                throw new IllegalStateException("failed plan");
            }));
        }
        assertEquals(7, assertTimeoutPreemptively(Duration.ofSeconds(20), () -> plans.run("gpu", () -> 7)));
    }
}
