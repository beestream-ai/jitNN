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

import static org.junit.jupiter.api.Assertions.assertFalse;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Plans freed after an out-of-memory error while a run on another device records a CUDA graph. */
class PlanFreeingAccelTest {

    /** The other device's run waits for this device's rank, as in a collective: this device must not wait for it. */
    @Test
    void freeingPlansDoesNotWaitForAnotherDevice() throws Exception {
        CountDownLatch recording = new CountDownLatch(1);
        CountDownLatch joined = new CountDownLatch(1);
        AtomicBoolean gaveUp = new AtomicBoolean();
        Thread other = new Thread(() -> {
            Devices.set("other");
            Storage.LOCK.lock();
            try {
                PlanCache.captureBegins();
            } finally {
                Storage.LOCK.unlock();
            }
            recording.countDown();
            try {
                gaveUp.set(!joined.await(5, TimeUnit.SECONDS));
            } catch (InterruptedException e) {
                gaveUp.set(true);
            }
            Storage.LOCK.lock();
            try {
                PlanCache.captureEnded();
                Storage.WRITTEN.signalAll();
            } finally {
                Storage.LOCK.unlock();
            }
        });
        JitnnRuntime.with(Backend.TORNADO, () -> {
            // a plan to free
            Tensor.of(new float[] { 1, 2 }, 2).add(Tensor.of(new float[] { 3, 4 }, 2)).toFloatArray();
            other.start();
            try {
                recording.await();
            } catch (InterruptedException e) {
                throw new IllegalStateException(e);
            }
            Storage.LOCK.lock();
            try {
                PlanCache.evictAllExcept(null);
            } finally {
                Storage.LOCK.unlock();
            }
            joined.countDown();
            return null;
        });
        other.join();
        assertFalse(gaveUp.get(), "waited for a run that waits for this device");
    }
}
