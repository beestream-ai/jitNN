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

import ai.beestream.jitnn.Tensor;

/** Test hooks that put a plan output in the states another thread's plan execution leaves it in. */
public final class StorageRaceHooks {

    private StorageRaceHooks() {
    }

    /** Marks the plan that computed {@code t} busy (as while it runs or is fetched from), or idle again. */
    public static void setBusy(Tensor t, boolean busy) {
        Storage.LOCK.lock();
        try {
            t.storage().boundTrace.busy = busy;
            if (!busy) {
                Storage.WRITTEN.signalAll();
            }
        } finally {
            Storage.LOCK.unlock();
        }
    }

    /** Waits until a thread waits for a plan to become idle. */
    public static void awaitWaiter() throws InterruptedException {
        long end = System.nanoTime() + 10_000_000_000L;
        while (System.nanoTime() < end) {
            Storage.LOCK.lock();
            try {
                if (Storage.LOCK.hasWaiters(Storage.WRITTEN)) {
                    return;
                }
            } finally {
                Storage.LOCK.unlock();
            }
            Thread.sleep(1);
        }
        throw new IllegalStateException("no thread waits for a plan");
    }

    /**
     * Does to {@code t} what a later execution of its plan does to an output not on the host (PlanRunner.execute
     * rebinds the slot and the output goes stale), then marks the plan idle.
     */
    public static void rebind(Tensor t) {
        Storage.LOCK.lock();
        try {
            Storage s = t.storage();
            CompiledTrace ct = s.boundTrace;
            ct.bound[PlanRunner.indexOf(ct, s)] = null;
            s.stale = true;
            s.boundTrace = null;
            ct.busy = false;
            Storage.WRITTEN.signalAll();
        } finally {
            Storage.LOCK.unlock();
        }
    }
}
