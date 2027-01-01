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

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Semaphore;
import java.util.function.Supplier;

import ai.beestream.jitnn.JitnnConfig;

/**
 * Limits how many plans with inputs uploaded by {@link CudaUpload} run on a device at once
 * ({@code jitnn.concurrency.running}).
 *
 * <p>Threads that keep a GPU busy fall into step when all of them may run: their kernels take turns, so
 * their plans end together, and then the GPU has nothing to run until the first of the next inputs is
 * there. With one plan fewer running than there are slots, another thread uploads its input meanwhile.
 * With many slots there is always a plan ready to run, and a limit only makes requests wait longer.
 *
 * <p>Other plans are not limited. A data-parallel rank's plan may wait for the other ranks' plans, but
 * those run on other devices, and each device has a limit of its own.
 */
final class RunningPlans {

    private static final int LIMIT = limit(JitnnConfig.current().get(JitnnConfig.CONCURRENCY_RUNNING), TornadoExecutor.SLOTS);
    private static final RunningPlans PLANS = new RunningPlans(LIMIT);

    private final int limit;
    /** Per device, a permit for each plan that may run. */
    private final Map<String, Semaphore> permits = new ConcurrentHashMap<>();

    RunningPlans(int limit) {
        this.limit = limit;
    }

    /** Slots from which the GPU stays busy without a limit (measured on an A100). */
    private static final int ENOUGH_SLOTS = 6;

    /** The plans that may run at once with {@code slots} concurrency slots; 0: any number. {@code configured} is null when not set. */
    static int limit(Integer configured, int slots) {
        int limit = configured != null ? Math.max(0, configured) : slots >= 3 && slots < ENOUGH_SLOTS ? slots - 1 : 0;
        return limit < slots ? limit : 0;
    }

    /** Runs {@code ct} on this thread's device, once fewer than the limit are running there. */
    static <T> T execute(CompiledTrace ct, Supplier<T> run) {
        // the first execution compiles the kernels and uploads the inputs itself
        return ct.uploads != null && ct.executions > 0 ? PLANS.run(Devices.key(), run) : run.get();
    }

    <T> T run(String device, Supplier<T> run) {
        if (limit == 0) {
            return run.get();
        }
        // first come, first served, so no thread's request is overtaken again and again
        Semaphore permit = permits.computeIfAbsent(device, d -> new Semaphore(limit, true));
        permit.acquireUninterruptibly();
        try {
            return run.get();
        } finally {
            permit.release();
        }
    }
}
