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

/** Test hook that puts a plan output in the state a later execution of its plan leaves it in. */
public final class StorageRaceHooks {

    private StorageRaceHooks() {
    }

    /**
     * Does to {@code t} what a later execution of its plan does to an output not on the host (PlanRunner.execute
     * rebinds the slot and the output goes stale).
     */
    public static void rebind(Tensor t) {
        Storage.LOCK.lock();
        try {
            Storage s = t.storage();
            CompiledTrace ct = s.boundTrace;
            ct.bound[PlanRunner.indexOf(ct, s)] = null;
            s.stale = true;
            s.boundTrace = null;
        } finally {
            Storage.LOCK.unlock();
        }
    }
}
