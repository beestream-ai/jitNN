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
package ai.beestream.jitnn.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.JitnnConfig;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.optim.SGD;
import org.junit.jupiter.api.Test;

/** A training loop that never reads a value, run in batches of whole steps (marked by zeroGrad), trains as one that reads every step. */
class TraceFlushTrainingTest {

    static final int STEPS = 40;

    @Test
    void batchesOfWholeStepsTrainAsEveryStepSynced() {
        float[] synced = JitnnRuntime.with(Backend.CPU, () -> train(true));
        long before = JitnnConfig.current().get(JitnnConfig.TRACE_FLUSH_BYTES);
        JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, 256L * 1024);
        try {
            float[] batched = JitnnRuntime.with(Backend.CPU, () -> train(false));
            for (int i = 0; i < synced.length; i++) {
                assertEquals(synced[i], batched[i], 1e-5f * (1 + Math.abs(synced[i])), "weight " + i);
            }
        } finally {
            JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, before);
        }
    }

    /** {@code STEPS} SGD steps of a small MLP; reads the loss every step when {@code sync}. Returns the first layer's weights. */
    static float[] train(boolean sync) {
        Linear l1 = new Linear(32, 64, 1);
        Linear l2 = new Linear(64, 4, 2);
        Module net = new Sequential(l1, new ReLU(), l2);
        SGD opt = new SGD(net.parameters(), 0.05f, 0.9f, 0, false);
        int maxPending = 0;
        for (int s = 0; s < STEPS; s++) {
            Tensor x = Tensor.uniform(100 + s, -1, 1, 64, 32);
            int[] y = new int[64];
            for (int i = 0; i < y.length; i++) {
                y[i] = (i * 7 + s) % 4;
            }
            Tensor loss = F.crossEntropy(net.forward(x), Tensor.of(y, 64));
            loss.backward();
            maxPending = Math.max(maxPending, JitnnRuntime.pending());
            opt.step();
            opt.zeroGrad();
            if (sync) {
                loss.item();
            }
        }
        if (!sync) {
            assertTrue(maxPending < STEPS * 10, "the loop ran in batches: at most " + maxPending + " operators waited");
        }
        return l1.parameters().get(0).toFloatArray();
    }
}
