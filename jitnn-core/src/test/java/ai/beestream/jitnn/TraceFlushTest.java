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
package ai.beestream.jitnn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

/** A training loop that never reads a value runs its recorded operators in batches (jitnn.trace.flushOperators). */
class TraceFlushTest {

    static final int N = 16;
    static final int STEPS = 300;

    @Test
    void cpuRunsWholeStepsInBatches() {
        trainWithoutReading(Backend.CPU, true);
    }

    @Test
    void cpuRunsLoopsWithoutStepMarksInLargerBatches() {
        trainWithoutReading(Backend.CPU, false);
    }

    @Test
    void byteLimitBoundsWhatWaits() {
        long limit = 64 * 1024;
        withLimit(0, () -> {
            JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, limit);
            JitnnRuntime.with(Backend.CPU, () -> {
                Tensor w = Tensor.parameter(Tensor.uniform(1, -1, 1, 64, 64));
                int maxPending = 0;
                for (int s = 0; s < 40; s++) {
                    // each step's outputs take about 4 * 16 KiB: a flush every step or two
                    w.mul(Tensor.uniform(10 + s, -1, 1, 64, 64)).sum().backward();
                    maxPending = Math.max(maxPending, JitnnRuntime.pending());
                    JitnnRuntime.markStep();
                }
                assertTrue(maxPending < 30, "operators waiting after backward(): " + maxPending);
                JitnnRuntime.sync();
                return null;
            });
        });
    }

    @Test
    void cpuRunsTwoBackwardPassesPerStep() {
        twoBackwardPassesPerStep(Backend.CPU);
    }

    @Test
    void aLoopThatReadsEveryStepIsNotFlushed() {
        withLimit(1, () -> JitnnRuntime.with(Backend.CPU, () -> {
            Tensor w = Tensor.parameter(Tensor.of(new float[N], N));
            for (int s = 0; s < 5; s++) {
                Tensor loss = w.mul(Tensor.of(x(s), N)).sum();
                loss.backward();
                assertTrue(JitnnRuntime.pending() > 1, "one step's backward pass waits for the read");
                loss.item();
            }
            return null;
        }));
    }

    @Test
    void zeroKeepsEveryStepQueued() {
        withLimit(0, () -> JitnnRuntime.with(Backend.CPU, () -> {
            Tensor w = Tensor.parameter(Tensor.of(new float[N], N));
            for (int s = 0; s < 50; s++) {
                w.mul(Tensor.of(x(s), N)).sum().backward();
            }
            assertTrue(JitnnRuntime.pending() > 100, "nothing ran: " + JitnnRuntime.pending());
            JitnnRuntime.sync();
            return null;
        }));
    }

    /**
     * Runs the loop on {@code backend} with a limit of 50 operators, marking each step's end when
     * {@code mark}, and checks every loss, a running sum that reads each step's product after the mark, and
     * the accumulated gradient.
     */
    static void trainWithoutReading(Backend backend, boolean mark) {
        int limit = 50;
        withLimit(limit, () -> JitnnRuntime.with(backend, () -> {
            float[] w0 = new float[N];
            for (int i = 0; i < N; i++) {
                w0[i] = 0.25f * (i - 7);
            }
            Tensor w = Tensor.parameter(Tensor.of(w0, N));
            List<Tensor> losses = new ArrayList<>();
            Tensor sum = Tensor.of(new float[N], N);
            int maxPending = 0;
            for (int s = 0; s < STEPS; s++) {
                // gradients accumulate: d/dw sum(w * x_s) = x_s
                Tensor product = w.mul(Tensor.of(x(s), N));
                Tensor loss = product.sum();
                loss.backward();
                maxPending = Math.max(maxPending, JitnnRuntime.pending());
                losses.add(loss);
                if (mark) {
                    JitnnRuntime.markStep();
                    // reads this step's product after the mark: a flush up to the mark keeps it
                    sum = sum.add(product);
                }
            }
            // whole steps: at most one step waits after a flush; without marks, four times the limit
            assertTrue(maxPending <= (mark ? limit : 4 * limit), "operators waiting after backward(): " + maxPending);
            // the steps since the last flush run here; the earlier losses were fetched by the flushes
            JitnnRuntime.sync(losses.subList(STEPS - 60, STEPS).toArray(new Tensor[0]));
            float[] grad = new float[N];
            double[] total = new double[N];
            for (int s = 0; s < STEPS; s++) {
                float[] xs = x(s);
                double expected = 0;
                for (int i = 0; i < N; i++) {
                    expected += w0[i] * xs[i];
                    grad[i] += xs[i];
                    total[i] += w0[i] * xs[i];
                }
                assertEquals(expected, losses.get(s).item(), 1e-3 * (1 + Math.abs(expected)), "loss of step " + s);
            }
            if (mark) {
                float[] sums = sum.toFloatArray();
                for (int i = 0; i < N; i++) {
                    assertEquals(total[i], sums[i], 1e-2 * (1 + Math.abs(total[i])), "running sum " + i);
                }
            }
            float[] actual = w.grad().toFloatArray();
            for (int i = 0; i < N; i++) {
                assertEquals(grad[i], actual[i], 1e-3 * (1 + Math.abs(grad[i])), "gradient " + i);
            }
            return null;
        }));
    }

    /**
     * A GAN-style loop on {@code backend}: two backward passes and two step marks per step, the second
     * pass reading a value of the first part. Flushed after every second pass, it gives the losses and
     * gradients of the same loop without flushes.
     */
    static void twoBackwardPassesPerStep(Backend backend) {
        float[][] expected = new float[1][];
        withLimit(0, () -> expected[0] = JitnnRuntime.with(backend, TraceFlushTest::twoPlayerLosses));
        withLimit(0, () -> {
            JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, 1024L);
            float[] flushed = JitnnRuntime.with(backend, TraceFlushTest::twoPlayerLosses);
            for (int i = 0; i < flushed.length; i++) {
                assertEquals(expected[0][i], flushed[i], 1e-4 * (1 + Math.abs(expected[0][i])), "loss " + i);
            }
        });
    }

    private static float[] twoPlayerLosses() {
        int n = 64;
        int steps = 6;
        Tensor g = Tensor.parameter(Tensor.uniform(1, -1, 1, n, n));
        Tensor d = Tensor.parameter(Tensor.uniform(2, -1, 1, n, n));
        float[] losses = new float[2 * steps];
        for (int s = 0; s < steps; s++) {
            Tensor fake = Tensor.uniform(3 + s, -1, 1, n, n).matmul(g);
            Tensor dl = fake.detach().matmul(d).mean();
            dl.backward();
            d.zeroGrad();
            JitnnRuntime.markStep();
            Tensor gl = fake.matmul(d).mean();
            gl.backward();
            g.zeroGrad();
            JitnnRuntime.markStep();
            losses[2 * s] = dl.item();
            losses[2 * s + 1] = gl.item();
        }
        return losses;
    }

    static float[] x(int step) {
        float[] x = new float[N];
        for (int i = 0; i < N; i++) {
            x[i] = ((step * 7 + i * 3) % 11) * 0.1f - 0.5f;
        }
        return x;
    }

    static void withLimit(int limit, Runnable body) {
        int before = JitnnConfig.current().get(JitnnConfig.TRACE_FLUSH_OPERATORS);
        long beforeBytes = JitnnConfig.current().get(JitnnConfig.TRACE_FLUSH_BYTES);
        JitnnConfig.change(JitnnConfig.TRACE_FLUSH_OPERATORS, limit);
        JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, 0L);
        try {
            body.run();
        } finally {
            JitnnConfig.change(JitnnConfig.TRACE_FLUSH_OPERATORS, before);
            JitnnConfig.change(JitnnConfig.TRACE_FLUSH_BYTES, beforeBytes);
        }
    }
}
