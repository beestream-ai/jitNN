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
package ai.beestream.jitnn.onnx;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Outputs of a bucketed session that a later run of the same bucket's plan could invalidate: every
 * output stays readable, in any order, after another run with other inputs. Run on the reference
 * backend here and on the accelerator by {@link OnnxBucketOutputAccelTest}.
 */
class OnnxBucketOutputTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void everyOutputOfTwoSameBucketRunsReadsBackInAnyOrder(@TempDir Path dir) throws Exception {
        twoRunsAnyReadOrder(dir, Backend.CPU);
    }

    @Test
    void singleOutputOfTwoSameBucketRunsReadsBackInAnyOrder(@TempDir Path dir) throws Exception {
        singleOutputTwoRuns(dir, Backend.CPU);
    }

    /** Input rows of a run: distinct per run, so a value read from the wrong run shows. */
    static float[] input(int run, int rows) {
        float[] x = new float[rows * 4];
        for (int i = 0; i < x.length; i++) {
            x[i] = (i % 3 == 0 ? -1 : 1) * (i + 1 + 100 * run);
        }
        return x;
    }

    static float[] relu(float[] x) {
        float[] y = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = Math.max(0, x[i]);
        }
        return y;
    }

    static float[] neg(float[] x) {
        float[] y = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = -x[i];
        }
        return y;
    }

    /**
     * Every order of the events of two runs of one bucket with distinct inputs: run 1, run 2 and the
     * reads of their outputs, a run before its own reads and run 1 before run 2. A read between the runs
     * runs run 1's plan alone, and run 2 then replays that plan.
     */
    static List<int[]> runReadOrders(int outputs) {
        int n = 2 + 2 * outputs;
        List<int[]> valid = new ArrayList<>();
        for (int[] order : permutations(n)) {
            int[] at = new int[n];
            for (int i = 0; i < n; i++) {
                at[order[i]] = i;
            }
            boolean ok = at[0] < at[1];
            for (int k = 0; k < 2 * outputs; k++) {
                ok &= at[k / outputs] < at[2 + k];
            }
            if (ok) {
                valid.add(order);
            }
        }
        return valid;
    }

    /** Plays one order of {@link #runReadOrders}: event 0 and 1 run, event 2 + k reads output k % outputs of run k / outputs. */
    static void play(OnnxSession s, int[] order, String[] names, float[][] x, int rows) {
        int outputs = names.length;
        List<Map<String, Tensor>> runs = new ArrayList<>(List.of(Map.of(), Map.of()));
        for (int ev : order) {
            if (ev < 2) {
                runs.set(ev, s.run(Map.of("x", Tensor.of(x[ev], rows, 4))));
                continue;
            }
            int run = (ev - 2) / outputs;
            String name = names[(ev - 2) % outputs];
            float[] want = name.equals("y") ? relu(x[run]) : neg(x[run]);
            assertArrayEquals(want, runs.get(run).get(name).toFloatArray(), 0f, "run " + run + " output " + name + " in order " + java.util.Arrays.toString(order));
        }
    }

    /**
     * Two outputs (y = Relu(x), z = Neg(x)) of two same-bucket runs with distinct inputs, in every order
     * of {@link #runReadOrders} (among them the first run's second output read last, after a replay);
     * then the second run padded to the bucket (batch 3 of 4) with the first run's second output read last.
     */
    static void twoRunsAnyReadOrder(Path dir, Backend backend) throws Exception {
        Path file = model(dir, true);
        JitnnRuntime.with(backend, () -> {
            try {
                OnnxSession s = OnnxSession.load(file).withBuckets(2, 4);
                List<int[]> orders = runReadOrders(2);
                assertEquals(40, orders.size());
                int seed = 0;
                for (int[] order : orders) {
                    play(s, order, new String[] { "y", "z" }, new float[][] { input(seed++, 4), input(seed++, 4) }, 4);
                }
                float[] x1 = input(seed++, 4);
                float[] x2 = input(seed++, 3);
                Map<String, Tensor> first = s.run(Map.of("x", Tensor.of(x1, 4, 4)));
                assertArrayEquals(relu(x1), first.get("y").toFloatArray(), 0f);
                Map<String, Tensor> second = s.run(Map.of("x", Tensor.of(x2, 3, 4)));
                assertArrayEquals(new int[] { 3, 4 }, second.get("z").shape().dims());
                assertArrayEquals(neg(x2), second.get("z").toFloatArray(), 0f);
                assertArrayEquals(relu(x2), second.get("y").toFloatArray(), 0f);
                assertArrayEquals(neg(x1), first.get("z").toFloatArray(), 0f, "the first run's second output, read last");
            } catch (java.io.IOException e) {
                throw new AssertionError(e);
            }
            return null;
        });
    }

    /**
     * One output: it stays lazy, and two same-bucket runs with distinct inputs read back in every order
     * of {@link #runReadOrders}; a value computed from an output reads back with the output itself.
     */
    static void singleOutputTwoRuns(Path dir, Backend backend) throws Exception {
        Path file = model(dir, false);
        JitnnRuntime.with(backend, () -> {
            try {
                OnnxSession s = OnnxSession.load(file).withBuckets(2, 4);
                assertFalse(s.run(Map.of("x", Tensor.of(input(50, 4), 4, 4))).get("y").storage().isHostValid(), "a single output without padding stays lazy");
                List<int[]> orders = runReadOrders(1);
                assertEquals(3, orders.size());
                int seed = 100;
                for (int[] order : orders) {
                    play(s, order, new String[] { "y" }, new float[][] { input(seed++, 4), input(seed++, 4) }, 4);
                }
                float[] x3 = input(seed++, 4);
                Tensor y3 = s.run(Map.of("x", Tensor.of(x3, 4, 4))).get("y");
                float[] plusOne = y3.add(1f).toFloatArray();
                float[] r3 = relu(x3);
                for (int i = 0; i < r3.length; i++) {
                    assertEquals(r3[i] + 1, plusOne[i], 0f);
                }
                assertArrayEquals(r3, y3.toFloatArray(), 0f, "read before the next run of the bucket");
                assertTrue(y3.storage().isHostValid());
            } catch (java.io.IOException e) {
                throw new AssertionError(e);
            }
            return null;
        });
    }

    static List<int[]> permutations(int n) {
        List<int[]> all = new ArrayList<>();
        permute(new int[n], new boolean[n], 0, all);
        return all;
    }

    private static void permute(int[] p, boolean[] used, int at, List<int[]> all) {
        if (at == p.length) {
            all.add(p.clone());
            return;
        }
        for (int v = 0; v < p.length; v++) {
            if (!used[v]) {
                used[v] = true;
                p[at] = v;
                permute(p, used, at + 1, all);
                used[v] = false;
            }
        }
    }

    /** y = Relu(x) and, with {@code two}, z = Neg(x); FLOAT [batch, 4], batch symbolic (ONNX protobuf by hand). */
    static Path model(Path dir, boolean two) throws java.io.IOException {
        byte[] shape = concat(field(1, field(2, "batch".getBytes())), field(1, varint(1, 4)));
        byte[] type = field(1, concat(varint(1, 1), field(2, shape)));
        byte[] in = concat(field(1, "x".getBytes()), field(2, type));
        byte[] outY = concat(field(1, "y".getBytes()), field(2, type));
        byte[] outZ = concat(field(1, "z".getBytes()), field(2, type));
        byte[] relu = concat(field(1, "x".getBytes()), field(2, "y".getBytes()), field(3, "relu".getBytes()), field(4, "Relu".getBytes()));
        byte[] neg = concat(field(1, "x".getBytes()), field(2, "z".getBytes()), field(3, "neg".getBytes()), field(4, "Neg".getBytes()));
        byte[] graph = two
                ? concat(field(1, relu), field(1, neg), field(2, "two".getBytes()), field(11, in), field(12, outY), field(12, outZ))
                : concat(field(1, relu), field(2, "one".getBytes()), field(11, in), field(12, outY));
        byte[] model = concat(varint(1, 8), field(7, graph), field(8, concat(field(1, new byte[0]), varint(2, 13))));
        Path file = dir.resolve(two ? "two.onnx" : "one.onnx");
        Files.write(file, model);
        return file;
    }

    private static byte[] field(int number, byte[] value) {
        return concat(raw((long) number << 3 | 2), raw(value.length), value);
    }

    private static byte[] varint(int number, long value) {
        return concat(raw((long) number << 3), raw(value));
    }

    private static byte[] raw(long v) {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        while ((v & ~0x7FL) != 0) {
            o.write((int) (v & 0x7F) | 0x80);
            v >>>= 7;
        }
        o.write((int) v);
        return o.toByteArray();
    }

    private static byte[] concat(byte[]... parts) {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        for (byte[] p : parts) {
            o.writeBytes(p);
        }
        return o.toByteArray();
    }
}
