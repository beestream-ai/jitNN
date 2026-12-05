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
import java.util.Map;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A bucketed session's outputs: one that carries padding is cut back on the host; one that carries
 * none stays lazy, so what the caller computes from it joins the model's plan.
 */
class OnnxBucketOutputAccelTest {

    @AfterAll
    static void release() {
        JitnnRuntime.reset();
    }

    @Test
    void unpaddedOutputStaysLazyAndPaddedOutputIsCut(@TempDir Path dir) throws Exception {
        Path file = reluModel(dir);
        JitnnRuntime.with(Backend.TORNADO, () -> {
            try {
                OnnxSession s = OnnxSession.load(file).withBuckets(2, 4);
                assertEquals(java.util.Set.of("batch"), s.paddedDimensions());
                float[] x = { -1, 2, -3, 4, 5, -6, 7, -8, 9, -10, 11, -12, -13, 14, 15, -16 };
                float[] relu = new float[x.length];
                for (int i = 0; i < x.length; i++) {
                    relu[i] = Math.max(0, x[i]);
                }
                // batch 4 is a bucket: nothing padded, nothing to cut
                Tensor full = s.run(Map.of("x", Tensor.of(x, 4, 4))).get("y");
                assertFalse(full.storage().isHostValid(), "an output without padding stays lazy");
                float[] plusOne = full.add(1f).toFloatArray();
                for (int i = 0; i < x.length; i++) {
                    assertEquals(relu[i] + 1, plusOne[i], 0f);
                }
                // batch 3 is padded to 4 and cut back to 3 rows on the host
                float[] x3 = java.util.Arrays.copyOf(x, 12);
                Tensor cut = s.run(Map.of("x", Tensor.of(x3, 3, 4))).get("y");
                assertTrue(cut.storage().isHostValid(), "a cut output is on the host");
                assertArrayEquals(new int[] { 3, 4 }, cut.shape().dims());
                assertArrayEquals(java.util.Arrays.copyOf(relu, 12), cut.toFloatArray(), 0f);
            } catch (java.io.IOException e) {
                throw new AssertionError(e);
            }
            return null;
        });
    }

    @Test
    void everyOutputOfTwoSameBucketRunsReadsBackInAnyOrder(@TempDir Path dir) throws Exception {
        OnnxBucketOutputTest.twoRunsAnyReadOrder(dir, Backend.TORNADO);
    }

    @Test
    void singleOutputOfTwoSameBucketRunsReadsBackInAnyOrder(@TempDir Path dir) throws Exception {
        OnnxBucketOutputTest.singleOutputTwoRuns(dir, Backend.TORNADO);
    }

    /** y = Relu(x), x and y FLOAT [batch, 4] with batch symbolic (ONNX protobuf written by hand). */
    private static Path reluModel(Path dir) throws java.io.IOException {
        byte[] shape = concat(field(1, field(2, "batch".getBytes())), field(1, varint(1, 4)));
        byte[] type = field(1, concat(varint(1, 1), field(2, shape)));
        byte[] in = concat(field(1, "x".getBytes()), field(2, type));
        byte[] out = concat(field(1, "y".getBytes()), field(2, type));
        byte[] node = concat(field(1, "x".getBytes()), field(2, "y".getBytes()), field(3, "relu".getBytes()), field(4, "Relu".getBytes()));
        byte[] graph = concat(field(1, node), field(2, "relu".getBytes()), field(11, in), field(12, out));
        byte[] model = concat(varint(1, 8), field(7, graph), field(8, concat(field(1, new byte[0]), varint(2, 13))));
        Path file = dir.resolve("relu.onnx");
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
