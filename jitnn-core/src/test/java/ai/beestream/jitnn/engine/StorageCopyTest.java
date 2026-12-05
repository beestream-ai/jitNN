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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import org.junit.jupiter.api.Test;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

class StorageCopyTest {

    @Test
    void copiesHostContents() {
        Storage s = Storage.ofHost(FloatArray.fromArray(new float[] { 1, 2, 3 }), DType.F32, false);
        float[] c = s.copyIfComputed();
        assertArrayEquals(new float[] { 1, 2, 3 }, c);
        c[0] = 9;
        assertArrayEquals(new float[] { 1, 2, 3 }, s.copyIfComputed());
        assertArrayEquals(new float[] { 4, 5 }, Storage.ofHeap(new float[] { 4, 5 }, DType.F32, 2).copyIfComputed());
    }

    @Test
    void givesNullWhenTheContentsAreNotReady() {
        assertNull(Storage.ofHost(IntArray.fromArray(new int[] { 1, 2 }), DType.I32, false).copyIfComputed(), "INT32");
        Storage dropped = Storage.ofHost(FloatArray.fromArray(new float[] { 1, 2 }), DType.F32, false);
        dropped.drop();
        assertNull(dropped.copyIfComputed(), "dropped");
        Storage fused = Storage.ofHost(FloatArray.fromArray(new float[] { 1, 2 }), DType.F32, false);
        fused.markFused();
        assertNull(fused.copyIfComputed(), "stale");
        // the CPU backend marks an output's host copy current before its kernel writes it
        Storage written = Storage.ofHost(FloatArray.fromArray(new float[] { 1, 2 }), DType.F32, false);
        written.writing = true;
        assertNull(written.copyIfComputed(), "being written");
        written.writing = false;
        assertArrayEquals(new float[] { 1, 2 }, written.copyIfComputed());
        // recorded, not run
        JitnnRuntime.with(Backend.CPU, () -> {
            Tensor y = Tensor.of(new float[] { 1, 2 }, 2).mul(2f);
            assertNull(y.storage().copyIfComputed(), "queued");
            assertArrayEquals(new float[] { 2, 4 }, y.toFloatArray());
            assertArrayEquals(new float[] { 2, 4 }, y.storage().copyIfComputed());
            return null;
        });
    }

    @Test
    void givesNullForPersistentStorages() {
        // weights: their release and writers are not tracked by the copy, which therefore never reads them
        Storage w = Storage.ofHost(FloatArray.fromArray(new float[] { 1, 2 }), DType.F32, true);
        assertNull(w.copyIfComputed(), "persistent");
        w.release();
        assertNull(w.copyIfComputed(), "released");
    }
}
