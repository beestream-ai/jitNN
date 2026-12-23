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

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import org.junit.jupiter.api.Test;

import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** Arrays over jitNN's own memory ({@link NativeArrays}) on the TornadoVM the tests run with. */
class NativeArraysTest {

    @Test
    void wrapsTheElementsAfterTheHeaderRoomWithoutCopying() {
        long h = NativeArrays.HEADER_BYTES;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(h + 3 * Float.BYTES, 16);
            for (int i = 0; i < 3; i++) {
                seg.set(ValueLayout.JAVA_FLOAT_UNALIGNED, h + i * Float.BYTES, i + 0.5f);
            }
            FloatArray a = NativeArrays.wrap(FloatArray.class, seg);
            assertEquals(3, a.getSize());
            assertEquals(2.5f, a.get(2));
            a.set(1, 7f); // shares the memory
            assertEquals(7f, seg.get(ValueLayout.JAVA_FLOAT_UNALIGNED, h + Float.BYTES));

            MemorySegment ints = arena.allocate(h + 2 * Integer.BYTES, 16);
            ints.set(ValueLayout.JAVA_INT_UNALIGNED, h + Integer.BYTES, 42);
            IntArray b = NativeArrays.wrap(IntArray.class, ints);
            assertEquals(2, b.getSize());
            assertEquals(42, b.get(1));

            MemorySegment bytes = arena.allocate(h + 5, 16);
            assertEquals(5, NativeArrays.wrap(ByteArray.class, bytes).getSize());
        }
    }

    @Test
    void refusesASegmentWithoutRoomForTheHeader() {
        if (NativeArrays.HEADER_BYTES == 0) {
            return; // no header on this TornadoVM
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(NativeArrays.HEADER_BYTES - 1);
            assertThrows(IllegalArgumentException.class, () -> NativeArrays.wrap(FloatArray.class, seg));
        }
    }
}
