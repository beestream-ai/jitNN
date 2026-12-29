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

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;

import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * TornadoVM arrays over memory jitNN owns (a mapped file, a lazily mapped host buffer), on TornadoVM
 * releases with and without the array header.
 *
 * <p>TornadoVM 8.3.0 keeps a header of {@code TornadoNativeArray.ARRAY_HEADER} bytes in front of
 * element 0 and wraps a segment with {@code fromSegmentShallow}, which writes the length into that
 * header. Later releases store arrays without a header and wrap with {@code wrap}, which writes
 * nothing. Both are looked up at run time, so one jitNN build runs on either.
 */
public final class NativeArrays {

    /** {@code TornadoNativeArray.ARRAY_HEADER}, or {@code null} on releases without the header. */
    private static final Long HEADER_FIELD = headerField();

    /** Bytes in front of element 0 of a TornadoVM array: the header on 8.3.0, 0 on releases without one. */
    public static final long HEADER_BYTES = HEADER_FIELD == null ? 0 : HEADER_FIELD;

    /** The wrapping method of this release, chosen by the field's presence, not its value (8.3.0 may run with a 0-byte header). */
    private static final String WRAP = HEADER_FIELD != null ? "fromSegmentShallow" : "wrap";

    private static final ClassValue<MethodHandle> WRAPPERS = new ClassValue<>() {
        @Override
        protected MethodHandle computeValue(Class<?> type) {
            try {
                return MethodHandles.publicLookup().findStatic(type, WRAP, MethodType.methodType(type, MemorySegment.class));
            } catch (NoSuchMethodException | IllegalAccessException e) {
                throw new IllegalStateException(type.getName() + "." + WRAP + "(MemorySegment) is missing from this TornadoVM"
                        + " (array header " + HEADER_BYTES + " bytes); jitNN supports TornadoVM 8.3.0 and its successors", e);
            }
        }
    };

    private NativeArrays() {
    }

    private static Long headerField() {
        try {
            return TornadoNativeArray.class.getField("ARRAY_HEADER").getLong(null);
        } catch (NoSuchFieldException e) {
            return null;
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("TornadoNativeArray.ARRAY_HEADER is not readable", e);
        }
    }

    /**
     * An array of {@code type} over {@code segment}, without copying it. The segment holds
     * {@link #HEADER_BYTES} bytes of room followed by the elements; on 8.3.0 the header is written
     * into that room, so the segment must be writable (map files {@code PRIVATE}).
     */
    public static <T extends TornadoNativeArray> T wrap(Class<T> type, MemorySegment segment) {
        if (segment.byteSize() < HEADER_BYTES) {
            throw new IllegalArgumentException(segment.byteSize() + " bytes leave no room for the " + HEADER_BYTES + "-byte array header");
        }
        if (HEADER_BYTES > 0) {
            segment.asSlice(0, HEADER_BYTES).fill((byte) 0);
        }
        try {
            return type.cast(WRAPPERS.get(type).invoke(segment));
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException(e);
        }
    }
}
