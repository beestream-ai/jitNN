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

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.ArrayDeque;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import uk.ac.manchester.tornado.api.common.LibraryTaskDescriptor;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.exceptions.TornadoRuntimeException;
import uk.ac.manchester.tornado.runtime.common.TornadoXPUDevice;
import uk.ac.manchester.tornado.runtime.ffm.FFMSupport;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryContext;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryInvocation;
import uk.ac.manchester.tornado.runtime.library.spi.TornadoLibraryProvider;
import uk.ac.manchester.tornado.runtime.library.spi.TornadoNativeStreamSupport;

/**
 * Uploads a plan's large host inputs on CUDA in chunks, each copied into page-locked memory while the
 * GPU fetches the one before it. A plan that uploads its inputs itself needs the whole input copied
 * into its host buffer first.
 *
 * <p>The device address of an input is TornadoVM's to choose, so the plan carries one library task per
 * such input that does no device work: TornadoVM calls {@link #dispatch} with the address when it runs
 * the plan or captures it as a CUDA graph. The chunks go to the plan's own stream, so the plan's
 * kernels run after them.
 */
public final class CudaUpload implements TornadoLibraryProvider {

    static final String LIBRARY = "jitnn/upload";
    private static final String FUNCTION = "address";
    private static final String HOLD = "hold";

    /** Four slots of 2 MiB: on an A100 (PCIe 4.0), smaller or fewer slots left the GPU waiting for the copy. */
    private static final long SLOT_BYTES = 2L << 20;
    private static final int SLOTS = 4;

    /** Where one input of a plan is on the device, known once the plan has run. */
    static final class Target {
        private volatile Place place;

        private record Place(long address, TornadoXPUDevice device, long plan) {
        }

        /** Uploads {@code bytes} of {@code from}, to be used by the plan's next run on this thread; false if the address is not known. */
        boolean upload(MemorySegment from, long bytes) {
            Place p = place;
            if (p == null) {
                return false;
            }
            TornadoNativeStreamSupport device = (TornadoNativeStreamSupport) p.device;
            device.makeNativeContextCurrent();
            // the stream belongs to the thread that runs the plan, not to the plan alone
            long stream = device.getNativeStream(p.plan);
            ArrayDeque<Ring> free = FREE.computeIfAbsent(device.getNativeContext(p.plan), c -> new ArrayDeque<>());
            Ring ring;
            synchronized (free) {
                ring = free.poll();
            }
            if (ring == null) {
                ring = new Ring();
            }
            try {
                ring.upload(from, bytes, p.address, stream);
            } finally {
                // chunks may still be in flight: the next user waits for each slot before writing to it
                synchronized (free) {
                    free.push(ring);
                }
            }
            return true;
        }
    }

    /** The rings no thread is using, per CUDA context: as many as inputs were ever uploaded at once. */
    private static final Map<Long, ArrayDeque<Ring>> FREE = new ConcurrentHashMap<>();

    /** Page-locked slots, each with the event of its latest upload. */
    private static final class Ring {
        private final MemorySegment memory;
        private final long[] events = new long[SLOTS];

        Ring() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                for (int i = 0; i < SLOTS; i++) {
                    check(Driver.call(Driver.EVENT_CREATE, out, 0), "cuEventCreate");
                    events[i] = out.get(ValueLayout.JAVA_LONG, 0);
                }
                check(Driver.call(Driver.ALLOCATE, out, SLOT_BYTES * SLOTS), "cuMemAllocHost");
                memory = FFMSupport.asSegment(out.get(ValueLayout.JAVA_LONG, 0), SLOT_BYTES * SLOTS);
            }
        }

        void upload(MemorySegment from, long bytes, long address, long stream) {
            int slot = 0;
            for (long at = 0; at < bytes; at += SLOT_BYTES) {
                long n = Math.min(SLOT_BYTES, bytes - at);
                check(Driver.call(Driver.EVENT_WAIT, events[slot]), "cuEventSynchronize");
                MemorySegment chunk = memory.asSlice(slot * SLOT_BYTES, n);
                PlanRunner.copyParallel(from.asSlice(at, n), chunk, n);
                check(Driver.call(Driver.COPY, address + at, chunk.address(), n, stream), "cuMemcpyHtoDAsync");
                check(Driver.call(Driver.EVENT_RECORD, events[slot], stream), "cuEventRecord");
                slot = (slot + 1) % SLOTS;
            }
        }
    }

    /** The CUDA driver's functions; each is null when the driver is missing. */
    private static final class Driver {
        private static final SymbolLookup CUDA = FFMSupport.loadLibrary("libcuda.so.1", "libcuda.so", "nvcuda.dll");
        static final MethodHandle COPY = find("cuMemcpyHtoDAsync_v2", ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG);
        static final MethodHandle ALLOCATE = find("cuMemAllocHost_v2", ValueLayout.ADDRESS, ValueLayout.JAVA_LONG);
        static final MethodHandle EVENT_CREATE = find("cuEventCreate", ValueLayout.ADDRESS, ValueLayout.JAVA_INT);
        static final MethodHandle EVENT_RECORD = find("cuEventRecord", ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG);
        static final MethodHandle EVENT_WAIT = find("cuEventSynchronize", ValueLayout.JAVA_LONG);

        private static MethodHandle find(String name, java.lang.foreign.MemoryLayout... parameters) {
            return CUDA == null ? null : FFMSupport.downcall(CUDA, FunctionDescriptor.of(ValueLayout.JAVA_INT, parameters), name);
        }

        static boolean available() {
            return COPY != null && ALLOCATE != null && EVENT_CREATE != null && EVENT_RECORD != null && EVENT_WAIT != null;
        }

        static int call(MethodHandle function, Object... arguments) {
            try {
                return (int) function.invokeWithArguments(arguments);
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new TornadoRuntimeException("[ERROR] CUDA upload: " + t);
            }
        }
    }

    private static void check(int status, String function) {
        if (status != 0) {
            throw new TornadoRuntimeException("[ERROR] CUDA upload: " + function + " failed with status " + status);
        }
    }

    /** The task that tells {@code target} where {@code array} is on the device. */
    static LibraryTaskDescriptor address(Object array, Target target) {
        return new LibraryTaskDescriptor().withLibrary(LIBRARY).withFunction(FUNCTION).withParameters(new Object[] { array })
                .withAccess(new uk.ac.manchester.tornado.api.common.Access[] { uk.ac.manchester.tornado.api.common.Access.READ_ONLY }).withTuning(target);
    }

    /** A task that does nothing but use {@code arrays}, so that its plan has them on the device ({@link SharedWeights}). */
    static LibraryTaskDescriptor hold(Object[] arrays) {
        var access = new uk.ac.manchester.tornado.api.common.Access[arrays.length];
        java.util.Arrays.fill(access, uk.ac.manchester.tornado.api.common.Access.READ_ONLY);
        return new LibraryTaskDescriptor().withLibrary(LIBRARY).withFunction(HOLD).withParameters(arrays).withAccess(access);
    }

    @Override
    public String libraryName() {
        return LIBRARY;
    }

    @Override
    public boolean canHandle(TornadoXPUDevice device) {
        return device.getTornadoVMBackend() == TornadoVMBackendType.CUDA && device instanceof TornadoNativeStreamSupport && Driver.available();
    }

    @Override
    public LibraryContext createContext(TornadoXPUDevice device, long executionPlanId) {
        return new LibraryContext() {
        };
    }

    @Override
    public void dispatch(String functionName, LibraryInvocation invocation) {
        if (functionName.equals(HOLD)) {
            return;
        }
        ((Target) invocation.getTuning()).place = new Target.Place(invocation.getDevicePointer(0), invocation.getDevice(), invocation.getExecutionPlanId());
    }

    @Override
    public void destroyContext(LibraryContext context) {
        // the page-locked memory is shared by the plans of a device
    }
}
