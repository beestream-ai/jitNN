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
package ai.beestream.jitnn.natives;

import static uk.ac.manchester.tornado.runtime.ffm.FFMSupport.C_FLOAT;
import static uk.ac.manchester.tornado.runtime.ffm.FFMSupport.C_INT;
import static uk.ac.manchester.tornado.runtime.ffm.FFMSupport.C_LONG;
import static uk.ac.manchester.tornado.runtime.ffm.FFMSupport.C_POINTER;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.exceptions.TornadoRuntimeException;
import uk.ac.manchester.tornado.runtime.common.TornadoXPUDevice;
import uk.ac.manchester.tornado.runtime.ffm.FFMSupport;
import uk.ac.manchester.tornado.runtime.ffm.ROCmLibraries;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryContext;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryInvocation;
import uk.ac.manchester.tornado.runtime.library.spi.TornadoLibraryProvider;
import uk.ac.manchester.tornado.runtime.library.spi.TornadoNativeStreamSupport;

/**
 * hipBLASLt's FP32 product with a bias, and a ReLU or tanh GELU, added by the kernel that computes it.
 * TornadoVM's own hipBLASLt tasks have these epilogues for FP16 only.
 *
 * <p>The parameters are those of TornadoVM's {@code ltMatmulBias} tasks: (transa, transb, m, n, k, alpha,
 * A, lda, B, ldb, beta, C, ldc, bias), column-major, with transposes 0 and 1.
 */
public final class HipBlasLtFp32 implements TornadoLibraryProvider {

    static final String LIBRARY = "jitnn/hipblaslt";

    /** {@code hipblasLtEpilogue_t} per task function. */
    private static final Map<String, Integer> EPILOGUES = Map.of("bias", 4, "reluBias", 6, "geluBias", 36);

    private static final int OP_N = 111;
    private static final int FP32 = 0;           // HIP_R_32F
    private static final int COMPUTE_FP32 = 2;   // HIPBLAS_COMPUTE_32F
    private static final int TRANS_A = 0;        // hipblasLtMatmulDescAttributes_t
    private static final int TRANS_B = 1;
    private static final int EPILOGUE = 2;
    private static final int BIAS_POINTER = 3;
    /** {@code hipblasLtMatmulHeuristicResult_t}: the algorithm comes first, the workspace it needs after it. */
    private static final int RESULT_BYTES = 56;
    private static final int WORKSPACE_AT = 24;

    /** hipBLASLt's functions; each is null when the library is missing. */
    private static final class Library {
        private static final SymbolLookup LT = ROCmLibraries.load(List.of("libhipblaslt.so.1", "libhipblaslt.so.0", "libhipblaslt.so"), List.of("hipblaslt.dll", "libhipblaslt.dll"));
        static final MethodHandle CREATE = find("hipblasLtCreate", C_POINTER);
        static final MethodHandle DESTROY = find("hipblasLtDestroy", C_LONG);
        static final MethodHandle DESC_CREATE = find("hipblasLtMatmulDescCreate", C_POINTER, C_INT, C_INT);
        static final MethodHandle DESC_DESTROY = find("hipblasLtMatmulDescDestroy", C_LONG);
        static final MethodHandle DESC_SET = find("hipblasLtMatmulDescSetAttribute", C_LONG, C_INT, C_POINTER, C_LONG);
        static final MethodHandle LAYOUT_CREATE = find("hipblasLtMatrixLayoutCreate", C_POINTER, C_INT, C_LONG, C_LONG, C_LONG);
        static final MethodHandle LAYOUT_DESTROY = find("hipblasLtMatrixLayoutDestroy", C_LONG);
        static final MethodHandle PREFERENCE_CREATE = find("hipblasLtMatmulPreferenceCreate", C_POINTER);
        static final MethodHandle PREFERENCE_DESTROY = find("hipblasLtMatmulPreferenceDestroy", C_LONG);
        static final MethodHandle HEURISTIC = find("hipblasLtMatmulAlgoGetHeuristic", C_LONG, C_LONG, C_LONG, C_LONG, C_LONG, C_LONG, C_LONG, C_INT, C_POINTER, C_POINTER);
        static final MethodHandle MATMUL = find("hipblasLtMatmul", C_LONG, C_LONG, C_POINTER, C_LONG, C_LONG, C_LONG, C_LONG, C_POINTER, C_LONG, C_LONG, C_LONG, C_LONG, C_POINTER,
                C_LONG, C_LONG, C_LONG);

        private static MethodHandle find(String name, MemoryLayout... parameters) {
            return LT == null ? null : FFMSupport.downcall(LT, FunctionDescriptor.of(ValueLayout.JAVA_INT, parameters), name);
        }

        static boolean available() {
            return CREATE != null && DESTROY != null && DESC_CREATE != null && DESC_DESTROY != null && DESC_SET != null && LAYOUT_CREATE != null && LAYOUT_DESTROY != null
                    && PREFERENCE_CREATE != null && PREFERENCE_DESTROY != null && HEURISTIC != null && MATMUL != null;
        }

        static void call(String name, MethodHandle function, Object... arguments) {
            int status;
            try {
                status = (int) function.invokeWithArguments(arguments);
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new TornadoRuntimeException("[ERROR] hipBLASLt: " + t);
            }
            if (status != 0) {
                throw new TornadoRuntimeException("[ERROR] hipBLASLt: " + name + " failed with status " + status);
            }
        }
    }

    /** Whether hipBLASLt is installed. */
    static boolean available() {
        return Library.available();
    }

    private record Key(String function, int transa, int transb, int m, int n, int k, int lda, int ldb, int ldc) {
    }

    /** One product: hipBLASLt's descriptors, the kernel it picked and the scalars, in memory that lives as long as the plan. */
    private static final class Product {
        private final Arena arena = FFMSupport.sharedArena();
        private final MemorySegment result = arena.allocate(RESULT_BYTES, 8);
        private final MemorySegment scalars = arena.allocate(8, 4);
        private final MemorySegment bias = arena.allocate(8, 8);
        private long descriptor;
        private final long[] layouts = new long[3];

        Product(long handle, Key p) {
            try {
                MemorySegment out = arena.allocate(8, 8);
                Library.call("hipblasLtMatmulDescCreate", Library.DESC_CREATE, out, COMPUTE_FP32, FP32);
                descriptor = out.get(C_LONG, 0);
                set(TRANS_A, p.transa);
                set(TRANS_B, p.transb);
                set(EPILOGUE, EPILOGUES.get(p.function));
                long[][] shapes = { p.transa == OP_N ? new long[] { p.m, p.k, p.lda } : new long[] { p.k, p.m, p.lda },
                        p.transb == OP_N ? new long[] { p.k, p.n, p.ldb } : new long[] { p.n, p.k, p.ldb }, { p.m, p.n, p.ldc } };
                for (int i = 0; i < 3; i++) {
                    Library.call("hipblasLtMatrixLayoutCreate", Library.LAYOUT_CREATE, out, FP32, shapes[i][0], shapes[i][1], shapes[i][2]);
                    layouts[i] = out.get(C_LONG, 0);
                }
                // a new preference allows no workspace
                Library.call("hipblasLtMatmulPreferenceCreate", Library.PREFERENCE_CREATE, out);
                long preference = out.get(C_LONG, 0);
                MemorySegment found = arena.allocate(4, 4);
                try {
                    Library.call("hipblasLtMatmulAlgoGetHeuristic", Library.HEURISTIC, handle, descriptor, layouts[0], layouts[1], layouts[2], layouts[2], preference, 1, result, found);
                } finally {
                    Library.call("hipblasLtMatmulPreferenceDestroy", Library.PREFERENCE_DESTROY, preference);
                }
                if (found.get(C_INT, 0) == 0 || result.get(C_LONG, WORKSPACE_AT) != 0) {
                    throw new TornadoRuntimeException("[ERROR] hipBLASLt has no kernel for " + p);
                }
            } catch (RuntimeException | Error e) {
                close();
                throw e;
            }
        }

        private void set(int attribute, int value) {
            MemorySegment v = arena.allocate(4, 4);
            v.set(C_INT, 0, value);
            Library.call("hipblasLtMatmulDescSetAttribute", Library.DESC_SET, descriptor, attribute, v, 4L);
        }

        void run(long handle, long stream, float alpha, long a, long b, float beta, long c, long biasAddress) {
            if (bias.get(C_LONG, 0) != biasAddress) {
                bias.set(C_LONG, 0, biasAddress);
                Library.call("hipblasLtMatmulDescSetAttribute", Library.DESC_SET, descriptor, BIAS_POINTER, bias, 8L);
            }
            scalars.set(C_FLOAT, 0, alpha);
            scalars.set(C_FLOAT, 4, beta);
            Library.call("hipblasLtMatmul", Library.MATMUL, handle, descriptor, scalars, a, layouts[0], b, layouts[1], scalars.asSlice(4), c, layouts[2], c, layouts[2], result, 0L, 0L, stream);
        }

        void close() {
            if (descriptor != 0) {
                Library.call("hipblasLtMatmulDescDestroy", Library.DESC_DESTROY, descriptor);
            }
            for (long layout : layouts) {
                if (layout != 0) {
                    Library.call("hipblasLtMatrixLayoutDestroy", Library.LAYOUT_DESTROY, layout);
                }
            }
            arena.close();
        }
    }

    private static final class Context implements LibraryContext {
        private final long handle;
        private final Map<Key, Product> products = new HashMap<>();

        Context(long handle) {
            this.handle = handle;
        }
    }

    @Override
    public String libraryName() {
        return LIBRARY;
    }

    @Override
    public boolean canHandle(TornadoXPUDevice device) {
        // by name: TornadoVM before 8.2.0 has no constant for HIP
        TornadoVMBackendType backend = device.getTornadoVMBackend();
        return backend.name().equals("HIP") && device instanceof TornadoNativeStreamSupport && Library.available();
    }

    @Override
    public LibraryContext createContext(TornadoXPUDevice device, long executionPlanId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(8, 8);
            Library.call("hipblasLtCreate", Library.CREATE, out);
            return new Context(out.get(C_LONG, 0));
        }
    }

    @Override
    public void dispatch(String function, LibraryInvocation call) {
        Context context = (Context) call.getContext();
        Key key = new Key(function, OP_N + (int) call.getArg(0), OP_N + (int) call.getArg(1), (int) call.getArg(2), (int) call.getArg(3), (int) call.getArg(4), (int) call.getArg(7),
                (int) call.getArg(9), (int) call.getArg(12));
        Product product = context.products.computeIfAbsent(key, p -> new Product(context.handle, p));
        // the stream belongs to the thread that runs the plan, not to the plan alone
        long stream = ((TornadoNativeStreamSupport) call.getDevice()).getNativeStream(call.getExecutionPlanId());
        product.run(context.handle, stream, (float) call.getArg(5), call.getDevicePointer(6), call.getDevicePointer(8), (float) call.getArg(10), call.getDevicePointer(11),
                call.getDevicePointer(13));
    }

    @Override
    public void destroyContext(LibraryContext libraryContext) {
        Context context = (Context) libraryContext;
        context.products.values().forEach(Product::close);
        context.products.clear();
        Library.call("hipblasLtDestroy", Library.DESTROY, context.handle);
    }
}
