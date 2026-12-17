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

import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;

import ai.beestream.jitnn.JitnnConfig;

/**
 * The device compiled plans run on: {@code -Djitnn.device=<driver>:<device>} (the numbering of
 * {@code tornado --devices}), else the default device ({@link #defaultSpec}); a thread may run on
 * another device with {@link Engine#onDevice} (one thread per rank in data-parallel training).
 */
final class Devices {

    private static final String SPEC = JitnnConfig.current().get(JitnnConfig.DEVICE).trim();
    private static final ThreadLocal<String> CURRENT = ThreadLocal.withInitial(() -> SPEC);
    private static final java.util.Map<String, TornadoVMBackendType> BACKENDS = new java.util.concurrent.ConcurrentHashMap<>();

    private Devices() {
    }

    static String key() {
        String spec = CURRENT.get();
        return spec.isEmpty() ? "default" : spec;
    }

    /** The device spec of this thread ("" for the default device). */
    static String current() {
        return CURRENT.get();
    }

    static void set(String spec) {
        CURRENT.set(spec == null ? SPEC : spec.trim());
    }

    /** The device spec plans run on: this thread's, else the default device's ("" for TornadoVM's own). */
    private static String resolved() {
        String spec = CURRENT.get();
        return spec.isEmpty() ? DefaultDevice.SPEC : spec;
    }

    /** The device plans run on. */
    private static TornadoDevice device() {
        String spec = resolved();
        if (spec.isEmpty()) {
            return TornadoExecutionPlan.getDefaultDevice();
        }
        String[] parts = spec.split(":");
        return TornadoExecutionPlan.getDevice(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]));
    }

    /** The backend type of the device plans run on. */
    static TornadoVMBackendType backend() {
        return BACKENDS.computeIfAbsent(key(), k -> device().getTornadoVMBackend());
    }

    private static final java.util.Map<String, Long> LOCAL_MEMORY = new java.util.concurrent.ConcurrentHashMap<>();

    /** Bytes of local (shared, threadgroup) memory a work-group may use on the device plans run on. */
    static long localMemory() {
        return LOCAL_MEMORY.computeIfAbsent(key(), k -> device().getDeviceLocalMemorySize());
    }

    private static final java.util.Map<String, Integer> GROUP_THREADS = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Threads a work-group may have on the device plans run on, as the driver reports it: 1024 on
     * CUDA and Metal, 256 on Apple silicon's OpenCL.
     */
    static int maxGroupThreads() {
        return GROUP_THREADS.computeIfAbsent(key(), k -> device().getPhysicalDevice().getMaxThreadsPerBlock());
    }

    private static final java.util.Map<String, Boolean> FRAGMENTS = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Whether TornadoVM's matrix fragments run on the matrix units of the device plans run on (WMMA on
     * AMD RDNA3/RDNA4 under HIP) in groups of 32 lanes; false on TornadoVM before 8.3.0, which has none.
     */
    static boolean matrixFragments() {
        return FRAGMENTS.computeIfAbsent(key(), k -> {
            String spec = CURRENT.get();
            TornadoDevice d;
            if (spec.isEmpty()) {
                d = TornadoExecutionPlan.getDefaultDevice();
            } else {
                String[] parts = spec.split(":");
                d = TornadoExecutionPlan.getDevice(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]));
            }
            try {
                var caps = d.getMatrixFragmentCaps();
                return caps.matrixUnits() && caps.groupSize() == 32;
            } catch (LinkageError e) {
                return false;
            }
        });
    }

    private static final java.util.Map<String, String> NAMES = new java.util.concurrent.ConcurrentHashMap<>();

    /** The name of the device plans run on, as the driver reports it (e.g. "NVIDIA A100 80GB PCIe"). */
    static String name() {
        return NAMES.computeIfAbsent(key(), k -> device().getPhysicalDevice().getDeviceName());
    }

    /**
     * Pins a task graph to the device before its tasks are added.
     *
     * <p>WORKAROUND(TornadoVM): a task's sketch is built when the task is added, for the
     * graph's device at that moment (the default device unless {@code <graph>.device} is set);
     * {@code withDevice} on the plan comes too late for backend-specific intrinsics such as the
     * Metal simdgroup matrix calls, which fail to sketch on OpenCL.
     */
    static void pin(String graphName) {
        String spec = resolved();
        if (!spec.isEmpty()) {
            System.setProperty(graphName + ".device", spec);
        }
    }

    /**
     * The default device, when {@code -Djitnn.device} is not set: the first device of the first backend
     * that has one, Metal first, then CUDA, then the others in TornadoVM's order ({@code ""} when that is
     * TornadoVM's own default device, 0:0).
     *
     * <p>TornadoVM's default is backend 0, and OpenCL comes first wherever it is installed: with every
     * driver on the class path (jitnn-VERSION.jar), Apple silicon would run on Apple's OpenCL instead of
     * Metal, an NVIDIA GPU on OpenCL instead of CUDA, and a host with CUDA but no OpenCL runtime on
     * nothing (an installed backend whose vendor runtime is missing has no devices). With one driver,
     * as with an SDK for one backend, this is TornadoVM's default. Setting {@code tornado.enabled.backends}
     * or a {@code tornado.<backend>.priority} keeps TornadoVM's default, which that setting chose.
     */
    static String defaultSpec() {
        return DefaultDevice.SPEC;
    }

    private static final class DefaultDevice {
        static final String SPEC = find();

        private static String find() {
            for (String p : new String[] { "tornado.enabled.backends", "tornado.metal.priority", "tornado.cuda.priority", "tornado.opencl.priority", "tornado.hip.priority" }) {
                if (System.getProperty(p) != null) {
                    return "";
                }
            }
            String found = "";
            int rank = Integer.MAX_VALUE;
            try {
                uk.ac.manchester.tornado.api.TornadoRuntime runtime = uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider.getTornadoRuntime();
                for (int b = 0; b < runtime.getNumBackends(); b++) {
                    int r;
                    try {
                        uk.ac.manchester.tornado.api.TornadoBackend backend = runtime.getBackend(b);
                        if (backend.getNumDevices() == 0) {
                            continue;
                        }
                        TornadoVMBackendType type = backend.getDevice(0).getTornadoVMBackend();
                        r = type == TornadoVMBackendType.METAL ? 0 : type == TornadoVMBackendType.CUDA ? 1 : 2;
                    } catch (RuntimeException | LinkageError e) {
                        continue; // a backend that cannot start
                    }
                    if (r < rank) {
                        rank = r;
                        found = b + ":0";
                    }
                }
            } catch (Throwable e) {
                return ""; // no TornadoVM runtime: TornadoVM's default reports why
            }
            if (found.equals("0:0")) {
                found = "";
            }
            if (!found.isEmpty() && JitnnConfig.current().get(JitnnConfig.VERBOSE)) {
                System.err.println("[jitnn] default device " + found + " (-Djitnn.device picks another)");
            }
            return found;
        }
    }

    /**
     * The OpenCL device on the host CPU ({@code <driver>:<device>}) that runs the operators the CPU
     * backend has no kernel for, or null: {@code -Djitnn.cpu.opencl=auto} (the default) takes the first
     * OpenCL device of type CPU (PoCL, the Intel CPU runtime) when a TornadoVM runtime is present and
     * the JVM's signal chaining library is preloaded, {@code off} none, anything else is a device spec.
     *
     * <p>The CPU OpenCL drivers install signal handlers of their own, which take signals the JVM
     * raises on purpose (safepoint polls, implicit null checks): the process dies of a SIGSEGV
     * without an error report, at a random point. {@code LD_PRELOAD=$JAVA_HOME/lib/libjsig.so} keeps
     * the JVM's handlers first; without it {@code auto} leaves the device alone and says so.
     */
    static String hostOpenCl() {
        return HostOpenCl.SPEC;
    }

    private static final class HostOpenCl {
        static final String SPEC = find();

        private static String find() {
            String p = JitnnConfig.current().get(JitnnConfig.CPU_OPENCL).trim();
            if (p.equals("off")) {
                return null;
            }
            if (!p.equals("auto")) {
                return p;
            }
            String found = null;
            try {
                Class.forName("uk.ac.manchester.tornado.runtime.TornadoCoreRuntime", false, Devices.class.getClassLoader());
                uk.ac.manchester.tornado.api.TornadoRuntime runtime = uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider.getTornadoRuntime();
                for (int b = 0; b < runtime.getNumBackends() && found == null; b++) {
                    uk.ac.manchester.tornado.api.TornadoBackend backend = runtime.getBackend(b);
                    for (int d = 0; d < backend.getNumDevices(); d++) {
                        TornadoDevice device = backend.getDevice(d);
                        if (device.getTornadoVMBackend() == TornadoVMBackendType.OPENCL && device.getDeviceType() == uk.ac.manchester.tornado.api.enums.TornadoDeviceType.CPU) {
                            found = b + ":" + d;
                            break;
                        }
                    }
                }
            } catch (Throwable e) {
                // no TornadoVM runtime, or none of its drivers started
            }
            if (found != null && !signalChaining()) {
                System.err.println("[jitnn] the CPU backend leaves OpenCL device " + found + " alone: its driver's signal handlers crash the JVM unless "
                        + "LD_PRELOAD=$JAVA_HOME/lib/libjsig.so is set; operators without a CPU kernel run their reference");
                return null;
            }
            return found;
        }

        private static boolean signalChaining() {
            String preload = System.getenv("LD_PRELOAD");
            return preload != null && preload.contains("libjsig");
        }
    }

    static void apply(TornadoExecutionPlan plan) {
        String spec = resolved();
        if (spec.isEmpty()) {
            return;
        }
        String[] parts = spec.split(":");
        TornadoDevice device = TornadoExecutionPlan.getDevice(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]));
        plan.withDevice(device);
    }
}
