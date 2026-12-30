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

import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;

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

    static {
        Runtimes.setup(); // the backends TornadoVM loads, before anything here starts it
    }

    private static final String SPEC = JitnnConfig.current().get(JitnnConfig.DEVICE).trim();
    private static final ThreadLocal<String> CURRENT = ThreadLocal.withInitial(() -> SPEC);
    private static final java.util.Map<String, TornadoVMBackendType> BACKENDS = new java.util.concurrent.ConcurrentHashMap<>();

    static {
        // Native sets TornadoVM properties (tornado.mlx.async, tornado.cuda.payloadAlignment) that TornadoVM's
        // drivers read once, when their classes load: set them before this class first touches a device. On Metal,
        // a driver loaded first kept tornado.mlx.async off while MLX read it on: MLX did not wait, the driver did not
        // wait for MLX, host reads saw zeros, and the MLX probe failed (an FP16 matmul as the first operation).
        Native.requested();
    }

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
        return spec.isEmpty() ? DefaultDevice.SPEC : numbered(spec);
    }

    /** The device plans run on. */
    private static TornadoDevice device() {
        String spec = resolved();
        return spec.isEmpty() ? TornadoExecutionPlan.getDefaultDevice() : tornadoDevice(spec);
    }

    /** The TornadoVM device of a spec: a backend's name ({@code cuda}, {@code cuda:1}) or {@code <driver>:<device>}. */
    static TornadoDevice tornadoDevice(String spec) {
        String[] parts = numbered(spec.trim()).split(":");
        return TornadoExecutionPlan.getDevice(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]));
    }

    private static final java.util.regex.Pattern NAMED = java.util.regex.Pattern.compile("(?i)(metal|cuda|hip|opencl)(?::(\\d+))?");
    private static final java.util.Map<String, String> NUMBERED = new java.util.concurrent.ConcurrentHashMap<>();

    /** {@code <driver>:<device>} for a spec that names a backend, the spec itself otherwise. */
    private static String numbered(String spec) {
        if (!NAMED.matcher(spec).matches()) {
            return spec;
        }
        return NUMBERED.computeIfAbsent(spec, s -> {
            try {
                return resolve(s, Loaded.TYPES);
            } catch (IllegalArgumentException e) {
                Runtimes.Gpu gpu = Runtimes.Gpu.valueOf(s.split(":")[0].toUpperCase(java.util.Locale.ROOT));
                Runtimes.Status status = Runtimes.current().get(gpu);
                throw new IllegalArgumentException(e.getMessage() + (status.usable() ? "" : ": " + status.detail()) + " (java -jar jitnn-<version>.jar lists the devices)", e);
            }
        });
    }

    /**
     * The {@code <driver>:<device>} of a spec that names a backend: {@code cuda} is the first device of
     * the CUDA backend, {@code cuda:1} its second.
     *
     * @param backends the backend type of each TornadoVM backend's first device, in TornadoVM's order;
     *                 null for a backend with no devices or one that cannot start
     */
    static String resolve(String spec, List<TornadoVMBackendType> backends) {
        java.util.regex.Matcher m = NAMED.matcher(spec.trim());
        if (!m.matches()) {
            throw new IllegalArgumentException("not a backend's name: " + spec);
        }
        TornadoVMBackendType type = TornadoVMBackendType.valueOf(m.group(1).toUpperCase(java.util.Locale.ROOT));
        int b = backends.indexOf(type);
        if (b < 0) {
            throw new IllegalArgumentException("no " + Runtimes.Gpu.valueOf(type.name()).label + " device for -Djitnn.device=" + spec);
        }
        return b + ":" + (m.group(2) == null ? "0" : m.group(2));
    }

    /** The backend type of the device plans run on. */
    static TornadoVMBackendType backend() {
        return BACKENDS.computeIfAbsent(key(), k -> device().getTornadoVMBackend());
    }

    private static final java.util.Map<String, Boolean> UPLOADS = new java.util.concurrent.ConcurrentHashMap<>();

    /** Whether {@link CudaUpload} can upload inputs to the device plans run on. */
    static boolean uploads() {
        return backend() == TornadoVMBackendType.CUDA && UPLOADS.computeIfAbsent(key(), k -> {
            try {
                return uk.ac.manchester.tornado.runtime.library.LibraryRegistry.isSupported(CudaUpload.LIBRARY, device());
            } catch (LinkageError e) {
                return false;
            }
        });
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
            TornadoDevice d = device();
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
     * The device spec plans run on unless a thread picks another: {@code -Djitnn.device}, else the
     * default device, as {@code <driver>:<device>} ("0:0" for TornadoVM's own default).
     */
    static String plansDevice() {
        String spec = SPEC.isEmpty() ? DefaultDevice.SPEC : numbered(SPEC);
        return spec.isEmpty() ? "0:0" : spec;
    }

    /**
     * The default device, when {@code -Djitnn.device} is not set ({@code ""} for TornadoVM's own
     * default device, 0:0): see {@link #pick}.
     */
    static String defaultSpec() {
        return DefaultDevice.SPEC;
    }

    /** The TornadoVM properties that choose TornadoVM's default backend; any of them set keeps that default. */
    static final String[] BACKEND_PROPERTIES = Runtimes.BACKEND_PROPERTIES;

    /**
     * Picks the default device: the first device of the first backend that has one, Metal first, then
     * CUDA, then HIP, then the others in TornadoVM's order. Returns {@code ""} when that is TornadoVM's
     * own default device, 0:0, when no backend has a device, or when one of {@link #BACKEND_PROPERTIES}
     * is set: that setting chose TornadoVM's default.
     *
     * <p>TornadoVM's default is backend 0, and OpenCL comes first wherever it is installed: with every
     * driver on the class path (jitnn-VERSION.jar, or an SDK with several backends), Apple silicon would
     * run on Apple's OpenCL instead of Metal, an NVIDIA GPU on OpenCL instead of CUDA, and a host with
     * CUDA but no OpenCL runtime on nothing (an installed backend whose vendor runtime is missing has no
     * devices). With one driver this is TornadoVM's default.
     *
     * @param backends the backend type of each TornadoVM backend's first device, in TornadoVM's order;
     *                 null for a backend with no devices or one that cannot start
     * @param property a system property's value, or null when it is not set
     */
    static String pick(List<TornadoVMBackendType> backends, UnaryOperator<String> property) {
        for (String p : BACKEND_PROPERTIES) {
            if (property.apply(p) != null) {
                return "";
            }
        }
        int best = -1;
        for (int b = 0; b < backends.size(); b++) {
            if (backends.get(b) != null && (best < 0 || rank(backends.get(b)) < rank(backends.get(best)))) {
                best = b;
            }
        }
        return best <= 0 ? "" : best + ":0";
    }

    private static int rank(TornadoVMBackendType type) {
        return switch (type) {
            case METAL -> 0;
            case CUDA -> 1;
            case HIP -> 2;
            default -> 3;
        };
    }

    /** One line per device TornadoVM lists: its name for -Djitnn.device, its number, and the driver's name for it. */
    record Listed(String name, String number, String device) {
    }

    /** The backends and devices TornadoVM loaded, read once. */
    private static final class Loaded {
        /** The backend type of each backend's first device, in TornadoVM's order; null for one with none. */
        static final List<TornadoVMBackendType> TYPES = new ArrayList<>();
        static final List<Listed> DEVICES = new ArrayList<>();
        /** Whether some device is a GPU or another accelerator, not the host CPU (PoCL, Intel's CPU runtime). */
        static final boolean ACCELERATOR;
        /** Whether TornadoVM started at all. */
        static final boolean STARTED;

        static {
            boolean accelerator = false;
            boolean started = false;
            try {
                uk.ac.manchester.tornado.api.TornadoRuntime runtime = uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider.getTornadoRuntime();
                started = true;
                for (int b = 0; b < runtime.getNumBackends(); b++) {
                    TornadoVMBackendType type = null;
                    try {
                        uk.ac.manchester.tornado.api.TornadoBackend backend = runtime.getBackend(b);
                        for (int d = 0; d < backend.getNumDevices(); d++) {
                            TornadoDevice device = backend.getDevice(d);
                            if (d == 0) {
                                type = device.getTornadoVMBackend();
                            }
                            accelerator |= device.getDeviceType() != uk.ac.manchester.tornado.api.enums.TornadoDeviceType.CPU;
                            DEVICES.add(new Listed(device.getTornadoVMBackend().name().toLowerCase(java.util.Locale.ROOT) + ":" + d, b + ":" + d,
                                    device.getPhysicalDevice().getDeviceName()));
                        }
                    } catch (RuntimeException | LinkageError e) {
                        // a backend that cannot start
                    }
                    TYPES.add(type);
                }
            } catch (Throwable e) {
                // no TornadoVM runtime, or none of its drivers started
            }
            ACCELERATOR = accelerator;
            STARTED = started;
        }
    }

    /** Whether TornadoVM lists a GPU or another accelerator (starts TornadoVM). */
    static boolean accelerator() {
        return Loaded.ACCELERATOR;
    }

    /** The devices TornadoVM lists (starts TornadoVM). */
    static List<Listed> listed() {
        return Loaded.DEVICES;
    }

    /** Whether the user picked the device ({@code -Djitnn.device}). */
    static boolean requested() {
        return !SPEC.isEmpty();
    }

    private static final class DefaultDevice {
        static final String SPEC = find();

        private static String find() {
            if (!Loaded.STARTED) {
                return ""; // no TornadoVM runtime: TornadoVM's default reports why
            }
            // the tornado.enabled.backends jitNN set itself is not a choice of the user's
            String found = pick(Loaded.TYPES, p -> Runtimes.setByJitnn(p) ? null : System.getProperty(p));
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
        plan.withDevice(tornadoDevice(spec));
    }
}
