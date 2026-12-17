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
import java.lang.foreign.SymbolLookup;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.Collectors;

import ai.beestream.jitnn.JitnnConfig;

/**
 * Which TornadoVM backends jitNN loads: those whose driver is on the class path, that run on this
 * operating system (Metal on macOS; CUDA and HIP elsewhere; OpenCL everywhere) and whose vendor
 * runtime is installed, as TornadoVM itself finds it (its drivers' {@code isAvailable} checks, which
 * load the libraries but start no backend). Where a driver does not export that check, jitNN loads the
 * vendor library itself by the names TornadoVM uses, so the dynamic loader searches for it as it would
 * for TornadoVM ({@code LD_LIBRARY_PATH}, the ldconfig cache, the system directories). jitNN names them in {@code tornado.enabled.backends}
 * before TornadoVM starts, so the others are neither started nor listed, and the device numbers count
 * only the loaded ones (on macOS: OpenCL 0, Metal 1).
 *
 * <p>Nothing changes when every driver on the class path is usable (an SDK for one backend), with
 * {@code -Djitnn.tornado.backends=all}, or when {@code tornado.enabled.backends} or a
 * {@code tornado.<backend>.priority} is already set: that setting chose.
 */
final class Runtimes {

    /** The TornadoVM backends, in the order jitNN prefers them. */
    enum Gpu {
        METAL("metal", "Metal", "uk.ac.manchester.tornado.drivers.metal.MetalTornadoDriverProvider"),
        CUDA("cuda", "CUDA", "uk.ac.manchester.tornado.drivers.cuda.CUDATornadoDriverProvider"),
        HIP("hip", "HIP", "uk.ac.manchester.tornado.drivers.hip.HIPTornadoDriverProvider"),
        OPENCL("opencl", "OpenCL", "uk.ac.manchester.tornado.drivers.opencl.OCLTornadoDriverProvider");

        /** The name in {@code tornado.enabled.backends} and {@code -Djitnn.device}. */
        final String id;
        final String label;
        final String provider;

        Gpu(String id, String label, String provider) {
            this.id = id;
            this.label = label;
            this.provider = provider;
        }
    }

    enum State {
        /** The vendor runtime is installed: the backend can run. */
        FOUND,
        /** Part of the vendor runtime is installed, not enough to compile kernels. */
        PARTIAL,
        /** The vendor runtime is not installed. */
        MISSING,
        /** The backend does not run on this operating system. */
        OTHER_OS,
        /** The driver is not on the class path. */
        ABSENT
    }

    /** What a check of a vendor library found. */
    enum Check {
        /** The library loads. */
        FOUND,
        /** The library is not installed, or does not load. */
        MISSING,
        /** jitNN cannot tell: TornadoVM's check is out of its reach and it has no other way to look. */
        UNKNOWN
    }

    record Status(State state, String detail) {
        boolean usable() {
            return state == State.FOUND;
        }
    }

    /** The TornadoVM properties that choose its backends; set by the user, jitNN leaves the choice to them. */
    static final String[] BACKEND_PROPERTIES = { "tornado.enabled.backends", "tornado.metal.priority", "tornado.cuda.priority", "tornado.hip.priority", "tornado.opencl.priority" };

    /** The vendor libraries, as TornadoVM's drivers look for them. */
    static final String OPENCL = "uk.ac.manchester.tornado.drivers.opencl.ffm.OpenCLAPI";
    static final String LIBCUDA = "uk.ac.manchester.tornado.drivers.cuda.ffm.CUDADriverAPI";
    static final String NVRTC = "uk.ac.manchester.tornado.drivers.cuda.ffm.NVRTCAPI";
    static final String AMDHIP = "uk.ac.manchester.tornado.drivers.hip.ffm.HIPDriverAPI";
    static final String HIPRTC = "uk.ac.manchester.tornado.drivers.hip.ffm.HIPRTCAPI";

    /**
     * A vendor library jitNN can load itself when TornadoVM's check of it is out of reach: the file
     * names TornadoVM's driver tries, in its order, and a symbol the driver needs from it.
     */
    record Library(List<String> names, String symbol) {
    }

    /** The driver libraries jitNN can look for itself; the kernel compilers (NVRTC, hipRTC) it leaves to TornadoVM. */
    static final Map<String, Library> LIBRARIES = Map.of(
            LIBCUDA, new Library(List.of("libcuda.so.1", "libcuda.so", "nvcuda.dll"), "cuInit"),
            AMDHIP, new Library(List.of("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"), "hipInit"),
            OPENCL, new Library(List.of("libOpenCL.so.1", "libOpenCL.so", "OpenCL.dll", "/System/Library/Frameworks/OpenCL.framework/OpenCL"), "clGetPlatformIDs"));

    /**
     * The state of each backend.
     *
     * @param macOs     whether this is macOS
     * @param installed whether a backend's driver is on the class path
     * @param available whether one of the vendor libraries above loads; a library jitNN cannot check
     *                  does not keep its backend from loading
     */
    static Map<Gpu, Status> statuses(boolean macOs, Predicate<Gpu> installed, Function<String, Check> available) {
        Map<Gpu, Status> s = new EnumMap<>(Gpu.class);
        for (Gpu g : Gpu.values()) {
            s.put(g, status(g, macOs, installed, available));
        }
        return s;
    }

    private static Status status(Gpu g, boolean macOs, Predicate<Gpu> installed, Function<String, Check> check) {
        Predicate<String> available = api -> check.apply(api) != Check.MISSING;
        if (!installed.test(g)) {
            return new Status(State.ABSENT, "not in this TornadoVM");
        }
        switch (g) {
            case METAL:
                return macOs ? new Status(State.FOUND, "found") : new Status(State.OTHER_OS, "macOS only");
            case CUDA:
                if (macOs) {
                    return new Status(State.OTHER_OS, "not on macOS");
                }
                if (!available.test(LIBCUDA)) {
                    return new Status(State.MISSING, "no NVIDIA driver (libcuda)");
                }
                return available.test(NVRTC) ? new Status(State.FOUND, "found")
                        : new Status(State.PARTIAL, "NVIDIA driver found, but no CUDA Toolkit (NVRTC), which compiles CUDA kernels: install it, or set CUDA_PATH to it");
            case HIP:
                if (macOs) {
                    return new Status(State.OTHER_OS, "not on macOS");
                }
                if (!available.test(AMDHIP)) {
                    return new Status(State.MISSING, "no ROCm (amdhip64)");
                }
                return available.test(HIPRTC) ? new Status(State.FOUND, "found")
                        : new Status(State.PARTIAL, "ROCm runtime found, but no hipRTC, which compiles HIP kernels: set ROCM_PATH or HIP_PATH to the ROCm root");
            default:
                return available.test(OPENCL) ? new Status(State.FOUND, "found") : new Status(State.MISSING, "no OpenCL driver (libOpenCL)");
        }
    }

    /**
     * Whether the vendor library behind {@code api} loads: TornadoVM's own check when jitNN can call it,
     * otherwise the library loaded by jitNN itself, by the names in {@link #LIBRARIES}.
     *
     * @param tornado what TornadoVM's check says, {@link Check#UNKNOWN} when jitNN cannot call it
     * @param loader  whether one of a library's names loads and has its symbol
     */
    static Check check(String api, Function<String, Check> tornado, BiFunction<List<String>, String, Check> loader) {
        Check c = tornado.apply(api);
        if (c != Check.UNKNOWN) {
            return c;
        }
        Library lib = LIBRARIES.get(api);
        return lib == null ? Check.UNKNOWN : loader.apply(lib.names(), lib.symbol());
    }

    /**
     * What TornadoVM's {@code isAvailable} check of a vendor library says, or {@link Check#UNKNOWN} when
     * jitNN cannot call it: the driver does not export the check's package (TornadoVM 8.3's CUDA and
     * HIP drivers), or this TornadoVM has no such check.
     */
    static Check tornadoCheck(String className, ClassLoader classLoader) {
        Class<?> api;
        try {
            api = Class.forName(className, false, classLoader);
        } catch (ClassNotFoundException | LinkageError e) {
            return Check.UNKNOWN;
        }
        if (!api.getModule().isExported(api.getPackageName(), Runtimes.class.getModule())) {
            return Check.UNKNOWN;
        }
        try {
            return (Boolean) api.getMethod("isAvailable").invoke(null) ? Check.FOUND : Check.MISSING;
        } catch (NoSuchMethodException | IllegalAccessException e) {
            return Check.UNKNOWN;
        } catch (Throwable e) {
            return Check.MISSING; // the library fails to load
        }
    }

    /**
     * Whether one of {@code names} loads, through the dynamic loader as TornadoVM loads it, and has
     * {@code symbol}; {@link Check#UNKNOWN} when this process may not load native libraries.
     */
    static Check loads(List<String> names, String symbol) {
        for (String name : names) {
            try (Arena arena = Arena.ofConfined()) {
                if (SymbolLookup.libraryLookup(name, arena).find(symbol).isPresent()) {
                    return Check.FOUND;
                }
            } catch (IllegalArgumentException e) {
                // not found under this name
            } catch (IllegalCallerException e) {
                return Check.UNKNOWN; // native access denied
            }
        }
        return Check.MISSING;
    }

    /**
     * The value jitNN gives {@code tornado.enabled.backends}, or null to leave TornadoVM's own choice:
     * the usable backends, when some installed driver is not usable.
     */
    static String enabledBackends(Map<Gpu, Status> statuses) {
        List<String> usable = new ArrayList<>();
        boolean filtered = false;
        for (Map.Entry<Gpu, Status> e : statuses.entrySet()) {
            if (e.getValue().usable()) {
                usable.add(e.getKey().id);
            } else if (e.getValue().state() != State.ABSENT) {
                filtered = true;
            }
        }
        return filtered && !usable.isEmpty() ? String.join(",", usable) : null;
    }

    /** Whether no backend can run: no driver is on the class path, or none of their runtimes is installed. */
    static boolean noneUsable(Map<Gpu, Status> statuses) {
        return statuses.values().stream().noneMatch(Status::usable);
    }

    /**
     * Why jitNN runs on the host instead of a GPU: each backend this operating system could run, with
     * what is missing for it (an empty string when nothing is missing).
     */
    static String missing(Map<Gpu, Status> statuses) {
        return statuses.entrySet().stream()
                .filter(e -> e.getValue().state() == State.MISSING || e.getValue().state() == State.PARTIAL)
                .map(e -> e.getKey().label + ": " + e.getValue().detail())
                .collect(Collectors.joining("; "));
    }

    /** The backends whose runtime is only partly installed, with what is missing ("" for none). */
    static String partial(Map<Gpu, Status> statuses) {
        return statuses.entrySet().stream()
                .filter(e -> e.getValue().state() == State.PARTIAL)
                .map(e -> e.getKey().label + ": " + e.getValue().detail())
                .collect(Collectors.joining("; "));
    }

    /**
     * What jitNN finds: the state of each backend, the devices TornadoVM lists with their names and
     * numbers for {@code -Djitnn.device}, and the backend and device plans run on.
     *
     * @param device the {@code <driver>:<device>} plans run on, or null on the host
     */
    static String report(Map<Gpu, Status> statuses, ai.beestream.jitnn.Backend backend, String device, List<Devices.Listed> devices, boolean vectorApi) {
        StringBuilder sb = new StringBuilder();
        sb.append("jitNN on ").append(System.getProperty("os.name")).append(' ').append(System.getProperty("os.arch"))
                .append(", Java ").append(Runtime.version()).append('\n');
        sb.append("GPU runtimes:\n");
        for (Map.Entry<Gpu, Status> e : statuses.entrySet()) {
            sb.append(String.format("  %-8s %s%n", e.getKey().label, e.getValue().detail()));
        }
        if (!devices.isEmpty()) {
            sb.append("Devices (-Djitnn.device=<name> or <number>):\n");
            for (Devices.Listed d : devices) {
                sb.append(String.format("  %-10s %-5s %s%s%n", d.name(), d.number(), d.device(), d.number().equals(device) ? "   <- plans run here" : ""));
            }
        }
        sb.append("Backend: ").append(backend.name().toLowerCase(Locale.ROOT));
        if (backend == ai.beestream.jitnn.Backend.TORNADO && device != null) {
            devices.stream().filter(d -> d.number().equals(device)).findFirst().ifPresent(d -> sb.append(", on ").append(d.name()).append(" (").append(d.number()).append(')'));
        } else if (backend != ai.beestream.jitnn.Backend.TORNADO && !vectorApi) {
            sb.append(" (add --add-modules jdk.incubator.vector for the faster cpu backend)");
        }
        return sb.append('\n').toString();
    }

    /** The message when jitNN runs on the host because no GPU can run: what is missing, and what runs instead. */
    static String hostMessage(String why, boolean vectorApi) {
        String runs = vectorApi ? "running on the CPU backend"
                : "running on the reference backend (add --add-modules jdk.incubator.vector for the faster CPU backend)";
        return "[jitnn] no GPU: " + why + ". jitNN is " + runs + "; -Djitnn.backend=cpu or =reference picks it without this message";
    }

    // --- this process -----------------------------------------------------------------------------

    private static final class Setup {
        static final boolean TORNADOVM = present("uk.ac.manchester.tornado.runtime.TornadoCoreRuntime");
        static final boolean USER_CHOSE = userChose();
        static final Map<Gpu, Status> STATUSES = TORNADOVM ? statuses(macOs(), g -> present(g.provider), Setup::available) : absent();
        static final String ENABLED = apply();

        private static boolean userChose() {
            for (String p : BACKEND_PROPERTIES) {
                if (System.getProperty(p) != null) {
                    return true;
                }
            }
            return false;
        }

        private static String apply() {
            String enabled = enabledBackends(STATUSES);
            boolean all = JitnnConfig.current().get(JitnnConfig.TORNADO_BACKENDS).equals("all");
            if (enabled == null || USER_CHOSE || all) {
                return null;
            }
            System.setProperty("tornado.enabled.backends", enabled);
            if (JitnnConfig.current().get(JitnnConfig.VERBOSE)) {
                System.err.println("[jitnn] TornadoVM backends: " + enabled + " (" + STATUSES.entrySet().stream()
                        .filter(e -> !e.getValue().usable() && e.getValue().state() != State.ABSENT)
                        .map(e -> e.getKey().label + ": " + e.getValue().detail()).collect(Collectors.joining("; ")) + ")");
            }
            return enabled;
        }

        private static Check available(String api) {
            return check(api, a -> tornadoCheck(a, Runtimes.class.getClassLoader()), Runtimes::loads);
        }

        private static Map<Gpu, Status> absent() {
            Map<Gpu, Status> s = new EnumMap<>(Gpu.class);
            for (Gpu g : Gpu.values()) {
                s.put(g, new Status(State.ABSENT, "no TornadoVM"));
            }
            return s;
        }
    }

    private static boolean present(String className) {
        try {
            Class.forName(className, false, Runtimes.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    static boolean macOs() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("mac");
    }

    /**
     * Chooses the backends TornadoVM loads, once, before TornadoVM starts; every path into TornadoVM
     * calls it first. Returns the {@code tornado.enabled.backends} jitNN set, or null.
     */
    static String report(ai.beestream.jitnn.Backend backend, String device, List<Devices.Listed> devices, boolean vectorApi) {
        return report(current(), backend, device, devices, vectorApi);
    }

    static String setup() {
        return Setup.ENABLED;
    }

    /** Whether a TornadoVM runtime is on the class path. */
    static boolean tornadoVm() {
        return Setup.TORNADOVM;
    }

    /** The state of each backend in this process. */
    static Map<Gpu, Status> current() {
        return Setup.STATUSES;
    }

    /** Whether {@code property} was set by jitNN rather than by the user. */
    static boolean setByJitnn(String property) {
        return property.equals("tornado.enabled.backends") && Setup.ENABLED != null;
    }

    private Runtimes() {
    }
}
