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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Predicate;

import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.engine.Runtimes.Check;
import ai.beestream.jitnn.engine.Runtimes.Gpu;
import ai.beestream.jitnn.engine.Runtimes.State;
import ai.beestream.jitnn.engine.Runtimes.Status;

/**
 * Which TornadoVM backends jitNN loads ({@link Runtimes}), on fake hosts: the operating system, the
 * drivers on the class path and the vendor libraries that load.
 */
class RuntimesTest {

    private static final Predicate<Gpu> ALL_DRIVERS = g -> true;

    private static Function<String, Check> libraries(String... found) {
        Set<String> f = Set.of(found);
        return api -> f.contains(api) ? Check.FOUND : Check.MISSING;
    }

    private static Map<Gpu, Status> linux(String... found) {
        return Runtimes.statuses(false, ALL_DRIVERS, libraries(found));
    }

    @Test
    void macOsLoadsMetalAndOpenClOnly() {
        Map<Gpu, Status> s = Runtimes.statuses(true, ALL_DRIVERS, libraries(Runtimes.OPENCL));
        assertEquals(State.FOUND, s.get(Gpu.METAL).state());
        assertEquals(State.FOUND, s.get(Gpu.OPENCL).state());
        assertEquals(State.OTHER_OS, s.get(Gpu.CUDA).state());
        assertEquals(State.OTHER_OS, s.get(Gpu.HIP).state());
        assertEquals("metal,opencl", Runtimes.enabledBackends(s));
        assertEquals("", Runtimes.missing(s));    // nothing a Mac could install
    }

    @Test
    void nvidiaWithTheToolkitLoadsCudaAndOpenCl() {
        Map<Gpu, Status> s = linux(Runtimes.OPENCL, Runtimes.LIBCUDA, Runtimes.NVRTC);
        assertEquals(State.OTHER_OS, s.get(Gpu.METAL).state());
        assertEquals(State.MISSING, s.get(Gpu.HIP).state());
        assertEquals("cuda,opencl", Runtimes.enabledBackends(s));
        assertEquals("", Runtimes.partial(s));     // no ROCm is nothing to warn about on an NVIDIA machine
    }

    @Test
    void nvidiaWithoutTheToolkitRunsOnOpenClAndSaysWhy() {
        Map<Gpu, Status> s = linux(Runtimes.OPENCL, Runtimes.LIBCUDA);
        assertEquals(State.PARTIAL, s.get(Gpu.CUDA).state());
        assertEquals("opencl", Runtimes.enabledBackends(s));
        assertTrue(Runtimes.partial(s).startsWith("CUDA: NVIDIA driver found, but no CUDA Toolkit (NVRTC)"), Runtimes.partial(s));
    }

    @Test
    void rocmWithoutHipRtcIsPartial() {
        Map<Gpu, Status> s = linux(Runtimes.OPENCL, Runtimes.AMDHIP);
        assertEquals(State.PARTIAL, s.get(Gpu.HIP).state());
        assertEquals("opencl", Runtimes.enabledBackends(s));
    }

    @Test
    void everyRuntimeLoadsCudaHipAndOpenCl() {
        Map<Gpu, Status> s = linux(Runtimes.OPENCL, Runtimes.LIBCUDA, Runtimes.NVRTC, Runtimes.AMDHIP, Runtimes.HIPRTC);
        assertEquals("cuda,hip,opencl", Runtimes.enabledBackends(s));
        assertFalse(Runtimes.noneUsable(s));
    }

    @Test
    void noRuntimeRunsOnTheHostAndSaysWhatIsMissing() {
        Map<Gpu, Status> s = linux();
        assertTrue(Runtimes.noneUsable(s));
        assertNull(Runtimes.enabledBackends(s));  // TornadoVM is not used at all
        assertEquals("CUDA: no NVIDIA driver (libcuda); HIP: no ROCm (amdhip64); OpenCL: no OpenCL driver (libOpenCL)", Runtimes.missing(s));
        String cpu = Runtimes.hostMessage(Runtimes.missing(s), true);
        assertTrue(cpu.startsWith("[jitnn] no GPU: CUDA: no NVIDIA driver") && cpu.contains("running on the CPU backend"), cpu);
        assertTrue(Runtimes.hostMessage("x", false).contains("add --add-modules jdk.incubator.vector"));
    }

    @Test
    void oneUsableDriverChangesNothing() {
        // an SDK for one backend: TornadoVM loads what it has
        Map<Gpu, Status> s = Runtimes.statuses(false, g -> g == Gpu.CUDA, libraries(Runtimes.LIBCUDA, Runtimes.NVRTC));
        assertEquals(State.ABSENT, s.get(Gpu.OPENCL).state());
        assertNull(Runtimes.enabledBackends(s));
    }

    @Test
    void aDriverForAnotherOsIsFilteredOut() {
        // Metal and OpenCL drivers on Linux: only OpenCL loads
        Map<Gpu, Status> s = Runtimes.statuses(false, g -> g == Gpu.METAL || g == Gpu.OPENCL, libraries(Runtimes.OPENCL));
        assertEquals("opencl", Runtimes.enabledBackends(s));
    }

    @Test
    void aLibraryJitnnCannotCheckDoesNotDropItsBackend() {
        // the driver is found, the compiler cannot be checked: TornadoVM decides
        Map<Gpu, Status> s = Runtimes.statuses(false, ALL_DRIVERS,
                api -> api.equals(Runtimes.LIBCUDA) ? Check.FOUND : api.equals(Runtimes.NVRTC) ? Check.UNKNOWN : Check.MISSING);
        assertEquals(State.FOUND, s.get(Gpu.CUDA).state());
        assertEquals("cuda", Runtimes.enabledBackends(s));
    }

    /** TornadoVM 8.3's CUDA driver does not export its check: jitNN loads libcuda itself, as the loader finds it. */
    @Test
    void anUnexportedCheckFallsBackToTheDynamicLoader() {
        List<String> tried = new ArrayList<>();
        Function<String, Check> unexported = api -> Check.UNKNOWN;
        // a driver that installs only libcuda.so.1, as NVIDIA's packages and WSL do
        Check found = Runtimes.check(Runtimes.LIBCUDA, unexported, (names, symbol) -> {
            tried.addAll(names);
            assertEquals("cuInit", symbol);
            return names.contains("libcuda.so.1") ? Check.FOUND : Check.MISSING;
        });
        assertEquals(Check.FOUND, found);
        assertEquals("libcuda.so.1", tried.get(0));
        assertEquals(Check.MISSING, Runtimes.check(Runtimes.LIBCUDA, unexported, (names, symbol) -> Check.MISSING));
        assertEquals(Check.FOUND, Runtimes.check(Runtimes.AMDHIP, unexported, (names, symbol) -> names.contains("libamdhip64.so.6") ? Check.FOUND : Check.MISSING));
        // the kernel compilers are left to TornadoVM, and the loader is not asked
        assertEquals(Check.UNKNOWN, Runtimes.check(Runtimes.NVRTC, unexported, (names, symbol) -> { throw new AssertionError(); }));
        // TornadoVM's own answer wins when jitNN can call it
        assertEquals(Check.MISSING, Runtimes.check(Runtimes.LIBCUDA, api -> Check.MISSING, (names, symbol) -> Check.FOUND));
    }

    @Test
    void noNvidiaDriverStillSaysSo() {
        Map<Gpu, Status> s = Runtimes.statuses(false, g -> g == Gpu.CUDA,
                api -> Runtimes.check(api, a -> Check.UNKNOWN, (names, symbol) -> Check.MISSING));
        assertTrue(Runtimes.noneUsable(s));
        assertEquals("CUDA: no NVIDIA driver (libcuda)", Runtimes.missing(s));
    }

    public static final class Available {
        public static boolean isAvailable() {
            return true;
        }
    }

    public static final class Unavailable {
        public static boolean isAvailable() {
            return false;
        }
    }

    @Test
    void tornadoCheckIsCalledOnlyWhereItsPackageIsExported() {
        ClassLoader cl = RuntimesTest.class.getClassLoader();
        assertEquals(Check.FOUND, Runtimes.tornadoCheck(Available.class.getName(), cl));
        assertEquals(Check.MISSING, Runtimes.tornadoCheck(Unavailable.class.getName(), cl));
        assertEquals(Check.UNKNOWN, Runtimes.tornadoCheck(RuntimesTest.class.getName(), cl));      // no isAvailable
        assertEquals(Check.UNKNOWN, Runtimes.tornadoCheck("no.such.DriverAPI", cl));
        // a public class whose package its module does not export, like ...drivers.cuda.ffm
        assertEquals(Check.UNKNOWN, Runtimes.tornadoCheck("jdk.internal.icu.lang.UCharacter", cl));
    }

    @Test
    void loadsAskTheDynamicLoader() {
        assertEquals(Check.MISSING, Runtimes.loads(List.of("libjitnn-no-such-library.so.1"), "cuInit"));
        String libc = Runtimes.macOs() ? "/usr/lib/libSystem.B.dylib" : "libc.so.6";
        assertEquals(Check.FOUND, Runtimes.loads(List.of("libjitnn-no-such-library.so.1", libc), "malloc"));
        assertEquals(Check.MISSING, Runtimes.loads(List.of(libc), "jitnnNoSuchSymbol"));
    }

    @Test
    void theReportListsTheRuntimesAndMarksTheDevicePlansRunOn() {
        Map<Gpu, Status> s = Runtimes.statuses(true, ALL_DRIVERS, libraries(Runtimes.OPENCL));
        String report = Runtimes.report(s, ai.beestream.jitnn.Backend.TORNADO, "1:0",
                java.util.List.of(new Devices.Listed("opencl:0", "0:0", "Apple M4 Pro"), new Devices.Listed("metal:0", "1:0", "Apple M4 Pro")), true);
        assertTrue(report.contains("CUDA     not on macOS"), report);
        assertTrue(report.contains("metal:0    1:0   Apple M4 Pro   <- plans run here"), report);
        assertTrue(report.contains("Backend: tornado, on metal:0 (1:0)"), report);
    }
}
