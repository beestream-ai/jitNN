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

import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;

import org.junit.jupiter.api.Test;

import ai.beestream.jitnn.engine.Runtimes.Gpu;
import ai.beestream.jitnn.engine.Runtimes.State;
import ai.beestream.jitnn.engine.Runtimes.Status;

/**
 * Which TornadoVM backends jitNN loads ({@link Runtimes}), on fake hosts: the operating system, the
 * drivers on the class path and the vendor libraries that load.
 */
class RuntimesTest {

    private static final Predicate<Gpu> ALL_DRIVERS = g -> true;

    private static Predicate<String> libraries(String... found) {
        return Set.of(found)::contains;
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
    void theReportListsTheRuntimesAndMarksTheDevicePlansRunOn() {
        Map<Gpu, Status> s = Runtimes.statuses(true, ALL_DRIVERS, libraries(Runtimes.OPENCL));
        String report = Runtimes.report(s, ai.beestream.jitnn.Backend.TORNADO, "1:0",
                java.util.List.of(new Devices.Listed("opencl:0", "0:0", "Apple M4 Pro"), new Devices.Listed("metal:0", "1:0", "Apple M4 Pro")), true);
        assertTrue(report.contains("CUDA     not on macOS"), report);
        assertTrue(report.contains("metal:0    1:0   Apple M4 Pro   <- plans run here"), report);
        assertTrue(report.contains("Backend: tornado, on metal:0 (1:0)"), report);
    }
}
