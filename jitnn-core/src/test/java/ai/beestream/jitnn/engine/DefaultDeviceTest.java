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

import static uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.CUDA;
import static uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.HIP;
import static uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.METAL;
import static uk.ac.manchester.tornado.api.enums.TornadoVMBackendType.OPENCL;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;

import org.junit.jupiter.api.Test;

import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;

/**
 * The default device when -Djitnn.device is not set ({@link Devices#pick}), on fake backend lists in
 * TornadoVM's order: OpenCL 0, CUDA 1, HIP 2, Metal 3 with every driver on the class path; null for
 * a backend with no devices or one that cannot start.
 */
class DefaultDeviceTest {

    private static final UnaryOperator<String> NONE = p -> null;

    private static List<TornadoVMBackendType> backends(TornadoVMBackendType... types) {
        return Arrays.asList(types);
    }

    @Test
    void metalComesFirst() {
        assertEquals("3:0", Devices.pick(backends(OPENCL, CUDA, HIP, METAL), NONE));
        assertEquals("3:0", Devices.pick(backends(OPENCL, null, null, METAL), NONE));     // Apple silicon, the one jar
    }

    @Test
    void thenCuda() {
        assertEquals("1:0", Devices.pick(backends(OPENCL, CUDA, null, null), NONE));     // NVIDIA, the one jar
        assertEquals("1:0", Devices.pick(backends(OPENCL, CUDA, HIP, null), NONE));
    }

    @Test
    void thenHip() {
        assertEquals("2:0", Devices.pick(backends(OPENCL, null, HIP, null), NONE));      // AMD, the one jar
    }

    @Test
    void backendsWithoutDevicesAreSkipped() {
        assertEquals("1:0", Devices.pick(backends(null, CUDA, null, null), NONE));       // CUDA, no OpenCL runtime
        assertEquals("2:0", Devices.pick(backends(null, null, OPENCL), NONE));
    }

    @Test
    void tornadoVmsOwnDefaultIsEmpty() {
        assertEquals("", Devices.pick(backends(OPENCL, null, null, null), NONE));        // only OpenCL: 0:0
        assertEquals("", Devices.pick(backends(CUDA), NONE));                            // an SDK with one driver
        assertEquals("", Devices.pick(backends(METAL, OPENCL), NONE));                   // Metal already first
    }

    @Test
    void noDeviceAtAllIsEmpty() {
        assertEquals("", Devices.pick(backends(), NONE));
        assertEquals("", Devices.pick(backends(null, null, null, null), NONE));
    }

    @Test
    void aTornadoVmBackendPropertyKeepsItsDefault() {
        for (String property : new String[] { "tornado.enabled.backends", "tornado.metal.priority", "tornado.cuda.priority", "tornado.hip.priority", "tornado.opencl.priority" }) {
            UnaryOperator<String> set = Map.of(property, "20")::get;
            assertEquals("", Devices.pick(backends(OPENCL, CUDA, HIP, METAL), set), property);
        }
    }

    @Test
    void backendNamesPickThatBackendsDevice() {
        List<TornadoVMBackendType> oneJarOnMac = backends(OPENCL, METAL);
        assertEquals("1:0", Devices.resolve("metal", oneJarOnMac));
        assertEquals("0:0", Devices.resolve("opencl", oneJarOnMac));
        assertEquals("0:0", Devices.resolve("OpenCL:0", oneJarOnMac));
        List<TornadoVMBackendType> rog = backends(OPENCL, CUDA, HIP);
        assertEquals("1:1", Devices.resolve("cuda:1", rog));
        assertEquals("2:0", Devices.resolve("hip", rog));
        assertEquals("1:0", Devices.resolve("cuda", backends(null, CUDA)));   // OpenCL loaded, without devices
    }

    @Test
    void aBackendWithoutDevicesCannotBeNamed() {
        IllegalArgumentException e = org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> Devices.resolve("cuda", backends(OPENCL, METAL)));
        assertEquals("no CUDA device for -Djitnn.device=cuda", e.getMessage());
    }

    @Test
    void otherPropertiesDoNotMatter() {
        UnaryOperator<String> set = Map.of("tornado.device.memory", "4GB")::get;
        assertEquals("1:0", Devices.pick(backends(OPENCL, CUDA), set));
    }
}
