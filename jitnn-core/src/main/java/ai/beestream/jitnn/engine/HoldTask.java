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

import java.util.Arrays;

import uk.ac.manchester.tornado.api.common.Access;
import uk.ac.manchester.tornado.api.common.LibraryTaskDescriptor;
import uk.ac.manchester.tornado.runtime.common.TornadoXPUDevice;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryContext;
import uk.ac.manchester.tornado.runtime.library.spi.LibraryInvocation;
import uk.ac.manchester.tornado.runtime.library.spi.TornadoLibraryProvider;

/**
 * A library task that does no work, on any backend. TornadoVM gives an array a device buffer only when
 * a task uses it, so the plan that holds {@link SharedWeights} has these tasks and no kernels.
 */
public final class HoldTask implements TornadoLibraryProvider {

    private static final String LIBRARY = "jitnn/hold";

    /** A task that uses {@code arrays} and does nothing with them. */
    static LibraryTaskDescriptor of(Object[] arrays) {
        Access[] access = new Access[arrays.length];
        Arrays.fill(access, Access.READ_ONLY);
        return new LibraryTaskDescriptor().withLibrary(LIBRARY).withFunction("hold").withParameters(arrays).withAccess(access);
    }

    @Override
    public String libraryName() {
        return LIBRARY;
    }

    @Override
    public boolean canHandle(TornadoXPUDevice device) {
        return true;
    }

    @Override
    public LibraryContext createContext(TornadoXPUDevice device, long executionPlanId) {
        return new LibraryContext() {
        };
    }

    @Override
    public void dispatch(String functionName, LibraryInvocation invocation) {
        // the arrays are on the device: that is all there is to do
    }

    @Override
    public void destroyContext(LibraryContext context) {
        // holds nothing
    }
}
