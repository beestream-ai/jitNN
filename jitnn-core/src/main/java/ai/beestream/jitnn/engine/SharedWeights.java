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

import static ai.beestream.jitnn.engine.PlanCompiler.GRAPHS;
import static ai.beestream.jitnn.engine.PlanRunner.awaitWritten;
import static ai.beestream.jitnn.engine.PlanRunner.fetch;
import static ai.beestream.jitnn.engine.Telemetry.transfers;
import static ai.beestream.jitnn.engine.TornadoExecutor.SLOTS;
import static ai.beestream.jitnn.engine.TornadoExecutor.WRITTEN;

import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.beestream.jitnn.JitnnConfig;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.exceptions.TornadoExecutionPlanException;
import uk.ac.manchester.tornado.api.exceptions.TornadoOutOfMemoryException;

/**
 * One device copy of the weights for the plans of all concurrency slots.
 *
 * <p>The device copies belong to a {@link Holder}, a TornadoVM plan that only uploads weights, and the
 * plans that read a weight without writing it use the holder's buffer. A plan that writes the weight
 * (training) keeps a copy of its own. A holder is closed after the last plan that reads from it, and
 * new contents are uploaded into it only while none of those plans is running.
 *
 * <p>Everything here is called with {@code LOCK} held.
 */
final class SharedWeights {

    private static final boolean ENABLED = SLOTS > 1 && JitnnConfig.current().get(JitnnConfig.SHARE_WEIGHTS);

    /** Where TornadoVM orders the work of plans that share buffers. */
    private static final Set<TornadoVMBackendType> BACKENDS = EnumSet.of(TornadoVMBackendType.CUDA, TornadoVMBackendType.HIP, TornadoVMBackendType.OPENCL, TornadoVMBackendType.METAL);

    /** Weights per task of a holder's graph. */
    private static final int TASK_WEIGHTS = 64;

    private SharedWeights() {
    }

    /**
     * Device copies of some weights. No request runs this plan: a plan that reads another's buffers
     * waits at the start of every run for that plan's run to end (TornadoVM takes the lock it runs
     * under), so readers of a plan that served requests would keep losing their turn to it.
     */
    static final class Holder {
        private final String device;
        final ImmutableTaskGraph graph;
        private final TornadoExecutionPlan plan;
        /** The storage each device copy is of, by host array. */
        private final Map<Object, Storage> weights = new IdentityHashMap<>();
        /** The storages whose current contents are on the device. */
        private final Set<Storage> valid = Collections.newSetFromMap(new IdentityHashMap<>());
        private final List<CompiledTrace> readers = new ArrayList<>();
        /** Compilations in progress of plans that will read from it. */
        private int holds;
        /** Plans waiting to upload new contents: no other plan starts reading meanwhile. */
        private int waiting;

        private Holder(String device, List<Storage> storages) {
            this.device = device;
            String name = "jitnn" + GRAPHS.incrementAndGet();
            Devices.pin(name);
            TaskGraph g = new TaskGraph(name);
            Object[] arrays = storages.stream().map(s -> (Object) s.array).toArray();
            g.transferToDevice(DataTransferMode.FIRST_EXECUTION, arrays);
            for (int from = 0; from < arrays.length; from += TASK_WEIGHTS) {
                Object[] some = java.util.Arrays.copyOfRange(arrays, from, Math.min(from + TASK_WEIGHTS, arrays.length));
                g.libraryTask("hold" + from / TASK_WEIGHTS, a -> HoldTask.of(some), some[0]);
            }
            g.persistOnDevice(arrays);
            graph = g.snapshot();
            plan = new TornadoExecutionPlan(graph);
            Devices.apply(plan);
            try {
                plan.execute();
            } catch (RuntimeException e) {
                close();
                throw e;
            }
            for (Storage s : storages) {
                weights.put(s.array, s);
                s.planBound = true;
                if (s.hostValid && s.writer == null) {
                    valid.add(s);
                }
                own(s);
            }
        }

        private void own(Storage s) {
            if (s.deviceCopies == null) {
                s.deviceCopies = new HashMap<>();
            }
            s.deviceCopies.put(device, this);
        }

        private boolean idle() {
            return holds == 0 && readers.stream().allMatch(CompiledTrace::idle);
        }

        private void closeUnused() {
            if (holds == 0 && readers.isEmpty()) {
                weights.values().forEach(s -> {
                    if (s.deviceCopies != null) {
                        s.deviceCopies.remove(device, this);
                    }
                });
                close();
            }
        }

        private void close() {
            PlanCache.whenNothingRecords(() -> {
                try {
                    plan.close();
                } catch (TornadoExecutionPlanException | RuntimeException ignored) {
                    // nothing is lost: the weights are on the host or in the plan that wrote them
                }
            });
        }
    }

    /**
     * Per slot of a plan about to be compiled for {@code layout}, the holder it reads the weight from
     * (null: a copy of its own); null when nothing is shared. Weights no holder has yet are uploaded.
     * {@link #compiled} must follow.
     */
    static Holder[] claim(TraceLayout layout) {
        if (!ENABLED || !BACKENDS.contains(Devices.backend())) {
            return null;
        }
        String device = Devices.key();
        try {
            hold(layout, device);
        } catch (TornadoOutOfMemoryException oom) {
            // as when a plan runs out of memory: this device's other plans are closed first
            if (!PlanCache.evictAllExcept(null)) {
                throw oom;
            }
            hold(layout, device);
        }
        Holder[] from = new Holder[layout.slots().size()];
        for (int i = 0; i < from.length; i++) {
            if (readOnly(layout.kinds(), layout.written(), i)) {
                from[i] = holder(layout.slots().get(i), device);
                from[i].holds++;
            }
        }
        return from;
    }

    private static void hold(TraceLayout layout, String device) {
        List<Storage> missing = new ArrayList<>();
        for (int i = 0; i < layout.slots().size(); i++) {
            if (readOnly(layout.kinds(), layout.written(), i) && holder(layout.slots().get(i), device) == null) {
                missing.add(layout.slots().get(i));
            }
        }
        if (!missing.isEmpty()) {
            new Holder(device, missing);
        }
    }

    /** What holds the device copy of {@code s} on {@code device}; null when nothing does. */
    private static Holder holder(Storage s, String device) {
        Holder h = s.deviceCopies == null ? null : s.deviceCopies.get(device);
        return h != null && h.weights.get(s.array) == s ? h : null;
    }

    private static boolean readOnly(int[] kinds, boolean[] written, int i) {
        return kinds[i] == CompiledTrace.PERSISTENT && !written[i];
    }

    /** Ends the compilation that {@link #claim} began; {@code ct} is the plan, null when it failed. */
    static void compiled(Holder[] from, CompiledTrace ct) {
        if (from == null) {
            return;
        }
        for (Holder h : from) {
            if (h != null) {
                h.holds--;
                if (ct != null && !h.readers.contains(ct)) {
                    h.readers.add(ct);
                }
            }
        }
        if (ct != null) {
            ct.sharedFrom = from;
        } else {
            closeUnused(from);
        }
        WRITTEN.signalAll();
    }

    /** Each holder in {@code from} that no plan reads is closed. */
    private static void closeUnused(Holder[] from) {
        Set<Holder> holders = Collections.newSetFromMap(new IdentityHashMap<>());
        Collections.addAll(holders, from);
        holders.remove(null);
        holders.forEach(Holder::closeUnused);
    }

    /** {@code ct} was closed: it reads from no holder any more. */
    static void detach(CompiledTrace ct) {
        Holder[] from = ct.sharedFrom;
        if (from == null) {
            return;
        }
        ct.sharedFrom = null;
        for (Holder h : from) {
            if (h != null) {
                h.readers.remove(ct);
            }
        }
        closeUnused(from);
    }

    /** Whether slot {@code i} of {@code ct} is read from a holder. */
    static boolean shared(CompiledTrace ct, int i) {
        return ct.sharedFrom != null && ct.sharedFrom[i] != null;
    }

    /**
     * Whether slot {@code i} of {@code ct}, bound to a released storage, can take {@code s} instead
     * ({@link PlanCache#reuse}): a shared buffer can when it has {@code s} already, or when its storage
     * was released and no plan is running on it.
     */
    static boolean rebindable(CompiledTrace ct, int i, Storage s) {
        if (!shared(ct, i)) {
            return true;
        }
        Holder h = ct.sharedFrom[i];
        Holder other = holder(s, h.device);
        if (other != null && other != h) {
            return false;
        }
        Storage held = h.weights.get(ct.arrays[i]);
        return held == s || held.released && h.idle();
    }

    /** Slot {@code i} of {@code ct} took {@code s}: so does the buffer it reads, for later plans too. */
    static void rebound(CompiledTrace ct, int i, Storage s) {
        if (!shared(ct, i)) {
            return;
        }
        Holder h = ct.sharedFrom[i];
        Storage held = h.weights.put(ct.arrays[i], s);
        if (held != s) {
            h.valid.remove(held);
            if (held.deviceCopies != null) {
                held.deviceCopies.remove(h.device, h);
            }
            h.own(s);
        }
    }

    /** The contents of {@code s} changed: what is on the device is old. */
    static void changed(Storage s) {
        if (s.deviceCopies != null) {
            s.deviceCopies.values().forEach(h -> h.valid.remove(s));
        }
    }

    /**
     * Brings the shared weights of {@code ct} up to date before it runs. False when the lock was
     * released to wait, so that something may have changed: call it again.
     */
    static boolean refresh(CompiledTrace ct, List<Storage> slots) {
        if (ct.sharedFrom == null) {
            return true;
        }
        for (int i = 0; i < slots.size(); i++) {
            Holder h = ct.sharedFrom[i];
            if (h == null) {
                continue;
            }
            Storage s = slots.get(i);
            if (s.writer != null) {
                awaitWritten(s, ct);
                return false;
            }
            if (h.valid.contains(s)) {
                continue;
            }
            // new contents: no plan may be reading the buffer while they are uploaded
            if (h.readers.stream().anyMatch(r -> r.busy)) {
                h.waiting++;
                try {
                    WRITTEN.awaitUninterruptibly();
                } finally {
                    if (--h.waiting == 0) {
                        // the plans that let this one go first continue once it runs
                        WRITTEN.signalAll();
                    }
                }
                return false;
            }
            if (!s.hostValid) {
                fetch(s);
                return false;
            }
            transfers[2]++;
            transfers[3] += s.numel;
            h.plan.transferToDevice(s.array);
            h.valid.add(s);
        }
        for (Holder h : ct.sharedFrom) {
            if (h != null && h.waiting > 0) {
                // a plan waits to upload: it goes first, or steady requests would keep it waiting
                WRITTEN.awaitUninterruptibly();
                return false;
            }
        }
        return true;
    }
}
