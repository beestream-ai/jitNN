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

import static ai.beestream.jitnn.engine.PlanRunner.awaitWritten;
import static ai.beestream.jitnn.engine.PlanRunner.fetch;
import static ai.beestream.jitnn.engine.Telemetry.transfers;
import static ai.beestream.jitnn.engine.TornadoExecutor.LOCK;
import static ai.beestream.jitnn.engine.TornadoExecutor.SLOTS;
import static ai.beestream.jitnn.engine.TornadoExecutor.WRITTEN;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.concurrent.TimeUnit;

import ai.beestream.jitnn.JitnnConfig;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;

/**
 * One device copy of the weights for the plans of all concurrency slots.
 *
 * <p>The first plan that reads a persistent storage on a device owns the device copy; plans compiled
 * later that only read the storage use the owner's buffer. A plan that writes the storage (training)
 * keeps a copy of its own. The owner stays open while other plans read its buffers, and new contents
 * are uploaded into a shared buffer only while none of its plans is running.
 *
 * <p>Everything here is called with {@code LOCK} held.
 */
final class SharedWeights {

    private static final boolean ENABLED = SLOTS > 1 && JitnnConfig.current().get(JitnnConfig.SHARE_WEIGHTS);

    /** How long a plan waits for another thread to compile and first run the plan that owns a buffer, before it takes copies of its own. */
    private static final long WAIT_NANOS = TimeUnit.SECONDS.toNanos(60);

    private SharedWeights() {
    }

    /** The device copy of one storage on one device; its plan is null while the owning thread compiles it. */
    static final class Copy {
        private CompiledTrace plan;

        /** The owner's buffer holds the weights only once the owner has run. */
        private boolean ready() {
            return plan != null && plan.executions > 0;
        }
    }

    /** What the plan being compiled for one trace takes from other plans, and what it will own. */
    static final class Claim {
        private final String device = Devices.key();
        /** Per slot, the plan whose buffer the new plan reads (null: its own). */
        final CompiledTrace[] from;
        private final List<Storage> owned = new ArrayList<>();
        private final List<Copy> copies = new ArrayList<>();

        private Claim(int slots) {
            from = new CompiledTrace[slots];
        }
    }

    /** The claims this thread made in the trace it is running. */
    private static final ThreadLocal<List<Claim>> CLAIMS = ThreadLocal.withInitial(ArrayList::new);

    /**
     * Finds the buffers a plan for {@code layout} can read and claims those no plan has yet; null when
     * weights are not shared. Waits (releasing the lock) for owners that have not run yet, and claims
     * nothing until then, so two threads never wait for each other.
     */
    static Claim claim(TraceLayout layout) {
        if (!ENABLED || Devices.backend() != TornadoVMBackendType.CUDA) {
            return null;
        }
        Claim claim = new Claim(layout.slots().size());
        long left = WAIT_NANOS;
        while (pending(layout, claim.device)) {
            if (left <= 0) {
                return null;
            }
            try {
                left = WRITTEN.awaitNanos(left);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return null;
            }
        }
        for (int i = 0; i < claim.from.length; i++) {
            if (!readOnly(layout.kinds(), layout.written(), i)) {
                continue;
            }
            Storage s = layout.slots().get(i);
            Copy copy = copy(s, claim.device);
            if (copy == null) {
                copy = new Copy();
                if (s.deviceCopies == null) {
                    s.deviceCopies = new HashMap<>();
                }
                s.deviceCopies.put(claim.device, copy);
                claim.owned.add(s);
                claim.copies.add(copy);
            } else if (copy.plan.graphOf.containsKey(s.array)) {
                claim.from[i] = copy.plan;
                copy.plan.holds++;
            }
        }
        CLAIMS.get().add(claim);
        return claim;
    }

    private static boolean pending(TraceLayout layout, String device) {
        for (int i = 0; i < layout.kinds().length; i++) {
            if (readOnly(layout.kinds(), layout.written(), i)) {
                Copy copy = copy(layout.slots().get(i), device);
                if (copy != null && !copy.ready()) {
                    return true;
                }
            }
        }
        return false;
    }

    /** The copy of {@code s} on {@code device}; null when there is none or its plan was closed. */
    private static Copy copy(Storage s, String device) {
        Copy copy = s.deviceCopies == null ? null : s.deviceCopies.get(device);
        return copy == null || copy.plan != null && copy.plan.closed ? null : copy;
    }

    private static boolean readOnly(int[] kinds, boolean[] written, int i) {
        return kinds[i] == CompiledTrace.PERSISTENT && !written[i];
    }

    /**
     * Ends the compilation of a claim's plan ({@code ct}; null when it failed). False when a plan it
     * reads from was closed meanwhile: {@code ct} must not run.
     */
    static boolean compiled(Claim claim, CompiledTrace ct) {
        boolean usable = ct != null;
        for (CompiledTrace owner : claim.from) {
            if (owner != null) {
                owner.holds--;
                usable &= !owner.closed;
            }
        }
        if (usable) {
            for (Copy copy : claim.copies) {
                copy.plan = ct;
            }
            for (CompiledTrace owner : claim.from) {
                if (owner != null) {
                    ct.sharedFrom = claim.from;
                    if (!owner.readers.contains(ct)) {
                        owner.readers.add(ct);
                    }
                }
            }
        } else {
            abandon(claim);
        }
        WRITTEN.signalAll();
        return usable;
    }

    /** Ends the trace this thread ran: claims whose plan never ran are given up, and waiting threads go on. */
    static void traceDone() {
        if (!ENABLED) {
            return;
        }
        List<Claim> claims = CLAIMS.get();
        if (!claims.isEmpty()) {
            claims.forEach(SharedWeights::abandon);
            claims.clear();
            WRITTEN.signalAll();
        }
    }

    private static void abandon(Claim claim) {
        for (int i = 0; i < claim.owned.size(); i++) {
            if (!claim.copies.get(i).ready()) {
                claim.owned.get(i).deviceCopies.remove(claim.device, claim.copies.get(i));
            }
        }
    }

    /** The slot of {@code owner} whose buffer is {@code array}. */
    private static int slotOf(CompiledTrace owner, Object array) {
        for (int i = 0; i < owner.arrays.length; i++) {
            if (owner.arrays[i] == array && readOnly(owner.kinds, owner.written, i)) {
                return i;
            }
        }
        throw new IllegalStateException("plan " + owner.name + " does not hold the weights read from it");
    }

    /**
     * Whether slot {@code i} of {@code ct}, bound to a released storage, can take {@code s} instead
     * ({@link PlanCache#reuse}): if the buffer is shared, no plan may be running on it or need it for a storage still in use.
     */
    static boolean rebindable(CompiledTrace ct, int i, Storage s) {
        Copy copy = ENABLED ? copy(s, Devices.key()) : null;
        CompiledTrace owner = ct.sharedFrom == null || ct.sharedFrom[i] == null ? ct : ct.sharedFrom[i];
        if (copy != null && copy.plan != owner) {
            // another plan has, or is being compiled to have, the device copy
            return false;
        }
        if (owner == ct) {
            return idle(ct);
        }
        Storage held = owner.bound[slotOf(owner, ct.arrays[i])];
        return held == s || held.released && idle(owner);
    }

    /** Slot {@code i} of {@code ct} took {@code s}: so does the plan that owns the buffer, and later plans read it there. */
    static void rebound(CompiledTrace ct, int i, Storage s) {
        if (!ENABLED || Devices.backend() != TornadoVMBackendType.CUDA || !readOnly(ct.kinds, ct.written, i)) {
            return;
        }
        CompiledTrace owner = ct.sharedFrom == null || ct.sharedFrom[i] == null ? ct : ct.sharedFrom[i];
        int slot = slotOf(owner, ct.arrays[i]);
        if (owner.bound[slot] != s) {
            owner.bound[slot].validOn.remove(owner);
            owner.bound[slot] = s;
        }
        if (copy(s, Devices.key()) == null && owner.graphOf.containsKey(s.array)) {
            Copy copy = new Copy();
            copy.plan = owner;
            if (s.deviceCopies == null) {
                s.deviceCopies = new HashMap<>();
            }
            s.deviceCopies.put(Devices.key(), copy);
        }
    }

    /** Whether other plans may use the buffer of slot {@code i} of {@code ct}, or it is another plan's. */
    static boolean shared(CompiledTrace ct, int i) {
        return ct.sharedFrom != null && ct.sharedFrom[i] != null || !ct.readers.isEmpty() && readOnly(ct.kinds, ct.written, i);
    }

    /**
     * Brings the shared weights of {@code ct} up to date before it runs. False when the lock was
     * released to wait, so that something may have changed: call it again.
     */
    static boolean refresh(CompiledTrace ct, List<Storage> slots) {
        if (ct.sharedFrom == null && ct.readers.isEmpty()) {
            return true;
        }
        for (int i = 0; i < slots.size(); i++) {
            if (!shared(ct, i)) {
                continue;
            }
            Storage s = slots.get(i);
            CompiledTrace owner = ct.sharedFrom != null && ct.sharedFrom[i] != null ? ct.sharedFrom[i] : ct;
            if (owner.closed) {
                throw new IllegalStateException("plan " + owner.name + ", whose weights " + ct.name + " reads, was closed");
            }
            if (s.writer != null && s.writer != ct) {
                awaitWritten(s, ct);
                return false;
            }
            if (s.validOn.contains(ct)) {
                continue;
            }
            if (s.validOn.contains(owner)) {
                s.validOn.add(ct);
                continue;
            }
            // new contents: no plan may be reading the buffer while they are uploaded
            if (owner != ct && owner.busy || owner.readers.stream().anyMatch(r -> r != ct && r.busy)) {
                WRITTEN.awaitUninterruptibly();
                return false;
            }
            if (!s.hostValid) {
                fetch(s);
                return false;
            }
            transfers[2]++;
            transfers[3] += s.numel;
            owner.plan.transferToDevice(s.array);
            s.validOn.add(owner);
            for (CompiledTrace r : owner.readers) {
                for (int j = 0; j < r.bound.length; j++) {
                    if (r.bound[j] == s && r.sharedFrom[j] == owner) {
                        s.validOn.add(r);
                    }
                }
            }
        }
        return true;
    }

    /** Whether {@code ct} and every plan reading its buffers can be closed now. */
    static boolean idle(CompiledTrace ct) {
        return !ct.busy && !ct.starting && ct.holds == 0 && ct.readers.stream().allMatch(SharedWeights::idle);
    }

    /** Waits until no other thread runs a plan that reads the buffers of {@code ct}, which is about to be closed. */
    static void awaitReaders(CompiledTrace ct) {
        while (!ct.readers.stream().allMatch(SharedWeights::idle)) {
            WRITTEN.awaitUninterruptibly();
        }
    }

    /** Takes a plan that is closing out of its owners' lists. */
    static void detach(CompiledTrace ct) {
        if (ct.sharedFrom != null) {
            for (CompiledTrace owner : ct.sharedFrom) {
                if (owner != null) {
                    owner.readers.remove(ct);
                }
            }
        }
    }
}
