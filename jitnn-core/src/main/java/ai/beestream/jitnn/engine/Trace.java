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

/** The operators recorded on this thread since the last sync point, in program order. */
final class Trace {

    private static final ThreadLocal<List<Node>> PENDING = ThreadLocal.withInitial(ArrayList::new);
    /** Bytes of the pending operators' outputs (not parameters): what running them allocates at most. */
    private static final ThreadLocal<long[]> BYTES = ThreadLocal.withInitial(() -> new long[1]);
    /**
     * Backward passes recorded on this thread since the last sync, those since the last step mark,
     * and the mark: the number of operators recorded when the last training step ended (-1: none).
     */
    private static final ThreadLocal<int[]> STEPS = ThreadLocal.withInitial(() -> new int[] { 0, 0, -1 });

    private Trace() {
    }

    static void record(Node node) {
        PENDING.get().add(node);
        BYTES.get()[0] += outputBytes(node);
    }

    static List<Node> drain() {
        List<Node> nodes = PENDING.get();
        PENDING.set(new ArrayList<>());
        BYTES.get()[0] = 0;
        int[] st = STEPS.get();
        st[0] = 0;
        st[1] = 0;
        st[2] = -1;
        return nodes;
    }

    /**
     * Takes the first {@code n} pending operators out, leaving the rest pending; for a step mark,
     * so the backward passes recorded since the mark stay counted.
     */
    static List<Node> drainPrefix(int n) {
        List<Node> nodes = PENDING.get();
        List<Node> prefix = new ArrayList<>(nodes.subList(0, n));
        List<Node> rest = new ArrayList<>(nodes.subList(n, nodes.size()));
        PENDING.set(rest);
        long b = 0;
        for (Node node : rest) {
            b += outputBytes(node);
        }
        BYTES.get()[0] = b;
        int[] st = STEPS.get();
        st[0] = st[1];
        st[2] = -1;
        return prefix;
    }

    /** Counts a finished backward pass; returns how many this thread has recorded since the last sync. */
    static int backwardRecorded() {
        int[] st = STEPS.get();
        st[1]++;
        return ++st[0];
    }

    /** Marks the end of a training step at the operators recorded so far. */
    static void markStep() {
        int[] st = STEPS.get();
        st[1] = 0;
        st[2] = PENDING.get().size();
    }

    /** The operators recorded when the last training step ended since the last sync, or -1. */
    static int stepMark() {
        return STEPS.get()[2];
    }

    /** Bytes of the outputs of the operators recorded on this thread and not yet run. */
    static long bytes() {
        return BYTES.get()[0];
    }

    private static long outputBytes(Node node) {
        long b = 0;
        for (ai.beestream.jitnn.Tensor t : node.outputs) {
            Storage s = t.storage();
            if (!s.persistent) {
                b += (long) s.numel * s.dtype.bytes();
            }
        }
        return b;
    }

    /** Takes {@code node} out of this thread's pending operators if it is the last one recorded; true when it did. */
    static boolean removeLast(Node node) {
        List<Node> nodes = PENDING.get();
        if (!nodes.isEmpty() && nodes.get(nodes.size() - 1) == node) {
            nodes.remove(nodes.size() - 1);
            BYTES.get()[0] -= outputBytes(node);
            int[] st = STEPS.get();
            st[2] = Math.min(st[2], nodes.size());
            return true;
        }
        return false;
    }

    static List<Node> pending() {
        return PENDING.get();
    }

    static int size() {
        return PENDING.get().size();
    }
}
