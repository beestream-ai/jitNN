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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

/**
 * How a plan is cut into task graphs: no graph holds more tasks than the budget, counting the joins
 * added at a graph's end for side streams (NCCL's started all-reduce) still forked there.
 */
class GraphSplitTest {

    private static final int MAX = PlanCompiler.CUDA_GRAPH_TASKS;

    /** A plan under construction: one or more tasks per node, in node order. */
    private static final class Plan {
        final List<Emitter.Spec> tasks = new ArrayList<>();
        int nodes;

        Plan plain(int count) {
            for (int i = 0; i < count; i++) {
                tasks.add(new Emitter.Spec("t" + tasks.size(), null, null, nodes++));
            }
            return this;
        }

        Plan fork(String key) {
            tasks.add(new Emitter.Spec("t" + tasks.size(), null, null, nodes++, key, 1));
            return this;
        }

        Plan join(String key) {
            tasks.add(new Emitter.Spec("t" + tasks.size(), null, null, nodes++, key, 2));
            return this;
        }

        Plan forks(String prefix, int count) {
            for (int i = 0; i < count; i++) {
                fork(prefix + i);
            }
            return this;
        }

        Plan joins(String prefix, int count) {
            for (int i = 0; i < count; i++) {
                join(prefix + i);
            }
            return this;
        }
    }

    /**
     * Tasks a graph over {@code [from, to)} holds, counted here independently of the compiler: its
     * tasks, less each join whose fork is outside the graph, plus a join at its end for each fork
     * whose join is outside it.
     */
    private static int holds(Plan p, int from, int to, boolean joinsAtEnd) {
        Map<String, Integer> forkNode = new HashMap<>();
        Map<String, Integer> joinNode = new HashMap<>();
        for (Emitter.Spec s : p.tasks) {
            if (s.joinKind() == 1) {
                forkNode.put(s.join(), s.node());
            } else if (s.joinKind() == 2) {
                joinNode.put(s.join(), s.node());
            }
        }
        int n = 0;
        for (Emitter.Spec s : p.tasks) {
            if (s.node() < from || s.node() >= to) {
                continue;
            }
            if (joinsAtEnd && s.joinKind() == 2) {
                int f = forkNode.get(s.join());
                if (f < from) {
                    continue;
                }
            }
            n++;
            if (joinsAtEnd && s.joinKind() == 1) {
                Integer j = joinNode.get(s.join());
                if (j == null || j >= to) {
                    n++;
                }
            }
        }
        return n;
    }

    /** Splits {@code p}, checks the ranges cover every node in order and fit the budget, returns per-graph task counts. */
    private static int[] split(Plan p, boolean joinsAtEnd) {
        List<int[]> ranges = PlanCompiler.split(p.tasks, p.nodes, MAX, joinsAtEnd);
        int[] sizes = new int[ranges.size()];
        int at = 0;
        for (int g = 0; g < ranges.size(); g++) {
            int[] r = ranges.get(g);
            assertEquals(at, r[0], "graph " + g + " starts where the last one ended");
            assertTrue(r[1] > r[0], "graph " + g + " is not empty");
            at = r[1];
            sizes[g] = holds(p, r[0], r[1], joinsAtEnd);
            assertTrue(sizes[g] <= MAX, "graph " + g + " holds " + sizes[g] + " tasks");
        }
        assertEquals(p.nodes, at, "every node is in a graph");
        return sizes;
    }

    @Test
    void outstandingReductionsCountAgainstTheBudget() {
        // the review's case: counting tasks only, nodes [0, 240) are one graph of 223 tasks and 17
        // started reductions, and the 17 joins added at its end make 257
        Plan p = new Plan().plain(223).forks("r", 17).joins("r", 17).plain(10);
        int[] sizes = split(p, true);
        // 223 tasks + 8 forks + their 8 joins at the end = 239; a 9th fork would make 241
        assertArrayEquals(new int[] { 0, 231 }, PlanCompiler.split(p.tasks, p.nodes, MAX, true).get(0));
        // the second graph: 9 forks joined inside it, the 8 joins of the first graph's forks left out, 10 tasks
        assertArrayEquals(new int[] { 239, 9 + 9 + 10 }, sizes);
    }

    @Test
    void oneTaskOverTheBoundaryStartsANewGraph() {
        // 206 + 17 forks + 17 joins at the end = 240 fits; one more task at the end does not
        Plan fits = new Plan().plain(206).forks("r", 17);
        assertArrayEquals(new int[] { MAX }, split(fits, true));
        Plan over = new Plan().plain(206).forks("r", 17).plain(1).joins("r", 17);
        int[] sizes = split(over, true);
        assertEquals(2, sizes.length);
        assertEquals(MAX, sizes[0]);
        assertEquals(1, sizes[1]);
        // one more fork instead costs two tasks: 207 + 17 + 17 = 241
        Plan oneMoreFork = new Plan().plain(207).forks("r", 17);
        int[] forked = split(oneMoreFork, true);
        assertEquals(2, forked.length);
        assertEquals(MAX - 1, forked[0]);
    }

    @Test
    void aForkJoinedInTheSameGraphCountsOnce() {
        Plan p = new Plan().plain(222).forks("r", 9).joins("r", 9);
        assertArrayEquals(new int[] { MAX }, split(p, true));
        Plan over = new Plan().plain(223).forks("r", 9).joins("r", 9);
        int[] sizes = split(over, true);
        assertEquals(2, sizes.length);
    }

    @Test
    void withoutJoinsAtTheEndOnlyTasksCount() {
        // no CUDA graph capture: forks stay open across graphs and every joining task is added where it is
        Plan p = new Plan().plain(223).forks("r", 17).joins("r", 17).plain(10);
        int[] sizes = split(p, false);
        assertEquals(MAX, sizes[0]);
        assertArrayEquals(new int[] { 0, MAX }, PlanCompiler.split(p.tasks, p.nodes, MAX, false).get(0));
    }

    @Test
    void severalTasksPerNodeStayTogether() {
        // a node's tasks (a reduction's pack, all-reduce start and unpack) never straddle two graphs
        Plan p = new Plan();
        for (int i = 0; i < 100; i++) {
            int node = p.nodes++;
            p.tasks.add(new Emitter.Spec("t" + p.tasks.size(), null, null, node));
            p.tasks.add(new Emitter.Spec("t" + p.tasks.size(), null, null, node, "r" + i, 1));
            p.tasks.add(new Emitter.Spec("t" + p.tasks.size(), null, null, node));
        }
        for (int i = 0; i < 100; i++) {
            p.join("r" + i);
        }
        int[] sizes = split(p, true);
        // 4 tasks per node with its join at the end: 60 nodes = 240
        assertEquals(MAX, sizes[0]);
    }

    @Test
    void carryCopiesAreNodesOfTheirOwn() {
        // the review's case: a last node of one task and 256 carried values; with the copies in that
        // node it was one node of 257 tasks, a graph TornadoVM rejects at jitnn.graph.maxTasks=256
        Emitter e = new Emitter("carry", new java.util.IdentityHashMap<>(), java.util.Set.of());
        e.beginNode(null);
        e.task(Emitter.grid1D(1), (g, id) -> {
        });
        int carries = 256;
        for (int i = 0; i < carries; i++) {
            e.carry(new uk.ac.manchester.tornado.api.types.arrays.FloatArray(4), new uk.ac.manchester.tornado.api.types.arrays.FloatArray(4), 4);
        }
        assertEquals(1 + carries, e.uses.size(), "one node per carry copy");
        for (int i = 1; i <= carries; i++) {
            assertEquals(2, e.uses.get(i).size(), "copy " + i + " uses its source and destination");
        }
        for (boolean joinsAtEnd : new boolean[] { true, false }) {
            List<int[]> ranges = PlanCompiler.split(e.tasks, e.uses.size(), PlanCompiler.GRAPH_TASK_LIMIT, joinsAtEnd);
            assertEquals(2, ranges.size());
            int at = 0;
            for (int[] r : ranges) {
                long tasks = e.tasks.stream().filter(t -> t.node() >= r[0] && t.node() < r[1]).count();
                assertTrue(tasks <= PlanCompiler.GRAPH_TASK_LIMIT, "graph [" + r[0] + ", " + r[1] + ") holds " + tasks + " tasks");
                assertEquals(at, r[0]);
                at = r[1];
            }
            assertEquals(e.uses.size(), at);
        }
    }
}
