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
package ai.beestream.jitnn.ops;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Node;
import org.junit.jupiter.api.Test;

/** When a channels-last rewrite on cuDNN is kept: its activation conversions against its convolutions' traffic. */
class ChannelsLastRuleTest {

    private static Tensor act(DType t, int c, int hw) {
        return Tensor.result(Shape.of(1, c, hw, 1), t);
    }

    private static Node node(ai.beestream.jitnn.engine.Op op, Tensor in, Tensor out) {
        return new Node(op, new Tensor[] { in }, new Tensor[] { out }, null, null, true);
    }

    /** A convolution c -> c over hw pixels, converted to channels-last before ({@code in}) and back after ({@code out}). */
    private static void conv(List<Node> nodes, DType t, int c, int hw, boolean in, boolean out) {
        Tensor x = act(t, c, hw);
        Tensor xl = x;
        if (in) {
            xl = act(t, c, hw);
            nodes.add(node(ChannelsLast.TO_LAST, x, xl));
        }
        Tensor yl = act(t, c, hw);
        nodes.add(node(ChannelsLast.CONV, xl, yl));
        if (out) {
            nodes.add(node(ChannelsLast.TO_FIRST, yl, act(t, c, hw)));
        }
    }

    @Test
    void isolatedConvolutionsRunChannelsFirst() {
        // each convolution converted in and out (SSD300's scattered TF32 convolutions): conversions equal the traffic, plus a residual input
        List<Node> nodes = new ArrayList<>();
        for (int i = 0; i < 6; i++) {
            conv(nodes, DType.F32, 256, 1444, true, true);
        }
        nodes.add(node(ChannelsLast.TO_LAST, act(DType.F32, 1024, 1444), act(DType.F32, 1024, 1444)));
        assertFalse(ChannelsLast.cudnnPays(nodes));
    }

    @Test
    void chainedConvolutionsStayChannelsLast() {
        // a chain converted once at each end
        List<Node> nodes = new ArrayList<>();
        conv(nodes, DType.F32, 256, 1444, true, false);
        for (int i = 0; i < 4; i++) {
            conv(nodes, DType.F32, 256, 1444, false, false);
        }
        conv(nodes, DType.F32, 256, 1444, false, true);
        assertTrue(ChannelsLast.cudnnPays(nodes));
    }

    @Test
    void weightConversionsDoNotCount() {
        List<Node> nodes = new ArrayList<>();
        Tensor w = Tensor.persistent(Tensor.of(new float[64 * 64 * 9], 64, 64, 3, 3));
        // the weight's kept channels-last copy is persistent, written once (lastWeight)
        Tensor wl = Tensor.persistent(Tensor.of(new float[64 * 64 * 9], 64, 3, 3, 64));
        nodes.add(node(ChannelsLast.TO_LAST, w, wl));
        conv(nodes, DType.F32, 64, 16, true, true);
        assertTrue(ChannelsLast.cudnnPays(nodes));
        w.release();
        wl.release();
    }

    @Test
    void halfRewritesAreKept() {
        List<Node> nodes = new ArrayList<>();
        for (int i = 0; i < 3; i++) {
            conv(nodes, DType.F16, 256, 1444, true, true);
        }
        nodes.add(node(ChannelsLast.TO_LAST, act(DType.F16, 1024, 1444), act(DType.F16, 1024, 1444)));
        assertTrue(ChannelsLast.cudnnPays(nodes));
    }

    // review round 1, finding 1: the rule was measured with TF32 only; strict FP32 on an explicitly named cuDNN keeps its layout

    @Test
    void ruleOnlyWithTf32() {
        assertTrue(ChannelsLast.cudnnRule(true, () -> true));
        assertFalse(ChannelsLast.cudnnRule(false, () -> true), "strict FP32 (cuDNN named in jitnn.native, TF32 off) is not decided by the rule");
        assertFalse(ChannelsLast.cudnnRule(true, () -> false));
    }

    // finding 2: a persistent activation (an image, a residual kept between calls) is converted on every call

    @Test
    void persistentActivationConversionsCount() {
        // one convolution converted in and out, plus a persistent residual converted to channels-last: 3 against 2
        List<Node> nodes = new ArrayList<>();
        Tensor image = Tensor.persistent(Tensor.of(new float[256 * 1444], 1, 256, 1444, 1));
        Tensor residual = Tensor.persistent(Tensor.of(new float[256 * 1444], 1, 256, 1444, 1));
        Tensor xl = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.TO_LAST, image, xl));
        Tensor yl = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.CONV, xl, yl));
        nodes.add(node(ChannelsLast.TO_LAST, residual, act(DType.F32, 256, 1444)));
        nodes.add(node(ChannelsLast.TO_FIRST, yl, act(DType.F32, 256, 1444)));
        assertFalse(ChannelsLast.cudnnPays(nodes));
        // a pinned output that is persistent is written back to NCHW on every call: 3 against 2
        List<Node> pinned = new ArrayList<>();
        Tensor out = Tensor.persistent(Tensor.of(new float[256 * 1444], 1, 256, 1444, 1));
        Tensor xl2 = act(DType.F32, 256, 1444);
        pinned.add(node(ChannelsLast.TO_LAST, act(DType.F32, 256, 1444), xl2));
        Tensor yl2 = act(DType.F32, 256, 1444);
        pinned.add(node(ChannelsLast.CONV, xl2, yl2));
        pinned.add(node(ChannelsLast.TO_LAST, act(DType.F32, 256, 1444), act(DType.F32, 256, 1444)));
        pinned.add(node(ChannelsLast.TO_FIRST, yl2, out));
        assertFalse(ChannelsLast.cudnnPays(pinned));
        image.release();
        residual.release();
        out.release();
    }

    // finding 3: Winograd convolutions the rewrite emits move data too; sums do not overflow

    @Test
    void winogradTrafficCounts() {
        // converted in once and out once, plus one residual: 3 conversions against 1 library and 2 Winograd convolutions
        List<Node> nodes = new ArrayList<>();
        Tensor x = act(DType.F32, 256, 1444);
        Tensor xl = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.TO_LAST, x, xl));
        Tensor a = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.WINOGRAD, xl, a));
        Tensor b = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.WINOGRAD, a, b));
        Tensor c = act(DType.F32, 256, 1444);
        nodes.add(node(ChannelsLast.CONV, b, c));
        nodes.add(node(ChannelsLast.TO_LAST, act(DType.F32, 256, 1444), act(DType.F32, 256, 1444)));
        nodes.add(node(ChannelsLast.TO_FIRST, c, act(DType.F32, 256, 1444)));
        assertTrue(ChannelsLast.cudnnPays(nodes));
        // 2^30 elements in and out (no storage is allocated): their sum does not fit an int
        List<Node> large = new ArrayList<>();
        large.add(node(ChannelsLast.CONV, Tensor.result(Shape.of(1, 1024, 1024, 1024), DType.F32), Tensor.result(Shape.of(1, 1024, 1024, 1024), DType.F32)));
        large.add(node(ChannelsLast.TO_LAST, act(DType.F32, 16, 16), act(DType.F32, 16, 16)));
        assertTrue(ChannelsLast.cudnnPays(large));
    }
}
