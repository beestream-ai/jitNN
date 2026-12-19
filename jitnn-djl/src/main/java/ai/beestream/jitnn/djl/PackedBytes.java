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
package ai.beestream.jitnn.djl;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * 8-bit values packed four to an INT32 word (value i in bits 8 (i % 4) to 8 (i % 4) + 7 of word i / 4), unpacked to
 * and packed from FP32 by one kernel each ({@link JitnnNDArray#packed}). Built from bitwise and cast operators, an
 * unpack was 31 kernels and a pack 22 (shift and mask constants made on the device, one operator per byte lane).
 */
final class PackedBytes {

    private PackedBytes() {
    }

    /** y[i] = byte i of the words (sign-extended when sgn != 0; not named signed, a C keyword), one thread per value. */
    public static void unpackBytes(KernelContext kc, IntArray words, FloatArray y, int n, int sgn) {
        int i = kc.globalIdx;
        if (i < n) {
            int w = words.get(i >> 2);
            int s = (i & 3) << 3;
            int b;
            b = (w >> s) & 255;
            if (sgn != 0) {
                b = (b ^ 128) - 128;
            }
            y.set(i, (float) b);
        }
    }

    /** words[j] = values 4j .. 4j + 3 (integers in [0, 255]) as bytes 0 .. 3, one thread per word. */
    public static void packBytes(KernelContext kc, FloatArray v, IntArray words, int m) {
        int j = kc.globalIdx;
        if (j < m) {
            int k = j << 2;
            int w = (int) v.get(k);
            w = w | ((int) v.get(k + 1) << 8);
            w = w | ((int) v.get(k + 2) << 16);
            w = w | ((int) v.get(k + 3) << 24);
            words.set(j, w);
        }
    }

    /** iattr = [count, signed]: the first count bytes of the INT32 words as FP32 [count]. */
    private static final CustomOp UNPACK = CustomOp.builder("jitnn.djl.unpackBytes")
            .inputs(DType.I32)
            .output((in, a) -> Shape.of(a[0]), DType.F32)
            .launch((e, n) -> {
                IntArray w = e.i32(n.in(0));
                FloatArray y = e.f32(n.out(0));
                int count = n.out(0).numel();
                int sgn = n.iattr[1];
                e.task(Emitter.grid1D(count), (g, id) -> g.task(id, PackedBytes::unpackBytes, e.context(), w, y, count, sgn));
            })
            .reference(n -> {
                IntArray w = (IntArray) n.in(0).storage().host();
                FloatArray y = (FloatArray) n.out(0).storage().host();
                for (int i = 0; i < n.out(0).numel(); i++) {
                    int b = (w.get(i >> 2) >> ((i & 3) * 8)) & 255;
                    if (n.iattr[1] != 0) {
                        b = (b ^ 128) - 128;
                    }
                    y.set(i, b);
                }
            })
            .build();

    /** FP32 [4m] (integers in [0, 255]) as INT32 words [m]. */
    private static final CustomOp PACK = CustomOp.builder("jitnn.djl.packBytes")
            .inputs(DType.F32)
            .output((in, a) -> Shape.of(in[0].numel() / 4), DType.I32)
            .launch((e, n) -> {
                FloatArray v = e.f32(n.in(0));
                IntArray w = e.i32(n.out(0));
                int m = n.out(0).numel();
                e.task(Emitter.grid1D(m), (g, id) -> g.task(id, PackedBytes::packBytes, e.context(), v, w, m));
            })
            .reference(n -> {
                FloatArray v = (FloatArray) n.in(0).storage().host();
                IntArray w = (IntArray) n.out(0).storage().host();
                for (int j = 0; j < n.out(0).numel(); j++) {
                    int x = 0;
                    for (int k = 0; k < 4; k++) {
                        x |= (int) v.get(4 * j + k) << (8 * k);
                    }
                    w.set(j, x);
                }
            })
            .build();

    /** The first {@code count} values of {@code words}, FP32, in the shape {@code dims}: one kernel. */
    static Tensor unpack(Tensor words, int count, boolean signed, int[] dims) {
        if (count < 0 || count > 4L * words.numel()) {
            throw new IllegalArgumentException("unpack: count " + count + " exceeds 4 * " + words.numel() + " words");
        }
        return UNPACK.apply(new int[] { count, signed ? 1 : 0 }, null, words).reshape(dims);
    }

    /** {@code v} (FP32, integers in [0, 255], a multiple of 4 values) packed four to a word: one kernel. */
    static Tensor pack(Tensor v) {
        if (v.numel() % 4 != 0) {
            throw new IllegalArgumentException("pack: needs a multiple of 4 values, got " + v.numel());
        }
        return PACK.apply(v.reshape(-1));
    }
}
