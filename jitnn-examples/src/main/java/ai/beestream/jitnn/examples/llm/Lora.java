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
package ai.beestream.jitnn.examples.llm;

import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;

/**
 * Low-rank adaptation (LoRA) of a linear layer: instead of changing its [out, in] weight, training
 * learns an update x A B through a bottleneck of {@code rank} features. B starts at zero, so the
 * model starts out unchanged.
 */
final class Lora extends Module {

    private final Tensor a;
    private final Tensor b;
    private final float scale;

    Lora(Linear linear, int rank, float alpha, long seed) {
        float bound = (float) (1 / Math.sqrt(rank));
        this.a = parameter(Tensor.uniform(seed, -bound, bound, linear.weight().dim(1), rank));
        this.b = parameter(Tensor.zeros(rank, linear.weight().dim(0)));
        this.scale = alpha / rank;
    }

    @Override
    public Tensor forward(Tensor x) {
        return x.matmul(a).matmul(b).mul(scale);
    }

    /** {@code linear} of {@code x}, plus the update when there is one. */
    static Tensor apply(Linear linear, Lora lora, Tensor x) {
        Tensor y = linear.forward(x);
        return lora == null ? y : y.add(lora.forward(x));
    }
}
