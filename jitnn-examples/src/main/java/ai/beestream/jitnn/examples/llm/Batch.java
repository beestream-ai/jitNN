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

/**
 * {@code rows} sequences of {@code length} tokens and what the model should answer: one target per
 * token for a language model, one per sequence for a classifier.
 *
 * @param weights how much each target counts in the loss, adding up to 1 (0 for padding); null when all count the same
 */
record Batch(int[] inputs, int[] targets, float[] weights, int rows, int length) {

    /** The input tokens [rows, length]. */
    Tensor inputTensor() {
        return Tensor.of(inputs, rows, length);
    }

    /** The targets, flattened. */
    Tensor targetTensor() {
        return Tensor.of(targets, targets.length);
    }
}
