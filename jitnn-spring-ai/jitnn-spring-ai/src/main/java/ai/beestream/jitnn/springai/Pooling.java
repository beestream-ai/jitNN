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
package ai.beestream.jitnn.springai;

/** How the vectors of a text's tokens become the text's one vector; the model's card says which it was trained with. */
public enum Pooling {

    /** The mean over the text's tokens, special tokens included (all-MiniLM, E5, GTE). */
    MEAN,

    /** The first token's vector, BERT's {@code [CLS]} (BGE). */
    CLS,

    /** The last token's vector. */
    LAST_TOKEN
}
