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

import java.util.List;

/** The engine side of the embedding model. Several threads may embed at once. */
interface Embedder extends AutoCloseable {

    /** The texts' vectors, in order, and the number of tokens embedded. */
    record Result(List<float[]> vectors, int tokens) {
    }

    /** The width of the vectors. */
    int dimensions();

    Result embed(List<String> texts);

    @Override
    void close();
}
