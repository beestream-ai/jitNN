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

import java.io.IOException;
import java.nio.file.Path;

import ai.beestream.jitnn.onnx.OnnxSession;
import ai.beestream.jitnn.tf.TfModel;

/**
 * Loads TensorFlow models through jitnn-tf, which is an optional dependency of jitnn-djl: this is the
 * only class that refers to it, so the engine works without it as long as no TensorFlow model is loaded.
 */
final class TfLoader {

    private TfLoader() {
    }

    /** Whether jitnn-tf is on the class path. */
    static boolean available() {
        try {
            Class.forName("ai.beestream.jitnn.tf.TfModel", false, TfLoader.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    /** A SavedModel directory's signature {@code signature}, or a frozen GraphDef file. */
    static OnnxSession load(Path path, String signature, boolean half) throws IOException {
        return TfModel.load(path, signature, half).session();
    }
}
