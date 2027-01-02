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

import java.util.Arrays;

import ai.beestream.jitnn.Tensor;

/**
 * The GPT architecture, after chapter 4 of "Build a Large Language Model (From Scratch)": builds
 * GPT-2's smallest size, counts its parameters and lets it write, which is noise before training.
 *
 * <pre>run.sh llm.Ch04Gpt ["prompt"]</pre>
 */
public final class Ch04Gpt {

    public static void main(String[] args) throws Exception {
        String prompt = args.length > 0 ? args[0] : "Hello, I am";
        BpeTokenizer tokenizer = BpeTokenizer.gpt2();
        GptConfig config = GptConfig.small(1024);
        GptModel model = new GptModel(config, 123);
        model.train(false);

        long parameters = model.parameterCount();
        System.out.println(config);
        System.out.printf("%,d parameters, %.1f MB as 32-bit floats%n", parameters, parameters * 4 / 1024.0 / 1024);
        System.out.printf("%,d without the head, which GPT-2 shares with the token embedding%n", parameters - (long) config.vocab() * config.dim());

        // an empty prompt starts from an end-of-text token; of a long one, the model sees the end
        int[] ids = tokenizer.encode(prompt.isEmpty() ? BpeTokenizer.END_OF_TEXT : prompt);
        ids = Arrays.copyOfRange(ids, Math.max(0, ids.length - config.context()), ids.length);
        Tensor logits = model.forward(Tensor.of(ids, 1, ids.length));
        System.out.printf("%d tokens in, scores %s out%n%n", ids.length, logits.shape());
        System.out.println(prompt + TextGenerator.greedy(model, tokenizer).complete(prompt, 10));
    }
}
