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

import ai.beestream.jitnn.examples.Examples;

/**
 * OpenAI's GPT-2 weights in the model of {@link GptModel}, after chapter 5 of "Build a Large Language
 * Model (From Scratch)": the same code as in {@link Ch05Pretrain}, now writing sentences.
 *
 * <pre>run.sh llm.Ch05Gpt2 ["prompt"] [tokens] [small|medium|large|xl]</pre>
 */
public final class Ch05Gpt2 {

    public static void main(String[] args) throws Exception {
        String prompt = args.length > 0 ? args[0] : "Every effort moves you";
        int tokens = Examples.intArg(args, 1, 25);
        var dir = GptModel.download(args.length > 2 ? args[2] : "small");
        BpeTokenizer tokenizer = BpeTokenizer.load(dir);
        GptModel model = GptModel.pretrained(dir);

        System.out.println("the most likely tokens:\n" + prompt + TextGenerator.greedy(model, tokenizer).complete(prompt, tokens));
        long t0 = System.nanoTime();
        String sampled = TextGenerator.sampling(model, tokenizer, 1.5f, 50, 123).complete(prompt, tokens);
        double seconds = Examples.seconds(t0);
        System.out.println("\ndrawn from the 50 most likely, temperature 1.5:\n" + prompt + sampled);
        System.out.printf("%n%.1f tokens/s%n", tokenizer.encode(sampled).length / seconds);
    }
}
