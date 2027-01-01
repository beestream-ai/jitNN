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

/**
 * From text to training data, after chapter 2 of "Build a Large Language Model (From Scratch)":
 * learns a small byte-pair vocabulary from a short story, encodes the story with GPT-2's vocabulary,
 * and slides a window over it to get inputs and the tokens that follow them.
 *
 * <pre>run.sh llm.Ch02Tokens ["text"]</pre>
 */
public final class Ch02Tokens {

    public static void main(String[] args) throws Exception {
        String text = args.length > 0 ? args[0] : "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace.";
        String story = Data.theVerdict();

        BpeTokenizer own = BpeTokenizer.train(story, 1000);
        int[] storyTokens = own.encode(story);
        System.out.printf("own vocabulary: %d tokens learned from %,d characters, which become %,d tokens%n", own.vocabSize(), story.length(), storyTokens.length);
        show(own, text);

        BpeTokenizer gpt2 = BpeTokenizer.load(GptModel.download("small"));
        int[] tokens = gpt2.encode(story);
        System.out.printf("%nGPT-2's vocabulary: %,d tokens; the story becomes %,d%n", gpt2.vocabSize(), tokens.length);
        show(gpt2, text);

        int length = 4;
        System.out.printf("%nwindows of %d tokens, and the tokens that follow:%n", length);
        Batch batch = Batches.evaluation(Batches.windowCount(tokens, length, length), 8, Batches.windows(tokens, length, length)).iterator().next();
        for (int r = 0; r < batch.rows(); r++) {
            int[] x = Arrays.copyOfRange(batch.inputs(), r * length, (r + 1) * length);
            int[] y = Arrays.copyOfRange(batch.targets(), r * length, (r + 1) * length);
            System.out.printf("  %-28s -> %-28s \"%s\" -> \"%s\"%n", Arrays.toString(x), Arrays.toString(y), line(gpt2.decode(x)), line(gpt2.decode(y)));
        }
    }

    private static void show(BpeTokenizer tokenizer, String text) {
        int[] ids = tokenizer.encode(text);
        StringBuilder pieces = new StringBuilder();
        for (int id : ids) {
            pieces.append('|').append(tokenizer.decode(id));
        }
        System.out.println("  " + Arrays.toString(ids));
        System.out.println("  " + line(pieces.toString()) + "|");
        System.out.println("  decodes to the same text: " + tokenizer.decode(ids).equals(text));
    }

    private static String line(String text) {
        return text.replace("\n", "\\n");
    }
}
