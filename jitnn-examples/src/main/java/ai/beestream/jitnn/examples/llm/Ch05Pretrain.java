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

import java.nio.file.Path;

import ai.beestream.jitnn.examples.Examples;
import ai.beestream.jitnn.io.StateDict;

/**
 * Pretraining, after chapter 5 of "Build a Large Language Model (From Scratch)": trains GPT-2's
 * smallest size from random weights to predict the next token of a short story. The story has only
 * 5,000 tokens, so the model learns it by heart: the training loss falls far below the validation
 * loss. With {@code schedule}, training warms up, decays along a cosine and clips gradients, as in the
 * book's appendix D. With a file name, the weights are saved and read back into a new model.
 *
 * <pre>run.sh llm.Ch05Pretrain [epochs] [constant|schedule] [weights.safetensors]</pre>
 */
public final class Ch05Pretrain {

    public static void main(String[] args) throws Exception {
        int epochs = Examples.intArg(args, 0, 10);
        boolean schedule = args.length > 1 && args[1].equals("schedule");
        int batchSize = 2;
        String prompt = "Every effort moves you";

        BpeTokenizer tokenizer = BpeTokenizer.load(GptModel.download("small"));
        GptConfig config = GptConfig.small(256);
        String story = Data.theVerdict();
        int split = story.length() * 9 / 10;
        int[] trainingTokens = tokenizer.encode(story.substring(0, split));
        int[] validationTokens = tokenizer.encode(story.substring(split));
        int length = config.context();
        Batches training = Batches.training(Batches.windowCount(trainingTokens, length, length), batchSize, 123, Batches.windows(trainingTokens, length, length));
        Batches validation = Batches.evaluation(Batches.windowCount(validationTokens, length, length), batchSize, Batches.windows(validationTokens, length, length));

        GptModel model = new GptModel(config, 123);
        System.out.printf("%,d parameters; %,d tokens to train on, %,d to validate%n", model.parameterCount(), trainingTokens.length, validationTokens.length);
        Trainer trainer = new Trainer(model, Trainer::nextTokenLoss, training, validation, schedule ? 1e-3f : 5e-4f, 5, 5);
        if (schedule) {
            trainer.withSchedule(epochs, training.size() * epochs / 5, 3e-5, 1e-6);
        }
        TextGenerator greedy = TextGenerator.greedy(model, tokenizer);
        long t0 = System.nanoTime();
        trainer.fit(epochs, () -> System.out.println("  " + (prompt + greedy.complete(prompt, 50)).replace('\n', ' ')));
        System.out.printf("%d steps in %.1f s%n%n", training.size() * epochs, Examples.seconds(t0));

        System.out.println("the most likely tokens: " + prompt + greedy.complete(prompt, 25));
        System.out.println("drawn from the 25 most likely, temperature 1.4: "
                + prompt + TextGenerator.sampling(model, tokenizer, 1.4f, 25, 123).complete(prompt, 25));

        if (args.length > 2) {
            Path file = Path.of(args[2]);
            model.stateDict().save(file);
            GptModel copy = new GptModel(config, 0);
            copy.loadStateDict(StateDict.load(file));
            boolean same = TextGenerator.greedy(copy, tokenizer).complete(prompt, 25).equals(greedy.complete(prompt, 25));
            System.out.printf("saved to %s; read back, it writes the %s text%n", file, same ? "same" : "WRONG");
        }
    }
}
