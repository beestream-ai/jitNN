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
import java.util.List;

import ai.beestream.jitnn.examples.Examples;

/**
 * Finetuning to follow instructions, after chapter 7 of "Build a Large Language Model (From
 * Scratch)": GPT-2 learns to answer from 935 instructions with answers, then answers some it has
 * not seen. The book uses the medium size (355M, a 1.5 GB download); small is faster and answers worse.
 * With a file name, the finetuned weights are saved.
 *
 * <pre>run.sh llm.Ch07Instructions [small|medium|large|xl] [epochs] [answers] [weights.safetensors]</pre>
 */
public final class Ch07Instructions {

    public static void main(String[] args) throws Exception {
        String size = args.length > 0 ? args[0] : "medium";
        int epochs = Examples.intArg(args, 1, 2);
        int answers = Examples.intArg(args, 2, 3);
        int batchSize = 8;

        var dir = GptModel.download(size);
        BpeTokenizer tokenizer = BpeTokenizer.load(dir);
        List<Data.Instruction> data = Data.instructions();
        int trainEnd = data.size() * 85 / 100;
        int testEnd = trainEnd + data.size() / 10;
        List<Data.Instruction> train = data.subList(0, trainEnd);
        List<Data.Instruction> test = data.subList(trainEnd, testEnd);
        List<Data.Instruction> validate = data.subList(testEnd, data.size());
        System.out.printf("%d instructions to train on, %d to validate, %d to test%n", train.size(), validate.size(), test.size());

        GptModel model = GptModel.pretrained(dir);
        int context = model.config().context();
        Batches training = Batches.training(train.size(), batchSize, 123, Data.instructionBatches(train, tokenizer, context));
        Batches validation = Batches.evaluation(validate.size(), batchSize, Data.instructionBatches(validate, tokenizer, context));
        TextGenerator greedy = TextGenerator.greedy(model, tokenizer);
        Trainer trainer = new Trainer(model, Trainer::nextTokenLoss, training, validation, 5e-5f, 5, 5);
        System.out.printf("before training: training loss %.3f, validation loss %.3f%n", trainer.meanLoss(training, 5), trainer.meanLoss(validation, 5));

        long t0 = System.nanoTime();
        trainer.fit(epochs, () -> System.out.println("  " + validate.getFirst().instruction() + " -> " + answer(greedy, validate.getFirst()).replace('\n', ' ')));
        System.out.printf("%d steps in %.1f s%n", training.size() * epochs, Examples.seconds(t0));

        for (Data.Instruction i : test.subList(0, Math.min(answers, test.size()))) {
            System.out.printf("%n%s%n%s  expected: %s%n  model:    %s%n", i.instruction(), i.input().isEmpty() ? "" : "  input:    " + i.input() + "\n",
                    i.output(), answer(greedy, i));
        }
        if (args.length > 3) {
            model.stateDict().save(Path.of(args[3]));
            System.out.println("\nsaved to " + args[3]);
        }
    }

    private static String answer(TextGenerator generator, Data.Instruction instruction) {
        return generator.complete(instruction.prompt(), 256).replace("### Response:", "").strip();
    }
}
