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

import java.util.List;

import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.examples.Examples;

/**
 * Finetuning for classification, after chapter 6 of "Build a Large Language Model (From Scratch)":
 * GPT-2 (124M) with a new two-class head learns to tell spam from normal text messages. By default
 * only the last transformer block, the final LayerNorm and the head are trained; with {@code lora},
 * every linear layer gets a trainable low-rank update instead, as in the book's appendix E.
 *
 * <pre>run.sh llm.Ch06SpamClassifier [epochs] [last-block|lora]</pre>
 */
public final class Ch06SpamClassifier {

    public static void main(String[] args) throws Exception {
        int epochs = Examples.intArg(args, 0, 5);
        boolean lora = args.length > 1 && args[1].equals("lora");
        int batchSize = 8;
        int all = Integer.MAX_VALUE;

        var dir = GptModel.download("small");
        BpeTokenizer tokenizer = BpeTokenizer.load(dir);
        List<Data.Message> messages = Data.messages(123);
        int trainEnd = messages.size() * 7 / 10;
        int validationEnd = trainEnd + messages.size() / 10;
        List<Data.Message> train = messages.subList(0, trainEnd);
        List<Data.Message> validate = messages.subList(trainEnd, validationEnd);
        List<Data.Message> test = messages.subList(validationEnd, messages.size());
        int length = train.stream().mapToInt(m -> tokenizer.encode(m.text()).length).max().orElseThrow();
        Batches training = Batches.training(train.size(), batchSize, 123, Data.classified(train, tokenizer, length));
        Batches validation = Batches.evaluation(validate.size(), batchSize, Data.classified(validate, tokenizer, length));
        Batches testing = Batches.evaluation(test.size(), batchSize, Data.classified(test, tokenizer, length));
        System.out.printf("%d messages to train on, %d to validate, %d to test, %d tokens each%n", train.size(), validate.size(), test.size(), length);

        GptModel model = GptModel.pretrained(dir);
        model.freeze();
        model.replaceHead(2, 123);
        if (lora) {
            model.addLora(16, 16, 123);
        } else {
            model.unfreezeLastBlock();
        }
        System.out.printf("training %,d of %,d parameters%n", model.trainableCount(), model.parameterCount());
        System.out.printf("test accuracy before training: %.1f%%%n", 100 * Trainer.accuracy(model, testing, all));

        long t0 = System.nanoTime();
        new Trainer(model, Trainer::classLoss, training, validation, lora ? 8e-4f : 5e-5f, 50, 5).fit(epochs, () -> System.out.printf(
                "  accuracy on 5 batches: training %.1f%%, validation %.1f%%%n",
                100 * Trainer.accuracy(model, training, 5), 100 * Trainer.accuracy(model, validation, 5)));
        System.out.printf("%d steps in %.1f s%n%n", training.size() * epochs, Examples.seconds(t0));
        System.out.printf("accuracy: training %.2f%%, validation %.2f%%, test %.2f%%%n%n", 100 * Trainer.accuracy(model, training, all),
                100 * Trainer.accuracy(model, validation, all), 100 * Trainer.accuracy(model, testing, all));

        for (String text : new String[] {
            "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
            "Hey, just wanted to check if we're still on for dinner tonight? Let me know!" }) {
            Batch one = Data.classified(List.of(new Data.Message(text, false)), tokenizer, length).apply(new int[] { 0 });
            int label = Grad.inference(() -> Trainer.classScores(model, one).argmax(1)).toIntArray()[0];
            System.out.println((label == 1 ? "spam:     " : "not spam: ") + text);
        }
    }
}
