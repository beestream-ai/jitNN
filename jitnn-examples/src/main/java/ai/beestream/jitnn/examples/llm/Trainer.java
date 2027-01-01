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

import java.util.function.IntToDoubleFunction;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.optim.Adam;

/** The training loop the chapters share, with the losses of a language model and of a classifier. */
final class Trainer {

    /** What a model gets wrong on a batch, as one number. */
    interface Loss {
        Tensor of(GptModel model, Batch batch);
    }

    private final GptModel model;
    private final Loss loss;
    private final Batches training;
    private final Batches validation;
    private final Adam optimizer;
    private final int evaluateEvery;
    private final int evaluationBatches;
    private IntToDoubleFunction schedule;
    private int clipFrom = Integer.MAX_VALUE;
    private int step;

    /** AdamW over the trainable parameters; the losses are printed every {@code evaluateEvery} steps, from {@code evaluationBatches} batches. */
    Trainer(GptModel model, Loss loss, Batches training, Batches validation, float learningRate, int evaluateEvery, int evaluationBatches) {
        this.model = model;
        this.loss = loss;
        this.training = training;
        this.validation = validation;
        this.optimizer = Adam.adamW(model.trainable(), learningRate, 0.1f);
        this.evaluateEvery = evaluateEvery;
        this.evaluationBatches = evaluationBatches;
    }

    /**
     * Raises the learning rate from {@code initial} to the optimiser's over {@code warmup} steps, lets
     * it fall to {@code lowest} along a cosine, and clips the gradients to norm 1 after the warm-up.
     */
    Trainer withSchedule(int epochs, int warmup, double initial, double lowest) {
        double peak = optimizer.learningRate();
        int total = training.size() * epochs;
        schedule = s -> s < warmup
                ? initial + s * (peak - initial) / warmup
                : lowest + (peak - lowest) * 0.5 * (1 + Math.cos(Math.PI * (s - warmup) / (total - warmup)));
        clipFrom = warmup;
        return this;
    }

    /** Goes over the training data {@code epochs} times, running {@code afterEpoch} after each. */
    void fit(int epochs, Runnable afterEpoch) {
        for (int epoch = 1; epoch <= epochs; epoch++) {
            for (Batch batch : training) {
                model.train(true);
                if (schedule != null) {
                    optimizer.setLearningRate((float) schedule.applyAsDouble(step));
                }
                Tensor l = loss.of(model, batch);
                l.backward();
                if (step >= clipFrom) {
                    optimizer.clipGradNorm(1);
                }
                optimizer.step();
                l.item();
                optimizer.zeroGrad();
                if (step % evaluateEvery == 0) {
                    System.out.printf("epoch %d, step %4d: training loss %.3f, validation loss %.3f%n", epoch, step,
                            meanLoss(training, evaluationBatches), meanLoss(validation, evaluationBatches));
                }
                step++;
            }
            afterEpoch.run();
        }
    }

    /** The mean loss over the first {@code limit} batches, without dropout. */
    float meanLoss(Batches data, int limit) {
        model.train(false);
        float sum = 0;
        int n = 0;
        for (Batch batch : data) {
            if (n == limit) {
                break;
            }
            sum += Grad.inference(() -> loss.of(model, batch)).item();
            n++;
        }
        return sum / n;
    }

    /** Cross-entropy between the scores at every position and the token that really came next. */
    static Tensor nextTokenLoss(GptModel model, Batch batch) {
        Tensor logits = model.forward(batch.inputTensor()).reshape(batch.targets().length, model.config().vocab());
        if (batch.weights() == null) {
            return F.crossEntropy(logits, batch.targetTensor());
        }
        // the weights are data, not constants, so that every batch runs the same compiled plan
        return F.nll(logits.logSoftmax(), batch.targetTensor()).mul(Tensor.of(batch.weights(), batch.weights().length)).sum();
    }

    /** Cross-entropy between the class scores at the last position, which has seen the whole text, and the label. */
    static Tensor classLoss(GptModel model, Batch batch) {
        return F.crossEntropy(classScores(model, batch), batch.targetTensor());
    }

    /** The class scores [rows, classes] of a classifier. */
    static Tensor classScores(GptModel model, Batch batch) {
        Tensor last = model.features(batch.inputTensor()).narrow(1, batch.length() - 1, 1);
        return model.head(last.reshape(batch.rows(), model.config().dim()));
    }

    /** The share of texts in the first {@code limit} batches whose class has the highest score. */
    static float accuracy(GptModel model, Batches data, int limit) {
        model.train(false);
        int right = 0;
        int seen = 0;
        int n = 0;
        for (Batch batch : data) {
            if (n++ == limit) {
                break;
            }
            int[] predicted = Grad.inference(() -> classScores(model, batch).argmax(1)).toIntArray();
            for (int i = 0; i < predicted.length; i++) {
                right += predicted[i] == batch.targets()[i] ? 1 : 0;
            }
            seen += predicted.length;
        }
        return (float) right / seen;
    }
}
