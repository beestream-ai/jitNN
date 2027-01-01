# jitNN examples

Small, complete programs that show what jitNN feels like to use: well-known examples from DL4J,
Deep Netts, DJL, PyTorch, Keras, H2O, Tribuo and Smile, written again with jitNN's API (one is DJL
code that runs on jitNN unchanged). Each downloads its data on first use and prints what it learned.

## Running them

The examples are inside the one jar, `jitnn-<version>.jar` from the
[releases page](https://github.com/beestream-ai/jitNN/releases), with TornadoVM and every backend:
each one is a single `java -jar` command, with no clone, `javac`, Maven or TornadoVM SDK. You need
JDK 22 or newer.

```bash
curl -LO https://github.com/beestream-ai/jitNN/releases/download/v<version>/jitnn-<version>.jar
java -jar jitnn-<version>.jar examples          # lists them
java -jar jitnn-<version>.jar MnistMlp          # runs one
```

- Arguments follow the name: `java -jar jitnn-<version>.jar Gpt2TextGeneration "The meaning of life is" 80`.
- JVM options go before `-jar`. The device is a Metal one on Apple silicon, else a CUDA one, else a
  HIP one, else an OpenCL one; `java -Djitnn.device=opencl -jar ...` (or `cuda:1`, or
  `<driver>:<device>`) picks another, `java --add-modules jdk.incubator.vector -Djitnn.backend=cpu -jar ...`
  runs on the CPU, and `java -jar jitnn-<version>.jar` lists the devices.
- `djl.TrainMnistDjl` also needs DJL's jars (`ai.djl:api`, `basicdataset`, `model-zoo`):
  `java -cp jitnn-<version>.jar:<DJL jars> ai.beestream.jitnn.examples.djl.TrainMnistDjl`.
- Downloads go to `~/.jitnn/examples` (`-Djitnn.examples.data=<dir>` to change it).

The first step of every example compiles the whole step (forward, backward and optimiser) into one
plan, so the first epoch takes longer; later steps replay the plan.

## The examples

Results are with the default arguments.

### Neural networks

| Example | After | What it does | Result | Command |
|---|---|---|---|---|
| `MnistMlp` | DL4J MLPMnistTwoLayerExample, Deep Netts' MNIST | a 784-500-100-10 perceptron on handwritten digits, Adam | 97.4% test accuracy in 3 epochs | `java ai.beestream.jitnn.examples.MnistMlp` |
| `MnistCnn` | PyTorch's MNIST example | two convolutions, max pooling and dropout, AdaDelta (lr 1.0) with the rate times 0.7 every epoch, 14 epochs | 99.2% test accuracy | `java ai.beestream.jitnn.examples.MnistCnn` |
| `LeNetMnist` | DL4J LeNetMNIST | two convolutions with max pooling, SGD with Nesterov momentum | 99.0% in 3 epochs | `java ai.beestream.jitnn.examples.LeNetMnist` |
| `IrisClassifier` | DL4J IrisClassifier, Deep Netts' iris | a 4-16-3 network against a random forest and logistic regression from `ai.beestream.jitnn.ml` | 30 of 30 test flowers for all three | `java ai.beestream.jitnn.examples.IrisClassifier` |
| `Cifar10ResNet` | DJL TrainResnetWithCifar10 | ResNet-18 with random crops and flips, batches assembled by four threads | 66.3% after 2 epochs | `java ai.beestream.jitnn.examples.Cifar10ResNet` |
| `CharLstmShakespeare` | DL4J LSTMCharModellingExample | a two-layer LSTM over the bytes of Tiny Shakespeare, then samples text one character at a time with its state | Shakespeare-shaped text after 2,000 steps | `java ai.beestream.jitnn.examples.CharLstmShakespeare` |
| `NanoGptShakespeare` | Andrej Karpathy's nanoGPT (shakespeare_char) | nanoGPT's settings: a 6-layer, 6-head, 384-wide GPT with 256 tokens of context, AdamW with warm-up and cosine decay over 5,000 steps, then a new scene | validation loss 1.69 after 5,000 steps (lowest 1.47 at step 2,000) | `java ai.beestream.jitnn.examples.NanoGptShakespeare` |
| `VaeMnist` | DL4J VariationalAutoEncoderExample, PyTorch's VAE | PyTorch's settings: a 784-400-20 variational autoencoder, 10 epochs; decodes 64 random latent points into `vae-digits.png` | test loss 105.5 per image | `java ai.beestream.jitnn.examples.VaeMnist` |
| `DcganMnist` | PyTorch's DCGAN (`--dataset mnist`) | MNIST at 64x64, five transposed convolutions against five convolutions, Adam for both, 25 epochs | generated digits in `dcgan-digits.png`; `-Djitnn.examples.dcgan.oneTrace=true` records both steps before reading a loss, so each training step is one compiled plan | `java ai.beestream.jitnn.examples.DcganMnist` |
| `Word2VecShakespeare` | DL4J Word2VecRawTextExample | skip-gram with negative sampling; nearest neighbours of a few words | "father": mother, guest, ... | `java ai.beestream.jitnn.examples.Word2VecShakespeare` |
| `GcnCora` | PyTorch's GCN (Kipf and Welling) | the original's settings: two graph convolutions on the Cora citation graph, 1,000 test papers, 500 for validation, 200 epochs | 77.6% test accuracy | `java ai.beestream.jitnn.examples.GcnCora` |
| `KerasImdbSentiment` | Keras' text classification from scratch | an embedding, strided 1-D convolutions and max pooling on 50,000 film reviews | 84.5% test accuracy in 3 epochs | `java ai.beestream.jitnn.examples.KerasImdbSentiment` |
| `KerasMovieLens` | Keras' collaborative filtering | user and film embeddings on 100,836 ratings; recommends films for a user | validation error 0.89 stars after 5 epochs | `java ai.beestream.jitnn.examples.KerasMovieLens` |

### Pretrained models

| Example | After | What it does | Result | Command |
|---|---|---|---|---|
| `OnnxImageClassification` | DJL ImageClassification | ResNet-50 from the ONNX model zoo, run on jitNN's kernels | "tabby" 62.5% on DJL's kitten | `java ai.beestream.jitnn.examples.OnnxImageClassification` |
| `BertFillMask` | BERT's masked-word task | bert-base-uncased from Hugging Face fills in `[MASK]` | "The capital of France is [MASK]." gives paris | `java ai.beestream.jitnn.examples.BertFillMask` |
| `Gpt2TextGeneration` | DJL TextGeneration | GPT-2 (124M) from Hugging Face continues a prompt; one compiled plan serves every token | the continued text | `java ai.beestream.jitnn.examples.Gpt2TextGeneration` |

### An LLM from scratch

The `llm` package builds GPT-2 from its parts, pretrains it and finetunes it, one program per chapter of Sebastian
Raschka's [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch), with the book's
settings. The tokenizer, attention, LayerNorm, GELU, the transformer block, LoRA, text generation and the training loop
are written out in plain Java on jitNN's tensors, to be read; `NanoGptShakespeare` and `Gpt2TextGeneration` show the same
with jitNN's fused attention.

| Example | Chapter | What it does | Result | Command |
|---|---|---|---|---|
| `llm.Ch02Tokens` | 2 | trains a byte-pair tokenizer on a short story, loads GPT-2's, and cuts the story into inputs and next tokens | 5,145 GPT-2 tokens, as in the book | `java ai.beestream.jitnn.examples.llm.Ch02Tokens` |
| `llm.Ch03Attention` | 3 | attention step by step: similarity, queries, keys and values, the causal mask, several heads | the book's attention weights | `java ai.beestream.jitnn.examples.llm.Ch03Attention` |
| `llm.Ch04Gpt` | 4 | builds GPT-2's smallest size with random weights and lets it write | 163,009,536 parameters; noise | `java ai.beestream.jitnn.examples.llm.Ch04Gpt` |
| `llm.Ch05Pretrain` | 5, appendix D | pretrains it on the story for 10 epochs; `schedule` adds warm-up, cosine decay and clipping | training loss 1.2, validation loss 6.4 after 10 epochs (it learns the story by heart); the training loss ends between 0.2 and 1.8 depending on the seed | `java ai.beestream.jitnn.examples.llm.Ch05Pretrain` |
| `llm.Ch05Gpt2` | 5 | loads OpenAI's GPT-2 weights (124M to 1.5B) into the same model and continues a prompt | "Every effort moves you forward. The first step is to understand the importance of your work.", as in the book | `java ai.beestream.jitnn.examples.llm.Ch05Gpt2` |
| `llm.Ch06SpamClassifier` | 6, appendix E | finetunes GPT-2 to tell spam from normal text messages: its last block, or with `lora` low-rank updates of every layer | 90.3% test accuracy (97% to 99% with three other seeds), 98.0% with `lora` | `java ai.beestream.jitnn.examples.llm.Ch06SpamClassifier` |
| `llm.Ch07Instructions` | 7 | finetunes GPT-2 (medium, a 1.5 GB download, or `small`) to follow instructions, then answers new ones | `small`: validation loss 4.05 to 0.73 in 2 epochs; answers in the right form, often with wrong facts | `java ai.beestream.jitnn.examples.llm.Ch07Instructions` |

### Classical machine learning

| Example | After | What it does | Result | Command |
|---|---|---|---|---|
| `H2oProstate` | H2O's GLM, GBM and random-forest walkthroughs | predicts capsule penetration of 380 prostate tumours | AUC: logistic regression 0.845, gradient boosting 0.837 | `java ai.beestream.jitnn.examples.H2oProstate` |
| `TribuoWineQuality` | Tribuo's regression tutorial | ridge regression, gradient-boosted trees and an early-stopped network on 1,599 red wines | R²: gradient boosting 0.376, ridge 0.316, network 0.272 | `java ai.beestream.jitnn.examples.TribuoWineQuality` |
| `SmileTsneMnist` | Smile's t-SNE | t-SNE of 2,000 digits on the device, drawn into `tsne-mnist.png` | 83% of each point's nearest neighbours share its digit | `java ai.beestream.jitnn.examples.SmileTsneMnist` |

### jitNN features

| Example | What it does | Result | Command |
|---|---|---|---|
| `CustomOpSwish` | a swish activation written as a TornadoVM `KernelContext` kernel, with a gradient; checked against the built-in `silu`, then trains an MNIST network | matches `silu` to 5e-7; 97.7% | `java ai.beestream.jitnn.examples.CustomOpSwish` |
| `DataParallelCifar10` | ResNet-18 on several devices at once (`--nccl` on NVIDIA GPUs), 128 images per device, then on one device | test accuracy and the scaling over one device | `java ai.beestream.jitnn.examples.DataParallelCifar10` |
| `djl.TrainMnistDjl` | DJL's TrainMnist: DJL's `Mlp`, dataset and `EasyTrain`, with jitNN as DJL's engine | 96.8% in 2 epochs | `java ai.beestream.jitnn.examples.djl.TrainMnistDjl` |

## Data

The examples download, on first use: MNIST, CIFAR-10, Tiny Shakespeare (from char-rnn), Cora
(LINQS), the IMDB reviews (fast.ai's copy of Maas et al.), MovieLens ml-latest-small (GroupLens),
the prostate data (H2O), the red wine quality data (UCI), ResNet-50 from the ONNX model zoo,
GPT-2 and bert-base-uncased from Hugging Face, the SMS Spam Collection (UCI), and "The Verdict" and the
instruction data from the LLMs-from-scratch repository. The iris data (UCI, CC BY 4.0, see
[NOTICE](../NOTICE)) ships with the module.
