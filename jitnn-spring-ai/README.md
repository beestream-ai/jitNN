# jitNN for Spring AI

A [Spring AI](https://docs.spring.io/spring-ai/reference/) `EmbeddingModel` backed by jitNN, with
Spring Boot auto-configuration and a starter. ONNX text encoders (all-MiniLM, BGE, E5, GTE and other
BERT or RoBERTa relatives) run inside your application's JVM: on a GPU through
[TornadoVM](https://github.com/beehive-lab/TornadoVM) (Metal, CUDA, HIP or OpenCL), or on the CPU.
It needs no inference server, Python runtime or native inference library.

For chat models, use [jitLLM's Spring AI integration](https://github.com/beehive-lab/jitllm/tree/main/spring-ai).

| Artifact | Contents |
|---|---|
| `ai.beestream:jitnn-spring-ai` | `JitnnEmbeddingModel`, `Pooling` (package `ai.beestream.jitnn.springai`) |
| `ai.beestream:jitnn-spring-ai-autoconfigure` | auto-configuration, `spring.ai.jitnn.embedding.*` |
| `ai.beestream:jitnn-spring-ai-spring-boot-starter` | the two above |

## Prerequisites

- **JDK 22 or newer.** For the CPU backend, start it with `--add-modules jdk.incubator.vector`.
- **Spring Boot 4.2 and Spring AI 2.1.** The integration is built and tested against Spring Boot
  `4.2.0` and Spring AI `2.1.0`.
- **An ONNX model and its `tokenizer.json`**, as Hugging Face repositories hold them. The tokenizer
  must be WordPiece or byte-level BPE; SentencePiece (Unigram) tokenizers, as multilingual E5 and
  BGE-M3 have, are not supported. The model takes `input_ids`, `attention_mask` and optionally
  `token_type_ids`.

## Auto-configuration

Build and install jitNN, this integration included, from the checkout:

```bash
./mvnw install -DskipTests
```

Then depend on the starter and on TornadoVM. `jitnn-bom` manages the versions of both:

```xml
<properties>
    <jitnn.version>0.4.0-dev</jitnn.version>
</properties>

<dependencyManagement>
    <dependencies>
        <dependency>
            <groupId>ai.beestream</groupId>
            <artifactId>jitnn-bom</artifactId>
            <version>${jitnn.version}</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency>
        <groupId>ai.beestream</groupId>
        <artifactId>jitnn-spring-ai-spring-boot-starter</artifactId>
    </dependency>
    <!-- enough for the CPU backend; for a GPU, add the rest of the list linked below -->
    <dependency>
        <groupId>io.github.beehive-lab</groupId>
        <artifactId>tornado-api</artifactId>
    </dependency>
</dependencies>
```

To run on a GPU, also add TornadoVM's runtime, its library modules and the driver of your backend, as
listed in [INSTALL.md](../docs/INSTALL.md#tornadovm-from-maven-central). jitNN then picks the GPU by
itself; `-Djitnn.backend` and `-Djitnn.device` choose otherwise. There is no launcher: start the
application as any Spring Boot application.

The embedding model is created when `spring.ai.jitnn.embedding.model-path` or
`spring.ai.jitnn.embedding.model-url` is set:

```properties
spring.ai.jitnn.embedding.model-url=hf://sentence-transformers/all-MiniLM-L6-v2/onnx/model.onnx
```

On Windows, write a `model-path` in a `.properties` file with forward slashes (`C:/models/model.onnx`)
or doubled backslashes: a single backslash is an escape character there.

```java
@Bean
VectorStore vectorStore(EmbeddingModel embeddingModel) {
    return SimpleVectorStore.builder(embeddingModel).build();
}
```

### Properties

The prefix is `spring.ai.jitnn.embedding`.

| Property | Description | Default |
|---|---|---|
| `spring.ai.model.embedding` | Selects the embedding model. Set it to `jitnn`, or leave it unset. Any other value disables this auto-configuration. | - |
| `spring.ai.jitnn.embedding.model-path` | The ONNX model file. Set this or `model-url`. | - |
| `spring.ai.jitnn.embedding.model-url` | The ONNX model to download once into the cache directory: an `https` URL, or `hf://<owner>/<repository>/<file>` for a file on a Hugging Face repository's `main` branch. Set this or `model-path`. | - |
| `spring.ai.jitnn.embedding.tokenizer-path` | The model's `tokenizer.json`, or the directory that holds it. | next to the model, or in the directory above |
| `spring.ai.jitnn.embedding.tokenizer-url` | The `tokenizer.json` to download, as `model-url`. Set this or `tokenizer-path`. | the root of the `hf://` repository |
| `spring.ai.jitnn.embedding.cache-directory` | Where downloaded files are kept. | `~/.cache/jitnn/models` |
| `spring.ai.jitnn.embedding.hugging-face-token` | A Hugging Face access token, for gated or private models. It is sent only to Hugging Face, for `hf://` files. | - |
| `spring.ai.jitnn.embedding.model-name` | The model name reported in response metadata and observations. | the model file name |
| `spring.ai.jitnn.embedding.output` | The model output to read. One of shape [texts, tokens, width] is pooled; one of shape [texts, width] is used as it is. | `sentence_embedding` if the model has it, else its first output |
| `spring.ai.jitnn.embedding.pooling` | How token vectors become one vector: `mean`, `cls` or `last-token`. Use what the model was trained with: `mean` for MiniLM, E5 and GTE, `cls` for BGE. | `mean` |
| `spring.ai.jitnn.embedding.normalize` | Whether vectors are scaled to length 1. | `true` |
| `spring.ai.jitnn.embedding.max-length` | The longest text, in tokens; longer texts are cut. It must not exceed the positions the model was trained with. | `512` |
| `spring.ai.jitnn.embedding.batch-size` | The most texts that run together. | `32` |
| `spring.ai.jitnn.embedding.half-precision` | Whether the model runs in FP16. | `false` |

Vectors have the model's own width. `EmbeddingOptions.dimensions` does not change it. The model adds
no prefixes: for a model trained with them, such as E5's `query: ` and `passage: `, put them in the
texts. A model with its weights in separate external data files has to be on disk (`model-path`), as
`model-url` downloads one file.

Texts are padded to a power of two of tokens, and run in batches of a power of two. Each of these
shapes compiles once, on the first request that needs it, so early requests take longer.

## Manual configuration

Depend on `jitnn-spring-ai` instead of the starter, and close the model when you are done with it:

```java
try (JitnnEmbeddingModel model = JitnnEmbeddingModel.builder()
        .modelPath(Path.of("/models/bge-small-en-v1.5/onnx/model.onnx"))
        .pooling(Pooling.CLS)
        .build()) {
    float[] vector = model.embed("Hello");
}
```

Several threads may use one model at once.

## Building and testing

The three modules are part of jitNN's build:

```bash
./mvnw install                                                                # everything, on the host
./mvnw verify -pl :jitnn-spring-ai,:jitnn-spring-ai-autoconfigure             # these two, once jitNN is installed
./mvnw test -Paccel-tests -pl :jitnn-spring-ai,:jitnn-spring-ai-autoconfigure # on the GPU
```

With `EMBEDDING_MODEL=<model.onnx>` in the environment, the last two also run that model and check
that it places related texts together.
