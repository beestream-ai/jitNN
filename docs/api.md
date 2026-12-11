# API reference (Javadoc)

The Javadoc of jitNN's public API, every module (`jitnn-core`, `jitnn-nn`, `jitnn-onnx`, `jitnn-gguf`,
`jitnn-tf`, `jitnn-djl`, `jitnn-llm`), is rebuilt on every push to `main` and published on GitHub Pages
when the repository enables it:

**[Open the jitNN API reference](https://beestream-ai.github.io/jitNN/)**

This site serves the same Javadoc under [api/](https://jitnn.readthedocs.io/en/latest/api/).

The packages, by area:

| Package | Contents |
|---|---|
| `ai.beestream.jitnn` | `Tensor`, autograd (`Grad`), `F` (functional operators), `Autocast`, `Linalg`, `Fft`, `SparseMatrix`, `CustomOp`, `JitnnRuntime`, `JitnnConfig`, `JitnnException` |
| `ai.beestream.jitnn.dist` | collectives and data-parallel training across devices and processes |
| `ai.beestream.jitnn.io` | checkpoints: state dicts, safetensors, JSON |
| `ai.beestream.jitnn.engine` | only `Emitter` and `Node`, the types a `CustomOp` works with |
| `ai.beestream.jitnn.nn`, `.nn.models`, `.nn.optim`, `.nn.text` | modules and layers, models (with `HfCheckpoint` for Hugging Face model directories), optimisers, tokenizers (Hugging Face `tokenizer.json`) |
| `ai.beestream.jitnn.ml` | classical machine learning |
| `ai.beestream.jitnn.data` | datasets and data loaders |
| `ai.beestream.jitnn.onnx`, `.tf`, `.gguf`, `.djl` | the ONNX and TensorFlow importers, the GGUF reader, the DJL engine |
| `ai.beestream.jitnn.llm` | text generation through jitllm (`jitnn-llm`, built with `-Pllm`) |

The rest of `engine` and the `ops`, `kernels`, `cpu` and `natives` packages are internal and may
change in any release; they are left out of the API reference ([DEVELOPMENT.md](DEVELOPMENT.md),
"API and internals"). The exceptions are `ops.Gguf` and `ops.Fp8`, which applications call for GGUF
and FP8 linear layers ([USAGE.md](USAGE.md)); they are not in the API reference yet.

## Building it locally

With JDK 22+ (see [INSTALL.md](INSTALL.md)); Maven fetches the TornadoVM jars from Maven Central:

```bash
./mvnw install -DskipTests -Pllm
./mvnw javadoc:aggregate -Pllm                        # the public API, in target/reports/apidocs
./mvnw javadoc:aggregate -Pllm,javadoc-internals      # every package, the internal ones included
```

`docs/build-javadoc.sh <output directory>` does the same and downloads a JDK when none is found,
as the Read the Docs build does. `make -C docs html-with-api` builds this site with the Javadoc
under `_build/html/api`.
