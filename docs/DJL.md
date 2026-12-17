# Using jitNN as a DJL engine

`jitnn-djl` is an engine for the [Deep Java Library](https://djl.ai/) (DJL). With it on the class
path, DJL programs run on jitNN without code changes: NDArrays become jitNN tensors, and DJL's
blocks, losses, optimisers, `Trainer` and `Predictor` run on jitNN's operators. Steps are recorded,
compiled into one TornadoVM task graph at the first sync point, and replayed on later steps of the
same shape. The same program runs on CUDA, OpenCL, Metal and HIP through TornadoVM, or on the CPU
without TornadoVM.

The engine is tested with DJL 0.38 to 0.41. DJL's own integration suite (DJL 0.41.0) passes on the
CPU and CUDA backends, apart from the operations listed in [Limitations](#limitations). On the
reference backend one more test, `SqueezenetTest.testTrain`, can fail: it expects an FP32 gradient
to cancel to exactly zero, which depends on summation order.

## Add the dependencies

jitNN is on Maven Central. Import `jitnn-bom`, then add `jitnn-djl`, DJL's `api`, and TornadoVM
for your backend. jitNN declares TornadoVM `provided`, so list its modules yourself; the BOM manages
their versions:

```xml
<properties>
    <djl.version>0.41.0</djl.version>
</properties>

<dependencyManagement>
    <dependencies>
        <dependency>
            <groupId>ai.beestream</groupId>
            <artifactId>jitnn-bom</artifactId>
            <version>0.2.0</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency><groupId>ai.beestream</groupId><artifactId>jitnn-djl</artifactId></dependency>
    <dependency><groupId>ai.djl</groupId><artifactId>api</artifactId><version>${djl.version}</version></dependency>

    <!-- TornadoVM: the API, the runtime and every library module, whatever the backend -->
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-api</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-runtime</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cublas</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cudnn</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cufft</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cusparse</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cutlass</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-mlx</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-nccl</artifactId></dependency>

    <!-- and one driver -->
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-cuda</artifactId></dependency>     <!-- NVIDIA -->
    <!-- <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-metal</artifactId></dependency>   Apple silicon -->
    <!-- <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-hip</artifactId></dependency>     AMD (ROCm) -->
    <!-- <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-opencl</artifactId></dependency>  OpenCL -->
</dependencies>
```

Add DJL's other modules (`basicdataset`, `model-zoo`, ...) as usual. Nothing needs installing
beyond a JDK 22 or newer and the GPU's driver, plus the CUDA toolkit on NVIDIA, since TornadoVM
compiles CUDA kernels with its NVRTC, or ROCm with hipRTC on AMD. [INSTALL.md](INSTALL.md) has the details, a TornadoVM SDK
setup, and the one-jar build for running without a build tool.

**Without a GPU.** Leave out the TornadoVM runtime and driver (keep `tornado-api`). jitNN then runs
on the CPU backend (multithreaded, Java Vector API) when the JVM has the Vector API module, or else on
the scalar reference backend. See [CPU_BACKEND.md](CPU_BACKEND.md).

## Run

Run your program as any Java program, with native access enabled:

```bash
mvn package dependency:copy-dependencies
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/dependency/*" MyDjlApp
```

For the CPU backend, add `--add-modules jdk.incubator.vector`. To pick a backend explicitly, add
`-Djitnn.backend=tornado`, `cpu` or `reference`.

Leave `TORNADOVM_HOME` unset: the TornadoVM jars on the class path bring the runtime.

### The class path

`dependency:copy-dependencies` puts every jar in `target/dependency`. For a CUDA program with DJL
0.41.0 and jitNN 0.2.0 (TornadoVM 8.3.0), that is:

| Group | Jars |
|---|---|
| DJL | `api-0.41.0`, `basicdataset-0.41.0`, `model-zoo-0.41.0` |
| jitNN | `jitnn-core-0.2.0`, `jitnn-djl-0.2.0`, `jitnn-onnx-0.2.0` |
| TornadoVM runtime | `tornado-api`, `tornado-runtime`, `tornado-drivers-common`, `tornado-drivers-cuda` (each `-8.3.0-jdk22plus`) |
| TornadoVM libraries | `tornado-cublas`, `tornado-cudnn`, `tornado-cufft`, `tornado-cusparse`, `tornado-cutlass`, `tornado-mlx`, `tornado-nccl` (each `-8.3.0-jdk22plus`) |
| TornadoVM compiler | `tc-codegen`, `tc-debug`, `tc-frontend`, `tc-ir`, `tc-lower`, `tc-opt`, `tc-runtime`, `tc-tornado` (each `-8.3.0-jdk22plus`) |
| Other | `gson-2.13.1`, `jna-5.17.0`, `commons-codec-1.17.1`, `commons-compress-1.27.1`, `commons-csv-1.14.1`, `commons-io-2.16.1`, `error_prone_annotations-2.38.0`, `slf4j-api-2.0.17`, plus an SLF4J binding such as `slf4j-simple-2.0.17` |

To load TensorFlow models, add `jitnn-tf-0.2.0` (an optional dependency of `jitnn-djl`).
On Apple silicon, AMD or OpenCL, `tornado-drivers-metal`, `tornado-drivers-hip` or
`tornado-drivers-opencl` replaces `tornado-drivers-cuda`. Without a GPU, only `tornado-api` remains of TornadoVM.

### From source

To run an unreleased jitNN, install it into the local Maven repository from a checkout:

```bash
./mvnw -B -q install -DskipTests
```

Then import `jitnn-bom` at the version in the checkout's `pom.xml` (for example `0.3.0-dev` on `develop`)
instead of `0.2.0`. The jitNN jars on the class path carry that version; the rest is unchanged.

### DJL's integration suite

To run DJL's integration tests on jitNN, build DJL's `integration` module at the DJL version you
test, then put its jar and its dependencies in front of your program's class path. Leave out DJL's
other engines (`pytorch`, `tensorflow`, `mxnet`, `onnxruntime`, `xgboost`, `lightgbm`, `tokenizers`,
`fasttext`, `sentencepiece`), so that DJL picks jitNN. Run one JVM per test class:

```bash
java --enable-native-access=ALL-UNNAMED -Dai.djl.default_engine=jitNN \
    -cp "integration-0.41.0.jar:<integration dependencies>:target/dependency/*" \
    ai.djl.integration.IntegrationTest -c ai.djl.integration.tests.ndarray.NDArrayOtherOpTest
```

## Select the engine

The engine is named `jitNN` and registers with rank 0, so DJL picks it as the default engine when it
is the only one on the class path. DJL breaks ties by load order, and MXNet also has rank 0. When
other DJL engines are on the class path, name jitNN explicitly, with one of:

- `-Dai.djl.default_engine=jitNN`, or the environment variable `DJL_DEFAULT_ENGINE=jitNN`;
- `Model.newInstance("name", "jitNN")`, `NDManager.newBaseManager("jitNN")`,
  `Criteria.builder().optEngine("jitNN")`.

`Engine.getInstance()` prints `jitNN:<version> (TornadoVM)` when jitNN runs on a TornadoVM device,
and `(cpu)` or `(reference)` when it runs on the host with that backend.

## Train a model

DJL training code runs unchanged:

```java
Mnist train = Mnist.builder().optUsage(Dataset.Usage.TRAIN).setSampling(64, true).build();
Mnist test = Mnist.builder().optUsage(Dataset.Usage.TEST).setSampling(64, false).build();
train.prepare();
test.prepare();

try (Model model = Model.newInstance("mlp")) {                    // jitNN is the default engine
    model.setBlock(new Mlp(28 * 28, 10, new int[] { 128, 64 }));
    DefaultTrainingConfig config = new DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
            .addEvaluator(new Accuracy())
            .optOptimizer(Optimizer.adam().build())
            .addTrainingListeners(TrainingListener.Defaults.logging());
    try (Trainer trainer = model.newTrainer(config)) {
        trainer.initialize(new Shape(1, 28 * 28));
        EasyTrain.fit(trainer, 2, train, test);
    }
}
```

The forward pass, the backward pass and the optimiser step of each training step compile into one
plan, which later steps replay. DJL's `Sgd` (with momentum), `Nag`, `Adam`, AdamW, `Adagrad`, `RmsProp`
and `Adadelta` run as jitNN's fused in-place updates.

## Run inference on an ONNX or TensorFlow model

`Model.load` and `Criteria` read ONNX files through `jitnn-onnx`, and TensorFlow models through
`jitnn-tf`:

```java
Criteria<Image, Classifications> criteria = Criteria.builder()
        .setTypes(Image.class, Classifications.class)
        .optModelPath(Paths.get("models/resnet50"))     // a directory with resnet50.onnx, or the .onnx file
        .optEngine("jitNN")
        .optTranslator(translator)
        .build();

try (ZooModel<Image, Classifications> model = criteria.loadModel();
     Predictor<Image, Classifications> predictor = model.newPredictor()) {
    Classifications result = predictor.predict(image);
}
```

The format comes from the files in the model directory:

| Files | Read through |
|---|---|
| `<model name>.onnx`, a `.onnx` file, or the directory's only `.onnx` file | `jitnn-onnx` |
| `saved_model.pb` (a TensorFlow SavedModel; option `"signature"`, default `serving_default`) | `jitnn-tf` |
| `<model name>.pb`, a `.pb` file, or the directory's only `.pb` file (a frozen GraphDef) | `jitnn-tf` |
| `<model name>-NNNN.params`, for a model whose block is built in Java (`model.setBlock(...)`) | DJL |

`jitnn-tf` is an optional dependency of `jitnn-djl`: add it to load TensorFlow models. TensorFlow
images stay NHWC. The option `"fp16" = "true"` (`Criteria.builder().optOption("fp16", "true")`)
runs an ONNX or TensorFlow model's products in half precision. `Model.load(InputStream)` reads an
ONNX model or a frozen GraphDef, or DJL parameters into the model's block; SavedModels are
directories, so they load from a path only. A directory with both `saved_model.pb` and `.onnx` files
not named after the model is refused as ambiguous: pass the file to load.

TorchScript (`.pt`), MXNet (`-symbol.json`) and TensorFlow Lite files fail with an error that names
the way forward: export the model to ONNX (`torch.onnx.export`, `mxnet.onnx.export_model`,
`tf2onnx`) and load the `.onnx` file. GGUF files hold weights without a graph, so they do not load
as a DJL model; run them with `jitnn-llm`.

## Options

| Option | Default | Effect |
|---|---|---|
| `jitnn.backend` | `tornado` when TornadoVM lists a GPU or `jitnn.device` is set, else `cpu` with the Vector API, else `reference` | where operators run |
| `jitnn.device` | a Metal device, else a CUDA one, else a HIP one, else TornadoVM's default device | the device: a backend's name, `metal` or `cuda:1` (the second CUDA GPU), or `<driver>:<device>`, as `java -jar jitnn-<version>.jar` lists them; DJL sees it as `gpu(0)` |
| `jitnn.djl.fallback` | empty | a DJL engine on the class path (for example `PyTorch`) that runs the operations jitNN lacks; empty: they throw `UnsupportedOperationException` |
| `jitnn.djl.persistentBytes` | `4194304` (4 MiB) | arrays created from host data at least this large are uploaded once into persistent device storage |

Every option is a system property (`-Djitnn.backend=cpu`). [CONFIGURATION.md](CONFIGURATION.md)
lists the others, such as profiling and vendor libraries.

## Behaviour

- **Data types.** Every numeric DJL type is held in FP32 and tagged with its DJL type, which results
  and host copies follow. Integer division truncates, and an integer array combined with a floating
  scalar gives FLOAT32, as in PyTorch. Sums of integer and boolean arrays are INT64.
- **Exact values.** FLOAT64, INT64, INT32, UINT32 and UINT64 arrays created from host data
  (`create`, `zeros`, `ones`, `full`) below `jitnn.djl.persistentBytes` also keep their exact
  values on the host. Operators whose inputs all have exact values compute from them and keep them:
  arithmetic (`add`, `sub`, `mul`, `div`, `mod`, `pow`, `maximum`, `minimum`, with scalars or
  broadcast arrays), comparisons, `neg`, `abs`, `sign`, `square`, rounding, `clip`, `sum`, `prod`,
  `max`, `min`, `toType` between these types, the element-wise functions of FLOAT64 (`exp`, `log`,
  trigonometric, hyperbolic, `sqrt`) and shape operations (`reshape`, `transpose`, `get`, `split`,
  `tile`, `repeat`, `flip`, `concat`, `stack`). FLOAT64 results then have double precision and
  range, and integers are exact over 64 bits and wrap around as in PyTorch. Reading an array back
  returns its exact values. Every other operator (matrix products, layers, `mean`, `softmax`,
  sorting) runs in FP32, and its result has no exact values. Neither has an array written in place
  with `set` or trained as a parameter. So the same function can give a different result for a
  large array than for a small one (`tan` next to pi/2, `exp` of a large value).
- **Strings.** `NDManager.create(String...)` makes a string array, held on the host. It supports
  `toStringArray`, `eq`, `neq`, `duplicate` and the shape operations above. Other operators throw
  `UnsupportedOperationException`.
- **NumPy rules.** Empty and rank-0 arrays work. Slices past the end of an axis stop at the end.
  `dot` contracts as NumPy does. A 1-D condition in `where` that matches the first axis selects
  whole rows, as in DJL's other engines.
- **Indexing.** Integer and boolean index arrays follow NumPy's advanced indexing, alone or mixed
  with slices, fixed indices and new axes.
- **Complex numbers.** A COMPLEX64 array holds (real, imaginary) pairs. The Fourier transforms
  (`fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `stft`), `real`, `conj` and `toType` take
  complex arrays; other operators need `real()` first.
- **Sparse arrays.** `createCSR`, `createRowSparse`, `createCoo` and `toSparse` give arrays that
  report their sparse format but hold their values dense.
- **Host operators.** `unique`, `median`, `percentile`, the multibox operators and the Poisson and
  gamma samplers compute on the host, then upload their result.
- **Gradients.** Only one `GradientCollector` can be open at a time, as on DJL's PyTorch engine.
- **One device.** DJL sees one GPU, the one `jitnn.device` selects. For training across several
  GPUs, use jitNN's own data-parallel training ([USAGE.md, Several devices](USAGE.md#several-devices)).

## Limitations

Open issues for what does not work yet:

- [#42](https://github.com/beestream-ai/jitNN/issues/42): **FP32 storage.** jitNN's tensors are
  FP32. FLOAT64 and integer arrays are exact only through the operators listed under exact values.
  Elsewhere FLOAT64 has FP32 precision and range, and integers are exact only up to 2^24.
- **Model formats.** TorchScript and MXNet models, including DJL model-zoo artifacts published in
  those formats, must be exported to ONNX first. DJL's `BlockFactoryTest` needs a ResNet-50 v2
  for the `jitNN` engine in DJL's model zoo (`ai.djl.jitnn/resnet`), which DJL does not publish, so
  it reports the test as unsupported.
