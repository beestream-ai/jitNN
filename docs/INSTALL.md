# Installing and building jitNN

## Requirements

| What | Version | Notes |
|---|---|---|
| JDK | 22 or newer | compiled with `--release 22`; tested on JDK 25 |
| TornadoVM | 8.3.0 (8.1.0 also runs, without the fused cuBLASLt and cuDNN epilogues) | needs `TornadoExecutionPlan.transferToDevice(Object...)`, `withDynamicShapes()` and the library tasks (`TaskGraph.libraryTask`) with their modules (`tornado-cublas`, `tornado-cudnn`, `tornado-cufft`, `tornado-cusparse`, `tornado-cutlass`, `tornado-mlx`, `tornado-nccl`), all on Maven Central |
| A device | CUDA, OpenCL or Metal | optional: the reference backend runs on any CPU |
| CUDA toolkit | 12 or 13; 13 for Blackwell GPUs (RTX 50 series) | optional, for the CUDA backend |
| cuDNN, MLX | cuDNN 9; MLX from `brew install mlx` | optional, for `-Djitnn.native` (see [NATIVE.md](NATIVE.md)); cuBLAS, cuFFT and cuSPARSE come with the CUDA toolkit |
| Python packages | `torch`, `numpy`, `gguf` (llama.cpp's), `onnx`, `onnxruntime`: any recent; `scikit-learn` 1.9.1; `tensorflow` 2.x with Keras 3 | optional, only to regenerate the [references](#regenerating-the-references) |

jitNN depends only on TornadoVM's `tornado-api` and library modules, which Maven fetches from
Maven Central; at run time TornadoVM comes from Maven Central too, with no SDK installed
([TornadoVM](#tornadovm)), or from a TornadoVM SDK. `jitnn-onnx` and `jitnn-tf` use their own protobuf reader, `jitnn-gguf` its own GGUF
reader. `jitnn-djl` depends on DJL's `ai.djl:api` (0.38.0). The optional `jitnn-llm`
(`./mvnw -Pllm ...`) takes jitllm from Maven Central; it must be built against jitNN's TornadoVM
(jitNN uses jitllm 3.1.1, built against TornadoVM 8.3.0).

## TornadoVM

jitNN runs on TornadoVM 8.3.0, the version it compiles against. There is nothing to install but a
JDK 22 or newer and the GPU's driver: TornadoVM's jars come from Maven Central, like any library.

- **In a Maven project**, as dependencies of your application:
  [TornadoVM from Maven Central](#tornadovm-from-maven-central).
- **Without a build tool**, inside the one jar for your backend, `jitnn-<version>-metal.jar`,
  `-cuda.jar` or `-opencl.jar`: [The one jar](#the-one-jar-without-a-build-tool).
- **For the examples and jitNN's own device tests**, `jitnn-examples/run.sh` and
  `scripts/ci/accel-tests.sh` fetch them.

A [TornadoVM SDK](#a-tornadovm-sdk-optional) is optional. It brings the `tornado` launcher and a
`tornado-argfile`, and it is how to run on TornadoVM's `develop` branch.

### TornadoVM from Maven Central

TornadoVM publishes its runtime, its drivers and its library modules to Maven Central under
`io.github.beehive-lab`, version `8.3.0-jdk22plus`. An application can take them from Maven like
any other dependency and run jitNN on a GPU with no TornadoVM SDK installed. It needs a JDK 22 or
newer and the GPU's driver: the CUDA toolkit on NVIDIA, the OpenCL runtime for OpenCL, nothing on
Apple silicon. The vendor libraries of `-Djitnn.native` ([NATIVE.md](NATIVE.md)) still need cuDNN
or MLX installed, as with an SDK.

TornadoVM's jars then work like any other library: on the class path, with no launcher, argument
file or module path. Two steps:

**1. Depend on TornadoVM.** Next to the jitNN modules (see [Maven](#maven)), add TornadoVM's
API, its runtime, its library modules and the driver for your backend. jitNN declares TornadoVM
`provided`, so Maven does not bring them by itself. `jitnn-bom` manages their versions, at the
TornadoVM jitNN was built against, so the blocks below carry none. Inside `<dependencies>`:

```xml
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-api</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-runtime</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cublas</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cudnn</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cufft</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cusparse</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-cutlass</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-mlx</artifactId></dependency>
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-nccl</artifactId></dependency>
```

and one driver:

```xml
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-metal</artifactId></dependency>      <!-- Apple silicon -->
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-cuda</artifactId></dependency>       <!-- NVIDIA -->
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-opencl</artifactId></dependency>     <!-- OpenCL: Intel, AMD, NVIDIA, Apple -->
```

Keep every library module, whatever the backend: jitNN's code refers to all of them (as an SDK
ships them all), and without one some operators fail with `NoClassDefFoundError` (bfloat16 matrix
products and convolution gradients among them). They are small Java jars: a vendor library itself
(cuDNN, MLX, ...) is only loaded on a backend that has it. When one is not installed, jitNN prints
`native <library>: not available ... using jitNN kernels` once and runs those operators on its own
kernels ([NATIVE.md](NATIVE.md)).

**2. Build and run.** Run your program as any Java program: from your IDE, with `mvn exec:java`,
or with `java` and the jars Maven copies to `target/dependency`. To list the devices, then run on
one:

```bash
mvn package dependency:copy-dependencies
java -cp "target/dependency/*" uk.ac.manchester.tornado.drivers.TornadoDeviceQuery         # as tornado --devices
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/dependency/*" Hello      # on device 0:0
java --enable-native-access=ALL-UNNAMED -Djitnn.device=0:1 -cp "target/classes:target/dependency/*" Hello   # a second device, if listed
java --enable-native-access=ALL-UNNAMED -Djitnn.native=auto -cp "target/classes:target/dependency/*" Hello   # with the vendor libraries
mvn exec:java -Dexec.mainClass=Hello                                                        # or from Maven
```

`--enable-native-access=ALL-UNNAMED` only keeps the JDK from warning that TornadoVM loads native
code. With `Hello.java` from [The one jar](#the-one-jar-without-a-build-tool) in `src/main/java`, on
an Apple M4 Pro with the Metal block:

```text
$ java --enable-native-access=ALL-UNNAMED -Djitnn.verbose=true -Djitnn.native=auto -cp "target/classes:target/dependency/*" Hello
[jitnn] native mlx: available on Apple M4 Pro
[jitnn] compiled jitnn1 on METAL metal-0-0: 1 nodes, 1 tasks in 1 graph(s), 3 slots, 0.0 MB of intermediates, 157.2 ms
TORNADO: [4.0, 5.0, 10.0, 11.0]
```

The same build runs on jitNN's CPU backend: add `--add-modules jdk.incubator.vector` (the Vector
API) and `-Djitnn.backend=cpu` ([CPU_BACKEND.md](CPU_BACKEND.md)):

```bash
java --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -Djitnn.backend=cpu \
     -cp "target/classes:target/dependency/*" Hello
# CPU: [4.0, 5.0, 10.0, 11.0]
```

- **One driver per build.** With one `tornado-drivers-*` jar, device `0:0` is that backend's first
  device.
- **Verified** with the full device test suite, no SDK installed: on an NVIDIA RTX 5080 with the
  CUDA and OpenCL drivers, and on an Apple M4 Pro with the Metal driver (MLX included).
- **Upgrading TornadoVM** comes with upgrading jitNN: each `jitnn-bom` manages the TornadoVM its
  jitNN was built against. To try another TornadoVM, give each TornadoVM dependency a `<version>`
  of its own.
- **jitNN's own tests** take the same jars from Maven Central in CI, on the module path with the
  flags of an SDK's `tornado-argfile` (`scripts/ci/accel-tests.sh`,
  [Continuous integration](#continuous-integration)).

### A TornadoVM SDK (optional)

Install an SDK, and a JDK, with [SDKMAN!](https://sdkman.io), which keeps several versions side by
side:

```bash
curl -s "https://get.sdkman.io" | bash          # once, then open a new shell
sdk install java 25.0.4-tem                     # any JDK 22+; the TornadoVM SDK does not include one
sdk install tornadovm 8.3.0-jdk22plus-metal     # the SDK for your platform, from the table below
tornado --devices                               # device ids, as <driver>:<device>
```

| Platform | SDKMAN! identifier |
|---|---|
| macOS, Apple Silicon | `8.3.0-jdk22plus-metal` (recommended) or `8.3.0-jdk22plus-opencl` |
| Linux x86-64, NVIDIA GPU | `8.3.0-jdk22plus-cuda` |
| Linux x86-64, other OpenCL GPU | `8.3.0-jdk22plus-opencl` |
| Linux x86-64, every backend in one SDK | `8.3.0-jdk22plus-full` |
| Linux AArch64 (such as NVIDIA Grace), Windows | not on SDKMAN!: see below |

Use the `jdk22plus` SDKs; the `jdk21` ones do not run jitNN. Every SDK includes the library modules
jitNN uses (`tornado-cublas`, `tornado-cudnn`, `tornado-cufft`, `tornado-cusparse`, `tornado-cutlass`,
`tornado-mlx`, `tornado-nccl`).
SDKMAN! sets `TORNADOVM_HOME` and `PATH` for the default version, which
`sdk default tornadovm <identifier>` changes; `sdk use tornadovm <identifier>` switches the current
shell only, and `sdk list tornadovm` shows what is available.

#### Without SDKMAN!

Every SDK, including CUDA for Linux AArch64 and Windows, is attached to the
[TornadoVM 8.3.0 release](https://github.com/beehive-lab/TornadoVM/releases/tag/v8.3.0) and on
[tornadovm.org/downloads](https://www.tornadovm.org/downloads). Unpack it and point `TORNADOVM_HOME`
at it:

```bash
curl -fLO https://github.com/beehive-lab/TornadoVM/releases/download/v8.3.0/tornadovm-8.3.0-jdk22plus-cuda-linux-aarch64.tar.gz
tar xzf tornadovm-8.3.0-jdk22plus-cuda-linux-aarch64.tar.gz
export TORNADOVM_HOME=$PWD/tornadovm-8.3.0-cuda PATH=$PWD/tornadovm-8.3.0-cuda/bin:$PATH
tornado --devices
```

#### Building TornadoVM

Build from source only for TornadoVM's `develop` branch, with `JAVA_HOME` at the JDK you will run
jitNN with:

```bash
git clone -b develop https://github.com/beehive-lab/TornadoVM && cd TornadoVM
make jdk22plus BACKEND=opencl,metal      # or BACKEND=cuda, or several
source setvars.sh                        # JAVA_HOME, TORNADOVM_HOME, PATH
```

Run `source setvars.sh` in every shell that builds or runs jitNN, and pass the SDK's version on
every Maven command (below).

## jitNN

```bash
git clone https://github.com/beestream-ai/jitNN && cd jitNN
./mvnw install -DskipTests
./mvnw test                                          # reference backend only
./mvnw test -Paccel-tests -Djitnn.test.device=0:0    # plus the device tests
```

The device tests need no SDK. With `TORNADOVM_HOME` unset, they put TornadoVM from Maven Central on
the test class path, with the driver for the machine: Metal on Apple silicon, CUDA with an NVIDIA
driver loaded, else OpenCL (`-Djitnn.test.tornadovm.backend=opencl` picks one). With an SDK in
`TORNADOVM_HOME`, they run on it. `scripts/ci/accel-tests.sh` runs them as CI does
([Continuous integration](#continuous-integration)).

The Maven wrapper downloads Maven 3.9.6 on first use; `./mvnw -o` builds offline once the
dependencies are in `~/.m2`. To build against a TornadoVM `develop` install instead of the
release, pass its version on every Maven command: `-Dtornadovm.version=8.3.1-jdk22plus-dev`.

### Releases

Released versions are on the [GitHub releases page](https://github.com/beestream-ai/jitNN/releases).
Each release has the one jar for each backend, `jitnn-<version>-metal.jar`, `-cuda.jar` and
`-opencl.jar` (every module and TornadoVM), the one jar without TornadoVM, `jitnn-<version>.jar`,
and the Javadoc. The
modules and `jitnn-bom` are on [Maven Central](https://central.sonatype.com/namespace/ai.beestream)
under `ai.beestream`, one artifact per module.

#### Which module do I need

Depend on the module for what you do; Maven brings the jitNN modules it builds on:

| You want to | Depend on | It also brings |
|---|---|---|
| Tensors, autograd, operators, `Linalg`, `Fft`, data-parallel training | `jitnn-core` | |
| Layers, models, optimisers, data loaders, tokenizers, classical ML | `jitnn-nn` | core |
| Run or export ONNX models | `jitnn-onnx` | nn, core |
| Run TensorFlow SavedModels and GraphDefs | `jitnn-tf` | onnx, nn, core |
| Read GGUF quantised weights | `jitnn-gguf` | core |
| Use jitNN as DJL's engine | `jitnn-djl` | onnx, nn, core, DJL's `api` |

`jitnn-llm` (text generation through jitllm) is not released; build it with `-Pllm`. TornadoVM is a
`provided` dependency of every module, so Maven does not bring it with jitNN. At run time it comes
from a TornadoVM SDK (`java @$TORNADOVM_HOME/tornado-argfile ...`), or from Maven Central as
dependencies of your application ([TornadoVM from Maven Central](#tornadovm-from-maven-central)).

#### Maven

jitNN is on Maven Central, so there is no repository to add. Import `jitnn-bom` once, then list
modules without versions, so they always match:

```xml
<dependencyManagement>
    <dependencies>
        <dependency>
            <groupId>ai.beestream</groupId>
            <artifactId>jitnn-bom</artifactId>
            <version>0.1.0</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency>
        <groupId>ai.beestream</groupId>
        <artifactId>jitnn-onnx</artifactId>
    </dependency>
</dependencies>
```

#### The one jar, without a build tool

`jitnn-<version>-<backend>.jar` holds every module except `jitnn-llm`, and TornadoVM for one
backend: `metal` (Apple silicon), `cuda` (NVIDIA) or `opencl`. It runs with `java` alone, no
TornadoVM SDK. DJL (only for `jitnn-djl`) comes from your application. Build it from the
checkout, and point `JAR` at the one for your backend:

```bash
./mvnw install -DskipTests       # writes jitnn-all/target/jitnn-<version>-metal.jar, -cuda.jar, -opencl.jar
VERSION=$(./mvnw -q help:evaluate -Dexpression=project.version -DforceStdout)   # 0.1.0-SNAPSHOT on main
JAR=jitnn-all/target/jitnn-$VERSION-metal.jar                                    # or -cuda.jar, -opencl.jar
```

The same jars, with the release version in their names (`jitnn-0.1.0-metal.jar`), are on the
[releases page](https://github.com/beestream-ai/jitNN/releases); set `JAR` to the downloaded one
to use it instead.

The commands below run from the checkout, with a program `Hello.java` there:

```java
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

public class Hello {
    public static void main(String[] args) {
        Tensor a = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
        Tensor b = Tensor.of(new float[] { 1, 0, 0, 1, 1, 1 }, 3, 2);
        System.out.println(JitnnRuntime.backend() + ": " + java.util.Arrays.toString(a.matmul(b).toFloatArray()));
    }
}
```

```bash
javac -cp $JAR Hello.java
java --enable-native-access=ALL-UNNAMED -cp $JAR:. Hello
# TORNADO: [4.0, 5.0, 10.0, 11.0]
java -cp $JAR uk.ac.manchester.tornado.drivers.TornadoDeviceQuery    # the devices
```

`-Djitnn.device=0:<n>` picks another device, `-Djitnn.native=auto` the vendor libraries
([NATIVE.md](NATIVE.md)). `java --enable-native-access=ALL-UNNAMED -cp $JAR Hello.java`
compiles and runs in one step.

**Run on the CPU.** The same jar runs on jitNN's CPU backend:

```bash
java --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -Djitnn.backend=cpu -cp $JAR:. Hello
# CPU: [4.0, 5.0, 10.0, 11.0]
```

Without `--add-modules jdk.incubator.vector`, jitNN uses the `reference` backend (scalar Java).

**With a TornadoVM SDK**, use `jitnn-all/target/jitnn-$VERSION.jar`, the one jar without
TornadoVM, and the SDK's argument file:

```bash
javac -cp jitnn-all/target/jitnn-$VERSION.jar:$TORNADOVM_HOME/share/java/tornado/tornado-api-8.3.0.jar Hello.java
java @$TORNADOVM_HOME/tornado-argfile -cp jitnn-all/target/jitnn-$VERSION.jar:. Hello
```

The argument file puts the current directory on the module path, so run from a directory without
unrelated or damaged jars in it (macOS `._*.jar` files left by copying count too).

#### Making a release

Maintainers release from the Actions tab: Release > Run workflow, with the version (for example
`0.1.0`). It sets that version on a commit of its own and tags it `v0.1.0` (`main` keeps its
`-SNAPSHOT` version), runs the tests, publishes the modules and the BOM to Maven Central and GitHub
Packages and creates the GitHub release. "Dry run" stops after building, testing and signing.
[RELEASING.md](RELEASING.md) covers the Maven Central setup and the workflow's options.

## Test data

The MNIST gate needs the four MNIST IDX files (gzipped is fine) and a PyTorch reference run in the
same directory:

```bash
mkdir -p ~/jitnn-data/mnist && cd ~/jitnn-data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fLO https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz
done
python <jitnn>/scripts/pytorch/mnist_mlp.py ~/jitnn-data/mnist ~/jitnn-data/mnist/mnist_mlp_pytorch.f32
./mvnw test -Paccel-tests -Djitnn.mnist=$HOME/jitnn-data/mnist
```

The CIFAR-10 gates need the binary CIFAR-10 (170 MB) and PyTorch references (set
`JITNN_TORCH_DEVICE=cuda` or `mps` to make them on a GPU):

```bash
mkdir -p ~/jitnn-data/cifar10 && cd ~/jitnn-data/cifar10
curl -fLO https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz && tar xzf cifar-10-binary.tar.gz
for m in resnet18 mobilenetv2; do
  python <jitnn>/scripts/pytorch/cnn_train.py $m . ${m}_cifar10_pytorch.f32 0 cifar10
  python <jitnn>/scripts/pytorch/cnn_grad64.py $m . ${m}_cifar10_pytorch.f32 cifar10
done
./mvnw test -Paccel-tests -Djitnn.cifar10=$HOME/jitnn-data/cifar10 -Dtest='CnnAccelTest#*Cifar10*'
```

The transformer gates train on a byte-level corpus. Any text works; the documented results use
TornadoVM's documentation (`docs/source/*.rst` concatenated):

```bash
mkdir -p ~/jitnn-data/text && cat <TornadoVM>/docs/source/*.rst > ~/jitnn-data/text/corpus.txt
for m in gpt2 llama bert; do
  python <jitnn>/scripts/pytorch/transformers.py train  $m ~/jitnn-data/text/corpus.txt ~/jitnn-data/text/${m}_pytorch.f32 300
  python <jitnn>/scripts/pytorch/transformers.py grad64 $m ~/jitnn-data/text/corpus.txt ~/jitnn-data/text/${m}_pytorch.f32
done
./mvnw test -Paccel-tests -Djitnn.text=$HOME/jitnn-data/text -Dtest=TransformerAccelTest
```

The Hugging Face test downloads `gpt2` and `bert-base-uncased` and compares jitNN's tokenizers and
models with the `tokenizers` and `transformers` libraries:

```bash
pip install torch transformers tokenizers huggingface_hub safetensors
python <jitnn>/scripts/hf/hf_reference.py ~/jitnn-data/hf
./mvnw test -Paccel-tests -Djitnn.hf=$HOME/jitnn-data/hf -Dtest=HfAccelTest
```

`scripts/ci/stage-test-data.sh [data dir] [mnist cifar10 text hf llm]` does all of the above, and also
makes the references of the LeNet, CNN-on-MNIST, VAE, DCGAN, U-Net, LSTM, GRU and Llama-family gates.
It puts everything in `~/jitnn-data` by default, with its own PyTorch venv there. Set
`JITNN_TORCH_DEVICE=cuda` or `mps` to compute the references on a GPU.

## Continuous integration

`.github/workflows/pr-tests.yml` builds and tests every pull request to `main` on two self-hosted
runners. Each TornadoVM backend gets its own job, in two chains that run in parallel:

| Runner labels | First job | Then |
|---|---|---|
| `self-hosted, Linux, X64` | `linux-x64 / CUDA`: build, host tests, CUDA | `linux-x64 / OpenCL`: build, OpenCL |
| `self-hosted, macOS, ARM64` | `macos-arm64 / Metal`: build, host tests, Metal | `macos-arm64 / OpenCL`: build, OpenCL |

Every build includes `jitnn-llm` (`-Pllm`). Pull requests that change no code skip the workflow: those
that touch only Markdown files, `docs/`, `.readthedocs.yaml`, `LICENSE`, `NOTICE`, `.gitignore` or the
Javadoc, release and jitllm bump workflows.
`docs/CONFIGURATION.md` still triggers it, since `ConfigurationDocTest` checks its generated tables
against the code. The workflow can always be run by hand (Actions > PR tests > Run workflow).

The second job of a chain starts when the first ends, even if the first failed. In each job,
`scripts/ci/accel-tests.sh <backend>` runs `./mvnw test -Paccel-tests` on the backend's device. It
takes TornadoVM from Maven Central at the pom's `tornadovm.version`: the runtime, the backend's driver
and its library modules, copied to `target/tornadovm/<version>-<backend>` with a `tornado-argfile`
that adds every `tornado.*` module there. It then prints the TornadoVM devices. It passes the data gates whose data it finds under `~/jitnn-data`, with a
warning for each gate it skips. Each job uploads its reports (`ci-reports/<backend>`). Self-hosted runners execute the pull
request's code, so jobs run for branches of this repository and for forks whose author has write
access to it, which a first `trust` job checks on a GitHub-hosted runner; other pull requests are
skipped until a maintainer pushes the branch here. Draft pull requests are skipped until they are marked ready. The script also runs
locally, after `./mvnw install`.

Each runner needs a JDK 22+ and its GPU drivers (CUDA, OpenCL, Metal), but no TornadoVM SDK: a
TornadoVM bump in the pom is all the runners need. Run `scripts/ci/stage-test-data.sh` once on each
runner. Repository variables override the defaults:

| Variable | Default |
|---|---|
| `JITNN_JAVA_HOME` | `~/.sdkman/candidates/java/current` |
| `TORNADOVM_CUDA_HOME`, `TORNADOVM_OPENCL_LINUX_HOME`, `TORNADOVM_METAL_HOME`, `TORNADOVM_OPENCL_MAC_HOME` | none: Maven Central's jars. Set one to run that backend on an installed SDK instead |
| `JITNN_DEVICE_CUDA`, `JITNN_DEVICE_OPENCL_LINUX`, `JITNN_DEVICE_METAL`, `JITNN_DEVICE_OPENCL_MAC` | `0:0` |
| `JITNN_DATA` | `~/jitnn-data` |
| `JITNN_DEVICE_MEMORY` | `12GB` |

`.github/workflows/jitllm-bump.yml` opens a pull request for each new jitllm release on Maven Central;
its header describes the setup.

## Regenerating the references

All references are committed; regenerate them only to change or extend them:

```bash
python3 -m venv ~/jitnn-data/torch-venv
~/jitnn-data/torch-venv/bin/pip install torch numpy scikit-learn==1.9.1 onnx onnxruntime gguf
~/jitnn-data/torch-venv/bin/python scripts/pytorch/goldens.py jitnn-core/src/test/resources/golden
~/jitnn-data/torch-venv/bin/python scripts/pytorch/goldens_ops2.py jitnn-core/src/test/resources/golden/ops2
~/jitnn-data/torch-venv/bin/python scripts/sklearn/ml_goldens.py jitnn-nn/src/test/resources/ml
~/jitnn-data/torch-venv/bin/python scripts/onnx/onnx_goldens.py jitnn-onnx/src/test/resources/onnx
~/jitnn-data/torch-venv/bin/python scripts/gguf/gguf_fixture.py jitnn-gguf/src/test/resources/gguf/fixture.gguf
```

The TensorFlow goldens need TensorFlow (CPU is enough), best in a separate environment:

```bash
python3 -m venv ~/jitnn-data/tf-venv
~/jitnn-data/tf-venv/bin/pip install tensorflow numpy
~/jitnn-data/tf-venv/bin/python scripts/tf/tf_goldens.py jitnn-tf/src/test/resources/tf
```
