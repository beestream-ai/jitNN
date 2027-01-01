# Installing and building jitNN

## Requirements

| What | Version | Notes |
|---|---|---|
| JDK | 22 or newer | compiled with `--release 22`; tested on JDK 25 |
| TornadoVM | 8.3.1 (8.3.0 also runs, and 8.1.0 without the fused cuBLASLt and cuDNN epilogues) | needs `TornadoExecutionPlan.transferToDevice(Object...)`, `withDynamicShapes()` and the library tasks (`TaskGraph.libraryTask`) with their modules (`tornado-cublas`, `tornado-cudnn`, `tornado-cufft`, `tornado-cusparse`, `tornado-cutlass`, `tornado-mlx`, `tornado-nccl`), all on Maven Central |
| A device | CUDA, OpenCL, Metal or HIP | optional: the reference backend runs on any CPU |
| CUDA toolkit | 12 or 13; 13 for Blackwell GPUs (RTX 50 series) | for the CUDA backend, which compiles its kernels with the toolkit's NVRTC: the driver alone is not enough |
| cuDNN, MLX | cuDNN 9; MLX from `brew install mlx` | optional, for `-Djitnn.native` (see [NATIVE.md](NATIVE.md)); cuBLAS, cuFFT and cuSPARSE come with the CUDA toolkit |
| Python packages | `torch`, `numpy`, `gguf` (llama.cpp's), `onnx`, `onnxruntime`: any recent; `scikit-learn` 1.9.1; `tensorflow` 2.x with Keras 3 | optional, only to regenerate the [references](#regenerating-the-references) |

jitNN depends only on TornadoVM's `tornado-api` and library modules, which Maven fetches from
Maven Central; at run time TornadoVM comes from Maven Central too, with no SDK installed
([TornadoVM](#tornadovm)), or from a TornadoVM SDK. `jitnn-onnx` and `jitnn-tf` use their own protobuf reader, `jitnn-gguf` its own GGUF
reader. `jitnn-djl` depends on DJL's `ai.djl:api` (0.40.0). The optional `jitnn-llm`
(`./mvnw -Pllm ...`) takes jitllm from Maven Central; it must be built against jitNN's TornadoVM
(jitNN uses jitllm 3.3.0, built against TornadoVM 8.3.1).

## TornadoVM

jitNN runs on TornadoVM 8.3.1. There is nothing to install but a JDK 22 or newer and the GPU's
driver, plus the CUDA toolkit on NVIDIA (TornadoVM compiles CUDA kernels with its NVRTC): TornadoVM's
jars come from Maven Central, like any library. Without a build tool, take the one jar,
`jitnn-<version>.jar`, which has TornadoVM inside with every backend and runs on any machine
([The one jar](#the-one-jar-without-a-build-tool)). A [TornadoVM SDK](#a-tornadovm-sdk-optional) is
optional.

### TornadoVM from Maven Central

TornadoVM's jars work like any other library: on the class path, with no launcher, argument file
or module path. Two steps:

**1. Depend on TornadoVM.** Next to the jitNN modules (see [Maven](#maven)), add TornadoVM's
API, runtime and library modules, and the driver for your backend. jitNN declares TornadoVM
`provided`, so Maven does not bring them by itself; `jitnn-bom` manages their versions. Inside
`<dependencies>`:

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
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-hip</artifactId></dependency>        <!-- AMD (ROCm) -->
    <dependency><groupId>io.github.beehive-lab</groupId><artifactId>tornado-drivers-opencl</artifactId></dependency>     <!-- OpenCL: Intel, AMD, NVIDIA, Apple -->
```

Keep every library module, whatever the backend: jitNN's code refers to all of them, and without
one some operators fail with `NoClassDefFoundError`. They are small Java jars; the vendor libraries
of `-Djitnn.native` (cuDNN, MLX) still need installing ([NATIVE.md](NATIVE.md)).

**2. Build and run.** Run your program as any Java program: from your IDE, with
`mvn exec:java -Dexec.mainClass=Hello`, or with `java`:

```bash
mvn package dependency:copy-dependencies
java -cp "target/dependency/*" uk.ac.manchester.tornado.drivers.TornadoDeviceQuery     # list the devices
java --enable-native-access=ALL-UNNAMED -cp "target/classes:target/dependency/*" Hello  # TORNADO: [4.0, 5.0, 10.0, 11.0]
```

`--enable-native-access=ALL-UNNAMED` only keeps the JDK from warning that TornadoVM loads native
code. `-Djitnn.device=0:1` picks another device and `-Djitnn.native=auto` the vendor libraries. For
jitNN's CPU backend add `--add-modules jdk.incubator.vector -Djitnn.backend=cpu`
([CPU_BACKEND.md](CPU_BACKEND.md)).

- **One driver or several.** With one `tornado-drivers-*` jar, device `0:0` is that backend's first
  device. With several, jitNN loads only those that run on the OS (Metal on macOS; CUDA and HIP
  elsewhere; OpenCL everywhere) and whose runtime is installed: an OpenCL driver; the NVIDIA driver
  and the CUDA Toolkit; ROCm with hipRTC. TornadoVM numbers the loaded ones OpenCL first (`0`), then
  CUDA, HIP and Metal in that order: on macOS OpenCL `0` and Metal `1`, on Linux and Windows OpenCL
  `0`, CUDA `1`, HIP `2`. jitNN's default device is a Metal one, else a CUDA one, else a HIP one, else
  an OpenCL one, and `-Djitnn.device` takes a backend's name for another: `opencl`, `cuda:1`. With no
  GPU runtime, jitNN runs on the host and says what is missing. This holds for an SDK with several
  backends too: with OpenCL and CUDA installed and no `-Djitnn.device`, jitNN runs on CUDA. Set
  `-Djitnn.device=opencl`, `tornado.enabled.backends` or a `tornado.<backend>.priority` to use OpenCL; `-Djitnn.tornado.backends=all` loads every driver.
- **Upgrading TornadoVM** comes with upgrading jitNN: each `jitnn-bom` manages the TornadoVM its
  jitNN was built against. To try another, give each TornadoVM dependency a `<version>` of its own.

### A TornadoVM SDK (optional)

An SDK brings the `tornado` launcher and a `tornado-argfile`. Install one, and a JDK, with
[SDKMAN!](https://sdkman.io), and run through its argument file:

```bash
sdk install java 25.0.4-tem                     # any JDK 22+; the SDK does not include one
sdk install tornadovm 8.3.1-jdk22plus-metal     # -metal or -opencl on Apple silicon; -cuda, -opencl or -hip on Linux x86-64
tornado --devices                               # device ids, as <driver>:<device>
java @$TORNADOVM_HOME/tornado-argfile -cp jitnn-<version>.jar:. Hello      # the plain jar, no TornadoVM jars
```

Use the `jdk22plus` SDKs; the `jdk21` ones do not run jitNN. SDKs for Linux AArch64 (such as NVIDIA
Grace) and Windows are not on SDKMAN!: unpack one from the
[TornadoVM 8.3.1 release](https://github.com/beehive-lab/TornadoVM/releases/tag/v8.3.1) and point
`TORNADOVM_HOME` and `PATH` at it.

To run on TornadoVM's `develop` branch, build it from source with `JAVA_HOME` at the JDK you will
run jitNN with:

```bash
git clone -b develop https://github.com/beehive-lab/TornadoVM && cd TornadoVM
make jdk22plus BACKEND=opencl,metal      # or BACKEND=cuda, or several
source setvars.sh                        # JAVA_HOME, TORNADOVM_HOME, PATH
```

Run `source setvars.sh` in every shell that builds or runs jitNN, and pass the build's version on
every Maven command, such as `-Dtornadovm.version=8.3.2-jdk22plus-dev` ([jitNN](#jitnn)).

## jitNN

```bash
git clone https://github.com/beestream-ai/jitNN && cd jitNN
./mvnw install -DskipTests
./mvnw test                                          # reference backend only
./mvnw test -Paccel-tests -Djitnn.test.device=0:0    # plus the device tests
```

The device tests need no SDK. With `TORNADOVM_HOME` unset, they put TornadoVM from Maven Central on
the test class path, with the driver for the machine: Metal on Apple silicon, CUDA with an NVIDIA
driver loaded, else OpenCL (`-Djitnn.test.tornadovm.backend=hip` or `=opencl` picks one). With an SDK in
`TORNADOVM_HOME`, they run on it. `scripts/ci/accel-tests.sh` runs them as CI does
([Continuous integration](#continuous-integration)).

The Maven wrapper downloads Maven 3.9.6 on first use; `./mvnw -o` builds offline once the
dependencies are in `~/.m2`. To build against a TornadoVM `develop` install instead of the
release, pass its version on every Maven command: `-Dtornadovm.version=8.3.2-jdk22plus-dev`.

### Releases

Released versions are on the [GitHub releases page](https://github.com/beestream-ai/jitNN/releases).
Each release has the one jar, `jitnn-<version>.jar` (every module but `jitnn-llm`, and TornadoVM with
every backend), and the Javadoc. The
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
            <version>0.3.0</version>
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

`jitnn-<version>.jar` holds every module except `jitnn-llm`, and TornadoVM with all four backends:
Metal (Apple silicon), CUDA (NVIDIA), HIP (AMD) and OpenCL. It runs with `java` alone, no TornadoVM SDK, on any
machine: a backend whose driver is not installed there is listed with no devices. DJL (only for
`jitnn-djl`) comes from your application. Build it from the checkout:

```bash
./mvnw install -DskipTests       # writes jitnn-all/target/jitnn-<version>.jar
VERSION=$(./mvnw -q help:evaluate -Dexpression=project.version -DforceStdout)   # 0.4.0-dev on develop
JAR=jitnn-all/target/jitnn-$VERSION.jar
```

The same jar, with the release version in its name, is on the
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
java -jar $JAR                                                       # the GPU runtimes and devices
java -jar $JAR examples                                              # the examples; java -jar $JAR MnistMlp runs one
```

`java -jar` prints what jitNN finds: on a Mac

```
jitNN on Mac OS X aarch64, Java 25.0.1+8-LTS
GPU runtimes:
  Metal    found
  CUDA     not on macOS
  HIP      not on macOS
  OpenCL   found
Devices (-Djitnn.device=<name> or <number>):
  opencl:0   0:0   Apple M4 Pro
  metal:0    1:0   Apple M4 Pro   <- plans run here
Backend: tornado, on metal:0 (1:0)
```

The default device is a Metal one (Apple silicon), else a CUDA one (NVIDIA), else a HIP one (AMD),
else an OpenCL one. `-Djitnn.device` picks another by name, `opencl`, `cuda:1` (the second CUDA GPU),
or by number. A backend whose runtime is missing is not loaded: the list says what is missing (an
NVIDIA driver without the CUDA Toolkit, say), and with no GPU at all jitNN runs on the CPU backend
and says why. When the toolkit is installed but not found, set `CUDA_PATH` to the CUDA Toolkit, or
`ROCM_PATH` (or `HIP_PATH`) to the ROCm root for hipRTC. `-Djitnn.backend=cpu` or `=reference` runs on
the host without the message. `-Djitnn.native=auto` picks the vendor libraries ([NATIVE.md](NATIVE.md)). `java --enable-native-access=ALL-UNNAMED -cp $JAR Hello.java`
compiles and runs in one step.

**Run on the CPU.** The same jar runs on jitNN's CPU backend:

```bash
java --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -Djitnn.backend=cpu -cp $JAR:. Hello
# CPU: [4.0, 5.0, 10.0, 11.0]
```

Without `--add-modules jdk.incubator.vector`, jitNN uses the `reference` backend (scalar Java).

**With a TornadoVM SDK**, the one jar needs none of it: run it with `java` as above, not through
the SDK's argument file, which would load a second TornadoVM next to the one inside. To run jitNN on
an SDK, such as a TornadoVM `develop` build, use the modules from Maven or from this checkout
([jitNN](#jitnn)) with the SDK's argument file instead.

#### Making a release

Maintainers release from the Actions tab: Release > Run workflow. `develop` and `main` carry the
next version with `-dev` (for example `0.4.0-dev`), and the run releases it without `-dev` unless
given another. It sets that version on a commit of its own and tags it `v0.4.0`, runs the tests,
publishes the modules and the BOM to Maven Central and GitHub Packages, creates the GitHub release
and moves `develop` to the next version (`0.5.0-dev`), with its README and docs pointing at the
release. "Dry run" stops after building, testing and signing.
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

`.github/workflows/pr-tests.yml` builds and tests every pull request to `develop` or `main` that
changes more than Markdown or `docs/`, on two self-hosted runners. Each TornadoVM backend gets its
own job, in two chains that run in parallel:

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
`scripts/ci/accel-tests.sh <backend>` runs `./mvnw test -Paccel-tests` on the backend's device, then
`SharedWeightsAccelTest` with four concurrency slots. It
takes TornadoVM from Maven Central at the pom's `tornadovm.version`: the runtime, the backend's driver
and its library modules, copied to `target/tornadovm/<version>-<backend>` with a `tornado-argfile`
that adds every `tornado.*` module there. It then prints the TornadoVM devices. It passes the data gates whose data it finds under `~/jitnn-data`, with a
warning for each gate it skips. Each job uploads its reports (`ci-reports/<backend>`). Self-hosted runners execute the pull
request's code, so a first `trust` job decides on a GitHub-hosted runner: branches of this
repository and forks whose author has write access run at once; other forks wait until a maintainer
approves the `gpu-runners` environment (required reviewers, under Settings > Environments), and are
skipped if it has none. Since a pull request runs its own copy of the workflow, the repository must
also require approval for every fork run from external contributors (Settings > Actions > General),
and a maintainer approves only after reading the diff, `.github/` and `scripts/` above all. Draft pull requests are skipped until they are marked ready. The script also runs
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
~/jitnn-data/torch-venv/bin/python scripts/pytorch/goldens_grid_sample.py jitnn-core/src/test/resources/golden/grid_sample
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
