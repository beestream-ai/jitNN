# Vendor libraries

jitNN runs every operator on its own TornadoVM kernels. With `-Djitnn.native=auto` (or
`-Djitnn.withNative=true`), some operators
call a vendor library instead: cuBLAS, cuDNN, cuFFT, cuSPARSE and CUTLASS on CUDA, hipBLAS, hipBLASLt and
MIOpen on HIP (AMD GPUs), MLX on Metal.

The calls are TornadoVM library tasks in the same task graph as the JIT kernels. They use the same
device buffers and stream, so nothing is copied to the host between a library call and the kernels
around it.

```bash
java -Djitnn.native=auto -cp <your class path> ...                    # every library available
java -Djitnn.native=cublas,cudnn -cp <your class path> ...             # only these
java @$TORNADOVM_HOME/tornado-argfile -Djitnn.native=auto ...         # with a TornadoVM SDK
```

On AMD GPUs the names stay those of the TornadoVM modules: `cublas` is hipBLAS and hipBLASLt, `cudnn` is
MIOpen.

Without an SDK ([TornadoVM from Maven Central](INSTALL.md#tornadovm-from-maven-central)), each
library needs its module (`tornado-cudnn`, `tornado-mlx`, ...) among your application's dependencies.

## Detection and fallback

- **Probes.** The first time an operator could use a library on a device, jitNN runs a one-task
  probe plan with it and checks the result.
- **Unavailable libraries.** A library is unavailable when its TornadoVM module is missing, its
  native library does not load (`libcublas`, `libcudnn`, ...), the probe fails, or the device
  belongs to another backend. It is reported once, and those operators keep jitNN's kernels:

  ```
  [jitnn] native cudnn: not available on NVIDIA A10 (...); using jitNN kernels
  ```
- **Failures at run time.** A plan whose library calls fail on its first execution is compiled
  again with jitNN's kernels. The functions it called that had not yet run in another plan
  (`cudnn.sdpa`, say) are not used again in that JVM; the library's other functions (`cudnn.conv`)
  still are.
- **Plan cache.** The libraries in use are part of the plan cache key.

`-Djitnn.native.unavailable=cudnn,...` treats libraries as missing, to test the fallback.
`-Djitnn.native.verbose=true` logs the libraries found. `Native.emittedTasks()` counts the library
tasks compiled into plans.

## Requirements

- **TornadoVM** 8.3.1 (or 8.1.0, without the fused epilogues) with the CUDA, HIP or Metal backend, and
  the backend's library modules: in the one jar (`jitnn-<version>.jar`), as Maven dependencies
  ([TornadoVM from Maven Central](INSTALL.md#tornadovm-from-maven-central)), or in a TornadoVM SDK.
  It loads the newest CUDA libraries first, which Blackwell GPUs (RTX 50 series) need: cuBLAS 12.0,
  found first on many systems, has no kernels for them.
- **cuDNN** 9 (`libcudnn.so.9`) on the library path. cuBLAS, cuFFT and cuSPARSE come with the CUDA
  toolkit.
- **hipBLAS, hipBLASLt and MIOpen** come with ROCm (`libhipblas`, `libhipblaslt`, `libMIOpen`). Validated
  with ROCm 10.2 on a Radeon AI PRO R9700.
- **MLX** needs TornadoVM's Metal backend, `brew install mlx` (for `mlx.metallib`;
  `-Dtornado.mlx.metallib` names another copy) and an Apple M4-class GPU or newer. Validated with
  MLX 0.32.3. jitNN sets `-Dtornado.mlx.async=true` whenever MLX is in use, so MLX calls are
  committed without waiting for the GPU.

## Operators

| Operator | CUDA | Metal (MLX) | Conditions |
|---|---|---|---|
| Matrix products: `matmul`, `linear`, every transpose, the A^T B weight gradients | cuBLAS `Sgemm` | `matmul`, `matmulTransposed` | MLX: A not transposed, not a 1x1 result; operands in arrays of exactly their size, or in larger ones copied out once the product reaches `jitnn.native.mlxCopyMinFlops` multiply-adds |
| Batched products, broadcast operands | cuBLAS `SgemmStridedBatched` | `einsumBatchedMatmul` | MLX: no transposes, nothing broadcast |
| FP16 products (FP32 result) | cuBLAS `GemmEx` FP16 → FP32 | – | both operands FP16 |
| `linear` with an FP16 weight (autocast) | FP16 cast + cuBLAS `GemmEx` | – | |
| BF16 products (autocast to BF16, FP32 result) | cuBLAS `GemmEx` BF16 → FP32 | – | a TornadoVM whose cuBLAS binding takes BF16 bits in a `ShortArray` |
| Convolution forward | cuDNN `conv2d`, channels-last (NHWC) in inference | `conv2d` (channels-last) | one group, no dilation. cuDNN (FP32): at least `jitnn.native.convMinFlops` multiply-adds. MLX: at least `jitnn.native.mlxConvMinFlops` multiply-adds, inputs of at most 4 or a multiple of 16 channels, outputs of at most 16 or a multiple of 16, and not the 3x3 stride-1 shapes MLX runs with Winograd |
| FP16 convolution forward in `Autocast.enableHalf` inference | cuDNN FP16 `conv2d` on the tensor cores, channels-last | `conv2d` FP16 (channels-last) | one group, no dilation. MLX: the sizes and shapes of the FP32 row |
| Convolution gradients | cuDNN `ConvolutionBackwardData` and `ConvolutionBackwardFilter` | – | FP32 NCHW, one group, no dilation, at least `jitnn.native.convMinFlops` multiply-adds; a TornadoVM whose cuDNN binding has backward convolutions |
| Other convolution gradients, 1x1 convolutions, Winograd | cuBLAS (the GEMMs jitNN expresses them as) | – | |
| Bias and activation after any of the above | jitNN kernel, except the cuBLASLt epilogues and fused cuDNN convolutions below | jitNN kernel | |
| `softmax` (not the log form) | cuDNN `softmax` | `softmaxRows` | cuDNN only where its probe gives a row of `-Float.MAX_VALUE` (a fully masked row) 1 / width, probed per class (power-of-two widths at 8 and 8192, others at 5 and 1000; both must pass) (cuDNN 9.24 on an RTX 5090 fails the second: those widths run jitNN's kernel) |
| `layerNorm`, `rmsNorm` in inference | – | `layerNorm`, `rmsNorm` | statistics not needed (`Grad.inference`), LayerNorm with a bias |
| FP16 linear layers in `Autocast.enableHalf` inference | cuBLASLt with the bias and ReLU or GELU in its epilogue; cuBLAS `GemmEx` without a bias | – | cuBLASLt's GELU is the tanh approximation; it also stands in for the exact GELU unless `-Djitnn.native.approximateGelu=false` |
| FP16 attention in `Autocast.enableHalf` inference | cuDNN fused attention where it builds a plan on the device (probed once), reading q, k and v in place from a packed projection when TornadoVM's binding has that form; else CUTLASS batched FP16 GEMMs (S = q k^T, O = P v) around jitNN's softmax | – | no mask tensor, log-sum-exp not needed. cuDNN: head dimension a multiple of 8, at most 256. CUTLASS: key length and head dimension multiples of 4 |
| Attention in inference | cuDNN fused SDPA (FP16) with `-Djitnn.native.attentionFp16=true`; falls back where cuDNN builds no plan for the device | `scaledDotProductAttention` | no mask tensor, [B, H, T, D] layout, log-sum-exp not needed. MLX: head dimension 64/72/80/96/128 (decode: 64/96/128/256). cuDNN: head dimension a multiple of 8, at most 256. Causal only with T = S |
| FFT: complex to complex, real to complex | cuFFT | – | full length, contiguous rows |
| Sparse × dense (`SparseMatrix.mm`) | cuSPARSE `SpMM` | – | |

### AMD GPUs

On HIP, TornadoVM runs the cuBLAS and cuDNN calls of the CUDA column on AMD's libraries, with these
differences:

| Operator | On HIP |
|---|---|
| FP32, FP16 and BF16 products, batched products | hipBLAS |
| FP16 linear layers in `Autocast.enableHalf` inference | hipBLASLt with the bias and activation in its epilogue |
| FP32 linear layers with a bias | hipBLASLt with the bias and ReLU in its epilogue; with GELU: hipBLAS, then jitNN's bias and activation kernel |
| FP16 convolution forward in `Autocast.enableHalf` inference | MIOpen |
| FP32 convolutions and their gradients | jitNN's kernels, which are faster (ResNet-50 at batch 32 on a Radeon AI PRO R9700: 26 vs 38 ms); naming `cudnn` in `jitnn.native` sends them to MIOpen |
| FP16 attention in `Autocast.enableHalf` inference | Composable Kernel's fused attention, with `libtornado-ck` (below); without it jitNN reports `cudnn.sdpa` as not available and runs its own kernels |
| Fused convolutions (`jitnn.native.cudnnFusedConvHalf`) | MIOpen, then an epilogue kernel of `libtornado-ck`; no faster for ResNet-50 at batch 32 and 128 |
| FFT, sparse products, CUTLASS | jitNN's kernels |

`jitnn.native.tf32` does not apply: AMD GPUs have no TF32.

**`libtornado-ck`** holds the attention kernels TornadoVM builds from AMD's Composable Kernel. The
TornadoVM 8.3.0 SDK for HIP has it in `lib/`; the packages on Maven Central do not. Without an SDK in use,
name the directory that has the library:

```bash
java -Djitnn.native=auto -Djava.library.path=<TornadoVM HIP SDK>/lib -cp <your class path> ...
```

BERT in half precision on a Radeon AI PRO R9700, `jitnn.native=auto`, ms:

| Batch, tokens | Without `libtornado-ck` | With it |
|---|---|---|
| 1, 128 | 2.42 | 1.96 |
| 32, 128 | 12.8 | 9.5 |
| 8, 512 | 21.4 | 10.1 |

On a Radeon AI PRO R9700 hipBLAS and MIOpen make BERT, GPT-2 and Llama 1.1-2.7x faster and FP16 ResNet-50
1.3-1.8x. Two cases run 2-6% slower with them: FP32 ResNet-50, and BERT at batch 8 and 32 with FP16
products and FP32 activations (`Autocast.enable`); leave `jitnn.native` off for those.

Everything else runs on jitNN's kernels, mostly because TornadoVM has no binding for it:

| Not covered | Reason |
|---|---|
| Grouped and dilated convolutions | the cuDNN binding has one-group, undilated convolutions only |
| BatchNorm, LayerNorm with gradients, pooling, RNN/LSTM/GRU | no binding. Max pooling has no padding argument and no argmax for the gradient |
| Random numbers (cuRAND) | jitNN's Philox streams must match the host and regenerate dropout masks in the backward pass |
| Linear algebra (LU, QR, SVD, ...), SDDMM | no cuSOLVER binding, no SDDMM in cuSPARSE's binding |
| cuBLASLt epilogues for FP32 products on TornadoVM before 8.2.0, CUTLASS epilogues | those bindings write FP16 only; FP32 products keep jitNN's bias and activation kernel (TornadoVM 8.2.0 and newer have cuBLASLt's FP32 epilogues, see `jitnn.native.biasEpilogue` in [CONFIGURATION.md](CONFIGURATION.md)) |

## Options

| Option | Default | Effect |
|---|---|---|
| `jitnn.native.convMinFlops` | 2^30 | smallest FP32 convolution (multiply-adds) cuDNN takes; smaller ones keep jitNN's kernels |
| `jitnn.native.cudnnChannelsLast` | `all` | in inference, keep image tensors [N, H, W, C] between the convolutions cuDNN runs channels-last, converting only around operators that need [N, C, H, W]; `half` limits it to FP16 convolutions, `off` turns it off. Needs a TornadoVM whose cuDNN binding has NHWC convolutions |
| `jitnn.native.cudnnFusedConv` | `3` | add the bias and ReLU of a channels-last FP32 cuDNN convolution in the convolution's own kernel (cuDNN graph API) instead of a separate pass; the first run of each shape times this many of cuDNN's candidate kernels and keeps the fastest (`all` times every one: faster kernels, a longer first run); `off` keeps the separate pass. Needs a TornadoVM 8.2.0 or newer built against CUDA 12 or newer |
| `jitnn.native.cudnnFusedConvHalf` | `false` | do the same for FP16 convolutions. Off by default: cuDNN compiles fused FP16 kernels on the first run (seconds per shape) and they gain little over cuDNN's FP16 convolution plus jitNN's epilogue |
| `jitnn.native.tf32` | `false` | run cuBLAS FP32 products on TF32 tensor cores; under `auto`, FP32 convolutions go to cuDNN only with this set (or with `cudnn` named in `jitnn.native`) |
| `jitnn.native.attentionFp16` | `false` | cuDNN fused SDPA in FP32 inference (rounds q, k, v to FP16) |
| `jitnn.native.approximateGelu` | `true` | let cuBLASLt's tanh GELU stand in for the exact GELU |
| `jitnn.native.biasEpilogue` | `true` | add the bias and ReLU of linear layers in cuBLASLt's GEMM epilogue: FP16 ones in `Autocast.enableHalf` inference, FP32 ones on a TornadoVM 8.2.0 or newer (ReLU only with `jitnn.native.tf32`) and on AMD GPUs (hipBLASLt) (GELU too: see [CONFIGURATION.md](CONFIGURATION.md)); `false` runs a separate kernel |
| `jitnn.native.mlxConvMinFlops` | 2^28 | smallest convolution (multiply-adds) MLX takes, for the shapes it takes |
| `jitnn.native.mlxCopyMinFlops` | 2^30 | smallest product (multiply-adds) MLX takes when its operands sit in larger reused arrays, through exact-size copies |
| `jitnn.native.mlxGatherMin` | 2^26 | smallest attention (q k^T multiply-adds) in another layout (packed, or [B, T, H, d]) gathered into [B, H, T, d] for MLX |

### Long-running services

`-Djitnn.native.cudnnFusedConv=all` times every cuDNN candidate kernel for each convolution
shape, where the default times three. On an A100 80GB with TF32 and TornadoVM 8.3.0, ResNet-50
inference ran 6.6% faster at batch 32 (10.83 to 10.12 ms) and 3.1% faster at batch 128
(29.77 to 28.86 ms); batch 1 did not change. Timing eight candidates gained nothing. The cost is
the first call of each new batch size: 0.5 s with three candidates, 4.6-12.4 s with all of them.
Set it for a server that runs the same shapes for a long time; keep the default where first-call
time matters.

## Numerics

- **cuBLAS.** FP32 products are FP32 unless `jitnn.native.tf32=true`.
- **cuDNN convolutions.** Under `jitnn.native=auto`, FP32 convolutions go to cuDNN only with
  `jitnn.native.tf32=true`. They use cuDNN's default math, TF32 on Ampere and newer GPUs, for the
  forward convolution and, where available, both gradients. Results differ from FP32 by about 1e-3
  relative; `NVIDIA_TF32_OVERRIDE=0` in the environment makes them FP32. With `cudnn` named in
  `jitnn.native` and `jitnn.native.tf32=false`, jitNN switches cuDNN's FP32 convolutions to FP32
  arithmetic itself, on a TornadoVM that has the switch, unless `tornado.cudnn.fp32Math` is given or
  `NVIDIA_TF32_OVERRIDE=0` already keeps them FP32.
- **FP16 attention** rounds q, k and v to FP16, with an error of about 5e-3.

## CUDA graphs

Plans that call the libraries are captured as CUDA graphs like any other plan.
