# NF28 and NF57 native kernels

The input to each backend is the same packed weight tensor, a table of escaped groups and an integer exponent base. Decode restores the original FP32 or FP64 bit patterns, including signed zero and NaN payloads. The inference kernels can accumulate in a different order from dense Torch.

| Format | Weight round trip | Dense bits per weight | Packed bits per weight (main stream) |
|---|---|---:|---:|
| NF12 | BF16 → BF16, bit-exact | 16 | 12 |
| NF28 | FP32 → FP32, bit-exact | 32 | 28 |
| NF57 | FP64 → FP64, bit-exact | 64 | 57 |

The packed rates are nominal. Each escaped group adds eight original values to the escape table. The payload rate including escapes is `8 × (packed bytes + escape-table bytes) / number of weights`. The exponent base and container metadata are counted separately. NF12 has its own kernels under `gptqmodel_ext/nf12*`.

## Running a projection

```python
import torch
from gptqmodel_nfx.cuda import NfxCudaLinear

weight = torch.randn(1024, 4096, device="cuda", dtype=torch.float64)
layer = NfxCudaLinear.from_weight(weight)
x = torch.randn(8, 4096, device=weight.device, dtype=weight.dtype)
y = layer(x)
assert torch.equal(layer.decode().view(torch.int64), weight.view(torch.int64))
```

Use `gptqmodel_nfx.cpu.NfxCpuLinear` for x86 CPUs and `gptqmodel_nfx.hip.NfxHipLinear` for RDNA4 with a ROCm build of Torch. The latter also uses Torch's `cuda` device spelling. The weight has shape `[N, K]` with positive dimensions and K divisible by eight. The projection accepts `[..., K]` inputs in the original weight dtype and returns `[..., N]`. Native FP64 arithmetic is available on all three backends. The optional HIP double-double mode approximates FP64 with FP32 limbs and has a narrower exponent range.

The first native call uses the local C++ compiler, nvcc or hipcc to build the corresponding extension in PyTorch's JIT cache. Projection layers retain compressed weights and an optional bias between calls.

Small batches decode groups inside the dot product. On x86 CPUs with AVX-512 VBMI, full-precision inference uses fused block decoding and matrix multiplication from 16 rows for K and N in {4096, 8192}, and from 64 rows for other widths. Other CPU prefill paths can decode into a temporary dense matrix. `force_scalar=True` exercises scalar decoding and projection.

GPU layers accept `fast=False` to force the fused path or `fast_min_rows` to change the default prefill threshold of 64 rows. The prefill implementation depends on the GPU, shape and dtype.

- NF28 on the RTX 4090 can overlap FP32 weight-panel decoding and GEMM. On Ada (sm_89), CUDA 13.4+ can select cuBLAS dynamic fixed-point emulation when K and N are each 4096 or 8192, and M≥256 or M=64 with bias. Large NF57 projections decode successive output panels and write directly into the output. For eligible FP64 inputs at K=N=4096 with M in {64, 128, 256, 512, 1024}, or at M=64, K=4096, N=8192, the Ada path encodes residues modulo 25 primes, uses INT8 GEMMs, and reconstructs the dot product in FP64. The residue path fuses packed-weight decoding into its residue encoder (`cutlass_encode_packed`) and caps its activation batch at 256 rows, so no FP64 weight panel is materialized; see [NF57 residue prefill scratch](../../docs/kernel-scratch-lifecycle.md#nf57-residue-prefill-scratch). Selected other 4096/8192-wide prefills use signed INT8 digit products. The measured phase peaks below include temporary operand panels and intermediate products. Use `fp64_mode="native"` for native FP64 arithmetic.
- On the R9700 (gfx1201), the guarded INT8 digit path covers M=64, 128, 256, 512 and 1024 when N=4096 and K is 4096 or 8192. At N=8192 it covers M=64, 128 and 256 for K=4096, and M=64, 128, 256 and 512 for K=8192. It uses Triton and a zero-workspace hipBLASLt integer product. Unsupported ranges and unavailable emulation use the fused packed FP64 kernel for eligible 64- and 128-row projections or bounded native FP64 panels for larger batches. The digit path accepts zero or magnitudes from 2⁻²⁸ inclusive to 16 exclusive. `fp64_mode="native"` selects native FP64 and `fp64_mode="dd"` selects two-limb FP32 arithmetic.
- GPU NF28 defaults to `fp32_mode="auto"`. On Ada and RDNA4, the layer starts with the canonical packed layout. For layers whose input and output widths are each 4096 or 8192, its first eligible eager prefill (16 through 1024 rows by default) prepares the compensated layout. A single-token warmup leaves this choice open. Starting graph capture before prefill keeps the native layout so replay can reuse its buffer addresses. After preparation all batch sizes share the same compressed weight until checkpoint reload. Use `fp32_mode="native"` for native arithmetic or `"compensated"` to request the tiled layout explicitly. Both decode the original FP32 bits. Compensated prefill uses three FP16 products with FP32 accumulation and can round differently. Preparation is a one-time cost at the first eligible prefill in auto mode. Ada and the larger RDNA4 projections stage the replacement layout in host RAM. During upload, host RAM also holds the original canonical bytes for recovery if allocation fails. The conversion waits for outstanding GPU work before releasing the old storage. Callers that retain checkpoint tensors on the GPU continue to own those allocations.

### Forward-mode differentiation of canonical GPU weights

For `torch.func.jvp` and PyTorch's forward AD, `NfxDeviceLinear` reads canonical
packed weights in bounded output-row panels. Each transient panel feeds
PyTorch linear, which propagates the activation tangent and keeps the output
in the activation dtype. Ordinary forwards continue to use the selected
native decode or prefill kernel.

| Canonical forward | Previous path | Current path |
| --- | --- | --- |
| Active forward AD | Small decode or prefill could request the storage address of a transformed tensor and raise | Use the existing packed panel projection and propagate the tangent through Torch |
| Ordinary execution | Existing native shape and precision dispatch | Existing native shape and precision dispatch |

```mermaid
flowchart TD
    A["NfxDeviceLinear validates the input dtype and device"] --> B{"Canonical packed weights and active forward AD?"}
    B -->|Yes| C["Decode one packed panel and use Torch linear"]
    B -->|No| D["Run the ordinary native dispatch"]
    C --> E["Return the primal output and tangent through PyTorch"]
```

### CPU launch policy

The CPU wrapper handles gradient requirements before issuing a packed
inference launch. A gradient-bearing call uses the operation-local decoded
weight in a Torch linear. The ordinary packed path covers rectangular NF28
projections whose work can amortize short-prefill VBMI panels, in addition
to the larger prefill cases. Both packed CPU paths present a contiguous
launch bias while retaining the checkpoint's logical bias.

```mermaid
flowchart LR
    A[NfxCpuLinear forward] --> B{Input or bias needs gradients}
    B -->|Yes| C[Torch linear with operation-local weight]
    B -->|No| D{VBMI panels eligible}
    D -->|Yes| E[Launch packed panels]
    D -->|No| F[Use ordinary decode or existing wide fallback]
```

### Logical operands and GPU gradients

Native CPU and GPU launches resolve a tensor's lazy sign before reading its
storage. The CUDA launcher also reads a contiguous view of checkpoint bias
when needed. The registered bias retains its original shape and values.

For GPU reverse-mode gradients, the projection and backward reconstruct the
weight from packed output-row panels. Backward saves only the packed tensors
needed for the input gradient. Small decode batches now take this path when
the input or bias requires a gradient, regardless of the normal prefill
threshold.

```mermaid
flowchart LR
    Input["NfxDeviceLinear.forward"] --> Grad{"Input or bias needs a gradient?"}
    Grad -- No --> Normal["Existing decode and prefill selection"]
    Normal --> Launch["Canonical native decode resolves sign and strides"]
    Grad -- Yes --> Panels["packed_linear reconstructs one weight panel"]
    Panels --> Backward["Backward reads packed buffers and reconstructs panels"]
```

## Apple MLX and Metal arithmetic

Metal Shading Language has no `double` type, and MLX allows `float64` operations only on its CPU stream. NF57's custom Metal decoder restores the original binary64 bits into `uint64` buffers. The default `MlxNF57Linear` projection (`backend="auto"`), `backend="cpu"` and `emulate=False` use MLX CPU FP64 matmul after decoding. [Apple Metal Shading Language specification, §2.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=25) · [MLX data types](https://ml-explore.github.io/mlx/build/html/python/data_types.html#supported-data-types)

| MLX NF57 projection | Matmul arithmetic | Output assembly |
|---|---|---|
| Default or explicit CPU | Native FP64 on the Apple CPU | FP64 bias addition on the CPU |
| `backend="gpu"` | FP32 limb products and compensated FP32 accumulation in a custom Metal kernel | Sum the two result words in CPU FP64 |
| `fast=True` with the full-FP32 GEMM path | Six Metal FP32 limb GEMMs | Sum the products and add bias in CPU FP64 |

The Metal projection modes take FP64 inputs and return FP64 outputs. They use CPU FP64 to split values into FP32 limbs before dispatch. Their arithmetic is approximate and inherits FP32 range limits. Finite FP64 values can overflow or underflow when converted to limbs. `fast=True` selects the compensated kernel when MLX is detected using TF32. Apple throughput and accuracy figures in the PR predate the bounded-panel path. [NF57 MLX implementation](../../gptqmodel_nfx/mlx.py) · [Apple benchmark tables](https://github.com/ModelCloud/GPTQModel/pull/7639#historical-apple-m5-ultra-results)

## Byte layout for NF28 and NF57

An eight-weight group occupies 28 bytes in the NF28 main stream or 57 bytes in the NF57 main stream. Each escaped group adds 32 bytes for NF28 or 64 bytes for NF57 to the side table.

Each group stores eight five-bit sign/exponent fields in five bytes, followed by eight complete mantissas. A field is `(sign << 4) | (exponent - 2 * exp_base)`. Fields are emitted most-significant bit first. Stream bit `b` occupies bit `b % 8` of byte `b // 8`. Five zero metadata bytes signal an escape. Bytes 5 through 8 then contain the little-endian uint32 index of a row of eight original bit patterns.

### Portable escape-only chunks

The portable encoder identifies escape rows before bit packing. A chunk
whose groups all escape writes their offsets and exact source bits directly.
Previously that chunk computed both normal bit planes and then overwrote
them with escape records. Mixed chunks use the existing bit-plane path.

```mermaid
flowchart LR
    A[Grouped source bits] --> B{Every group in chunk escapes}
    B -->|Yes| C[Write escape records]
    B -->|No| D[Pack normal bit planes]
    D --> C
```

## Measuring throughput

Run the benchmark from the checkout with a matching PyTorch build. It measures the public layer forward against `torch.nn.functional.linear` with identical inputs and bias, after packing and JIT compilation. Each table reports TFLOPS, speedup over dense, logical bytes per forward, µs per forward, logical GB/s and error against CPU FP64. The optional decimal check compares both CPU FP64 and the measured paths against selected 90-digit dot products. Logical GB/s counts the resident weight representation, input, bias and output once. Cache reuse, transient decode buffers and secondary reads affect physical bus traffic.

`scripts/bench_nfx_escape.py` compares nominal and escape-inclusive bits per weight. `scripts/bench_nfx_mlx.py` measures logical GB/s using the actual packed and escape tensors. The historical Apple bandwidth tables in PR #7639 used dense or FP32-limb sizes in their estimates.

```sh
PYTHONPATH=. python scripts/bench_nfx_native.py cuda --format nf28 --rows 1 16 32 64 128 256 512 1024 1 --native-baseline --interleave --reuse-layer --samples 15 --iters 16
PYTHONPATH=. python scripts/bench_nfx_native.py hip --format nf28 --rows 1 16 32 64 128 256 512 1024 1 --native-baseline --interleave --reuse-layer --samples 15 --iters 16
PYTHONPATH=. python scripts/bench_nfx_native.py cuda --k 8192 --n 8192 --rows 1
```

The 16-core CPU measurements on the AMD EPYC host used one hardware thread per selected physical core, four warmup rounds, and the median of sixteen alternating dense and NFX forwards. Substitute physical-core IDs available on your host. Set thread placement before launching Python so the OpenMP runtime inherits it.

```sh
OMP_NUM_THREADS=16 OMP_PROC_BIND=true \
OMP_PLACES='{32},{34},{37},{43},{44},{45},{47},{48},{50},{52},{53},{54},{56},{57},{58},{59}' \
PYTHONPATH=. taskset -c 32,34,37,43,44,45,47,48,50,52,53,54,56,57,58,59 \
  python scripts/bench_nfx_native.py cpu --threads 16 \
  --rows 1 64 256 1024 --warmup 4 --samples 16 --iters 1 --interleave
```

## Throughput against the earlier kernels and native dense

Each cell gives **earlier → current TFLOPS**, followed by **current / earlier** and **current / dense** throughput ratios. Ratios above 1.00× indicate a faster current NFX forward. The earlier kernel is revision `f9b8b4ae2` and the current dispatch is revision `a01cc140a`. Dense is biased `torch.nn.functional.linear` in the source precision on the same device. Throughput counts 2MKN operations per forward. The column headings give K × N.

The three paths rotate within each timing round and share one set of weights, bias and inputs generated with seed 7639. Timings exclude packing, compilation and initial layout preparation. The first M=1 row precedes prefill and the final M=1 row reuses the same layers after prefill. The CPU run uses the same 16 pinned EPYC cores for all paths. Values near parity can vary between runs.

```mermaid
flowchart TD
    A[Packed NF28 or NF57 projection] --> B{Backend and source dtype}
    B -->|CPU FP32 or FP64| C[AVX-512 VBMI block decode and GEMM for eligible prefill]
    B -->|GPU FP32| D[Packed GEMV or compensated prefill with FP32 accumulation]
    B -->|GPU FP64| E{Eligible shape and finite operand range}
    E -->|Selected Ada prefill shapes| F[Residue encoding, INT8 GEMMs, FP64 reconstruction]
    E -->|Selected Ada or RDNA4 shapes| G[Signed INT8 digit GEMMs and FP64 reconstruction]
    E -->|Other input or mode| H[Fused native projection or fixed-point / native panel GEMMs]
```

### AMD EPYC

Bias-free packed CPU projections pass an absent launch bias. The native
epilogue supplies zero without materializing a per-call vector. Projections
with bias add the stored value once after their reduction.


#### NF28 vs FP32

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 0.0649 → 0.0868 (1.339× / 13.381×) | 0.0324 → 0.0477 (1.471× / 6.426×) | 0.0389 → 0.0396 (1.017× / 3.325×) | 0.0249 → 0.0221 (0.888× / 3.221×) |
| 16 | 0.0724 → 0.4 (5.523× / 2.142×) | 0.0684 → 0.364 (5.325× / 1.955×) | 0.0649 → 0.31 (4.778× / 1.603×) | 0.0664 → 0.301 (4.533× / 1.567×) |
| 32 | 0.0846 → 0.883 (10.438× / 2.637×) | 0.0692 → 0.633 (9.137× / 2.029×) | 0.0703 → 0.593 (8.436× / 1.884×) | 0.0706 → 0.576 (8.154× / 2.140×) |
| 64 | 0.812 → 0.915 (1.126× / 2.453×) | 0.728 → 0.764 (1.049× / 1.845×) | 1.12 → 1.13 (1.009× / 1.925×) | 0.596 → 0.674 (1.131× / 1.647×) |
| 128 | 1.02 → 0.879 (0.864× / 1.610×) | 1.2 → 1.14 (0.949× / 2.029×) | 1.69 → 1.58 (0.934× / 2.108×) | 0.884 → 0.961 (1.087× / 2.103×) |
| 256 | 1.11 → 1.29 (1.165× / 2.050×) | 1.39 → 1.49 (1.072× / 2.248×) | 1.92 → 1.78 (0.924× / 2.109×) | 1.27 → 1.32 (1.037× / 2.158×) |
| 512 | 1.44 → 1.43 (0.987× / 1.908×) | 1.52 → 1.54 (1.015× / 2.098×) | 2.27 → 2.29 (1.008× / 2.080×) | 1.34 → 1.35 (1.012× / 1.963×) |
| 1024 | 1.62 → 1.58 (0.977× / 1.895×) | 1.02 → 1.21 (1.180× / 2.029×) | 1.34 → 1.35 (1.007× / 1.755×) | 1.29 → 1.31 (1.011× / 1.760×) |
| 1 after prefill | 0.0115 → 0.0413 (3.599× / 3.300×) | 0.0255 → 0.0316 (1.241× / 4.624×) | 0.0267 → 0.0378 (1.414× / 5.590×) | 0.0258 → 0.0275 (1.067× / 4.047×) |

Of 36 timed cases, 29 matched or exceeded the earlier kernel and 36 matched or exceeded dense. Geometric mean speedups were 1.658× over the earlier kernel and 2.415× over dense. Maximum relative L2 error against CPU FP64 was 4.15e-07.

In a repeat with 24 rounds over all six invocation orders, M128 at 4096² measured 0.957× the earlier kernel (0.864× in the table), and M128 at K4096/N8192 measured 0.888× (0.949× in the table). The CPU C++ implementation and compiler optimization flags were identical for these shapes.

#### NF57 vs FP64

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 0.0142 → 0.0145 (1.017× / 3.593×) | 0.0164 → 0.0178 (1.081× / 2.896×) | 0.013 → 0.0145 (1.114× / 3.496×) | 0.0136 → 0.0139 (1.022× / 2.212×) |
| 16 | 0.0411 → 0.171 (4.167× / 1.114×) | 0.0386 → 0.158 (4.093× / 1.048×) | 0.0375 → 0.162 (4.323× / 0.965×) | 0.037 → 0.173 (4.671× / 1.016×) |
| 32 | 0.0465 → 0.297 (6.390× / 1.074×) | 0.0427 → 0.279 (6.541× / 1.018×) | 0.0412 → 0.298 (7.248× / 1.038×) | 0.037 → 0.293 (7.910× / 1.085×) |
| 64 | 0.402 → 0.457 (1.137× / 1.383×) | 0.468 → 0.478 (1.020× / 1.133×) | 0.454 → 0.466 (1.026× / 1.203×) | 0.468 → 0.468 (1.000× / 1.143×) |
| 128 | 0.69 → 0.663 (0.961× / 1.709×) | 0.641 → 0.646 (1.007× / 1.244×) | 0.903 → 0.879 (0.973× / 1.408×) | 0.902 → 0.895 (0.992× / 1.412×) |
| 256 | 0.702 → 0.728 (1.037× / 1.521×) | 0.834 → 0.852 (1.022× / 1.501×) | 1.08 → 1.11 (1.025× / 1.592×) | 1.04 → 1.06 (1.013× / 1.493×) |
| 512 | 0.781 → 0.791 (1.013× / 1.632×) | 0.856 → 0.85 (0.993× / 1.544×) | 0.959 → 1.08 (1.128× / 1.724×) | 1.07 → 1.06 (0.995× / 1.426×) |
| 1024 | 0.716 → 0.709 (0.989× / 1.542×) | 0.64 → 0.604 (0.944× / 1.550×) | 0.651 → 0.663 (1.019× / 1.557×) | 1.06 → 1.06 (1.000× / 1.448×) |
| 1 after prefill | 0.0199 → 0.018 (0.905× / 4.275×) | 0.0125 → 0.0128 (1.024× / 3.450×) | 0.0134 → 0.0132 (0.985× / 3.562×) | 0.0141 → 0.0147 (1.046× / 2.328×) |

Of 36 timed cases, 26 matched or exceeded the earlier kernel and 35 matched or exceeded dense. Geometric mean speedups were 1.478× over the earlier kernel and 1.601× over dense. Maximum relative L2 error against CPU FP64 was 3.12e-15.

The main run measured 0.965× dense at M16/K8192/N4096 and a second 16-core placement measured 1.059×. For M16 at 8192² the second placement measured 0.987× dense.

### NVIDIA GeForce RTX 4090

#### NF28 vs FP32

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 1.49 → 1.47 (0.989× / 1.163×) | 0.53 → 0.53 (1.000× / 1.243×) | 0.53 → 0.53 (1.001× / 1.248×) | 0.546 → 0.546 (1.001× / 1.284×) |
| 16 | 16.4 → 16.5 (1.008× / 1.650×) | 7.2 → 7.28 (1.011× / 1.238×) | 8.1 → 8.1 (1.001× / 1.194×) | 7.7 → 7.68 (0.998× / 1.191×) |
| 32 | 26.1 → 24.3 (0.930× / 1.716×) | 15 → 15 (1.002× / 1.162×) | 15.7 → 15.7 (0.998× / 1.303×) | 15.7 → 15.7 (1.001× / 1.153×) |
| 64 | 35.4 → 35 (0.990× / 1.182×) | 26.3 → 26.2 (0.995× / 1.171×) | 28.8 → 28.9 (1.003× / 1.152×) | 28.6 → 28.6 (1.000× / 1.185×) |
| 128 | 41.2 → 40.8 (0.992× / 1.225×) | 35.6 → 35.5 (0.997× / 1.028×) | 38.2 → 38.2 (1.002× / 1.157×) | 38.4 → 38.4 (0.999× / 1.140×) |
| 256 | 52.3 → 52.7 (1.008× / 1.406×) | 48.2 → 48 (0.996× / 1.306×) | 49.7 → 49.7 (0.999× / 1.388×) | 50.2 → 50.1 (1.000× / 1.397×) |
| 512 | 44.1 → 43 (0.974× / 1.241×) | 49.6 → 48.6 (0.980× / 1.075×) | 46.9 → 46.4 (0.989× / 1.228×) | 45.1 → 45.9 (1.018× / 1.002×) |
| 1024 | 46.6 → 48.9 (1.051× / 1.145×) | 51.2 → 51.7 (1.008× / 1.122×) | 46.3 → 47.2 (1.019× / 0.990×) | 31.9 → 30.1 (0.942× / 1.263×) |
| 1 after prefill | 1.48 → 1.51 (1.018× / 1.132×) | 0.612 → 0.613 (1.001× / 1.439×) | 0.615 → 0.615 (1.000× / 1.437×) | 0.614 → 0.61 (0.994× / 2.762×) |

Of 36 timed cases, 18 matched or exceeded the earlier kernel and 35 matched or exceeded dense. Geometric mean speedups were 0.997× over the earlier kernel and 1.258× over dense. Maximum relative L2 error against CPU FP64 was 3.15e-07.

In the 13-round run, M32 at 4096² and M1024 at 8192² reached 0.930× and 0.942× the earlier kernel. A separate 18-round run rotating all six path orders measured 0.998× and 1.014× for the same cases.

#### NF57 vs FP64

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 0.236 → 0.235 (0.999× / 1.026×) | 0.254 → 0.254 (1.001× / 1.161×) | 0.238 → 0.237 (0.999× / 1.007×) | 0.249 → 0.249 (1.000× / 1.121×) |
| 16 | 0.648 → 0.647 (0.999× / 1.511×) | 0.62 → 0.645 (1.040× / 1.135×) | 0.673 → 0.673 (1.000× / 1.437×) | 0.682 → 0.682 (1.000× / 1.094×) |
| 32 | 0.712 → 0.711 (1.000× / 0.768×) | 0.604 → 0.604 (1.000× / 0.568×) | 0.674 → 0.674 (1.000× / 0.721×) | 0.683 → 0.676 (0.990× / 0.549×) |
| 64 | 1.19 → 1.84 (1.543× / 1.775×) | 1.07 → 1.92 (1.786× / 1.558×) | 1.06 → 1.4 (1.316× / 1.150×) | 1.08 → 1.62 (1.499× / 1.301×) |
| 128 | 1.15 → 3.5 (3.037× / 2.839×) | 1.14 → 1.69 (1.476× / 1.377×) | 1.15 → 1.51 (1.306× / 1.216×) | 1.16 → 1.87 (1.613× / 1.498×) |
| 256 | 2.25 → 5.91 (2.626× / 4.781×) | 1.19 → 1.55 (1.298× / 1.251×) | 1.2 → 1.52 (1.271× / 1.226×) | 1.21 → 1.6 (1.321× / 1.272×) |
| 512 | 4.36 → 6.36 (1.458× / 5.138×) | 1.22 → 2.97 (2.441× / 2.397×) | 1.2 → 2.2 (1.832× / 1.798×) | 1.23 → 3.04 (2.483× / 2.436×) |
| 1024 | 6.94 → 7.24 (1.043× / 5.872×) | 1.23 → 4.23 (3.443× / 3.411×) | 1.23 → 2.95 (2.397× / 2.374×) | 1.24 → 4.37 (3.533× / 3.499×) |
| 1 after prefill | 0.24 → 0.24 (0.999× / 1.040×) | 0.256 → 0.256 (0.999× / 1.149×) | 0.245 → 0.245 (1.001× / 1.033×) | 0.253 → 0.254 (1.002× / 1.122×) |

Of 36 timed cases, 28 matched or exceeded the earlier kernel and 32 matched or exceeded dense. Geometric mean speedups were 1.392× over the earlier kernel and 1.499× over dense. Maximum relative L2 error against CPU FP64 was 3.05e-15.

For M128 at 4096², 16 dot products checked against a 90-digit decimal reference gave relative L2 errors of 9.59e−17 for NF57 and 8.49e−16 for native GPU FP64. At M512 the corresponding errors were 7.31e−17 and 1.42e−15.

### AMD Radeon AI PRO R9700

#### NF28 vs FP32

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 0.769 → 0.92 (1.196× / 2.699×) | 0.351 → 0.351 (1.000× / 1.192×) | 0.347 → 0.347 (1.000× / 1.153×) | 0.356 → 0.355 (0.997× / 1.149×) |
| 16 | 5.5 → 5.45 (0.990× / 1.727×) | 4.57 → 4.56 (0.997× / 1.204×) | 4.89 → 4.88 (0.998× / 1.438×) | 4.95 → 4.88 (0.986× / 1.215×) |
| 32 | 7.99 → 8.13 (1.018× / 1.309×) | 8.92 → 9.01 (1.010× / 1.203×) | 9.1 → 9.14 (1.004× / 1.365×) | 9.71 → 9.62 (0.991× / 1.206×) |
| 64 | 16.2 → 16.4 (1.014× / 1.270×) | 16.3 → 16.2 (1.000× / 1.093×) | 17.9 → 18 (1.005× / 1.327×) | 17.7 → 17.5 (0.990× / 1.104×) |
| 128 | 21 → 20.3 (0.968× / 1.678×) | 20.8 → 24.7 (1.186× / 1.129×) | 21.1 → 21.3 (1.008× / 1.850×) | 20.6 → 20.5 (0.993× / 1.724×) |
| 256 | 25.5 → 25.3 (0.992× / 1.140×) | 24.2 → 24.4 (1.007× / 1.051×) | 25.8 → 25.7 (0.995× / 1.157×) | 24.5 → 24.5 (1.003× / 1.045×) |
| 512 | 24.7 → 25.3 (1.025× / 1.036×) | 25.6 → 25.7 (1.004× / 1.058×) | 26.4 → 26.5 (1.004× / 1.125×) | 25.4 → 25.7 (1.013× / 1.078×) |
| 1024 | 25.3 → 25.5 (1.007× / 1.044×) | 26.2 → 26.4 (1.007× / 1.068×) | 27 → 27.2 (1.009× / 1.143×) | 25.8 → 26 (1.006× / 1.084×) |
| 1 after prefill | 0.687 → 0.687 (1.000× / 2.111×) | 0.396 → 0.397 (1.001× / 1.334×) | 0.396 → 0.397 (1.002× / 1.324×) | 0.405 → 0.405 (1.002× / 1.317×) |

Of 36 timed cases, 21 matched or exceeded the earlier kernel and 36 matched or exceeded dense. Geometric mean speedups were 1.011× over the earlier kernel and 1.276× over dense. Maximum relative L2 error against CPU FP64 was 4.41e-07.

In a separate activation sequence, both revisions entered the guarded FP32 fallback at M1024 and measured about 0.36× dense. The compensated-path ratios depend on activation range.

#### NF57 vs FP64

| M | 4096 × 4096 (TFLOPS) | 4096 × 8192 (TFLOPS) | 8192 × 4096 (TFLOPS) | 8192 × 8192 (TFLOPS) |
|---|---:|---:|---:|---:|
| 1 | 0.14 → 0.143 (1.025× / 11.495×) | 0.154 → 0.153 (0.998× / 11.895×) | 0.149 → 0.151 (1.010× / 11.941×) | 0.153 → 0.153 (1.002× / 11.634×) |
| 16 | 0.449 → 0.446 (0.995× / 2.234×) | 0.45 → 0.451 (1.002× / 2.195×) | 0.523 → 0.511 (0.978× / 2.558×) | 0.519 → 0.513 (0.988× / 2.504×) |
| 32 | 0.449 → 0.444 (0.991× / 1.125×) | 0.451 → 0.431 (0.956× / 1.058×) | 0.519 → 0.498 (0.960× / 1.258×) | 0.512 → 0.483 (0.944× / 1.183×) |
| 64 | 0.693 → 0.816 (1.178× / 1.026×) | 0.705 → 0.835 (1.184× / 1.022×) | 0.681 → 0.897 (1.317× / 1.136×) | 0.7 → 0.888 (1.269× / 1.097×) |
| 128 | 0.763 → 0.978 (1.282× / 1.194×) | 0.768 → 0.991 (1.290× / 1.202×) | 0.76 → 1.08 (1.423× / 1.330×) | 0.761 → 1.08 (1.414× / 1.316×) |
| 256 | 1.23 → 1.21 (0.979× / 1.463×) | 0.719 → 1.24 (1.728× / 1.680×) | 0.799 → 1.29 (1.610× / 1.560×) | 0.718 → 1.29 (1.792× / 1.733×) |
| 512 | 0.733 → 1.25 (1.701× / 1.682×) | 0.807 → 0.802 (0.993× / 0.973×) | 0.741 → 1.28 (1.723× / 1.722×) | 0.786 → 1.26 (1.607× / 1.578×) |
| 1024 | 1.21 → 1.19 (0.983× / 1.515×) | 0.841 → 0.845 (1.004× / 0.993×) | 0.809 → 1.25 (1.550× / 1.548×) | 0.815 → 0.823 (1.009× / 0.992×) |
| 1 after prefill | 0.141 → 0.143 (1.008× / 11.490×) | 0.156 → 0.153 (0.980× / 11.472×) | 0.153 → 0.153 (1.002× / 11.801×) | 0.151 → 0.151 (1.002× / 11.545×) |

Of 36 timed cases, 24 matched or exceeded the earlier kernel and 33 matched or exceeded dense. Geometric mean speedups were 1.163× over the earlier kernel and 2.243× over dense. Maximum relative L2 error against CPU FP64 was 3.04e-15.

At M32 and K=N=8192 the full sweep measured 0.944× the earlier kernel. Two isolated reruns with opposite timing orders measured 0.999× and 0.999×.

## CPU finite cancellation after range overflow

Native NF28 and NF57 preserve their normal packed reductions. A non-finite
result from finite operands is recomputed one output at a time in exponent
scaled arithmetic. Each retry decodes one eight-weight group into local
scratch, scales the products to a shared binary exponent, and adds the bias
before bringing the sum back to the output range.

```mermaid
flowchart LR
    A[Native packed CPU dot] --> B{Result finite}
    B -->|Yes| C[Return native output]
    B -->|No| D{Operands finite}
    D -->|No| C
    D -->|Yes| E[Retry with exponent-scaled products and bias]
    E --> F[Round recovered output]
```

## Canonical accelerator cancellation after range overflow

The canonical NF28 and NF57 packed reductions use their normal FMA and
reduction order for finite outputs. `finish_dot` adds the canonical bias and
checks the output before writing it. If the output is nonfinite,
`recover_finite_dot` decodes one weight group at a time and accumulates the
exact signed products and bias on an integer grid with unit `2**-2148`. That
grid covers the full range of finite binary64 products, including two
subnormal operands. The recovered value rounds once to the actual output
dtype. A genuinely nonfinite operand keeps the original result.

Previously the canonical CUDA and HIP kernels could publish a nonfinite
intermediate even when the finite products cancel and leave a representable
answer. The recovery requires no new launch, host synchronization or decoded
weight buffer.

```mermaid
flowchart LR
    A["Canonical packed NF28 or NF57 FMA"] --> B["finish_dot adds bias"]
    B --> C{"Result finite?"}
    C -->|yes| D["Write native result"]
    C -->|no| E["recover_finite_dot reads one packed group at a time"]
    E --> F{"Operands finite?"}
    F -->|yes| G["Round exact products plus bias to output dtype"]
    F -->|no| H["Keep original nonfinite result"]
    classDef nonfinite fill:#fdd,stroke:#c00,color:#000;
    class H nonfinite;
```

## Peak memory for the revised dispatch

Each dense / NFX cell shows the absolute phase peak in MiB for an independently measured projection. A separate process primes compilation before each fresh worker. CPU checkpoints contain dense FP32/FP64 or canonical packed tensors, and CPU figures are Linux RSS. GPU figures cover PyTorch allocated and reserved bytes. They include layer storage, input, output and allocator-visible scratch.

### AMD EPYC

| Format | M | K | N | Load | First forward | Warm forward |
|---|---:|---:|---:|---:|---:|---:|
| NF28 | 16 | 4096 | 4096 | 637.9 / 630.3 | 647.2 / 633.2 | 647.5 / 633.2 |
| NF28 | 32 | 4096 | 4096 | 638.1 / 630.6 | 650.8 / 633.7 | 651.3 / 633.7 |
| NF28 | 16 | 4096 | 8192 | 702.1 / 686.2 | 717.7 / 689.4 | 717.7 / 689.4 |
| NF28 | 32 | 4096 | 8192 | 702.1 / 686.5 | 724.4 / 690.2 | 724.4 / 690.2 |
| NF28 | 16 | 8192 | 4096 | 702.1 / 686.4 | 711.4 / 689.3 | 711.7 / 689.3 |
| NF28 | 32 | 8192 | 4096 | 702.7 / 686.9 | 715.3 / 690.1 | 715.8 / 690.1 |
| NF28 | 16 | 8192 | 8192 | 830.1 / 798.6 | 845.7 / 801.7 | 845.7 / 801.7 |
| NF28 | 32 | 8192 | 8192 | 830.7 / 799.0 | 853.0 / 802.7 | 853.0 / 802.7 |
| NF57 | 16 | 4096 | 4096 | 702.1 / 688.5 | 711.8 / 692.6 | 712.3 / 692.6 |
| NF57 | 32 | 4096 | 4096 | 702.6 / 688.8 | 713.3 / 693.5 | 714.3 / 693.5 |
| NF57 | 16 | 4096 | 8192 | 830.1 / 802.5 | 846.1 / 807.1 | 847.1 / 807.1 |
| NF57 | 32 | 4096 | 8192 | 830.5 / 803.0 | 846.1 / 806.7 | 848.0 / 808.7 |
| NF57 | 16 | 8192 | 4096 | 830.6 / 803.1 | 840.3 / 807.3 | 840.8 / 807.3 |
| NF57 | 32 | 8192 | 4096 | 831.6 / 804.0 | 842.2 / 808.7 | 843.2 / 808.7 |
| NF57 | 16 | 8192 | 8192 | 1086.8 / 1031.3 | 1102.8 / 1036.0 | 1103.8 / 1036.0 |
| NF57 | 32 | 8192 | 8192 | 1087.8 / 1032.3 | 1103.2 / 1036.1 | 1105.2 / 1038.1 |

16 of 16 measured configurations had strictly lower NFX peaks in every phase and reported metric.

### NVIDIA GeForce RTX 4090

| Format | M | K | N | Load | First forward | Warm forward | Load reserved | First reserved | Warm reserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF57 | 64 | 4096 | 4096 | 130.0 / 116.7 | 133.0 / 141.7 | 133.0 / 141.7 | 150.0 / 136.0 | 150.0 / 150.0 | 150.0 / 150.0 |
| NF57 | 128 | 4096 | 4096 | 132.0 / 118.7 | 137.0 / 152.7 | 137.0 / 152.7 | 150.0 / 136.0 | 150.0 / 170.0 | 150.0 / 170.0 |
| NF57 | 256 | 4096 | 4096 | 136.0 / 122.7 | 145.0 / 176.6 | 145.0 / 176.6 | 150.0 / 136.0 | 150.0 / 196.0 | 150.0 / 196.0 |
| NF57 | 512 | 4096 | 4096 | 144.0 / 130.7 | 161.0 / 192.6 | 161.0 / 192.6 | 146.0 / 132.0 | 162.0 / 212.0 | 162.0 / 212.0 |
| NF57 | 1024 | 4096 | 4096 | 160.0 / 146.7 | 193.0 / 250.9 | 193.0 / 250.9 | 162.0 / 148.0 | 194.0 / 264.0 | 194.0 / 264.0 |
| NF57 | 64 | 4096 | 8192 | 258.1 / 230.8 | 263.1 / 257.8 | 263.1 / 257.8 | 278.0 / 250.0 | 278.0 / 264.0 | 278.0 / 264.0 |
| NF57 | 128 | 4096 | 8192 | 260.1 / 232.8 | 269.1 / 261.3 | 269.1 / 261.3 | 278.0 / 250.0 | 278.0 / 282.0 | 278.0 / 282.0 |
| NF57 | 64 | 8192 | 4096 | 260.0 / 232.8 | 263.0 / 250.2 | 263.0 / 250.2 | 278.0 / 250.0 | 278.0 / 270.0 | 278.0 / 270.0 |
| NF57 | 128 | 8192 | 4096 | 264.0 / 236.8 | 269.0 / 262.7 | 269.0 / 262.7 | 278.0 / 250.0 | 278.0 / 268.0 | 278.0 / 268.0 |
| NF57 | 256 | 8192 | 4096 | 272.0 / 244.8 | 281.0 / 274.7 | 281.0 / 274.7 | 274.0 / 246.0 | 294.0 / 284.0 | 294.0 / 284.0 |
| NF57 | 128 | 8192 | 8192 | 520.1 / 465.0 | 529.1 / 505.5 | 529.1 / 505.5 | 534.0 / 478.0 | 534.0 / 522.0 | 534.0 / 522.0 |

5 of 11 measured configurations had strictly lower NFX peaks in every phase and reported metric.

At K=N=4096 the updated NF57 residue path uses more allocated memory than dense FP64. The same path reduces both allocated and reserved peaks relative to the earlier NF57 implementation. Each entry below is the earlier NF57 peak → current NF57 peak, in MiB. The later fused packed-to-residue kernel removes the 4 MiB decoded panel and caps activation batches at 256 rows, lowering the measured transient peak at `M=1024, K=N=4096` from 104.75 MiB to 73.63 MiB including the 32 MiB output; see [NF57 residue prefill scratch](../../docs/kernel-scratch-lifecycle.md#nf57-residue-prefill-scratch).

| M | First allocated (MiB) | First reserved (MiB) | Warm allocated (MiB) | Warm reserved (MiB) |
|---:|---:|---:|---:|---:|
| 64 | 246.1 → 141.7 | 264.0 → 150.0 | 246.1 → 141.7 | 264.0 → 150.0 |
| 128 | 251.1 → 152.7 | 264.0 → 170.0 | 251.1 → 152.7 | 264.0 → 170.0 |
| 256 | 258.1 → 176.6 | 264.0 → 196.0 | 258.1 → 176.6 | 264.0 → 196.0 |
| 512 | 274.1 → 192.6 | 280.0 → 212.0 | 274.1 → 192.6 | 280.0 → 212.0 |
| 1024 | 306.1 → 250.9 | 328.0 → 264.0 | 306.1 → 250.9 | 328.0 → 264.0 |

### AMD Radeon AI PRO R9700

| Format | M | K | N | Load | First forward | Warm forward | Load reserved | First reserved | Warm reserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 128 | 4096 | 8192 | 130.0 / 114.7 | 214.0 / 120.0 | 214.0 / 120.0 | 150.0 / 134.0 | 230.0 / 134.0 | 230.0 / 134.0 |
| NF57 | 128 | 4096 | 4096 | 132.0 / 118.7 | 168.0 / 143.1 | 168.0 / 143.1 | 150.0 / 136.0 | 182.0 / 156.0 | 182.0 / 156.0 |
| NF57 | 64 | 4096 | 8192 | 258.1 / 230.8 | 294.1 / 259.3 | 294.1 / 258.3 | 278.0 / 250.0 | 310.0 / 266.0 | 310.0 / 266.0 |
| NF57 | 128 | 4096 | 8192 | 260.1 / 232.8 | 300.1 / 261.3 | 300.1 / 261.3 | 278.0 / 250.0 | 310.0 / 282.0 | 310.0 / 282.0 |
| NF57 | 256 | 4096 | 8192 | 264.1 / 236.8 | 312.1 / 288.3 | 312.1 / 288.3 | 278.0 / 250.0 | 326.0 / 302.0 | 326.0 / 302.0 |
| NF57 | 64 | 8192 | 4096 | 260.0 / 232.8 | 294.0 / 280.2 | 294.0 / 280.2 | 278.0 / 250.0 | 310.0 / 296.0 | 310.0 / 296.0 |
| NF57 | 128 | 8192 | 4096 | 264.0 / 236.8 | 300.0 / 273.2 | 300.0 / 273.2 | 278.0 / 250.0 | 310.0 / 294.0 | 310.0 / 294.0 |
| NF57 | 256 | 8192 | 4096 | 272.0 / 244.8 | 312.0 / 306.2 | 312.0 / 306.2 | 274.0 / 246.0 | 326.0 / 320.0 | 326.0 / 320.0 |
| NF57 | 512 | 8192 | 4096 | 288.0 / 260.8 | 336.0 / 330.2 | 336.0 / 330.2 | 290.0 / 262.0 | 338.0 / 334.0 | 338.0 / 334.0 |
| NF57 | 1024 | 8192 | 4096 | 320.0 / 292.8 | 384.0 / 378.2 | 384.0 / 378.2 | 322.0 / 294.0 | 386.0 / 382.0 | 386.0 / 382.0 |
| NF57 | 64 | 8192 | 8192 | 516.1 / 461.0 | 552.1 / 510.5 | 552.1 / 510.5 | 534.0 / 478.0 | 566.0 / 524.0 | 566.0 / 524.0 |
| NF57 | 128 | 8192 | 8192 | 520.1 / 465.0 | 560.1 / 505.5 | 560.1 / 505.5 | 534.0 / 478.0 | 566.0 / 522.0 | 566.0 / 522.0 |
| NF57 | 256 | 8192 | 8192 | 528.1 / 473.0 | 576.1 / 542.5 | 576.1 / 542.5 | 530.0 / 474.0 | 578.0 / 546.0 | 578.0 / 546.0 |

13 of 13 measured configurations had strictly lower NFX peaks in every phase and reported metric.

## Peak memory per projection

The following 33-pair memory audit measured revision `412740972`. The revised-dispatch measurements above cover later kernel changes.

Each cell reports **dense / NFX** in MiB. NF28 uses dense FP32 and NF57 uses dense FP64. The Linux benchmarks use matching weights, bias and input (seed 7639) and PyTorch 2.16.0.dev20261130. Before each measurement, a disposable process exercises the exact projection configuration and populates the on-disk compilation caches. A fresh worker then measures load, first forward, and warm forward after two additional calls. Each forward peak includes the output. Runtime initialization and layout conversion remain in their respective phases. The workers retain allocator caches between phases.

All three phase peaks were strictly below the corresponding dense metrics for 8/8 on EPYC, 13/13 on RTX 4090, 12/12 on R9700. These counts cover complete paired measurements.

### AMD EPYC CPU

Each worker eagerly reads a PyTorch checkpoint with `torch.load(weights_only=True, mmap=False)`. The dense checkpoint contains the weight and bias. The NFX checkpoint contains the canonical packed bytes, escape table, exponent base and bias. The layer recovers shape and precision from the packed tensors. Loading it into the CPU layer reuses those tensors. The values are Linux process peak RSS including Python, runtime libraries and retained allocator arenas. The 4096² measurements used eight threads and the 8192² measurements used sixteen pinned physical cores.

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 637.5 / 629.8 | 639.6 / 631.1 | 639.6 / 631.1 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.1 | 645.5 / 637.7 | 656.1 / 640.5 | 664.0 / 648.5 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 829.8 / 798.0 | 831.9 / 799.7 | 831.9 / 799.7 |
| NF28 | 512 | 8192 | 8192 | 256.0 / 224.2 | 845.7 / 814.2 | 869.0 / 818.7 | 885.0 / 834.7 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 701.6 / 688.0 | 703.4 / 689.3 | 703.4 / 689.3 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 717.4 / 703.8 | 736.2 / 707.1 | 752.1 / 723.1 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 1085.6 / 1030.3 | 1087.4 / 1031.9 | 1087.4 / 1032.0 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 1117.5 / 1062.0 | 1144.5 / 1067.6 | 1144.5 / 1067.6 |

### NVIDIA GeForce RTX 4090

GPU load starts from a CPU weight. The load and forward columns report peak PyTorch allocated memory for live tensors and allocator-visible runtime workspaces. The reserved columns report peak bytes held by PyTorch during the same phase, including cached blocks. Driver context and allocations outside PyTorch are excluded.

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak | Load reserved | First reserved | Warm reserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 64.0 / 56.6 | 65.0 / 56.1 | 65.0 / 56.1 | 66.0 / 58.0 | 66.0 / 58.0 | 66.0 / 58.0 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.5 | 72.0 / 64.6 | 81.0 / 72.5 | 81.0 / 72.5 | 86.0 / 78.0 | 86.0 / 78.0 | 86.0 / 78.0 |
| NF28 | 64 | 8192 | 4096 | 128.0 / 112.9 | 130.0 / 114.6 | 132.0 / 119.9 | 132.0 / 119.9 | 150.0 / 134.0 | 152.0 / 136.0 | 152.0 / 136.0 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 256.1 / 224.8 | 257.1 / 224.3 | 257.1 / 224.3 | 258.0 / 226.0 | 258.0 / 226.0 | 258.0 / 226.0 |
| NF28 | 512 | 8192 | 8192 | 256.0 / 225.8 | 272.0 / 240.8 | 289.0 / 257.8 | 289.0 / 257.8 | 274.0 / 242.0 | 290.0 / 262.0 | 290.0 / 262.0 |
| NF28 | 1024 | 8192 | 8192 | 256.0 / 225.8 | 288.0 / 256.8 | 321.0 / 305.8 | 321.0 / 305.8 | 290.0 / 258.0 | 322.0 / 310.0 | 322.0 / 310.0 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 128.1 / 114.7 | 129.1 / 114.2 | 129.1 / 114.2 | 130.0 / 116.0 | 130.0 / 116.0 | 130.0 / 116.0 |
| NF57 | 64 | 4096 | 4096 | 128.0 / 114.1 | 130.0 / 116.7 | 133.0 / 130.1 | 133.0 / 130.1 | 150.0 / 136.0 | 150.0 / 136.0 | 150.0 / 136.0 |
| NF57 | 256 | 4096 | 4096 | 128.0 / 114.1 | 136.0 / 122.7 | 145.0 / 140.1 | 145.0 / 140.1 | 150.0 / 136.0 | 150.0 / 146.0 | 150.0 / 146.0 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 144.0 / 130.7 | 161.0 / 158.1 | 161.0 / 158.1 | 146.0 / 132.0 | 162.0 / 160.0 | 162.0 / 160.0 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 512.1 / 457.1 | 513.2 / 456.6 | 513.2 / 456.6 | 514.0 / 458.0 | 514.0 / 458.0 | 514.0 / 458.0 |
| NF57 | 64 | 8192 | 8192 | 512.1 / 456.5 | 516.1 / 461.0 | 521.1 / 510.5 | 521.1 / 510.5 | 534.0 / 478.0 | 534.0 / 524.0 | 534.0 / 524.0 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 544.1 / 489.0 | 577.1 / 574.5 | 577.1 / 574.5 | 546.0 / 490.0 | 578.0 / 576.0 | 578.0 / 576.0 |

### AMD Radeon AI PRO R9700

GPU load starts from a CPU weight. The load and forward columns report peak PyTorch allocated memory for live tensors and allocator-visible runtime workspaces. The reserved columns report peak bytes held by PyTorch during the same phase, including cached blocks. Driver context and allocations outside PyTorch are excluded.

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak | Load reserved | First reserved | Warm reserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 64.0 / 56.6 | 144.0 / 56.1 | 144.0 / 56.1 | 66.0 / 58.0 | 146.0 / 58.0 | 146.0 / 58.0 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.0 | 72.0 / 64.6 | 160.0 / 122.0 | 160.0 / 80.0 | 86.0 / 78.0 | 166.0 / 128.0 | 166.0 / 128.0 |
| NF28 | 512 | 8192 | 4096 | 128.0 / 112.9 | 144.0 / 128.6 | 232.0 / 152.9 | 232.0 / 152.9 | 146.0 / 130.0 | 246.0 / 166.0 | 246.0 / 166.0 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 256.1 / 224.8 | 336.1 / 224.3 | 336.1 / 224.3 | 258.0 / 226.0 | 338.0 / 226.0 | 338.0 / 226.0 |
| NF28 | 512 | 8192 | 8192 | 256.0 / 224.1 | 272.0 / 240.8 | 368.0 / 272.1 | 368.0 / 272.1 | 274.0 / 242.0 | 370.0 / 276.0 | 370.0 / 276.0 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 128.1 / 114.7 | 160.1 / 114.2 | 160.1 / 114.2 | 130.0 / 116.0 | 162.0 / 116.0 | 162.0 / 116.0 |
| NF57 | 64 | 4096 | 4096 | 128.0 / 114.1 | 130.0 / 116.7 | 164.0 / 143.1 | 164.0 / 143.1 | 150.0 / 136.0 | 182.0 / 156.0 | 182.0 / 156.0 |
| NF57 | 256 | 4096 | 4096 | 128.0 / 114.1 | 136.0 / 122.7 | 176.0 / 166.1 | 176.0 / 166.1 | 150.0 / 136.0 | 182.0 / 172.0 | 182.0 / 172.0 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 144.0 / 130.7 | 192.0 / 182.1 | 192.0 / 182.1 | 146.0 / 132.0 | 194.0 / 186.0 | 194.0 / 186.0 |
| NF57 | 1024 | 4096 | 4096 | 128.0 / 114.1 | 160.0 / 146.7 | 224.0 / 214.1 | 224.0 / 214.1 | 162.0 / 148.0 | 226.0 / 218.0 | 226.0 / 218.0 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 512.1 / 457.1 | 544.2 / 456.6 | 544.2 / 456.6 | 514.0 / 458.0 | 546.0 / 458.0 | 546.0 / 458.0 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 544.1 / 489.0 | 608.1 / 574.5 | 608.1 / 574.5 | 546.0 / 490.0 | 610.0 / 578.0 | 610.0 / 578.0 |

#### RTX 4090 GPU peaks from the earlier kernel to the current kernel

Fresh workers ran each exact workload at `f9b8b4ae2` and on the current kernels with compilation excluded. Each cell shows the NFX peak in MiB at the earlier revision → current revision.

| Format | M × K × N | Load allocated | Load reserved | First allocated | First reserved | Warm allocated | Warm reserved |
|---|---|---:|---:|---:|---:|---:|---:|
| NF28 | 1024 × 8192 × 8192 | 262.5 → 256.8 | 278.0 → 258.0 | 786.5 → 305.8 | 976.0 → 310.0 | 322.0 → 305.8 | 976.0 → 310.0 |
| NF57 | 512 × 8192 × 8192 | 494.7 → 489.0 | 510.0 → 490.0 | 1033.5 → 574.5 | 1054.0 → 576.0 | 1033.5 → 574.5 | 1054.0 → 576.0 |

#### R9700 GPU peaks from the earlier kernel to the current kernel

Fresh workers ran each exact workload at `f9b8b4ae2` and on the current kernels with compilation excluded. Each cell shows the NFX peak in MiB at the earlier revision → current revision.

| Format | M × K × N | Load allocated | Load reserved | First allocated | First reserved | Warm allocated | Warm reserved |
|---|---|---:|---:|---:|---:|---:|---:|
| NF28 | 512 × 8192 × 4096 | 134.4 → 128.6 | 150.0 → 130.0 | 546.3 → 152.9 | 610.0 → 166.0 | 152.9 → 152.9 | 610.0 → 166.0 |
| NF57 | 512 × 8192 × 8192 | 494.7 → 489.0 | 510.0 → 490.0 | 1064.5 → 574.5 | 1086.0 → 578.0 | 1064.5 → 574.5 | 1086.0 → 578.0 |

### Host staging during GPU inference

Eligible large NF28 projections stage weight planes in host memory on first prefill. This adds host memory use and preparation latency while reducing peak device memory. External references to the canonical GPU tensors or an escape-heavy weight can change the peak. The measurements report whole-process host RSS for the same fresh workers as the GPU measurement. It includes Python, loaded libraries and retained allocator arenas.

**NVIDIA GeForce RTX 4090** at M=1024, K=8192, N=8192 peaked at 1000.9 / 1242.8 MiB during load, 862.2 / 1461.5 MiB during first forward, and 862.2 / 1042.6 MiB during warm forward (dense / NF28 host RSS).

**AMD Radeon AI PRO R9700** at M=512, K=8192, N=4096 peaked at 945.7 / 1072.2 MiB during load, 928.2 / 1295.0 MiB during first forward, and 928.2 / 1154.0 MiB during warm forward (dense / NF28 host RSS).

Use `--host-rss` for host measurements alongside device memory. To check strict memory parity, add `--require-lower`. The command reports all requested configurations, then exits with a nonzero status if a phase ties or exceeds dense RSS on CPU or either dense allocator metric on GPU.

### CPU conversion from a dense weight

These earlier 16-core `from_weight()` runs measure offline conversion: a dense input weight and its packed output coexist during construction. For NF57 at 8192², the dense source occupies 512 MiB and the packed buffers and bias occupy 456.5 MiB. The inference checkpoint-loading measurements above begin with the serialized dense or packed representation.

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 512 | 8192 | 8192 | 256.0 / 224.2 | 845.5 / 1079.9 | 869.0 / 830.4 | 884.8 / 843.6 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 1116.5 / 1586.8 | 1143.6 / 1084.9 | 1143.6 / 1084.9 |

### Warm throughput at revision `412740972`

Paired public forwards use the same weights, input, bias and native dense baseline. The relative L2 error compares the NFX result to CPU FP64.

#### NVIDIA GeForce RTX 4090

| Format | M | K | N | NFX (TFLOPS) | Dense (TFLOPS) | NFX (µs) | Dense (µs) | NFX / dense speed | Relative L2 vs CPU FP64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 512 | 4096 | 4096 | 46.7953 | 41.0036 | 367.128 | 418.984 | 1.141× | 2.41e-07 |
| NF28 | 512 | 8192 | 8192 | 44.9066 | 45.6920 | 1530.276 | 1503.972 | 0.983× | 3.15e-07 |
| NF28 | 1024 | 8192 | 8192 | 54.2294 | 42.8967 | 2534.400 | 3203.948 | 1.264× | 3.15e-07 |
| NF57 | 64 | 4096 | 4096 | 0.8327 | 1.0361 | 2579.046 | 2072.576 | 0.804× | 2.18e-15 |
| NF57 | 64 | 8192 | 8192 | 1.5671 | 1.2152 | 5481.472 | 7068.715 | 1.290× | 3.02e-15 |
| NF57 | 256 | 4096 | 4096 | 1.0632 | 1.2174 | 8079.360 | 7055.702 | 0.873× | 2.23e-15 |
| NF57 | 512 | 4096 | 4096 | 2.0797 | 1.2328 | 8260.813 | 13935.616 | 1.687× | 2.14e-15 |
| NF57 | 512 | 8192 | 8192 | 3.0113 | 1.2361 | 22820.454 | 55594.836 | 2.436× | 3.02e-15 |

#### AMD Radeon AI PRO R9700

| Format | M | K | N | NFX (TFLOPS) | Dense (TFLOPS) | NFX (µs) | Dense (µs) | NFX / dense speed | Relative L2 vs CPU FP64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 512 | 8192 | 4096 | 28.1109 | 26.1899 | 1222.293 | 1311.946 | 1.073× | 4.40e-07 |
| NF28 | 512 | 8192 | 8192 | 25.8523 | 24.6646 | 2658.162 | 2786.155 | 1.048× | 4.41e-07 |
| NF57 | 256 | 4096 | 4096 | 1.2349 | 0.8329 | 6956.043 | 10313.123 | 1.483× | 2.14e-15 |
| NF57 | 512 | 4096 | 4096 | 1.2093 | 0.7489 | 14206.897 | 22940.269 | 1.615× | 2.14e-15 |
| NF57 | 1024 | 4096 | 4096 | 1.2055 | 0.7906 | 28502.283 | 43460.712 | 1.525× | 2.13e-15 |

### Earlier memory and throughput measurements

This historical comparison covers `f9b8b4ae2` through `4755b152c`, before host-staged NF28 and the stricter NF57 workspace budgets. Each revision used a separate JIT cache. Timings are medians of eleven alternating steady-state samples on the same hardware and inputs as the corresponding before run. Lower forward latency is faster. GPU memory uses PyTorch allocated bytes and CPU memory uses process RSS.


#### AMD EPYC CPU dense-to-packed conversion and forward before and after

| Format | M × K × N | NFX load peak (MiB), before → after | NFX first peak (MiB), before → after | NFX warm peak (MiB), before → after | NFX warm µs, before → after | Dense warm µs, after | NFX / dense speed, after | Relative L2 vs CPU FP64, after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 512 × 8192 × 8192 | 1078.5 → 1079.9 | 876.3 → 830.4 | 891.8 → 843.6 | 32,330.2 → 28,028.6 | 62,061.3 | 2.214× | 3.07e-07 |
| NF57 | 512 × 8192 × 8192 | 1617.1 → 1586.8 | 1126.2 → 1084.9 | 1126.2 → 1084.9 | 64,719.7 → 65,448.1 | 95,494.8 | 1.459× | 3.11e-15 |

#### NVIDIA GeForce RTX 4090 before and after

| Format | M × K × N | NFX load peak (MiB), before → after | NFX first peak (MiB), before → after | NFX warm peak (MiB), before → after | NFX warm µs, before → after | Dense warm µs, after | NFX / dense speed, after | Relative L2 vs CPU FP64, after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1024 × 8192 × 8192 | 262.5 → 256.8 | 786.5 → 482.2 | 322.0 → 321.8 | 2,752.9 → 2,758.9 | 3,597.6 | 1.304× | 3.15e-07 |
| NF57 | 512 × 4096 × 4096 | 136.4 → 130.7 | 274.1 → 160.1 | 274.1 → 160.1 | 4,702.9 → 8,623.7 | 16,720.0 | 1.939× | 2.14e-15 |
| NF57 | 512 × 8192 × 8192 | 494.7 → 489.0 | 1033.5 → 576.5 | 1033.5 → 576.5 | 68,554.0 → 27,077.8 | 66,745.3 | 2.465× | 3.02e-15 |

#### AMD Radeon AI PRO R9700 before and after

| Format | M × K × N | NFX load peak (MiB), before → after | NFX first peak (MiB), before → after | NFX warm peak (MiB), before → after | NFX warm µs, before → after | Dense warm µs, after | NFX / dense speed, after | Relative L2 vs CPU FP64, after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 512 × 8192 × 4096 | 134.4 → 128.6 | 546.3 → 241.1 | 152.9 → 152.9 | 1,509.7 → 1,293.0 | 1,415.0 | 1.094× | 4.40e-07 |
| NF57 | 512 × 4096 × 4096 | 136.4 → 130.7 | 306.1 → 182.1 | 306.1 → 182.1 | 22,952.3 → 12,627.4 | 23,425.4 | 1.855× | 2.14e-15 |
| NF57 | 512 × 8192 × 8192 | 494.7 → 489.0 | 1064.5 → 574.5 | 1064.5 → 574.5 | 87,059.1 → 52,969.3 | 85,975.9 | 1.623× | 3.02e-15 |

For NF28 M1024, K=N=8192 on Ada, the canonical packed weight and escape table occupy 224.2 MiB and the prepared planes plus bias occupy 225.8 MiB. In that earlier implementation both occupied GPU memory during conversion. The input, output and temporary buffers also contribute to the first-forward peak. CPU construction here starts with a dense source weight. At NF57 K=N=8192, the 512 MiB FP64 source overlaps the 456.5 MiB packed destination, bias and escape table before the source is released.

The earlier Ada small-batch NF57 implementation used a wider output panel. At M64 and K=N=8192, its warm peak was 592.5 MiB versus 521.1 MiB for dense FP64, and measured throughput was 0.958× dense.

Apple silicon uses a shared memory pool. The MLX benchmark reports its active allocator peak and cache figures, which cover only MLX-managed allocations, for dense Metal FP32 and NF28, plus CPU FP64 and the CPU, emulated Metal and fast Metal NF57 paths. Apple hardware was unavailable for this run.

```sh
PYTHONPATH=. python scripts/bench_nfx_memory.py cuda --k 4096 --n 4096 --rows 1 512 --format both
PYTHONPATH=. python scripts/bench_nfx_memory.py hip --k 4096 --n 4096 --rows 1 512 --format both
PYTHONPATH=. python scripts/bench_nfx_memory.py cpu --checkpoint-dir /tmp/nfx-cpu-checkpoints --k 4096 --n 4096 --rows 1 512 --format both --threads 16
python scripts/bench_nfx_mlx_memory.py --shape 512 4096 4096
```

## Native CPU prefill scratch

The AVX-512 VBMI CPU prefill in `nfx_cpu.cpp` processes output-column panels
in `1024`-row batch tiles.  Each worker reuses one `[tile_rows, width]`
partial instead of a full `[M, width]` plane, so transient host scratch is
bounded by the tile and no longer grows with the prefill batch.  The tiled
loop keeps the same K-block accumulation order and adds bias once per output
element; results remain bitwise identical to the previous full-batch path.
The full lifecycle diagrams and measurements are in [Native NFX CPU prefill
scratch](../../docs/kernel-scratch-lifecycle.md#native-nfx-cpu-prefill-scratch).

```sh
python scripts/bench_nfx_native_scratch.py --rows 1 4096 8192
```

The benchmark runs one fresh worker per row count, reports the peak RSS
increment above the resident layer and input, and times warm forwards.  See
[`tests/test_nfx_cpu_prefill_scratch.py`](../../tests/test_nfx_cpu_prefill_scratch.py)
for the bounded-scratch and FP64-oracle regressions.

## NF57 residue prefill scratch

On Ada, `gptqmodel_nfx/_nf57_residues.py` runs the `K=4096` residue prefill
over 128-output-column panels.  `cutlass_encode_packed` now reads each packed
57-byte group directly and writes the 25 signed residue planes, replacing the
`decode57_bits` FP64 panel allocation and its second `cutlass_encode` launch.
The activation batch is capped at 256 rows, so the `a` activation residues and
`products` INT32 plane stay bounded while every supported `M` still splits on a
whole batch.  The existing `residue_mm` INT8 GEMM and `cutlass_merge` CRT
reconstruction are unchanged, and an invalid exponent or unsupported GEMM
returns `None` to the bounded packed-panel path.  Kernel handles are cached per
device; no decoded plane or residue buffer is retained between calls.

The kernel decodes aligned 32-bit windows for the common case and falls back to
byte extraction at the buffer end, preserving escape groups and the exact
element order of `cutlass_encode`.  It is one thread per output element, so the
residue output is deterministic; `atomicOr` only records the shared invalid
flag.  The full lifecycle diagrams and before/after measurements are in
[NF57 residue prefill scratch](../../docs/kernel-scratch-lifecycle.md#nf57-residue-prefill-scratch).

```sh
PYTHONPATH=. python scripts/bench_nfx_nf57_residue_scratch.py \
  --rounds 12 --iters 10 --warmup 6
```

The benchmark runs the old and new loops in one process with alternating arms
and reports bitwise parity, peak allocated-memory deltas and the measured noise
floor.  See
[`tests/test_nfx_nf57_residue_scratch.py`](../../tests/test_nfx_nf57_residue_scratch.py)
for the bounded-peak, FP64-oracle and packed-kernel bitwise parity regressions.

## Credits and prior work

- **NF28 and NF57.** [@Qubitium](https://github.com/Qubitium) ([X](https://x.com/qubitum)) contributed the GPT-QModel FP32 and FP64 formats and inference kernels. The formats preserve every mantissa bit and pack a sign and four-bit exponent offset per weight, with a raw escape for an eight-weight group. This attribution covers the named formats and implementation in this repository. [Introducing PR](https://github.com/ModelCloud/GPTQModel/pull/7639)
- **NF12 lineage.** Liberman, Fang, Zhang, Dao and Fu (Together AI) introduced NyoomFloat12 for BF16. AlpinDale and the dphnAI NF12 contributors developed the tiled implementation used by GPT-QModel’s NF12 backend. Its group packing and escape mechanism informed NF28 and NF57. [NyoomFloat12 paper](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf) · [dphnAI NF12 format specification](https://github.com/dphnAI/nf12/blob/main/docs/SPEC.md) · [Contributors](https://github.com/dphnAI/nf12/graphs/contributors)
- **Earlier lossless compression.** ALP evaluated lossless compression of FP32 model weights, including a result of 28.1 bits per value. A similar average size can arise from a different encoding. [ALP, SIGMOD 2024](https://ir.cwi.nl/pub/33334/33334.pdf)
- **FP64 arithmetic on lower-precision hardware.** Katsuhisa Ozaki, Yuki Uchino and Toshiyuki Imamura introduced the integer modular method used by the Ada NF57 residue kernel. Pratyai Mazumder, Alexandru Calotoiu and Torsten Hoefler studied related implementations on Blackwell. Their reported 83× speedup used their own B300 kernels. GPT-QModel also uses signed integer digits on RDNA4 and selected CUDA shapes, cuBLAS fixed-point emulation on Ada, and compensated FP32 limbs on Metal. [Ozaki Scheme II paper](https://arxiv.org/abs/2504.08009) · [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693)
