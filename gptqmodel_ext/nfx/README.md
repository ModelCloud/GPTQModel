# NF28 and NF57 native kernels

The input to each backend is the same packed weight tensor, a table of escaped groups and an integer exponent base. Decode restores the original FP32 or FP64 bit patterns, including signed zero and NaN payloads. The inference kernels can accumulate in a different order from dense Torch.

| Format | Weight round trip | Main stream per 8 values | Extra storage per escaped group |
|---|---|---:|---:|
| NF12 | BF16 → BF16, bit-exact | 12 bytes | 16 bytes |
| NF28 | FP32 → FP32, bit-exact | 28 bytes | 32 bytes |
| NF57 | FP64 → FP64, bit-exact | 57 bytes | 64 bytes |

The nominal bits per weight exclude escapes, the exponent base and container overhead. NF12 has its own kernels under `gptqmodel_ext/nf12*`.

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

Small batches decode groups inside the dot product. On x86 CPUs with the required AVX-512 extensions, batches of at least 64 rows use fused block decoding and matrix multiplication. Other CPU prefill paths can decode into a temporary dense matrix. `force_scalar=True` exercises scalar decoding and projection.

GPU layers accept `fast=False` to force the fused path or `fast_min_rows` to change the default prefill threshold of 64 rows. The prefill implementation depends on the GPU, shape and dtype.

- On the RTX 4090 (sm_89), NF28 can overlap FP32 weight-panel decoding and GEMM. For NF57, `fp64_mode="auto"` enables cuBLAS dynamic fixed-point emulation on CUDA 13.4+ at K=N=4096 for M≥256 or M=64 with bias. Use `fp64_mode="native"` to compare native FP64 arithmetic. Fixed-point accumulation can give a different rounded result from the native GEMM.
- On the R9700 (gfx1201), `fp64_mode="auto"` enables an INT8 digit decomposition for NF57 at M=256 or M=1024 and K=N=4096 when Triton is available. The fast path accepts zero or magnitudes from 2⁻²⁸ inclusive to 16 exclusive. Out-of-range operands use native FP64. Select `fp64_mode="native"` for native double precision or `fp64_mode="dd"` for the two-limb FP32 approximation.
- GPU NF28 defaults to `fp32_mode="auto"`. On Ada and RDNA4, the layer starts with the canonical packed layout. For layers whose input and output widths are each 4096 or 8192, its first eligible eager prefill (16 through 1024 rows by default) prepares the compensated layout. A single-token warmup leaves this choice open. Starting graph capture before prefill keeps the native layout so replay can reuse its buffer addresses. After preparation all batch sizes share the same compressed weight until checkpoint reload. Use `fp32_mode="native"` for native arithmetic or `"compensated"` to request the tiled layout explicitly. Both decode the original FP32 bits. Compensated prefill uses three FP16 products with FP32 accumulation and can round differently. Preparation is a one-time cost at the first eligible prefill in auto mode.

## Byte layout for NF28 and NF57

Each group stores eight five-bit sign/exponent fields in five bytes, followed by eight complete mantissas. A field is `(sign << 4) | (exponent - 2 * exp_base)`. Fields are emitted most-significant bit first. Stream bit `b` occupies bit `b % 8` of byte `b // 8`. Five zero metadata bytes signal an escape. Bytes 5 through 8 then contain the little-endian uint32 index of a row of eight original bit patterns.

## Measuring throughput

Run the benchmark from the checkout with a matching PyTorch build. It measures the public layer forward against `torch.nn.functional.linear` with identical inputs and bias, after packing and JIT compilation. Each table reports TFLOPS, speedup over dense, logical bytes per forward, µs per forward, logical GB/s and error against CPU FP64. The optional decimal check compares both CPU FP64 and the measured paths against selected 90-digit dot products. Logical GB/s counts the resident weight representation, input, bias and output once. Cache reuse, transient decode buffers and secondary reads affect physical bus traffic.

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

## Peak memory per projection

Each dense or default NFX projection runs in a fresh process with matching weights, bias and input (seed 7639). The Linux runs used PyTorch 2.16.0.dev20261130, CUDA 13.4 or ROCm 10.2, and 16 physical cores for CPU inference. Each cell shows **dense / NFX** in MiB (1 MiB = 2²⁰ bytes). NF28 uses dense FP32 as its baseline and NF57 uses dense FP64. Load covers construction from a CPU weight. The first forward includes any layout conversion and lazy library initialization. The warm forward reuses the layer after two additional calls. Both forward peaks include the output.

GPU columns use PyTorch's peak allocated bytes, which include live tensors and workspaces visible to its allocator. The final column reports peak reserved memory, including cached blocks. Driver context and allocations outside PyTorch's allocator are excluded. CPU columns use Linux process RSS, including Python, native libraries and retained allocator arenas. These are single-layer measurements.

### AMD EPYC CPU

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 636.5 / 703.2 | 638.7 / 725.3 | 638.7 / 725.3 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.1 | 644.3 / 715.8 | 658.8 / 744.7 | 666.8 / 744.7 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 828.4 / 1067.6 | 830.7 / 895.7 | 830.7 / 895.7 |
| NF28 | 512 | 8192 | 8192 | 256.0 / 224.2 | 844.5 / 1078.3 | 868.0 / 876.9 | 884.0 / 892.9 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 700.6 / 853.1 | 702.6 / 784.2 | 702.6 / 784.2 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 716.5 / 865.3 | 737.9 / 819.9 | 753.9 / 819.9 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 1084.6 / 1574.8 | 1086.7 / 1128.7 | 1086.7 / 1128.7 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 1116.4 / 1614.3 | 1143.5 / 1164.5 | 1143.5 / 1164.5 |

### NVIDIA GeForce RTX 4090

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak | Warm reserved peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 64.0 / 62.3 | 65.0 / 56.1 | 65.0 / 56.1 | 66.0 / 78.0 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.5 | 72.0 / 70.3 | 81.0 / 273.2 | 81.0 / 72.5 | 86.0 / 316.0 |
| NF28 | 64 | 8192 | 4096 | 128.0 / 112.9 | 130.0 / 120.4 | 132.0 / 532.8 | 132.0 / 119.9 | 152.0 / 594.0 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 256.1 / 230.5 | 257.1 / 224.3 | 257.1 / 224.3 | 258.0 / 246.0 |
| NF28 | 512 | 8192 | 8192 | 256.0 / 225.8 | 272.0 / 246.5 | 289.0 / 770.5 | 289.0 / 258.0 | 290.0 / 960.0 |
| NF28 | 1024 | 8192 | 8192 | 256.0 / 225.8 | 288.0 / 262.5 | 321.0 / 786.5 | 321.0 / 322.0 | 322.0 / 976.0 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 128.1 / 120.4 | 129.1 / 114.2 | 129.1 / 114.2 | 130.0 / 136.0 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 144.0 / 136.4 | 161.0 / 274.1 | 161.0 / 274.1 | 162.0 / 280.0 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 512.1 / 462.8 | 513.2 / 456.6 | 513.2 / 456.6 | 514.0 / 478.0 |
| NF57 | 512 | 8192 | 8192 | 512.1 / 456.5 | 544.1 / 494.7 | 577.1 / 1033.5 | 577.1 / 1033.5 | 578.0 / 1054.0 |

### AMD Radeon AI PRO R9700

| Format | M | K | N | Layer + bias | Load peak | First forward peak | Warm forward peak | Warm reserved peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NF28 | 1 | 4096 | 4096 | 64.0 / 56.1 | 64.0 / 62.3 | 144.0 / 56.1 | 144.0 / 56.1 | 146.0 / 78.0 |
| NF28 | 512 | 4096 | 4096 | 64.0 / 56.0 | 72.0 / 70.3 | 160.0 / 273.2 | 160.0 / 80.0 | 166.0 / 312.0 |
| NF28 | 512 | 8192 | 4096 | 128.0 / 112.9 | 144.0 / 134.4 | 232.0 / 546.3 | 232.0 / 152.9 | 246.0 / 610.0 |
| NF28 | 1 | 8192 | 8192 | 256.0 / 224.2 | 256.1 / 230.5 | 336.1 / 224.3 | 336.1 / 224.3 | 338.0 / 246.0 |
| NF57 | 1 | 4096 | 4096 | 128.0 / 114.1 | 128.1 / 120.4 | 160.1 / 114.2 | 160.1 / 114.2 | 162.0 / 136.0 |
| NF57 | 512 | 4096 | 4096 | 128.0 / 114.1 | 144.0 / 136.4 | 192.0 / 306.1 | 192.0 / 306.1 | 194.0 / 312.0 |
| NF57 | 1 | 8192 | 8192 | 512.1 / 456.5 | 512.1 / 462.8 | 544.2 / 456.6 | 544.2 / 456.6 | 546.0 / 478.0 |

Apple silicon uses a shared memory pool. The MLX benchmark reports allocator peaks for dense Metal FP32 and NF28, plus CPU FP64 and the CPU, emulated Metal and fast Metal NF57 paths. Apple hardware was unavailable for this run.

```sh
PYTHONPATH=. python scripts/bench_nfx_memory.py cuda --k 4096 --n 4096 --rows 1 512 --format both
PYTHONPATH=. python scripts/bench_nfx_memory.py hip --k 4096 --n 4096 --rows 1 512 --format both
PYTHONPATH=. python scripts/bench_nfx_memory.py cpu --k 4096 --n 4096 --rows 1 512 --format both --threads 16
python scripts/bench_nfx_mlx_memory.py --shape 512 4096 4096
```

## Credits and prior work

- **NF28 and NF57.** [@Qubitium](https://github.com/Qubitium) ([X](https://x.com/qubitum)) contributed the GPT-QModel FP32 and FP64 formats and inference kernels. The formats preserve every mantissa bit and pack a sign and four-bit exponent offset per weight, with a raw escape for an eight-weight group. This attribution covers the named formats and implementation in this repository. [Introducing PR](https://github.com/ModelCloud/GPTQModel/pull/7639)
- **NF12 lineage.** Liberman, Fang, Zhang, Dao and Fu (Together AI) introduced NyoomFloat12 for BF16. AlpinDale and the dphnAI NF12 contributors developed the tiled implementation used by GPT-QModel’s NF12 backend. Its group packing and escape mechanism informed NF28 and NF57. [NyoomFloat12](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf) · [dphnAI NF12 format specification](https://github.com/dphnAI/nf12/blob/main/docs/SPEC.md) · [Contributors](https://github.com/dphnAI/nf12/graphs/contributors)
- **Earlier lossless compression.** ALP evaluated lossless compression of FP32 model weights, including a result of 28.1 bits per value. A similar average size can arise from a different encoding. [ALP, SIGMOD 2024](https://ir.cwi.nl/pub/33334/33334.pdf)
- **FP64 arithmetic on lower-precision hardware.** Pratyai Mazumder, Alexandru Calotoiu and Torsten Hoefler studied Ozaki-II modular matrix products on low-precision units. Their work informed the investigation of NF57 acceleration. The RDNA4 fast path uses signed integer digits, CUDA uses cuBLAS fixed-point emulation on eligible shapes, and the Metal implementation uses FP32 limbs and compensated summation. The paper’s 83× result was measured on B300 using its own kernels. [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693)
