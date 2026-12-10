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

- NF28 on the RTX 4090 can overlap FP32 weight-panel decoding and GEMM. On Ada (sm_89), CUDA 13.4+ can select cuBLAS dynamic fixed-point emulation when K and N are each 4096 or 8192, and M≥256 or M=64 with bias. Large NF57 projections decode successive output panels and write directly into the output. Use `fp64_mode="native"` for native FP64 arithmetic.
- On the R9700 (gfx1201), the guarded INT8 digit path covers K=N=4096 with M=64, 256, 512 or 1024, and K=N=8192 with M=512. It uses Triton and a zero-workspace hipBLASLt integer product. Unsupported ranges and unavailable emulation use the fused packed FP64 kernel for eligible 64-row projections or bounded native FP64 panels for larger batches. The digit path accepts zero or magnitudes from 2⁻²⁸ inclusive to 16 exclusive. `fp64_mode="native"` selects native FP64 and `fp64_mode="dd"` selects two-limb FP32 arithmetic.
- GPU NF28 defaults to `fp32_mode="auto"`. On Ada and RDNA4, the layer starts with the canonical packed layout. For layers whose input and output widths are each 4096 or 8192, its first eligible eager prefill (16 through 1024 rows by default) prepares the compensated layout. A single-token warmup leaves this choice open. Starting graph capture before prefill keeps the native layout so replay can reuse its buffer addresses. After preparation all batch sizes share the same compressed weight until checkpoint reload. Use `fp32_mode="native"` for native arithmetic or `"compensated"` to request the tiled layout explicitly. Both decode the original FP32 bits. Compensated prefill uses three FP16 products with FP32 accumulation and can round differently. Preparation is a one-time cost at the first eligible prefill in auto mode. Ada and the larger RDNA4 projections stage the replacement layout in host RAM. During upload, host RAM also holds the original canonical bytes for recovery if allocation fails. The conversion waits for outstanding GPU work before releasing the old storage. Callers that retain checkpoint tensors on the GPU continue to own those allocations.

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

### Warm throughput with the bounded-memory kernels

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

## Credits and prior work

- **NF28 and NF57.** [@Qubitium](https://github.com/Qubitium) ([X](https://x.com/qubitum)) contributed the GPT-QModel FP32 and FP64 formats and inference kernels. The formats preserve every mantissa bit and pack a sign and four-bit exponent offset per weight, with a raw escape for an eight-weight group. This attribution covers the named formats and implementation in this repository. [Introducing PR](https://github.com/ModelCloud/GPTQModel/pull/7639)
- **NF12 lineage.** Liberman, Fang, Zhang, Dao and Fu (Together AI) introduced NyoomFloat12 for BF16. AlpinDale and the dphnAI NF12 contributors developed the tiled implementation used by GPT-QModel’s NF12 backend. Its group packing and escape mechanism informed NF28 and NF57. [NyoomFloat12](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf) · [dphnAI NF12 format specification](https://github.com/dphnAI/nf12/blob/main/docs/SPEC.md) · [Contributors](https://github.com/dphnAI/nf12/graphs/contributors)
- **Earlier lossless compression.** ALP evaluated lossless compression of FP32 model weights, including a result of 28.1 bits per value. A similar average size can arise from a different encoding. [ALP, SIGMOD 2024](https://ir.cwi.nl/pub/33334/33334.pdf)
- **FP64 arithmetic on lower-precision hardware.** Pratyai Mazumder, Alexandru Calotoiu and Torsten Hoefler studied Ozaki-II modular matrix products on low-precision units. Their work informed the investigation of NF57 acceleration. The RDNA4 fast path uses signed integer digits, CUDA uses cuBLAS fixed-point emulation on eligible shapes, and the Metal implementation uses FP32 limbs and compensated summation. The paper’s 83× result was measured on B300 using its own kernels. [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693)
