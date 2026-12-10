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

The first native call uses the local C++ compiler, nvcc or hipcc to build the corresponding extension in PyTorch's JIT cache. Only the packed weight, escape table, exponent base and optional bias are needed between calls.

Small batches decode groups inside the dot product. At larger M, exact weight decoding into a temporary tensor lets the backend use its dense GEMM. The default crossover is 64 input rows on GPU and 256 on CPU. GPU layers accept `fast=False` to force the fused path or `fast_min_rows` to tune the crossover. The HIP `fp64_mode="dd"` path always uses compensated FP32 arithmetic. CPU layers accept `force_scalar=True` to exercise scalar decoding and projection.

## Byte layout for NF28 and NF57

Each group stores eight five-bit sign/exponent fields in five bytes, followed by eight complete mantissas. A field is `(sign << 4) | (exponent - 2 * exp_base)`. Fields are emitted most-significant bit first. Stream bit `b` occupies bit `b % 8` of byte `b // 8`. Five zero metadata bytes signal an escape. Bytes 5 through 8 then contain the little-endian uint32 index of a row of eight original bit patterns.

## Measuring throughput

From the checkout, run `PYTHONPATH=. python scripts/bench_nfx_native.py cuda --k 4096 --n 4096 --rows 1 64 256 --variants --decimal-samples 16`. Select `cpu` or `hip` for the other backends. The script compares the packed forward and dense projection using the same inputs and bias. Effective GB/s estimates logical tensor bytes divided by time. Cache reuse and repeated loads can make this differ from measured DRAM traffic.
