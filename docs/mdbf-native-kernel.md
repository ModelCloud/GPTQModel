# MDBF native CUDA and HIP kernel contract

`MDBFNativeLinear` accelerates `mdbf_v1` inference with handwritten CUDA and
HIP decode kernels for three accelerator targets:

| Architecture | Device | Native kernel |
| --- | --- | --- |
| NVIDIA SM89 | RTX 4090 | `gptqmodel_ext/mdbf_native/sm89.cu`, `sm89_ops.cpp` |
| NVIDIA SM120 | RTX 5090 | `gptqmodel_ext/mdbf_native/mdbf_native_sm120.cu` |
| AMD gfx1201 | Radeon AI PRO R9700 | `gptqmodel_ext/mdbf_native/mdbf_hip_gfx1201.hip` |

The packed sign and envelope buffers remain the only persistent weight
representation. Every decoded factor and projection intermediate is
per-call scratch released before the operator returns.

## Contract

| Field | Contract |
| --- | --- |
| Operation | For each packed path, decode `U` and `V` from sign bits and FP16 row/rank envelopes, compute `(X @ V) @ U.T`, sum paths in FP32, add FP32 bias once, and cast once to the activation dtype. |
| Regimes | Decode batches `M = 1..16` and prefill batches `M = 512..2048`, with no padding or dimension divisibility requirement. Measured on `N = K = 4096`, inner rank `3016`, target `1.5` BPW. |
| Dispatch domain | `METHOD.MDBF`, `FORMAT.MDBF`, `BACKEND.MDBF_NATIVE`, FP16/BF16/FP32 activation. Supported targets are NVIDIA SM89 and SM120 under CUDA, and AMD gfx1201 under ROCm. `BACKEND.AUTO` selects native when the target architecture matches and the JIT toolchain or prebuilt extension is available. |
| Layouts | Unchanged `mdbf_v1` sign masks, FP16 envelopes, optional FP32 bias, and output shape/dtype. |
| Numerics | SM89 and SM120 use fused decode/GEMV for small batches where validated, handwritten FP32 decode plus cuBLAS FP32 GEMMs for BF16/FP32 and fallback paths, and high/low FP16 factor decomposition with FP32 accumulation for range-safe FP16 prefill. gfx1201 uses handwritten FP32 decode plus ATen/rocBLAS FP32 GEMMs for BF16/FP32 and high/low FP16 decomposition for FP16. When the FP32 projection exceeds the finite FP16 range, the split emits zeros and a shared native kernel multiplies the original projection by the left factor decoded from its packed signs and envelopes in FP32. All paths add bias in FP32 and cast once. |
| Determinism | No persistent decoded-factor cache or cross-call factor buffers. The only memoized value is a scalar FP16 range verdict for unchanged checkpoint buffers. Repeated forwards are bitwise identical for fixed inputs. |
| Architecture coverage | Exact gates only: CUDA capability `(8, 9)` or `(12, 0)`, and ROCm `gfx1201`. No other GPU architecture is claimed. |
| Resources | Per-call decoded factors and intermediates are released as soon as their consuming stage finishes, before the next factor is allocated. On a `4096 x 4096`, 1.5 BPW projection with rank `3016`, an FP16 high/low factor pair is about 49 MiB. On SM120 an FP32 output is accumulated in place, and the epilogue reads and writes each element in the same thread. All transient scratch is released before the call returns. |
| Runtime contract | `no KERNEL_FEATURE.GRAPH_CAPTURE` and `CONSTRAINTS.compile_level = EAGER`. Forward enters `torch.cuda.device(x.device)` for multi-GPU correctness. Autograd-enabled calls fall back to the differentiable Torch reference. |
| Selectability | `BACKEND.MDBF_NATIVE` forces the native path; `BACKEND.MDBF_TRITON` forces Triton; `BACKEND.MDBF_TORCH` forces the portable reference. `BACKEND.AUTO` prefers native (`120`), then Triton (`110`), then Torch (`100`) when each passes validation. |

The native kernels decode signs and envelopes and, for small decode batches,
fuse the matrix-vector reduction. Dense prefill matrix products dispatch to
cuBLAS or ATen/rocBLAS so that their accumulation order matches the existing
Torch oracle. GPT-QModel keeps `ROCBLAS_USE_HIPBLASLT=0` for deterministic
quantization, which limits R9700 BF16/FP32 prefill performance.

The [FP16 projection range table](mdbf-triton-kernel.md#fp16-projection-range)
also applies to the native high/low paths. One native kernel chooses between
the FP16 split and the wide product, and initializes the accumulator on the
first path. The projection is released before decoding the left factor.

## Accuracy contract

All visible outputs are checked against an independent dense FP64 oracle.
FP16 and FP32 use `rtol=2e-3`, `atol=2e-3` directly. BF16 has only seven
explicit mantissa bits, so a single output ULP can exceed `2e-3` at larger
magnitudes. A BF16 result that differs from the correctly rounded oracle is
accepted only when it is exactly one adjacent BF16 value and the FP64 oracle
lies within 256 FP32 ULPs of the exact BF16 midpoint. This is implemented in
`tests/kernels/_mdbf_accuracy.py`; all other outputs must satisfy the original
`2e-3` gate.

The native tests cover:

- Independent decode oracles for envelope ranks one through five and odd
  dimensions, including high/low reconstruction.
- Independent dense FP64 forward oracles for FP16, BF16, and FP32, with empty,
  odd, small, and 512/2048-token batches.
- Multiple paths, no bias, leading dimensions, non-contiguous inputs, range
  fallback, dtype locks, differentiable fallback, repeated determinism, and
  absence of retained factor scratch.
- A synthetic projection whose decoded factors fit FP16 but whose activation
  product exceeds the FP16 range, for small and large batches and multiple
  paths, including small and large projections in the same row and batch.
- Profiler checks that the handwritten kernels execute without Triton decode
  kernels.
- End-to-end `GPTQModel.save` and `GPTQModel.load` through `BACKEND.AUTO`
  selects `MDBFNativeLinear` and matches the forced Torch reference on all
  three GPUs.

The CUDA/HIP suites passed on all three host GPUs:

| GPU | Native suite | Result |
| --- | --- | --- |
| RTX 4090 (SM89) | `test_mdbf_native_sm89.py`, `test_mdbf_native_linear.py` | 724 passed in the combined GPU run |
| RTX 5090 (SM120) | `test_mdbf_native_sm120.py`, `test_mdbf_native_linear.py` | 686 passed in the combined GPU run |
| Radeon AI PRO R9700 (gfx1201) | `test_mdbf_native_hip.py`, `test_mdbf_native_linear.py` | 676 passed in the combined GPU run |

The existing Triton contract remains covered separately; it passed on all
three GPUs after the same BF16 midpoint adjudication was applied.

## Performance protocol

All native benchmark scripts use the interleaved A/B harness in
`scripts/bench_ab.py`: both arms run in one process, arm order alternates,
each timed call synchronizes, and the A/A self-check establishes the noise
floor. Measurements use `N = K = 4096`, target `1.5` BPW, one path, envelope
rank two, inner rank `3016`, and a bias.

```sh
# RTX 4090
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_mdbf_native_sm89.py

# RTX 5090
CUDA_VISIBLE_DEVICES=4 python scripts/benchmark_mdbf_sm120.py

# Radeon AI PRO R9700 (ROCm environment)
python scripts/benchmark_mdbf_native_hip.py
```

Measured native/Triton speedup (above 1.00x means native is faster):

| GPU | Dtype | M=1 | M=4 | M=16 | M=512 | M=2048 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | FP16 | 2.12x | 2.17x | 1.16x | 1.09x | 1.13x |
| RTX 4090 | BF16 | 1.09x | 1.05x | 1.05x | 1.02x | 1.03x |
| RTX 4090 | FP32 | 1.28x | 1.51x | 1.02x | 1.02x | 1.01x |
| RTX 5090 | FP16 | 2.96x | 1.82x | 1.31x | 1.10x | 1.01x |
| RTX 5090 | BF16 | 1.21x | 1.13x | 1.13x | 1.01x | 1.01x |
| RTX 5090 | FP32 | 1.63x | 1.26x | 1.11x | 1.01x | 1.02x |
| R9700 | FP16 | 1.14x | 1.10x | 1.06x | 1.20x | 1.15x |
| R9700 | BF16 | 1.04x | 1.04x | 1.04x | 1.01x | 1.00x |
| R9700 | FP32 | 1.03x | 1.03x | 1.03x | 1.02x | 0.99x |

The RTX 5090 run also measured `M=8` and `M=9`: FP16 was `1.43x` and `1.42x`,
BF16 was `1.13x` and `1.13x`, and FP32 was `1.11x` and `1.12x`.

A/A noise floors were `3.0%` on RTX 4090, `3.0%` on RTX 5090, and `4.2%` on
R9700. Native is a clear improvement for every FP16 cell on all three GPUs.
On R9700, BF16 and FP32 are at parity within the measured noise floor except
for small decode batches, where the handwritten decode still removes a large
part of the eager reconstruction cost. On RTX 4090 and RTX 5090, native
decode wins are largest at `M=1..16`; prefill differences approach the noise
floor because both paths are dominated by dense GEMMs.

## Dispatch and fallback

`MDBFNativeLinear` declares `BACKEND.MDBF_NATIVE` and priority `120` for
`FORMAT.MDBF`. `MDBFTritonLinear` declares priority `110`, and the portable
`MDBFLinear` reference declares priority `100`. AUTO validates the exact
device architecture and toolchain before selecting native; on another CUDA
or ROCm GPU, or when no JIT toolchain/prebuilt extension is present, it falls
through to Triton and then Torch. CPU and MPS continue to use `MDBFLinear`.

The native JIT extensions are architecture-specific and compile on demand.
They use `TorchOpsJitExtension`, are included in `MANIFEST.in`, and do not
require Triton at runtime.
