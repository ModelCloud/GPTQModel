# MDBF Triton kernel contract

`MDBFTritonLinear` accelerates `mdbf_v1` inference on CUDA and ROCm without
changing the checkpoint layout. It is the fallback on CUDA and ROCm devices
without a validated native kernel; `MDBFNativeLinear` is preferred on RTX 4090
(SM89), RTX 5090 (SM120), and Radeon AI PRO R9700 (gfx1201). The portable
`MDBFLinear` implementation remains the reference and the CPU/MPS fallback.

## Contract

| Field | Contract |
| --- | --- |
| Operation | For each packed path, decode `U` and `V` from sign bits and FP16 row/rank envelopes, compute `(X @ V) @ U.T`, sum paths in FP32, add the FP32 bias once, and round to the activation dtype. |
| Regimes | Decode batches `M = 1..16` and prefill batches `M = 512..2048`. The kernel supports arbitrary positive `N`, `K`, envelope rank, and one or two paths that fit the MDBF payload budget. Measured on `N = K = 4096`, `r = 3016`, target `1.5` BPW. |
| Dispatch domain | `METHOD.MDBF`, `FORMAT.MDBF`, `BACKEND.MDBF_TRITON`, FP16/BF16/FP32 activation, CUDA or ROCm, Triton available. `BACKEND.AUTO` selects native first on SM89/SM120/gfx1201 and otherwise selects Triton. CPU, MPS, missing Triton, or explicit `BACKEND.MDBF_TORCH` uses `MDBFLinear`. No dimension divisibility or padding is required. |
| Layouts | Unchanged `mdbf_v1` buffers: packed low-bit-first sign masks and FP16 envelope buffers, plus optional FP32 bias. No repack or persistent decoded copy. Output follows the input's leading shape and dtype. |
| Numerics | FP32 activations, BF16 activations, and factors outside the FP16 range use a Triton FP32 decode and Torch FP32 matmuls. Decoded factors agree with `decode_factor` within `1e-6`. FP16 activations whose decoded envelopes are guaranteed to fit FP16 use high/low FP16 factors: `X @ (V_hi + V_lo)` with FP32 accumulation, then `(Z_hi + Z_lo) @ (U_hi + U_lo)^T` with the `low × low` term omitted. When any element of `Z = X @ V` exceeds the finite FP16 range, the split kernel instead multiplies the original FP32 projection by the packed left factor decoded in FP32. It emits zeros for that path so its FP16 products contribute zero. This preserves small projections in the same row or batch. All outputs are checked against independent dense oracles at `rtol=2e-3`, `atol=2e-3`. |
| Determinism | The decoder has no atomics or cross-program reductions. Matmul reduction order is fixed for a shape. Repeated forwards are bitwise identical in the contract test. |
| Architecture coverage | Executed on NVIDIA `sm_89` (RTX 4090), NVIDIA `sm_120` (RTX 5090), and AMD `gfx1201` (Radeon AI PRO R9700). No other architecture is claimed as tested. |
| Resources | The decoder uses a 1-D `BLOCK=1024` launch with four warps, no opt-in shared-memory carveout, and no persistent workspace. Per path, transient decode and intermediate storage is released before the next path. The FP16 high/low reconstruction uses `torch.addmm(..., out=..., out_dtype=torch.float32)` so the projections accumulate into the existing projected and output buffers instead of allocating another full FP32 product. The split helper computes its FP16-range verdict from the scalar infinity norm of the FP32 projection without materializing a projection-sized abs plane; see [MDBF Triton max-abs scan](kernel-scratch-lifecycle.md#mdbf-triton-max-abs-scan). For an `N x K` projection with inner rank `r` and `M` tokens, the peak transient factor/intermediate allocation is `max(4Kr + 4Mr, 8Mr, 4Nr + 4Mr)` bytes, in addition to the required `4MN`-byte FP32 output accumulator. On `4096 x 4096`, `r = 3016`, `M = 2048`, that transient tensor peak is about 74 MiB. |
| Runtime contract | `no KERNEL_FEATURE.GRAPH_CAPTURE` and `CONSTRAINTS.compile_level = EAGER`. Launches enter `torch.cuda.device(x.device)` for multi-GPU correctness. If autograd is active and an activation or bias requires gradients, forward falls back to the differentiable reference path. |
| Selectability | Force the reference with `backend=BACKEND.MDBF_TORCH`; force the native kernel with `backend=BACKEND.MDBF_NATIVE`; force the Triton fallback with `backend=BACKEND.MDBF_TRITON`. The legacy `BACKEND.TRITON` alias resolves to `MDBF_TRITON` for MDBF checkpoints. |

## Factor decode

The scalar and split decoders previously duplicated the sign extraction
and FP32 envelope reduction. One kernel now specializes at compile time for
the requested output layout. Both modes read each factor independently.

```mermaid
flowchart LR
    A[Packed sign and FP16 envelopes] --> B[Signed FP32 amplitude]
    B --> C{Output layout}
    C -->|Single| D[Cast to FP16 or FP32]
    C -->|Pair| E[FP16 high and FP16 residual]
```

## FP16 projection range

The split helper requires contiguous FP32 projection and accumulator matrices
with shapes `[M, rank]` and `[M, N]`, contiguous uint8 signs and contiguous FP16
envelopes on the same GPU. It checks these before writing the accumulator.

| Projection | Second product | Accumulation |
| --- | --- | --- |
| Previous path | Convert the FP32 projection to FP16 high and low parts directly. | A high part outside the finite FP16 range can produce `NaN` in the low part. |
| Within the FP16 range | Use the FP16 high and low parts and three GEMMs. | Add the products to the FP32 accumulator. |
| Outside the FP16 range | Use the original FP32 projection and decode the left factor inside the wide product. Supply zeros to the three FP16 GEMMs. | Add the wide product to the FP32 accumulator. |

The range decision stays on the current GPU stream. Each path contributes in
FP32, then the forward adds bias and rounds once to the input dtype.

The range verdict uses `torch.linalg.vector_norm(projection, ord=float("inf"))`
instead of a full `projection.abs()` temporary. NaN and `+/-inf` still take
the wide path, and the split pair remains bitwise identical. See the
[MDBF Triton max-abs scan scratch record](kernel-scratch-lifecycle.md#mdbf-triton-max-abs-scan).

## Accuracy checks

`tests/kernels/test_mdbf_triton_linear.py` checks:

- Triton decode against `decode_factor` for odd dimensions and envelope ranks
  one through three, including the FP16 high/low reconstruction.
- Forward results against an independent dense FP64 oracle for FP16, BF16,
  and FP32 activations, including empty, single-token, odd, and 512-token
  batches.
- A worst-case `1024 x 1024` synthetic projection where a single FP16 factor
  exceeds the `2e-3` tolerance, while the high/low path remains within it.
- A synthetic projection whose decoded factors fit FP16 but whose activation
  product exceeds the FP16 range, for small and large batches and multiple
  paths, including small and large projections in the same row and batch.
- Repeated-forward determinism, the forward dtype lock, differentiable
  fallback, range fallback for factors beyond FP16, backend selection, and
  absence of a retained decoded factor.
- Bounded live-storage peaks for the FP16 prefill path in
  `tests/kernels/test_mdbf_forward_scratch.py`.
- The split helper's scalar max-abs scan allocation bound and the
  split/wide boundary at zero, signed zero, FP16 maximum, finite overflow,
  `+/-inf` and NaN in `tests/kernels/test_mdbf_forward_scratch.py`.

On the synthetic `4096 x 4096` benchmark, the maximum observed error divided
by the `atol + rtol * |reference|` limit was `0.39` or less for FP16, and the
BF16/FP32 paths matched the Torch reference exactly at the output dtype.

## Performance protocol

Results use `scripts/bench_ab.py`: both arms run in one process, arm order
alternates for ten rounds, each timed call synchronizes, and the reported
noise floor is the larger IQR spread of the two arms. A/A self-checks measured
noise floors of 3.0% on RTX 4090, 3.0% on RTX 5090, and 7.3% on R9700.
Every table entry is an effect above its measured noise floor.

```sh
python scripts/benchmark_mdbf_triton.py \
  --rounds 10 --iters-decode 10 --iters-prefill 5 --warm-gpu-seconds 1.0
```

The CUDA runs selected GPU ordinals 0 (RTX 4090) and 4 (RTX 5090) through
`CUDA_VISIBLE_DEVICES`; the R9700 run used device 0 in the ROCm environment.

The layer shape is `N = K = 4096`, MDBF target `1.5` BPW, one path, envelope
rank two, giving inner rank `3016`, with a bias. Values are baseline/candidate
median latency in milliseconds and speedup.

| GPU | Dtype | M=1 | M=16 | M=512 | M=2048 |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 | FP16 | 1.155 / 0.209 (5.52x) | 1.179 / 0.236 (5.00x) | 1.685 / 0.632 (2.67x) | 3.330 / 2.010 (1.66x) |
| RTX 4090 | BF16 | 1.155 / 0.132 (8.75x) | 1.177 / 0.157 (7.48x) | 1.688 / 0.707 (2.39x) | 3.382 / 2.278 (1.48x) |
| RTX 4090 | FP32 | 1.152 / 0.126 (9.16x) | 1.173 / 0.151 (7.79x) | 1.681 / 0.693 (2.43x) | 3.333 / 2.233 (1.49x) |
| RTX 5090 | FP16 | 0.565 / 0.209 (2.71x) | 0.611 / 0.214 (2.86x) | 1.023 / 0.633 (1.62x) | 2.324 / 1.829 (1.27x) |
| RTX 5090 | BF16 | 0.568 / 0.115 (4.93x) | 0.615 / 0.187 (3.30x) | 1.019 / 0.580 (1.76x) | 2.317 / 1.875 (1.24x) |
| RTX 5090 | FP32 | 0.559 / 0.109 (5.13x) | 0.606 / 0.178 (3.40x) | 1.018 / 0.578 (1.76x) | 2.302 / 1.865 (1.23x) |
| R9700 | FP16 | 2.941 / 0.376 (7.82x) | 2.979 / 0.377 (7.90x) | 7.055 / 0.959 (7.36x) | 20.870 / 3.188 (6.55x) |
| R9700 | BF16 | 2.940 / 0.429 (6.86x) | 2.973 / 0.486 (6.12x) | 7.094 / 4.754 (1.49x) | 20.987 / 18.609 (1.13x) |
| R9700 | FP32 | 2.933 / 0.422 (6.96x) | 2.963 / 0.475 (6.24x) | 7.094 / 4.793 (1.48x) | 20.991 / 18.626 (1.13x) |

The R9700 BF16/FP32 prefill path remains dominated by FP32 GEMMs because
GPT-QModel sets `ROCBLAS_USE_HIPBLASLT=0` for deterministic quantization. It
still improves because factor reconstruction moved to Triton.
