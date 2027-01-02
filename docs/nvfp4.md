<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# NVFP4 weight-only quantization

NVFP4 stores each weight as a 4-bit E2M1 code, with one E4M3 block scale per
16 input columns and one FP32 per-tensor multiplier. GPT-QModel produces that
layout from a dense model with GPTQ's sequential error-feedback solve; the
block scale of every 16-column group is chosen by **Schur Replay**
([arXiv:2609.36654](https://arxiv.org/abs/2609.36654)) or by the max-scaled
baseline. Activations keep the model's dtype.

## E4M3 scale lookup

NVFP4 uses the nearest grid entry during scale initialization, replay
candidate selection, fallback rounding and scale encoding. The insertion
index now becomes the upper endpoint. Deriving the predecessor first keeps
both endpoints at the final entry for values above the grid. A strict
distance comparison preserves the lower endpoint on ties.

```mermaid
flowchart TD
    A[Find insertion indices] --> B[Before]
    B --> C[Allocate separate lower and upper endpoints]
    C --> D[Select while retaining indices and both distances]
    A --> E[After]
    E --> F[Derive lower endpoint and clamp both buffers in place]
    F --> G[Compare distances and release both distance buffers]
    G --> H[Select using the comparison mask]
```

### Scale encoding scratch

The 126 positive E4M3 entries fit in INT32 indices. For flat, same-dtype
scale encoding tiles, `index_select` gathers the endpoints into private
buffers. Each buffer becomes an absolute distance in place. Both distances
use the endpoint minus the input since absolute value removes the sign.
Mixed dtypes retain promoted arithmetic. Other users of the grid lookup
keep their INT64 indices.

```mermaid
flowchart TD
    A[Flat FP32 scale tile] --> B[Before]
    B --> C[INT64 endpoints and separate distance buffers]
    A --> D[After]
    D --> E[Gather with INT32 endpoints]
    E --> F[Reuse gathered values for absolute distances]
    C --> G[Compare distances and encode one-based bytes]
    F --> G
```

## E2M1 packing scratch

After calibrated replay, the packer maps magnitudes to eight bins. Asking
`searchsorted` for INT32 indices directly saves four bytes per element in the
active tile. Thresholds, NaN handling, sign bits and checkpoint layout stay
unchanged. The rounding helper keeps its existing index dtype by default.

```mermaid
flowchart LR
    A[Tile magnitudes] --> B[Before, INT64 bins]
    A --> C[After, INT32 bins]
    B --> D[Set NaN magnitudes to code zero]
    C --> D
    D --> E[Add sign bits and pack pairs]
```

## NVFP4 fallback rounding

The RTN fallback uses each FP32 reconstruction tile as temporary storage for
absolute values. After the lookup, the gather can overwrite those values.
Copying signs before releasing the normalized tile preserves negative zero
in the packed nibbles.

```mermaid
flowchart TD
    A[Normalize tile] --> B[Before]
    B --> C[Allocate magnitudes and find bins]
    C --> D[Gather levels and pack using normalized signs]
    A --> E[After]
    E --> F[Find bins using output tile for magnitudes]
    F --> G[Overwrite output with levels and copy signs]
    G --> H[Release normalized tile and encode from signed levels]
```

## What changed

GPT-QModel already decoded NVFP4 checkpoints written by ModelOpt/torchao
(`TorchFP4Linear`) and could quantize *activations* to NVFP4 for a GPTQ INT4
weight. Neither path could produce NVFP4 **weights**.

| Area | Before | After |
| --- | --- | --- |
| Weight format | INT4 affine (GPTQ) or MXFP4 (MACaQ); NVFP4 only loadable | `FORMAT.NVFP4` with E2M1 nibbles, E4M3 block scales, FP32 multiplier |
| Solver | — | GPTQ recursion with a per-group scale selector (`schur_replay` or `max`) |
| Checkpoint | — | GPT-QModel NVFP4 `weight` / `weight_scale` / `weight_scale_2` |
| Kernel | `TorchFP4Linear` (load-only) | `NVFP4Linear` packs, runs, and re-saves; fused W4A16 on accelerators, portable FP32 tile decoder elsewhere |
| Config | — | `NVFP4Config()` |

### Dense checkpoint export scale precision

The dense exporter previously combined the E4M3 local scale and global
multiplier in FP32 before multiplying by an E2M1 weight. A half-magnitude
weight can still fit when the intermediate scale product overflows.

```mermaid
flowchart LR
    A[Packed E2M1 and separate scales] --> B[Obtain local scale and global multiplier]
    B --> C{FP64 output or range-sensitive FP32 scale product?}
    C -->|Yes| D[Combine scales and multiply decoded E2M1 in FP64]
    C -->|No| E[Decode with the FP32 scale product]
    D --> F[Round once to the requested dense dtype]
    E --> F
```

The resume manifest identifies this conversion so an earlier export using
the narrower product is rebuilt.

## Quantization flow

```mermaid
flowchart TD
    A["QuantizeConfig method=nvfp4"] --> B["_resolve_quantize_config_class"]
    B --> C["NVFP4Config validates bits=4, group_size=16, desc_act=False"]
    C --> D["QuantizationRunPlan picks ProcessorStep.NVFP4"]
    D --> E["NVFP4Processor captures X^T X per device"]
    E --> S["NVFP4Task.adopt_hessian_from shares one read-only covariance per device"]
    S --> F["NVFP4Task.quantize"]
    F --> R{"Below configured fallback threshold?"}
    R -->|Yes| RTN["_quantize_rtn rounds each block; no Hessian solve"]
    RTN --> K
    R -->|No| T{"Shared capture?"}
    T -->|Yes| U["SharedHessianFactorCache looks up U by device and damping"]
    U -->|Miss| G["_damped_inverse_factor gives U = chol of inverse H"]
    U -->|Hit| H
    T -->|No| G
    G --> H["Per 16-column group: schur_replay_group"]
    H --> I["Compute conditional curvature from the upper factor and score replay candidates"]
    I --> J["GPTQ error feedback into the remaining columns"]
    J --> K["NVFP4QuantResult"]
    K --> N["Reconstructed weights for calibration replay"]
    K --> P["NVFP4PackedWeights"]
    P --> L["NVFP4Linear.pack"]
    L --> M["Checkpoint: weight, weight_scale, weight_scale_2"]
```

Cohort members used to clone the captured covariance on adoption. They now
hold one snapshot whose device copies are published on first use. Releasing
the leader's task leaves the snapshot available to other cohort members.

The selector never needs a second Hessian inverse: `U` is the same factor the
GPTQ recursion already uses, and each group's conditional curvature
`S_G = (U_GG^T U_GG)^-1` is computed from the upper-triangular `U_GG` once
per group. The `max` selector uses the same GPTQ recursion and skips the
conditional curvature calculation.

Previously each projection factored its own copy of a captured Hessian.
Projections in one shared-input capture cohort now reuse the read-only
factor when device and damping match. Low-sample fallback rounds each block
independently and computes its loss directly from squared residuals and source
weights. The factor cache is released when the cohort's tasks finish.

### GPTQ feedback for wide weight ranges

```mermaid
flowchart TD
    A["gptq_nvfp4_quantize"] --> B["_initialize_scale_grid reduces the largest block peak on device"]
    B --> C{"Peak above 2^16?"}
    C -->|Yes| D["Scale owned weights and block grid by a common power of two"]
    C -->|No| S["Obtain inverse Hessian factor"]
    D --> S
    S -->|Success| E["Run max or Schur GPTQ feedback"]
    S -->|Failure| V["Validate weight peak"]
    V -->|Non-finite| X["ValueError"]
    V -->|Finite| Y["Raise Hessian error"]
    E --> F["Encode selected scales in the feedback grid"]
    F --> G["Finalize: validate peak and restore physical scales and Schur scores"]
    G -->|Non-finite peak| X["ValueError"]
    G -->|Finite| H["NVFP4QuantResult"]
    classDef error fill:#fee,stroke:#a00
    class X,Y error
```

| Stage | Previous arithmetic | Current arithmetic |
| --- | --- | --- |
| Scale-grid initialization | Host scalar read of the largest block peak | Device-side peak reduction; validation is batched into the final scalar read |
| Error feedback | Physical weight units for every input | Power-of-two units for large magnitudes, physical units otherwise |
| Hessian factorization fails | The weight peak was already validated | Validate the peak before propagating the Hessian error |
| Checkpoint and replay | Use the physical block scales | Encode on the solver grid, then restore the physical block scales before replay |
| Schur diagnostics | Restore Hessian units | Restore both Hessian units and squared weight units |

The power of two keeps the FP32 inverse-factor division and subsequent feedback
multiplication away from overflow. The divisor stays on the device and is
exactly one for ordinary weights, so their arithmetic is unchanged. Both
selectors use the same weight units. The stored global multiplier follows the
original checkpoint formula.

## Load and save lifecycle

```mermaid
stateDiagram-v2
    [*] --> Dense
    Dense --> Calibrating: quantize starts
    Calibrating --> Packed: NVFP4Linear.pack
    Packed --> Packed: fused W4A16 GEMM on an accelerator
    Packed --> Packed: portable tile decode on CPU or FP32
    Packed --> Saved: save writes packed NVFP4 tensors
    Saved --> Packed: GPTQModel.load rebuilds the kernel
    Packed --> [*]
```

The saved method is `nvfp4`. GPT-QModel reads `weight_scale` as raw E4M3
bytes during inference, source materialization for requantization, and dense
export. ModelOpt exports typed FP8 scales and uses its own checkpoint
configuration. [ModelOpt exporter](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/export/unified_export_hf.py)

## Execution paths

For eager FP16/BF16 inference on NVIDIA SM89+ with NVRTC and default
launch settings, `NVFP4Linear.forward` prefers native CUDA through 16 rows,
or 17–32 rows with at most 8 MiB of packed weights. With Triton absent,
eligible CUDA calls also cover larger batches and weights. FP64 bias
uses the separate wide reduction.

The optional Triton W4A16 GEMM handles larger prefills and ROCm. Each K tile of
the packed weight is decoded inside the kernel, multiplied by the activation
tile with a BF16/FP16 `tl.dot`, accumulated in FP32, scaled by the
device-resident global scale, and rounded once after the bias add. The packed
weight never becomes a dense tensor. If the FP32 epilogue produces a
nonfinite value, the program recomputes that tile in FP64 through the bias
add. The retry stays on the device and reads the packed codes directly. An
FP64 stored bias selects an FP64 reduction and bias epilogue for that call, so
a cancelling bias keeps its low bits; the default FP16/BF16/FP32 bias keeps the
FP32 fast path.

```mermaid
flowchart TD
    A["NVFP4Linear.forward(x)"] --> B{"_fused_forward_available(x)"}
    B -->|yes| C["nvfp4_w4a16_linear"]
    C --> N{"Eligible native CUDA GEMM?"}
    N -->|yes| CU["CUDA packed W4A16 GEMM"] --> I
    N -->|no| D["_pick_tiles(rows, n, k)<br/>cached launch tiles"]
    D --> F64{"FP64 bias?"}
    F64 -->|yes| WB["CUDA wide reduction or Triton fallback<br/>FP64 reduction and bias"]
    F64 -->|no| E["_nvfp4_w4a16_kernel<br/>decode K tile, BF16/FP16 tl.dot, FP32 acc"]
    E --> F["Global scale and bias"]
    F --> J{"FP32 tile is finite"}
    J -->|yes| I
    J -->|no| W["_scaled_wide_tile repeats reduction and bias in FP64"]
    W --> I
    WB --> I
    B -->|"no: CPU, FP32, unsupported kernel, device mismatch, trainable operand in grad mode"| G["_wide_forward(x, bias)"]
    G --> H["_decode_tile per output tile<br/>FP32 or FP64 weight tile, torch.mm"]
    I["Round output once to x.dtype"]
    H --> I
    classDef fused fill:#e8f5e9,stroke:#2e7d32;
    classDef fallback fill:#fff4e6,stroke:#b26a00;
    class C,D,E,F,J,W,WB fused;
    class G,H fallback;
```

The two former Triton entry points for FP64 bias and range repair share
`gptqmodel_ext/fp8/nvfp4_wide.cu` on NVIDIA SM80+ with CUDA Python bindings
and NVRTC. This route works without Triton. ROCm and devices without native
support use the existing optional Triton GEMM's FP64 helper. Narrower biases follow the size limits above.

Each CUDA thread owns one output and consumes 16-column groups in order.
With an FP64 bias the entire dot, global scaling and bias addition use
FP64. With an FP32 output requiring repair, finite lanes return immediately.
The 64-thread blocks need no decoded weight scratch or shared memory.
The launch runs on the activation device's current stream, uses 64-bit
offsets, and has no atomic updates. The native launch stays outside compiler
traces. The same kernel handles one-row decode and multirow prefill.

On NVIDIA GB10, the native implementation beat the previous Triton launchers
in 12 alternating comparisons covering FP64 bias, finite FP32 output checks
and one nonfinite FP32 result. The A/A control was within 3% noise. With
M=1 and N=K=4096 the FP64-bias call fell from 4912.2 to 432.1 µs. Repairing
one invalid output fell from 727.8 to 415.2 µs. At M=N=512 and K=256 the
FP64-bias call fell from 1168.7 to 969.8 µs. The repair benchmarks exclude
the preceding FP32 multiplication.

The portable path keeps decoded weights in bounded output-channel tiles. If
the FP32 result after the bias is nonfinite, it re-decodes those tiles and
recomputes the product and bias in FP64 before the output cast. CUDA and ROCm
can dispatch this correction on the device through
`nvfp4_repair_portable_range`. A stored FP64 bias selects the FP64 tile path
for the whole reduction and bias add. For FP16 and BF16 output, the portable
path uses an FP32 round-to-odd intermediate so the final conversion gives
the same result as rounding the FP64 sum directly. CPU and other eager
executions check the FP32 result in Torch before retrying in FP64.

```mermaid
flowchart LR
    Input["_wide_forward"] --> Precision{"FP64 activation or bias?"}
    Precision -->|yes| Wide["_tiled_product in FP64"]
    Precision -->|no| Product["_tiled_product in FP32"]
    Product --> Dispatch{"Device correction available and no trainable operand in grad mode"}
    Dispatch -->|yes| Native["nvfp4_repair_portable_range checks and repairs tiles on device"]
    Dispatch -->|no| Finite{"Result after bias is finite"}
    Native --> Output["Round to input dtype"]
    Finite -->|yes| Output
    Finite -->|no| Wide
    Wide --> Narrow{"FP16 or BF16 output?"}
    Narrow -->|yes| Odd["_RoundFP64ToHalf"]
    Odd --> Output
    Narrow -->|no| Output
```

The previous forward had one path. It decoded an output-channel tile to FP32,
ran `torch.mm`, added the bias, and rounded; every call re-decoded the whole
layer and could not use the tensor cores.

```mermaid
flowchart LR
    A["NVFP4Linear.forward"] --> B["_wide_forward"]
    B --> C["_decode_tile<br/>packed nibbles to an FP32 weight tile"]
    C --> D["torch.mm in FP32"]
    D --> E["bias add and one cast"]
```

| Forward call | Selected path |
| --- | --- |
| FP16/BF16 activation, FP64 bias, NVIDIA SM80+ with CUDA Python bindings and NVRTC, no grad | Native CUDA wide reduction |
| Eligible eager FP16/BF16 on SM89+ with default launch settings and narrower bias or no bias | Native CUDA through 16 rows, through 32 rows for packed weights up to 8 MiB, or any size without Triton |
| Other FP16/BF16 calls with packed tensors and activation on one CUDA or ROCm device, Triton importable, no grad | `_fused_forward` → `nvfp4_w4a16_linear` with the corresponding precision |
| FP32 activation | `_wide_forward`, exact FP32 product (FP64 when the stored bias is FP64) and one rounding |
| CPU, `meta`, or a runtime without an eligible device kernel | `_wide_forward` |
| Activation and packed tensors on different devices | `_wide_forward` |
| Any differentiable operand requires grad under `torch.enable_grad` | `_wide_forward` |

`_needs_differentiable_forward(x)` is true when grad mode is enabled and any
of the activation `x`, `bias`, or `weight_scale_2` requires grad. Both the
fused dispatch and the device range-repair branch check that predicate. When
it is true, `_wide_forward` keeps the Torch graph and a nonfinite FP32 result
falls back to the FP64 Torch reduction instead of the repair kernel. Under
`no_grad` or inference mode the fused and repair kernels remain eligible.
An empty batch uses `empty_linear_output` with the trainable bias and scale,
so those operands receive zero gradients rather than leaving the graph.

The fused path is used by both `NVFP4Linear` and the Inkling 2 expert
projections that already called the shared scaled-WxA16 GEMM.

### MXFP8 scale range in packed experts

`Inkling2LoopPackedExpertLinear` calls `mxfp8_w8a16_linear` on supported
Triton devices. Previously the native path decoded E8M0 with the approximate
FP32 exponential and passed every reconstructed weight through the activation
dtype. The minimum E8M0 value was flushed to zero. Reconstruction could also
overflow or round a coefficient to zero before multiplying by the activation.
That range check now covers every supported activation dtype, and an
out-of-range tile skips the FP32 dot and is recomputed in FP64.
If the BF16 or FP32 dot and bias produce a nonfinite FP32 accumulator in a
valid output lane, the kernel also retries the tile in FP64. An exactly
decoded weight can still overflow during multiplication or accumulation,
before a later term or the bias brings the result back into range.

```mermaid
flowchart TD
    A["Inkling2LoopPackedExpertLinear.forward"] --> B["mxfp8_w8a16_linear"]
    B --> C["_mxfp8_w8a16_kernel scans the E8M0 scale bytes"]
    C --> D{"Tile has an exponent outside its activation dtype's exact range"}
    D -->|no| F["Use FP32 tensor-core accumulation and bias"]
    D -->|yes| E["_scaled_wide_tile recomputes packed products and bias in FP64"]
    E --> G["Round once to the output dtype"]
    F --> H{"BF16 or FP32 tile has a nonfinite result before output rounding"}
    H -->|yes| E
    H -->|no| G
    classDef exceptional fill:#fff4df,stroke:#b55d00,color:#2b1b03
    class E exceptional
```

E8M0 byte 0 encodes the exact value 2⁻¹²⁷. Byte 255 retains its NaN
meaning and takes the FP64 fallback so NaN propagates. The exact scale
intervals follow from the smallest nonzero E4M3 code (2⁻⁹), its largest finite
value (448), and each activation dtype's finite range:

| Activation dtype | Exact E8M0 byte range | Fallback trigger before the dot |
| --- | --- | --- |
| FP16 | 112 through 134 | Below 112, above 134, or NaN byte 255 |
| BF16 | 3 through 246 | Below 3, above 246, or NaN byte 255 |
| FP32 | 0 through 246 | Above 246 or NaN byte 255 |

The FP64 retry reads canonical packed bytes inside its tile and has no dense
weight or reduction buffer in device memory.

### Measured throughput

A 0.5B decoder in FP16, batch 1, 512-token prefill and 64-token greedy decode,
same harness for every row (`scripts/benchmark_nvfp4_throughput.py`; add
`--portable` for the Torch path):

| Device family | Dense decode tok/s | Fused NVFP4 decode tok/s | Dense prefill tok/s | Fused NVFP4 prefill tok/s |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA CUDA | 144.10 | 86.83 | 72,674.57 | 44,117.32 |
| AMD ROCm | 107.33 | 72.24 | 50,087.16 | 31,658.26 |

The same checkpoint on `origin/main`, which always used the Torch tile
decoder, measured with the same harness:

| Device family | Decode tok/s | Prefill tok/s |
| --- | ---: | ---: |
| NVIDIA CUDA | 28.10 | 11,925.29 |
| AMD ROCm | 11.70 | 4,909.96 |

| Device family | Decode speedup | Prefill speedup |
| --- | ---: | ---: |
| NVIDIA CUDA | 3.1x | 3.7x |
| AMD ROCm | 6.2x | 6.4x |

The absolute values move between runs; the `origin/main` to fused ratio is
the meaningful comparison.

### Apple Silicon MLX/Metal

`MlxNVFP4Linear` transfers the three packed checkpoint tensors unchanged.
The checkpoint's two-nibbles-per-byte storage is already the little-endian
prefix of MLX's eight-nibbles-per-`uint32` NVFP4 layout, so the weight is a
plain `uint8 -> uint32` reinterpretation. The per-tensor `weight_scale_2`
folds into the activation, and MLX's fused NVFP4 Metal matmul decodes each
E2M1 nibble and E4M3 block scale inside the kernel. A custom Metal GEMV and a
decoded-weight path remain as a fallback for MLX builds without the native
NVFP4 mode. The fallback decodes the inner weight in one call when it fits
72 Mi values (288 MB FP32) and tiles at 2048 rows otherwise, which takes a
`4096 x 14336` layer from 6.09 ms to 0.94 ms at 128 tokens and from 6.30 ms to
1.19 ms at 512.

On an M5 Ultra with a synthetic `K=N=4096` layer, FP32 activations, medians
of 20 warm forwards:

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.18 ms | 1.66 ms | **0.17 ms** | **10x** |
| 8 | 6.46 ms | 1.72 ms | **0.18 ms** | **9.4x** |
| 128 | 7.61 ms | 1.82 ms | **0.25 ms** | **7.2x** |

The one-token path matches the Torch FP32 reference at relative L2
`1.6e-7`. Wider batches use MLX's matrix units and stay at relative L2
`4.1e-4`. See [MLX runtime](mlx-runtime.md#nvfp4-linear-dispatch).

## End-to-end scores

Every row below was produced by the current solver (full conditional
curvature) with the scripts named in this section.

Two scripts score saved checkpoints: `scripts/benchmark_nvfp4_ppl.py` for
WikiText-2 perplexity and `scripts/benchmark_nvfp4_arc_easy.py` for ARC-Easy
accuracy. Both reload the checkpoint with `GPTQModel.load` before scoring, so
the pack/save/load path is included.

The perplexity protocol matches the INT4 comparison in #6063: 24 x 2048
calibration windows from the WikiText-2 train split, 32768 evaluation tokens
from the test split in 2048-token windows, and the same tokenizer for every
row. GPTQ uses `group_size=128`; NVFP4 uses its fixed block of 16. Lower is
better.

| Model | dtype | FP16/BF16 | GPTQ g128 | NVFP4 max | NVFP4 Schur | Quant s (GPTQ / max / Schur) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | fp16 | 14.7108 | 18.8363 | 17.2005 | **16.4614** | 42.8 / 85.2 / 147.1 |
| Qwen2.5-0.5B-Instruct | fp16 | 13.7697 | 14.9897 | 14.5516 | **14.2146** | 23.0 / 168.3 / 234.6 |
| Llama-3.2-1B-Instruct | bf16 | 13.7819 | — | 14.9419 | **14.4305** | — / 191.9 / 344.1 |

The dense and GPTQ rows reproduce the values reported in #6063
(14.711 / 18.836 and 13.770 / 14.990), so the harness is directly comparable.
Schur Replay lowers perplexity by 4.3% / 2.3% / 3.4% versus max-scaled NVFP4
and by 12.6% / 5.2% versus GPTQ on the first two models. The Llama-3.2-1B
GPTQ row is omitted because the INT4 baseline for that checkpoint is
pathological in this build (39.2 in fp16, 45.4 in bf16, against 13.78 dense);
it does not involve the NVFP4 path.

ARC-Easy (Qwen2.5-0.5B-Instruct, 400 test questions, fixed prompt):

| Config | acc | acc_norm |
| --- | ---: | ---: |
| dense | 0.6275 | 0.5950 |
| GPTQ g128 | 0.5775 | 0.5500 |
| NVFP4 max | 0.6250 | 0.6150 |
| NVFP4 Schur | 0.6175 | 0.5750 |

At 400 samples the one-sigma binomial noise is about 2.4 points, so both
NVFP4 rows are within noise of dense, and the max-versus-Schur gaps
(0.8 points on `acc`, 4 points on `acc_norm`) stay inside two sigma. The
perplexity gap is the stronger signal.

Schur Replay costs about 1.4-1.8x the max-scaled solve in these single-process
runs. That is the portable Torch path, not a tuned kernel; the absolute times
include calibration, packing and saving and vary with host load, so the ratio
is the meaningful part.

## Quantization performance

The solver is launch-bound: every input column is one sequential GPTQ step,
and Schur Replay additionally replays the candidate scales for each 16-column
group. The portable Torch path therefore spends most of its time in small
tensor operations, not arithmetic.

After all groups commit their E2M1 units, finalization records the packed
codes and rescales the private replay buffer in place.

```mermaid
flowchart LR
    A["Before: replay units"] --> B["Record E2M1 codes"]
    A --> C["Multiply block scales into a separate FP32 output"]
    D["Now: replay units"] --> E["Record E2M1 codes"]
    E --> F["Multiply block scales in the replay buffer"]
    F --> G["Return the replay buffer as the FP32 output"]
```

`NVFP4Config.half_window` (default 4) sets the candidate window: the incoming
max-scaled value plus `2 * half_window + 1` proposal-centered E4M3 grid
points, so `candidates = 2 * half_window + 2` (10 at the default). The solver
replays each group as a transient `rows x candidates x 16` FP32 tensor and
walks the 16 columns sequentially because each column's GPTQ error feedback
feeds the next; the column loop is the algorithm, not launch overhead that can
be vectorized away. Both the configured path and the public solver functions
bound `half_window` to `0..32`, which caps a group at 66 candidates (about
6.6x the default replay tensor) and keeps the transient memory proportional to
`rows x candidates x 16` rather than open-ended.

The fixed-code proposal normalizes each weight row before reducing its
numerator and restores the physical scale after division. This keeps a
finite scale proposal from overflowing its FP32 intermediate.

```mermaid
flowchart LR
    A["Before: reduce the physical numerator"] --> B["Divide by the curvature-weighted code energy"]
    C["Now: normalize each weight row"] --> D["Reduce and divide in normalized units"]
    D --> E["Restore the weight units before choosing the scale window"]
```

Three changes remove the largest per-step overheads without changing the
discrete payload:

* The E2M1 level, midpoint, tie-code and E4M3 grid tables are cached per
  device and dtype. Rebuilding them with `new_tensor` issued a synchronous
  host-to-device copy on every call.
* One midpoint bucket lookup now produces both the E2M1 code and its value,
  replacing the adjacent-level gather and the duplicate `searchsorted`.
* The commit loop stores the rounded unit value and derives the packed codes
  once from the completed matrix; per-group score diagnostics stay on the
  device until the final read.

`scripts/benchmark_nvfp4_quantize.py` times the current solver on synthetic
weights and a positive-definite Hessian. The before column comes from running
the pre-change solver interleaved with the current one on the same tensors,
so both see the same clock state. Median of 10 runs after 3 warmup pairs on
one CUDA host:

| Shape (out x in) | Selector | Before (ms) | After (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| 896 x 896 | `max` | 311.1 | 76.3 | 4.1x |
| 896 x 896 | `schur_replay` | 601.5 | 207.6 | 2.9x |
| 4864 x 896 | `max` | 313.9 | 76.7 | 4.1x |
| 4864 x 896 | `schur_replay` | 605.5 | 208.2 | 2.9x |
| 896 x 4864 | `max` | 1894.8 | 444.0 | 4.3x |
| 896 x 4864 | `schur_replay` | 3556.5 | 1164.4 | 3.1x |

The GPTQ solver bounds its transient planes without changing a single output
bit.  It reuses the FP32 work plane for the rounded E2M1 units and the
returned reconstruction, tiles the rank-1 feedback product, the E2M1 and
E4M3 code passes and the scale-grid initialization, and rebuilds the
symmetrized Hessian plane per damping attempt so the Cholesky factor, inverse
and upper transform never stack.  The old solver peaked at 1227 MiB on a
14336 x 4096 projection; the bounded solver peaks at 366 MiB (`max`) or
383 MiB (`schur_replay`) with the same bitwise output.  The 4864 x 896
decode-shaped projection drops from 89.6 MiB to 38.4 MiB.  See
[NVFP4 GPTQ solver scratch](kernel-scratch-lifecycle.md#nvfp4-gptq-solver-scratch)
for the lifetime diagrams, per-shape table and benchmark command.

The remaining cost is the one-step-per-column commit and replay loop. A fused
GPTQ block kernel can replace those launches later; the checkpoint and the
selected scales are unchanged by this optimization.

The calibration loss uses the captured Hessian and evaluates the replay
error and source energy in FP64. Each output row contributes independently,
so the diagnostic keeps one 256-row panel of projection scratch at a time.

```mermaid
flowchart LR
    A["Before: replay, source, and captured Hessian"] --> B["Widen both full projections and reduce"]
    C["Now: replay, source, and captured Hessian"] --> D["Widen one 256-row panel at a time"]
    D --> E["Accumulate both FP64 quadratic forms"]
```

## Failure contracts

* `desc_act=True` is rejected: the block scale covers 16 consecutive input
  columns, and a global activation-order permutation would break the
  checkpoint layout. `static_groups` is not offered for the same reason.
* The format fixes `group_size=16` and `bits=4`. A group size of `-1` selects
  the format's fixed block width.
* `half_window` must be an integer from 0 to 32, inclusive. `NVFP4Config` and
  the public solver functions raise `ValueError` for invalid values.
* `in_features` must be divisible by 16.
* The LM head is not quantized.
* Load the checkpoint through `GPTQModel.load`. The writer warns about
  unsupported loading through plain Transformers.
* With fallback enabled and triggered, a layer uses max-scaled RTN under an
  identity metric.

## Storage contract

The quantizer derives one effective E4M3 grid from the validated global scale.
Initial block scales, Schur replay candidates, and final scale codes use that
same grid. The public scale conversion helpers validate their own inputs.

```mermaid
flowchart LR
    A["Before: global scale"] --> B["Build grid for initialization"]
    A --> C["Build grid for replay"]
    A --> D["Build grid for encoding"]
    E["Now: validated global scale"] --> F["Build one scale grid"]
    F --> G["Initialize, replay, and encode"]
```

The module keeps only packed storage: `weight` is `uint8 [out, in/2]`,
`weight_scale` is `uint8 [out, in/16]`, and `weight_scale_2` is a scalar.
The fused forward decodes one K tile inside the GEMM and never materializes
the layer; the portable forward decodes output-channel tiles to FP32 (FP64
when the stored bias is FP64), multiplies, adds the bias, and rounds once to
the activation dtype. No decoded weight survives either call.

## Extension points

The portable Torch forward remains the correctness reference on every
supported family (CPU, NVIDIA CUDA, AMD ROCm) and the only path for FP32.
The fused Triton GEMM covers FP16/BF16 on both accelerator families without
`tl.dot_scaled`, CUTLASS or a scale permutation, so the same packed layout
serves every device. A native CUDA/HIP kernel or a different tile policy can
be added behind `nvfp4_w4a16_linear` as long as it keeps the packed storage
and the forward-dtype contract.

### Resuming Hessian capture

Previously, materializing a covariance cleared the pending partials, and later
materialization started from zero even when the task still had a snapshot and
its sample count. This could also affect a cohort follower that resumed
capture after adopting a leader's covariance.

```mermaid
flowchart LR
    A[New calibration batches] --> B[Accumulate per-device partials]
    C[Prior covariance snapshot] --> D[Copy to target device when present]
    B --> E[Merge on target device]
    D --> E
    E --> F[Publish updated snapshot]
```

The copy preserves an earlier snapshot for any other task using it. The
first merge still starts from zero, and an idle task returns its existing
snapshot.

### Processor replay and EoRA staging

`NVFP4Processor` consumes the solver's FP32 reconstruction plane in bounded
row chunks.  It casts the replay weight directly into the module's existing
weight storage (transposing `Conv1D` chunks in place), accumulates the EoRA
`w - wq` difference in one preallocated FP32 plane from the old values in the
same pass, and releases the solver's FP32 plane before moving the packed
payload to CPU.  The replay weight is shared with `state["wq"]` on the device
and moved to CPU once by EoRA or `submodule_finalize`, after the EoRA
difference is released.

| Mechanism | Before | After |
| --- | --- | --- |
| Replay cast and layout | Full target-dtype cast plus a full `Conv1D` transpose copy | Bounded row-chunk cast into the module weight storage; in-place transposed writes |
| EoRA difference | Two full FP32 casts plus a full subtraction plane | One preallocated FP32 plane filled by row chunks |
| Solver plane lifetime | FP32 `result.weight` live through payload transfer | Released after replay staging, before packed payload moves to CPU |
| Replay staging | Full CPU copy beside the device replay | Shared device storage; one CPU move at finalize or in EoRA |

At 2048 x 2048 FP16 on an RTX 4090 the processor peak drops from 56.0 MiB to
20.0 MiB and the staging pass from 752.6 us to 256.1 us (6 alternating rounds,
3.0% noise floor); on an RTX 5090 it moves 754.4 us to 257.1 us with the same
20.0 MiB peak.  See
[NVFP4 processor replay and EoRA diff scratch](kernel-scratch-lifecycle.md#nvfp4-processor-replay-and-eora-diff-scratch)
for the diagrams, CPU row and limitations.
