# Rotation Hadamard device dispatch

QuaRot/SpinQuant rotation fuses a normalized Walsh-Hadamard transform into the
weights and re-applies the same transform to activations at calibration and
inference time. Two interchangeable implementations exist:

- `_FastHadamardTransform` wraps the native `fast_hadamard_transform` package or
  the GPT-QModel JIT `gptqmodel_hadamard` extension. Both register a **CUDA
  kernel only**; the C++ entry point is `TORCH_CHECK(x.is_cuda(), ...)`.
- `_TorchHadamardTransform` is a portable butterfly that runs on any
  device and is the numerical reference for the CUDA kernel.

The backend is a property of the tensor, not of the process. Choosing one at
import time (the old behaviour) meant that on any CUDA host with the extension
built, every CPU tensor was handed to a CUDA-only op. Rotation therefore failed
for CPU inference of a rotated checkpoint and for CPU-only quantization, and the
MPS path in `models/base.py` — which deliberately rotates on the CPU because MPS
lacks float64 — could not run at all.

## Checking the norm folds before writing weights

`fuse_layer_norms` resolves each normalization and its projection consumers.
A conservative bound covers normal folded weights without materializing an
extra full tensor. When the bound is inconclusive, the exact calculation
checks whether each result is finite in its storage dtype. All folds pass
before the output head is untied or any source weight is written.

```mermaid
flowchart TD
    A["Resolve every norm and projection in the declared plan"] --> B["_validate_norm_fold checks each source dtype"]
    B -->|Bound inconclusive| C["Evaluate exact wide fold and check the stored result"]
    C -->|Unrepresentable| X["Raise with weights and ties intact"]
    B -->|All folds fit| D["Untie the head if requested"]
    C -->|All folds fit| D
    D --> E["fuse_ln_linear and reset_ln"]
    style X fill:#fee2e2,stroke:#dc2626
```

Previously the fold wrote each narrowed result immediately, including
infinities created by the cast. Purely representable folds keep the same
weights and logits.

## Dispatch flow

`_transform_for` resolves the backend from `x.device.type` on every call.
Only the CUDA branch probes or loads accelerator extensions, so a first CPU
transform on a GPU host uses the portable implementation immediately.
`apply_exact_had_to_linear` keeps the weight on its own device, so the transform
it applies is the same one the activation path will pick later.

```mermaid
flowchart TD
    A["matmul_hadU_cuda(X, hadK, K)"] --> B["_hadamard_with_grad(x, scale)"]
    C["apply_exact_had_to_linear(module, had_dim, output)"] --> D["W_ = weight.data.float().to(weight.device)"]
    D --> B
    B --> E["_transform_for(x)"]
    E --> F{"x.device.type == 'cuda'"}
    F -->|"yes"| P["import_fast_hadamard_transform"]
    P --> G["fast_hadamard_transform.hadamard_transform<br/>native package or JIT gptqmodel_hadamard op"]
    F -->|"no: cpu, mps, xpu, meta"| H["_TorchHadamardTransform.hadamard_transform<br/>portable FP32 butterfly"]
    G --> I["Walsh forward"]
    H --> I
    I --> J{"x.requires_grad and grad enabled"}
    J -->|"yes"| K["_HadamardAutograd wraps the chosen forward<br/>backward stays portable FP64"]
    J -->|"no"| L["plain call"]
    style G fill:#e8f4ff,stroke:#3b82f6
    style H fill:#eafbe7,stroke:#22c55e
```

`_HadamardAutograd.backward` always differentiates through the portable FP64
butterfly, so a gradient path never depends on which forward backend ran.

## Building a random signed rotation

`random_hadamard_matrix` draws signs in the existing RNG order. It grows the
Walsh basis in its destination buffer. Mixed widths combine a smaller Walsh
basis and the existing transposed Hadamard factor directly into the final
matrix. The same square-root rounding determines each signed row's magnitude.

```mermaid
flowchart TD
    A["Draw row signs and compute normalization"] --> B{"Mixed factor?"}
    B -->|No| C["_walsh_basis fills the final matrix"]
    B -->|Yes| D["_walsh_basis fills the small basis"]
    D --> E["Write the factored product to the final matrix"]
    C --> F["Apply signed normalization by row"]
    E --> F
```

The previous setup materialized the signs as a dense FP64 diagonal, cloned
the diagonal for the butterfly, then copied the finished matrix to the
rotation device. The direct construction preserves the same matrix entries.

## Reusing the normalization scalar

`matmul_hadU_cuda` resolves the normalization once per width and default
floating dtype. The bounded host cache retains Python scalars and gives
pure and mixed widths the same square-root and reciprocal rounding as
the original launch path.

| Stage | Previous flow | Current flow |
| --- | --- | --- |
| Resolve normalization | Create a scalar tensor and take its square root and reciprocal on every forward | Compute the same scalar on the CPU on a cache miss |
| Warmed forward | Extract a scalar before dispatch | Pass the cached scalar for pure or mixed width |

```mermaid
flowchart TD
    A["matmul_hadU_cuda"] --> B["_online_hadamard_scale using width and default dtype"]
    B --> C{"Host scalar cached?"}
    C -->|Yes| E["_hadamard_with_grad"]
    C -->|No| D["Compute sqrt then reciprocal and retain the scalar"]
    D --> E
```

## Placement of the replay factor

A mixed-width source projection prepares its small signed Hadamard factor in
the source weight dtype. The calibration wrapper owns that factor as a
nonpersistent buffer. Device placement and offload restoration move it with
the projection before any replay forward.

```mermaid
flowchart TD
    A["rotate_mlp_output prepares had_K"] --> B["copy_hooked_linear_runtime registers had_K"]
    B --> C["Place or restore the replay projection and buffer"]
    C --> D["apply_online_hadamard consumes the on-device factor"]
```

Previously the wrapper kept the factor as a plain CPU attribute and every
mixed-width CUDA replay moved it again. The saved checkpoint inventory is
unchanged.

## Row-streamed Hadamard scratch

The portable widened butterfly and mixed-width online factor product keep
their full-plane formulation for decode-sized and differentiable calls.  Once
the operand plane exceeds 32 MiB on CPU or 64 MiB on CUDA for a mixed width,
or the portable FP16/BF16 work plane exceeds 32 MiB, rows stream through one
bounded tile into a preallocated output.  Every row keeps its exact summation
tree, the native repair kernel runs in place per tile, and the fallback FP64
recovery batches stay aligned with the previous full-plane row boundaries.

```mermaid
flowchart TD
    A["matmul_hadU_cuda or _TorchHadamardTransform"] --> B{"decode, grad, or plane below threshold?"}
    B -- "yes" --> C["full-plane formulation"]
    B -- "no" --> D["allocate output plane"]
    D --> E["row tile: 8 MiB CPU or 16 MiB CUDA mixed; 32 MiB portable work"]
    E --> F["transform and factor multiply into output slice"]
    F --> G["in-place native repair or aligned fallback tile"]
    G --> H{"more rows?"}
    H -- "yes" --> E
    H -- "no" --> I["return output"]
    C --> I
```

No backend or configuration selector changes.  The full lifecycle, before and
after table, benchmark numbers and kernel contract are in
[row-streamed Hadamard transforms](kernel-scratch-lifecycle.md#row-streamed-hadamard-transforms).

## Wide accumulation for range-risky Walsh inputs

| Stage | Before | After |
| --- | --- | --- |
| Portable CPU butterfly | BF16 and FP32 inputs accumulated in FP32 | Widen a range-risky CPU tensor to FP64 before the first sum |
| Native Walsh epilogue | Scale the FP32 coefficient regardless of its range | Recompute a nonfinite FP32 coefficient with a FP64 butterfly-order reduction |
| Output | Cast the normalized coefficient to the activation dtype | Cast after normalization, including results that truly overflow |

```mermaid
flowchart TD
    A["apply_online_hadamard"] --> B{"Backend"}
    B -- "Portable CPU" --> C{"Could the input exceed the FP32 sum bound?"}
    C -- Yes --> D["_TorchHadamardTransform uses FP64"]
    C -- No --> E["_TorchHadamardTransform uses its ordinary compute dtype"]
    B -- "Native Walsh CUDA" --> F["Run the existing FP32 butterfly"]
    F --> G{"FP32 coefficient is finite?"}
    G -- Yes --> H["Use the FP32 coefficient"]
    G -- No --> I["wide_walsh_coefficient recomputes it in FP64"]
    D --> J["Normalize and round to the activation dtype"]
    E --> J
    H --> J
    I --> J
```

CUDA recovery runs in the existing launch and takes no host scalar reads.
Routine rows keep their existing FP32 reduction. The slow path has logarithmic
per-output scratch and reads the source row again for each coefficient it
recomputes. It preserves mixed-magnitude rows by leaving source values at
their original magnitude before reduction.

### Mixed-width cancellation

A mixed transform first applies a Walsh butterfly inside each block, then
mixes the blocks using its small signed factor. The first result may exceed
the carrier's range even when some final coefficients cancel exactly. If a
mixed output is nonfinite, recover it from the original carrier and the full
factorized dot product with FP64 arithmetic, then round it once.

```mermaid
flowchart TD
    A["matmul_hadU_cuda applies the Walsh stage and small factor"] --> B{"Output coefficient finite?"}
    B -->|Yes| C["Keep the original coefficient"]
    B -->|No| D["Recover from original activation and factor in FP64"]
    D --> E["Round to the activation dtype"]
```

CUDA SM80+ scans outputs on the device in `cutlass_hadamard_repair` and repairs
only failed entries in place, allocating no tensor scratch. SM90+ uses
`cvt.rn.bf16.f64`; SM80/SM89 convert through FP32 with round-to-nearest-even
because the direct BF16 conversion is SM90-only. The non-native fallback
(CPU, ROCm, pre-SM80 or tracing) releases the transformed plane before repair
and streams FP64 recovery rows in `_REPAIR_TILE_ELEMENTS` tiles, skipping
finite CPU tiles and using one device-side scan on CUDA. The finite
coefficients and output dtype stay unchanged; see
[mixed Hadamard repair scratch](kernel-scratch-lifecycle.md#mixed-hadamard-repair-scratch).
This recovery can cost more when many outputs overflow, and the usual CUDA
path incurs one additional launch.

The native launcher (`gptqmodel_ext/hadamard/hadamard.cpp`) allocates only the
output plane. When a width is not vector-aligned it copies only the valid
columns into the padded output buffer and the kernel zero-fills the tail, so no
separate padded input staging survives the call. Row-strided views whose rows
are not vector-aligned take element-wise loads instead of faulting. See
[native fast Hadamard launcher staging](kernel-scratch-lifecycle.md#native-fast-hadamard-launcher-staging).

## Placement after packed checkpoint load

`_setup_rotation_online_had` derives the factor after packed placement. It
installs the nonpersistent buffer on the actual packed device, or on the
resolved execution device when the checkpoint payload is offloaded to meta.
The chosen model dtype determines the factor dtype. CUDA range recovery
launches on the result's CUDA ordinal and uses that ordinal's current stream.

```mermaid
flowchart TD
    A["Inspect the placed packed module"] --> B{"Checkpoint payload on meta?"}
    B -->|No| C["Use the runtime tensor device"]
    B -->|Yes| D["Resolve placement execution device"]
    C --> E["Install nonpersistent had_K before forward"]
    D --> E
    E --> F["Online rotation uses the projection's CUDA ordinal"]
```

The previous loader installed a CPU factor after placement. A pageable
transfer on every CUDA call also prevented graph capture.

## Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| Backend selection | `import_fast_hadamard_transform` picked `_FastHadamardTransform` once per process whenever `hadamard_available()` (`gptqmodel/quantization/rotation/hadamard_utils.py:245` on `main`) | `_transform_for` selects per call from `x.device.type` (`hadamard_utils.py:232`) |
| Forward call | `transform = fast_hadamard_transform.hadamard_transform` regardless of device (`hadamard_utils.py:226` on `main`) | same symbol, but resolved for the tensor's device inside `_hadamard_with_grad` (`hadamard_utils.py:244`) |
| Weight placement | `W_ = W_.float().cuda()` and `b_ = b_.float().cuda()` (`hadamard_utils.py:327,336` on `main`) | `W_ = W_.float().to(dev)`, `b_ = b_.float().to(dev)` where `dev = module.weight.device` (`hadamard_utils.py:345,354`) |
| Head-dim branch | called `fast_hadamard_transform.hadamard_transform` directly (`hadamard_utils.py:353,363,372` on `main`) | routes through `_hadamard_with_grad`, so it follows the same dispatch (`hadamard_utils.py:371,381,390`) |

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| CPU tensor on a CUDA host with the extension built | `NotImplementedError: Could not run 'gptqmodel_hadamard::fast_hadamard_transform' with arguments from the 'CPU' backend` | portable butterfly runs on the CPU |
| CPU-only host, rotation quantization | `RuntimeError: No CUDA GPUs are available` from the unconditional `.cuda()` | exact Hadamard fusion runs on the CPU |
| CUDA tensor | CUDA op (unchanged) | CUDA op (unchanged) |
| MPS weight routed to CPU by `models/base.py` | crash before the first transform | portable butterfly on the CPU |
| Half precision on a non-CUDA device | portable path, FP32 accumulate | unchanged |

No fallback silently downgrades a CUDA call: a CUDA tensor still uses the
accelerator backend, and only non-CUDA devices take the portable path.

## Measured behaviour

| Case | Before | After |
| --- | --- | --- |
| `apply_online_hadamard(cpu_tensor)` on a CUDA host, JIT extension built | `NotImplementedError` (CPU backend) | returns the tensor, `device=cpu` |
| `apply_exact_had_to_linear` on a CPU-only host (`CUDA_VISIBLE_DEVICES=`) | `RuntimeError: No CUDA GPUs are available` | weight stays on `cpu`, finite result |
| `apply_exact_had_to_linear` with a CUDA-only backend installed, CPU weight | weight forced to `cuda:0` for the transform | weight never leaves `cpu` |

Regression coverage lives in `tests/test_rotation_persistence.py`
(`test_online_hadamard_dispatches_on_the_tensor_device`,
`test_online_hadamard_still_uses_the_accelerator_on_cuda`,
`test_exact_hadamard_fuses_on_the_weight_device`,
`test_exact_hadamard_head_dim_uses_the_weight_device`).

## Bounded dense rotation and folded-Hadamard weights

`rotate_model` still computes each weight rotation in FP64 on the configured
rotation device and stores the result in the source dtype on the CPU, but it no
longer materializes the whole FP64 input and product. `_rotate_weight_tiles`
slices the independent output rows (for `W @ Q`) or output columns (for
`Q.T @ W`) into at most 32 MiB of FP64 tile storage. `fold_online_hadamard_weight`
likewise streams output columns through at most 8 MiB of FP32/FP64 work plane
for dense export and the Torch fallback. Both preserve the reduction axis and
the row-independent transform order.

```mermaid
flowchart TD
    A["rotate_embeddings, rotate_attn_inputs, rotate_attn_output, rotate_mlp_input, rotate_mlp_output, rotate_head"] --> B["_rotate_weight_tiles"]
    B --> C{"left (Q.T @ W)?"}
    C -- "yes" --> D["column tile <= 32 MiB FP64"]
    C -- "no" --> E["row tile <= 32 MiB FP64"]
    D --> F["matmul with Q on rotation device"]
    E --> F
    F --> G["cast tile to stored dtype on CPU"]
    G --> H["copy into preallocated output"]
    H --> I{"more tiles?"}
    I -- "yes" --> C
    I -- "no" --> J["assign weight data"]
    B -. "empty weight" .-> K["return empty CPU tensor"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class K failure
```

The detailed old/new flows, before/after table and measurements are in
[dense rotation and folded-Hadamard weight tiles](kernel-scratch-lifecycle.md#dense-rotation-and-folded-hadamard-weight-tiles).
The `fold_online_hadamard_weight` partial-width validation still raises before
writing any output column, and no work plane or dense weight copy is retained.

| Field | Value |
| --- | --- |
| Operation | Dense FP64 weight rotation `W @ Q` or `Q.T @ W`; folding an online Hadamard transform into a dense `[in, out]` weight |
| Regimes | Quantization-time model rotation (`rotate_model`); explicit dense export/dequantization and Torch fallback `effective_weight` |
| Dispatch domain | Unchanged: rotation device from the caller, FP64 `Q`, stored weight dtype on CPU; online-Hadamard backend selection unchanged |
| Layouts | Unchanged `[out, in]` linear weight and `[in, out]` folded weight; bias transforms remain vector operations |
| Numerics | FP16/BF16 bitwise equal to the full-plane formulation; FP32/FP64 within one GEMM accumulation rounding step (`<= 1e-6` for rotation, `<= 1e-5` for FP32 fold), verified against a full FP64/dense Walsh oracle |
| Determinism | Row/column tiles are independent; no cross-tile reduction, atomics or ordering change |
| Arch coverage | CPU x86-64 and NVIDIA RTX 5090 (sm_120) exercised; other CUDA architectures, ROCm and MPS not rerun here |
| Resources | 32 MiB rotation tile budget (two FP64 planes), 8 MiB fold work plane; no new cache or persistent tensor |
| Runtime contract | Quantization and dense-export helpers only; quantized inference forward unchanged; no env switch or monkeypatching |
| Selectability | No new backend/config field; existing rotation mode and `backend=` selections unchanged |

## Not in scope

`apply_exact_had_to_linear` rewrites `module.bias` at rank 2 when the bias is not
transformed (`had_dim=-1`, `output=False`). That shape rewrite predates this
change and is tracked separately; it is not a device-dispatch issue.

## Releasing the model-wide rotation matrix

`rotate_model` returns the transformed model and its FP64 rotation matrix.
The quantization caller keeps the model. The matrix has no consumer after the
rotation completes, so its reference ends before calibration starts.

```mermaid
flowchart TD
    A["rotate_model returns the model and Q"] --> B["BaseQModel.quantize keeps the model"]
    B --> C["Release the auxiliary Q reference"]
    C --> D["_quantize_with_calibration"]
```

Previously `BaseQModel.quantize` retained the matrix in a local binding through
calibration, search and packing. At width 8192 this held 512 MiB on the
rotation device.
