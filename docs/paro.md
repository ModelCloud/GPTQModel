# Paro

## Rotation identity lifecycle

`ParoLinear` can skip activation rotation when both rotation buffers
describe the identity transform. The decision is derived from `theta` and
`channel_scales` when `clear_weight_cache()` invalidates runtime state. The
same method runs after `post_init()`, a state-dict load, and a module move.
Call it after manually changing rotation buffers, including tensors
created under `torch.inference_mode()` whose version cannot be tracked.

```mermaid
flowchart TD
    P["AwqTorchLinear.post_init() or train()"] --> A
    Q["BaseQuantLinear._load_from_state_dict()"] --> A
    R["BaseQuantLinear._apply() for module moves"] --> A
    S["Explicit cache clear after buffer mutation"] --> A
    A["ParoLinear.clear_weight_cache()"] --> B["AwqTorchLinear.clear_weight_cache()"]
    B --> C["_clear_rotation_runtime_cache()"]
    C --> D{"theta or channel_scales on meta?"}
    D -- "Yes" --> E["Set _rotation_identity to false"]
    E --> X["Meta storage cannot run forward"]
    X --> H["Materialized load or move calls clear_weight_cache() again"]
    H --> A
    D -- "No" --> F["is_identity_rotation(theta, channel_scales)"]
    F --> G["Store _rotation_identity"]
    G --> I["ParoLinear.forward() calls _rotate_inputs()"]
    I --> J{"_rotation_identity and no enabled gradient needs the rotation operands?"}
    J -- "Yes" --> K["Use input unchanged"]
    J -- "No" --> L["Apply Paro rotation"]
    K --> M["AWQ packed matmul"]
    L --> M
    classDef blocked fill:#fce8e6,stroke:#a33,color:#111
    class E,X blocked
```

| Entry point | Previous mechanism | Current mechanism |
| --- | --- | --- |
| `post_init()` | `paro.py:162-166` recalculated `_rotation_identity` after the AWQ cache clear | Inherited AWQ `post_init()` calls `ParoLinear.clear_weight_cache()`, which recalculates it |
| Explicit cache clear | `paro.py:168-171` dropped runtime tensors but left the old identity decision | `clear_weight_cache()` drops those tensors and recalculates from current rotation buffers |
| State-dict load or module move | `qlinear/__init__.py:319-337` called the same clear hook, so the old decision survived changed buffers | The clear hook refreshes the decision; meta storage conservatively disables the shortcut until materialized |

The decision is a boolean, not a dense weight cache. The packed AWQ weights
remain the only persistent weight representation. The CPU dense fallback still
dequantizes a temporary weight for its current forward.

Introduced in [PR #3744](https://github.com/ModelCloud/GPTQModel/pull/3744).

The shortcut is a value shortcut only: the identity still has nonzero
derivatives for `theta` and `channel_scales`, so `_rotate_inputs()` returns
the input unchanged only when `_rotation_parameters_need_grad()` is false
(grad mode is off, or both rotation buffers are frozen). A trainable
identity rotation therefore takes the autograd path instead of silently
dropping those gradients (issue #5419).

## Activation Checkpointing

`ParoConfig.opt_gradient_checkpointing` controls activation checkpointing during Paro's train-style optimization stages.

- `opt_scope="layer"` defaults to `opt_gradient_checkpointing=True`
- `opt_scope="module"` defaults to `opt_gradient_checkpointing=False`
- `opt_scope="compute_block"` defaults to `opt_gradient_checkpointing=False`

Current internal benchmarks have only shown a clear resource-usage benefit for `layer` scope. `module` and `compute_block` support the toggle, but they are not enabled by default because we have not yet measured a consistent memory win there.

## ROCm quantization determinism

Paro derives per-module seeds from `opt_seed`, so a fixed seed is expected
to produce the same checkpoint. CUDA runs are bitwise-identical after
[PR #4499](https://github.com/ModelCloud/GPTQModel/pull/4499) made the fused
rotation gradient independent of the launch plan.

ROCm needed a separate fix. Paro accumulates no Hessian, so it used to
keep hipBLASLt, which selects GEMM kernels per process. Two Qwen2.5-0.5B runs
with the same seed and calibration produced PPL `21.26` and `21.44`. The
quantization run plan now treats `ProcessorStep.PARO` like the Hessian builders
in `_needs_deterministic_hessian` (`gptqmodel/models/base.py`), so
`quant_blas_backend(deterministic=True)` pins rocBLAS for the whole run. Two
runs with rocBLAS pinned produced bitwise-identical checkpoints (issue #4460).

The trade-off is accepted: rocBLAS is deterministic but its fp16/bf16 GEMMs are
slower than hipBLASLt (8-14x on gfx1201 for the shapes in
[ROCm default environment](rocm-default-environment.md)). Deterministic
checkpoints are the product contract, so Paro pays that cost. The
documented reproducibility opt-out remains
`KernelConfig(rocm_quant_blas="hipblaslt")`.

The fused-rotation autotune timing knobs are internal C++ constants now; they
are no longer read from `GPTQMODEL_PARO_ROTATE_AUTOTUNE_*` environment
variables. `KernelConfig.paro_rotate_autotune`,
`KernelConfig.paro_rotate_cta_m` and `KernelConfig.paro_rotate_row_pad`
are the only controls.

| Test | Invariant |
| --- | --- |
| `test_paro_selects_the_deterministic_pin_on_mocked_rocm` | A `ProcessorStep.PARO` run plan selects the rocBLAS pin on a mocked ROCm platform |
| `test_paro_has_no_environment_variable_reads` | The Paro extension sources contain no `GPTQMODEL_PARO_*` environment reads |

## Triton bias epilogue

Paro Triton decode and prefill kernels accumulate quantized products in
FP32 when a bias is present, add the bias in that accumulator, and cast once to
the activation dtype. This preserves a finite FP16 result when the unbiased
intermediate exceeds the FP16 range. The dense plan uses
`matmul_fp32_reduce` for the same NVIDIA CUDA contract. A differentiable
rotated input or trainable bias uses the dense plan so autograd can return
its gradient. An unbiased fused call
keeps its existing accumulation setting, while a biased call uses FP32
accumulation even when `KernelConfig(fp32_accum=False)`. On NVIDIA CUDA, the dense plan
keeps the stored bias precision until the FP32 epilogue instead of casting it
to the activation dtype first.

```mermaid
flowchart TD
    A["ParoTritonLinear.forward"] --> B["_select_plan"]
    B --> C{"_needs_dense_autograd(rotated)?"}
    C -- "Yes" --> D["Return dense plan"]
    C -- "No" --> E["Choose default or measured plan"]
    D --> F["_run_plan"]
    E --> F
    F --> G{"Selected plan"}
    G -- "Dense" --> H["_forward_triton_dense via matmul_fp32_reduce"]
    G -- "Decode or prefill fused" --> I{"Bias present?"}
    I -- "No" --> J["Existing GEMM accumulation and output store"]
    I -- "Yes" --> K{"Bias is floating [N] on input device?"}
    K -- "No" --> L["Raise ValueError before launch"]
    K -- "Yes" --> M["FP32 GEMM accumulator plus bias"]
    M --> N["Cast once to activation dtype"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class L failure
```

| Path | Previous mechanism | Current mechanism |
| --- | --- | --- |
| Fused decode and prefill | `gemm.py:308` cast the GEMM result to FP16/BF16; `paro_triton.py:143-152` added bias afterward | The Triton kernel adds bias to its FP32 accumulator before its output store |
| Dense fallback | `paro_triton.py:136-138` rounded the matmul before bias and cast the stored bias to the activation dtype | `matmul_fp32_reduce` adds the stored bias in FP32 before NVIDIA CUDA output rounding |
| Differentiable input or bias | Fused output had no input gradient; separate post-kernel addition provided only a bias gradient | `_select_plan` chooses the differentiable dense wide path; `_run_plan` also guards direct calls |

On an NVIDIA GB10 (SM 12.1), a packed all-ones weight with 128 FP16 inputs of
`516` and a bias of `-1024` returned `inf` from both prior fused paths; an
independent FP32 Torch oracle and the corrected paths return `65024`. With
BF16 inputs of 127 ones plus `1.25`, and a bias of `-0.5`, the prior paths
returned `127.5`; the oracle and corrected paths return `128`. Tests cover
both dtypes, decode and prefill, the dense fallback, the unchanged unbiased
call, a noncontiguous bias, exact output against an independent packed-code
Torch oracle, malformed-bias rejection, mixed bias and activation dtypes, and
exact input and bias gradients. The CUDA wide reduction does not change
ROCm dense-path arithmetic; the fused ROCm bias path was not measured here.

For resident FP16 inputs with K=N=1024, five warmups and the median of five
runs of twenty calls with CUDA synchronization gave these per-forward results.
The prior behavior was reproduced by a bias-free kernel call followed by a
separate addition. Peak allocator delta includes the output allocations.

| Rows | Prior post-kernel bias | Fused bias |
| --- | --- | --- |
| 1 | 0.063 ms; 4 KiB peak | 0.055 ms; 2 KiB peak |
| 16 | 0.064 ms; 64 KiB peak | 0.056 ms; 32 KiB peak |

The Triton bias epilogue was introduced by [PR #3657](https://github.com/ModelCloud/GPTQModel/pull/3657).

### Dense dequantization output dtype

`gptqmodel.quantization.paro.modules.dequant.paro_dequantize` expands AWQ
words directly on NVIDIA SM80+ with NVRTC. Each warp decodes 256 columns
and reuses the scales and zero points across two rows. The standalone CUDA
decoder requires no Triton import. The fused GEMM remains a Triton operation.
ROCm, compiled graphs and devices without the CUDA decoder retain the Triton
dequantizer. For 16-bit outputs above 16,777,216 elements, Triton remains
preferred when installed because CUDA did not consistently improve latency
on GB10.

`paro_dequantize` accepts an optional output `dtype`. When a
checkpoint stores FP32 scales while the activation is FP16 or BF16, the dense
plan now asks the kernel to write the activation dtype directly.  The kernel
still evaluates the affine decode in registers and casts once at the store, so
this is bitwise identical to materializing the FP32 weight and casting it
afterward, without keeping both full-width weights alive.  Other
scale/activation mismatches keep the historical rounding order by decoding into
one target-dtype weight buffer in 32 MiB column tiles, so the source-dtype and
target-dtype full weights never coexist.  `paro_dequantize` also accepts
an eight-column-aligned `col_start`/`col_stop` range and decodes only that
output-column tile directly from the full packed operands.

## Transient allocation bounds

Paro inference keeps only packed weights, scales, zero points and rotation
buffers resident.  The remaining allocations are call-local:

```mermaid
flowchart TD
    A["ParoLinear.forward"] --> B{"Native CUDA path?"}
    B -- "No" --> D["_forward_dense -> _dense_matmul_for_dtype"]
    B -- "Yes" --> C{"rows >= dense crossover?"}
    C -- "No" --> N["Native split-K GEMM"]
    C -- "Yes" --> P["_forward_dense_batch"]
    N --> N1["FP32 result"]
    N1 --> N2["in-place FP32 bias add"]
    N2 --> N3["cast once to activation dtype"]
    P --> P1{"Weight > 64 MiB and rows tileable?"}
    P1 -- "No" --> P2["dequantize weight at activation dtype"]
    P2 --> P3["row-chunked torch.mm out_dtype=float32, release weight"]
    P3 --> P4["in-place FP32 bias add, cast once"]
    P1 -- "Yes" --> P5["for each output-column tile"]
    P5 --> P6["dequantize tile, row-chunked mm, bias slice, copy into output"]
    D --> D1{"Grad required?"}
    D1 -- "Yes" --> D2["linear_wide_bias autograd path"]
    D1 -- "No" --> D3{"FP32 weight > 64 MiB and rows tileable?"}
    D3 -- "No" --> D4["dequantize full compute-dtype weight, mm, release, bias add, cast"]
    D3 -- "Yes" --> D5["for each output-column tile: dequantize, row-chunked mm, bias slice, copy"]
```

| Path | Old transient peak | Current transient peak |
| --- | --- | --- |
| `_forward_dense_batch` (FP16/BF16 prefill) | Dequantized weight + FP32 matmul result + a second FP32 result for the bias add | Dequantized weight + one FP32 result; the weight is released before the in-place bias add and final cast |
| Dense fallback above 64 MiB reconstructed weight | Full FP32 or activation-dtype reconstructed weight live during the whole matmul | Output-column tile at a time; each tile is released after its matmul and bias add; see [Paro dense fallback weight tiles](kernel-scratch-lifecycle.md#paro-dense-fallback-weight-tiles) |
| Native AWQ bias epilogue | FP32 split-K result + a second FP32 result for the bias add | One FP32 result, bias added in place before the activation-dtype cast |
| Dense fallback (`_dense_matmul_for_dtype`, inference) | FP32 reconstructed weight held through the bias add and cast | FP32 reconstructed weight released after the matmul; bias added in place into the FP32 result; training keeps the autograd `linear_wide_bias` path |
| Triton dense plan with FP32 scales | Full FP32 weight, then a full FP16/BF16 copy | Kernel writes the activation dtype directly; 64 MiB decode tiles and 32 MiB prefill tiles above 64 MiB |
| Triton dense plan with FP16 scales and BF16 activation | Full source-dtype weight, then a full target-dtype copy | Direct BF16 decode into one tile; source and target tiles never coexist |
| Triton dense plan with other dtype mismatch | Full source-dtype weight, then a full target-dtype copy | 32 MiB source-dtype decode tiles stream into one target-dtype buffer |
| Wide row batches in the dense fallbacks | Full FP32 activation and product planes for every flattened row | Bounded row chunks written into one preallocated activation-dtype output; see [Paro and SINQ wide row-chunked reductions](kernel-scratch-lifecycle.md#paro-and-sinq-wide-row-chunked-reductions) |
| Unfused rotation fallback (`apply_paro_rotation_vectorized`) | 8 MiB work tile plus a full-tile clone and expression planes per Givens stage: 44.2 MiB scratch for a 64 MiB output | Two reusable 4 MiB result/product planes, in-place scatter and explicit tile release: 24.2 MiB scratch for the same output; see [Paro rotation fallback tile plane reuse](kernel-scratch-lifecycle.md#paro-rotation-fallback-tile-plane-reuse) |
| Differentiable fallback rotation (`apply_paro_rotation_autograd`) | Reference autograd graph retained one full work plane per Givens stage: 512.8 MiB peak for 2048x4096 FP32 krot 8 | Row-tiled fallback node keeps `krot + 1` bounded stage tiles, sweeps gradients in place and reduces one full-row scale product: 161.2 MiB peak for the same call; see [Paro rotation autograd fallback scratch](kernel-scratch-lifecycle.md#paro-rotation-autograd-fallback-scratch) |
| Optimizer non-fused rotation (`_apply_rotation`, `fused_rotation=False`) | Full-plane scale multiply, full-plane clone per Givens stage and per-stage saved pair operands: 544.4 MiB peak for 2048x4096 FP32 krot 8 | 8 MiB row tiles rotated in place and stage inputs recomputed during backward: 208.45 MiB peak for the same call; see [Paro optimizer rotation and dequant empty-range scratch](kernel-scratch-lifecycle.md#paro-optimizer-rotation-and-dequant-empty-range-scratch) |
| Empty Paro dequant column range | Staged contiguous copies of packed `qweight`, `scales` and `qzeros` before returning a zero-width tile | Returns the empty output before any contiguous copy; non-empty ranges keep the existing staged copy only for non-contiguous operands |

Each in-place epilogue is bitwise identical to the previous out-of-place
expression because it performs the same FP32 addition before the single
activation-dtype cast.  The tests in
`tests/kernels/test_paro_memory.py` compare the dense fallback to an
independent packed-code oracle and the epilogues to their out-of-place forms,
and assert peak-memory bounds for the dense-batch, native-bias and Triton
dense paths.  Row chunking changes the FP32 GEMM M dimension, so its outputs
can differ from the unchunked path by a few FP16/BF16 ULP; the FP64 oracle gate
and parity bounds are recorded in
[tests/kernels/test_qlinear_row_chunk_memory.py](../tests/kernels/test_qlinear_row_chunk_memory.py).

### Dense fallback tiling and kernel contract

`ParoLinear` and `ParoTritonLinear` keep the full-weight fast path below 64 MiB
of reconstructed weight. Above it, inference tiles output columns while
autograd, 2D bias, non-4-bit layers and cross-device operands stay on the
existing paths. The measurements and old/new diagrams are in
[Paro dense fallback weight tiles](kernel-scratch-lifecycle.md#paro-dense-fallback-weight-tiles)
and [Paro Triton dense prefill tiles](kernel-scratch-lifecycle.md#paro-triton-dense-prefill-tiles).

| Path | Small rows 1-64 | Rows 65-511 | Rows 512-1023 | Rows 1024+ |
| --- | --- | --- | --- | --- |
| `_dense_matmul_for_dtype` (FP32 compute weight > 64 MiB) | 64 MiB compute-dtype tile budget | full weight | 64 MiB activation-dtype budget, outputs wider than 8192 columns | 32 MiB activation-dtype budget |
| `_forward_dense_batch` (activation-dtype weight > 64 MiB) | half-width tile capped at 4096 columns | full weight | half-width tile capped at 4096 columns, outputs wider than 8192 columns | same capped tile |
| `_forward_triton_dense` (activation-dtype weight > 64 MiB) | 64 MiB tile budget | full weight | 32 MiB tile budget, up to 16 tiles | same 32 MiB tile |

The Triton dense plan decodes FP16 scales into BF16 activations directly into
one target-dtype tile, streams the remaining BF16-to-FP16 mismatch in 32 MiB
source tiles, and releases the reconstructed weight before the output cast for
`rows >= 512`.  Its tiled epilogue row-chunks the FP32 product under the same
64 MiB budget as the full-weight path.
`paro_dequantize` accepts `col_start` and `col_stop` multiples of eight
with `0 <= col_start <= col_stop <= out_features`; a full-range call is
bitwise identical to the pre-change kernel.

Long row batches also bound the activation and product planes. Above 1024 rows
on CUDA (2048 on CPU), `_dense_matmul_tiled` halves the row batch;
`_dense_matmul_for_dtype` uses `paro_row_chunk_rows` with a 24 MiB GPU / 128
MiB CPU budget, and `_forward_dense_batch` (tiled or not) uses an 8 MiB chunk
budget. `_forward_triton_dense` chunks its FP32 product in both full and
tiled epilogues only for batches of at least 2048 rows whose full product
exceeds 64 MiB, at most four chunks of 64 MiB. See
[Paro and SINQ wide row-chunked reductions](kernel-scratch-lifecycle.md#paro-and-sinq-wide-row-chunked-reductions).

| Contract field | Dense fallback and column-range decode |
| --- | --- |
| Operation | Dequantize packed INT4 AWQ weights (`qweight`, `qzeros`, `scales`) and compute `y = x W + bias`; optional output-column range decodes only the selected tile columns from the full packed operands |
| Regimes | Decode rows 1-16, mid rows 65-511, and prefill rows 512-2048+; shapes 2048x8192, 4096x14336, 8192x8192, 8192x28672; 4-bit weights, group sizes 32/64/128/-1 for Triton decode, 128/32 for the tests; FP16 and BF16 activations, FP16/BF16/FP32 scales and bias |
| Dispatch domain | `ParoLinear._dense_matmul_for_dtype` and `_forward_dense_batch` inference when no differentiable operand requires grad, `bits == 4`, bias is `None` or 1D, and reconstructed weight exceeds 64 MiB; `ParoTritonLinear._forward_triton_dense` when the Triton plan selects dense: rows 1-64 use a 64 MiB tile, rows 65-511 keep the full weight, rows 512+ use a 32 MiB tile with up to 16 tiles; direct target-dtype decode applies when the scale is FP32, matches the activation dtype, or is FP16 with a BF16 activation; the remaining BF16-to-FP16 mismatch streams source tiles; long batches additionally row-chunk the activation and product planes; fallback to full-weight path below the threshold or when a guard fails; autograd uses `linear_wide_bias` |
| Layouts | `qweight`/`qzeros` are contiguous `int32` `[in_features, out_features/8]`; `scales` is `[in_features/group_size, out_features]`; output is contiguous `[..., out_features]` in the activation dtype; no auto padding or post-init repack |
| Numerics | FP32 reconstruction and reduction for the compute-dtype dense fallback; activation-dtype reconstructed tiles with FP32 `torch.mm` output for the batch and Triton fallbacks; bias added in FP32 before one activation-dtype cast; FP16-to-BF16 direct decode rounds the product in FP16 before the BF16 store, matching decode-then-cast bitwise; column tiles preserve per-column K reduction but a changed cuBLAS N tile can differ by a few activation ULPs from the full path; row-chunked wide reductions change the FP32 GEMM M dimension and stay within 1-2 FP16 ULP or 2-4 BF16 ULP of the unchunked path; FP64 oracle gate is 2e-3 relative/absolute |
| Determinism | Fixed ascending tile order, no atomics; repeated runs are bitwise identical and independent of tile launch scheduling |
| Arch coverage | Run on SM 8.9 (RTX 4090) and SM 12.0 (RTX 5090), torch 2.15.0+cu132, Triton 3.9.0; ROCm and other architectures were not run |
| Resources | Transient weight tiles bounded by 64 MiB compute / 64 MiB and 32 MiB activation budgets and 4096-column batch cap; Triton dense uses 64 MiB decode tiles, 32 MiB prefill tiles (at most 16), and 32 MiB streamed mismatch tiles; row chunks bounded by 24 MiB GPU / 128 MiB CPU compute, 8 MiB batch and 64 MiB Triton budgets; no persistent scratch or weight cache |
| Runtime contract | Shape and row-count decisions only, no host sync or data-dependent branch; existing graph-capture and stream behaviour unchanged; dense fallback is eager |
| Selectability | `backend=BACKEND.PARO` or `BACKEND.PARO_TRITON` selects the module; full-weight fallback is selected below 64 MiB or when the tile predicate is false; no environment switch is added |

## STE calibration scratch and kernel contract

Paro's calibration pseudo-quantizer runs the affine and symmetric STE once per
optimizer step. The fused Triton forwards previously saved full-size
intermediates for backward, and the Triton affine backward materialized three
full-size partials. The forwards now write only the dequantized output and
small per-group buffers, and the backwards recompute the elementwise factors in
bounded row chunks (2 Mi elements, 8 MiB FP32) while keeping the per-row
reductions in Torch for bitwise `grad_scale` parity. The opt-in CUDA affine
backward now reuses one 16 MiB partial buffer (4 Mi elements) across row
chunks instead of a full-weight partial, and slices the upstream gradient per
chunk so a contiguous gradient is never copied in full. The hybrid and
symmetric backward reuse their two 8 MiB recompute planes in place, removing
the product temporaries. The eager torch node uses eight row chunks; inside a
Dynamo trace it keeps one chunk so the compiled graph stays bitwise identical
and does not materialize all chunks at once.

The old/new lifetimes, measured peaks and latency table are in
[Paro STE calibration scratch](kernel-scratch-lifecycle.md#paro-ste-calibration-scratch)
and [Paro STE backward scratch](kernel-scratch-lifecycle.md#paro-ste-backward-scratch).
Optimizer best-state snapshots now copy only parameters the stage's optimizer
can mutate and refresh in place; `optimize_paro_linear` reuses the freshly cast
FP32 weight for FP16/BF16 inputs and still clones FP32 inputs. The snapshot
staging details are in
[Paro optimization controls](paro-optimization.md#best-state-snapshots-and-weight-staging).

| Contract field | Paro STE calibration |
| --- | --- |
| Operation | Affine and symmetric pseudo-quantize/dequantize straight-through estimator forward and backward; optional CUDA affine backward with two recompute kernels and a reused partial buffer |
| Regimes | CUDA FP32 weights with per-group `(groups, 1)` FP32 qparams; group sizes 32/64/128, bits 2/4/8; training shapes 4096x4096 and 4096x14336; CPU and low-precision weights keep the composed reference graph |
| Dispatch domain | `_affine_quant_dequant_ste_fused` requires CUDA, FP32 weight/scale/zero-point, `numel % group_size == 0`, `(groups, 1)` qparams, grad enabled and at least one differentiable input; `paro_affine_ste_cuda=False` or `paro_sym_ste_cuda=False` disables the CUDA node; `dynamo_is_compiling()` keeps the pure-torch node |
| Layouts | Contiguous `(rows, group_size)` weight view and per-group `(groups, 1)` scale/zero-point; a non-contiguous input weight gets a contiguous kernel view; output has the weight shape and dtype |
| Numerics | `div_rn` and round-half-to-even `rint` match the composed reference; forward output, weight gradient, scale gradient and explicit zero zero-point gradient are bitwise identical; the FP64 oracle covers exact binary inputs; non-contiguous upstream gradients are compared within `1e-5` tolerance because the reference reduction layout can differ |
| Determinism | Fixed row order and chunk order; per-row reductions stay in Torch; repeated runs are bitwise identical; no atomics or scheduling-dependent partial order |
| Arch coverage | NVIDIA GB10, Torch 2.15.0+cu132. ROCm uses the Torch fallback. |
| Resources | Forward saves the input view plus small per-group buffers; hybrid/symmetric backward allocates one full-size `grad_weight` and two bounded 8 MiB recompute planes; CUDA backward allocates `grad_weight` plus one reused 16 MiB partial buffer; no persistent scratch or cache |
| Runtime contract | No host sync or data-dependent branch; chunk count is fixed (8 eager, 1 compiled); the compiled large-train path keeps one chunk to preserve bitwise parity; no environment switch |
| Selectability | CUDA affine/symmetric nodes are selected by `KernelConfig.paro_affine_ste_cuda`, `paro_sym_ste_cuda` and `paro_affine_ste_cuda_backward` (default `False`); fallback is the torch node or composed reference graph |

On NVIDIA GB10, CUDA reduced median latency across 15 comparisons against the
previous Triton kernels. CUDA events measured 30 calls after 10 warmups in
alternating order. Square FP32 weights of width 512, 2048 and 4096 used group
sizes 64, 32 and 128 respectively. The sweep covered symmetric and affine
replay, both training forwards, and the opt-in affine forward plus backward.
At width 4096, affine replay fell from 606.94 to 588.50 µs and the combined
step from 3494.93 to 3371.23 µs. The training forward alone was effectively
tied (604.91 versus 604.51 µs).

On an RTX 4090 (torch 2.15.0+cu132, shared host, 3.0% A/B noise floor),
bounding the CUDA affine partial and gradient copy reduced the 4096x4096
forward-plus-backward step peak from 194.5 to 146.1 MiB and median latency
from 0.436 to 0.320 ms; at 4096x14336 the peak fell from 680.8 to 471.1 MiB
and median latency from 1.635 to 1.065 ms. Hybrid and symmetric step peaks
each fell by 8.0 MiB (169.6 to 161.6 and 169.1 to 161.1 MiB at 4096x4096)
with latency within the noise floor. The remaining assigned Paro paths add no
extra transient plane: `paro_dequantize` peaks at exactly its output size, and
the fused Triton GEMM reads packed operands directly with peak equal to its
output. Full measurements and the old/new diagrams are in
[Paro STE backward scratch](kernel-scratch-lifecycle.md#paro-ste-backward-scratch).

The regression file is
[tests/kernels/test_paro_ste_memory.py](../tests/kernels/test_paro_ste_memory.py).
On the unmodified base `9af52cb0e` the five peak/snapshot tests fail and the
24 parity tests pass; the branch passes all 29. `tests/test_paro.py` still
passes its existing STE dispatch, launch-count and parity tests. The bounded
backward tests added in this change fail on base `750c3552e` at 194.5, 680.8
and 169.6 MiB against 155, 500 and 166 MiB bounds; all 39 tests in the file
pass on the change.

## Grouped best-state snapshot scratch

The grouped `compute_block` and `layer` stages keep the best validation state
of the optimized modules. `_snapshot_group_best_state` used to allocate a fresh
snapshot for every validation improvement, converting and cloning each tensor
again while the previous best snapshot stayed live. It now allocates one
target-device and target-dtype buffer per active key and refreshes it with
`copy_`; a first snapshot uses `copy=True` directly. Active-prefix filtering,
stale-key removal and the in-place rollback contract are unchanged.

| Mechanism | Before | After |
| --- | --- | --- |
| Initial streamed snapshot | Convert and then clone into two buffers | One target buffer with `copy=True` |
| Validation improvement | Old snapshot plus a second converted snapshot | Existing buffers refreshed with `copy_` |
| Grouped GPU improvement | Old snapshot plus a new full snapshot | Existing GPU buffers refreshed with `copy_` |
| Rollback | Restore active-prefix values only | Unchanged |

On a 4096-wide decoder layer (928 MiB FP32), the streamed refresh peak dropped
from 1152 MiB of replacement scratch to zero extra allocation and latency from
698.98 ms to 52.62 ms; the grouped GPU refresh saved 928 MiB. Full diagrams,
commands, noise and red/green evidence are in
[Paro grouped best-state snapshot scratch](kernel-scratch-lifecycle.md#paro-grouped-best-state-snapshot-scratch).

## Processor quantization and finalization scratch

The processor no longer clones the live source weight before module-scope or
grouped optimization; both paths keep a detached view and read it before
`module.weight.data` is replaced.  When EoRA's `w_wq_diff` is requested for
non-FP16 weights, the FP32 result plane is filled in place from bounded 2 MiB
casts of the pseudo weight instead of holding two full FP32 cast planes plus
the result.  Packed payloads that are consumed on CPU (`pack_weight`, `q_scales`,
`q_zeros`, `pairs`, `theta`, `channel_scales`) move directly to CPU in their
final dtype; `pack_weight` stages an 8 MiB accelerator cast slice at a time so
the host copy does not allocate a full accelerator cast plane.  Finalization
then consumes the popped payloads without cloning them.

```mermaid
flowchart TD
    A["module.weight"] --> B["optimize_paro_linear"]
    B --> C["_apply_optimization_result"]
    A -.->|"detached view, no clone"| C
    C --> D["w_wq_diff: FP32 output + 2 MiB cast slices"]
    C --> E["pack_weight: 8 MiB cast slices to CPU"]
    C --> F["module.state payloads"]
    F --> G["pack_module: pop and consume directly"]
    classDef new fill:#dcfce7,stroke:#15803d,color:#14532d
    class C,D,E,G new
```

| Mechanism | Before | After |
| --- | --- | --- |
| Module/grouped original weight | Full clone per module | Detached view, no allocation |
| EoRA diff, non-FP16 | Two FP32 cast planes plus result | One FP32 result plane plus 2 MiB slices |
| Packed weight host staging | Full accelerator cast plane then host copy | 8 MiB accelerator cast slices into one CPU output |
| Finalization payloads | Clone six popped tensors | Consume popped tensors directly |

On a 4096x14336 BF16 layer (RTX 4090, shared host, torch 2.15.0+cu132), the
module-scope original-weight peak fell from 112.00 to 0.00 MiB, the host cast
staging peak from 112.00 to 7.98 MiB, the BF16 EoRA diff peak from 672.00 to
225.97 MiB (latency 83.823 to 35.792 ms), and the finalization payload peak
from 112.12 to 0.00 MiB.  Full diagrams, commands, noise and red/green evidence
are in
[Paro processor residual copies](kernel-scratch-lifecycle.md#paro-processor-residual-copies).

## Calibration pseudo-quantize and export scratch

The non-STE reference path used by identity export and
`_ParoOptimLinear._export_runtime_state` previously materialized four
full-size planes for one pseudo-quantize call and kept the transformed weight
alive while export built both the inverse-rotated and scaled pseudo-weight
planes.  On a 4096x14336 FP32 layer the affine call peaked at 675.5 MiB and
export at 906.5 MiB.

`pseudo_quantize_dequant(use_ste=False)` now mutates one fresh scaled plane in
place when no operand requires gradients, preserving the out-of-place path for
autograd.  Export releases the transformed weight after producing the packed
qparams and quantized plane, detaches `theta` for the inverse rotation, and
scales the fresh inverse result in place unless an empty rotation schedule
returned the quantized tensor itself.  The measured peaks drop to 227.5 MiB
and 458.5 MiB on the same layer, with bitwise-identical output digests.

The diagrams, full before/after table, measurements and regression coverage
are in
[Paro calibration pseudo-quantize and export scratch](kernel-scratch-lifecycle.md#paro-calibration-pseudo-quantize-and-export-scratch).

| Contract field | Paro calibration reference and export |
| --- | --- |
| Operation | In-place non-STE affine/symmetric pseudo-quantize/dequantize and transformed-domain export of packed qparams, quantized weights and the inverse-rotated pseudo weight |
| Regimes | FP32/F16/BF16 calibration weights from 4096x4096 through 4096x14336, group sizes 32/64/128 and bits 2/4/8; inference decode/prefill paths untouched |
| Dispatch domain | In-place non-STE path when `use_ste=False` and no input tensor requires gradients; differentiable calls keep the out-of-place composition; export always releases the transformed plane before the inverse rotation |
| Layouts | Per-group `(groups, 1)` scale/zero-point and contiguous `(rows, group_size)` weight views; output keeps the weight shape and dtype |
| Numerics | Bitwise identical to the out-of-place expression for affine and symmetric boundaries, FP16/BF16 casts and the exported runtime contract; no rounding or reduction order changed |
| Determinism | Fixed elementwise operation order and one pass over the weight; repeated runs are bitwise identical; no atomics |
| Arch coverage | Measured on SM 8.9 (RTX 4090) with torch 2.15.0+cu132, Triton 3.9.0; CPU parity tests run without CUDA; ROCm and other architectures were not run |
| Resources | One fresh full-size plane for pseudo quantize; export holds at most the required quantized and pseudo-weight outputs plus one inverse-rotation plane; no persistent scratch or cache |
| Runtime contract | No host sync or data-dependent branch; no graph-capture or stream behavior change; inference kernels unchanged |
| Selectability | Selected by `use_ste=False` and `_ParoOptimLinear._export_runtime_state`; no environment switch or config flag added |

The regression tests live in
[tests/kernels/test_paro_calibration_scratch.py](../tests/kernels/test_paro_calibration_scratch.py).
On the unmodified base `568add2b6`, the four peak tests fail and the 25
correctness tests pass; the branch passes all 29.

## Optimizer rotation and dequant empty-range scratch

Layer-scope Paro optimization uses the portable non-fused rotation
(`fused_rotation=False`).  The old implementation scaled the whole weight plane
and cloned it for every Givens stage, retaining each stage's gathered pair
operands for autograd.  The new path rotates an 8 MiB row tile in place and
uses a custom autograd node that keeps only the input operands and recomputes
each stage's input plane during backward.  The forward value and every
parameter gradient are bitwise identical to the previous expression.  The
quantizer bootstrap and export projection also run under `torch.no_grad`, so
they take the bounded forward path instead of building a discarded graph.

`paro_dequantize` now returns an empty column range before calling
`.contiguous()` on the packed operands; the fused Triton GEMM and non-empty
dequant paths keep their previous staging behavior and allocate only the
requested output for contiguous buffers.

The diagrams, full before/after table, measurements and regression coverage
are in
[Paro optimizer rotation and dequant empty-range scratch](kernel-scratch-lifecycle.md#paro-optimizer-rotation-and-dequant-empty-range-scratch).

| Contract field | Paro optimizer rotation and dequant |
| --- | --- |
| Operation | Non-fused forward/inverse Givens rotation in the optimizer and empty-range packed dequantization |
| Regimes | Optimizer weight and activation planes from 1 to 4096 rows and hidden widths through 14336; FP32/FP16/BF16; group sizes 32/64/128 and `-1`; dequantization column ranges including empty boundaries |
| Dispatch domain | `_apply_rotation(..., fused_rotation=False)` uses the tiled/autograd node path; `fused_rotation=True` keeps the fused rotation path; `paro_dequantize` returns early when `col_start == col_stop` |
| Layouts | Row-independent `(rows, hidden)` activation/weight plane, per-group pair indices and angles; packed AWQ `(K, N/8)` operands with 8-column aligned ranges |
| Numerics | Bitwise identical forward and gradients to the pre-change non-fused expression; dequant output unchanged for non-empty ranges |
| Determinism | Fixed row-tile and stage order; no atomics or re-associated reductions; repeated runs bitwise identical |
| Arch coverage | Measured on SM 8.9 (RTX 4090); CPU parity tests cover FP32/FP16/BF16; RTX 5090, ROCm and MPS were not run |
| Resources | 8 MiB rotation work tile; backward holds the required gradient/output planes plus bounded stage scratch; empty dequant allocates no packed-operand copy |
| Runtime contract | No host sync or data-dependent branch; no graph-capture change; layer-scope `fused_rotation=False` remains selected through the existing config |
| Selectability | `fused_rotation=False` selects the bounded rotation; `paro_dequantize(..., col_start=x, col_stop=x)` exercises the empty-range path; no environment switch added |

## GSQ Paro basis and affine export scratch

`paro_gsq_basis` and `refine_paro_export` (`gptqmodel/quantization/gsq_paro.py`)
transform a teacher weight and calibration inputs into export coordinates before
GSQ scalar refinement.  They used to hold full-size transformed teacher/input
planes, clone a full plane for every reference rotation, recompute the teacher
transform for clean inputs, and materialize a separate clean plane for the cross
moment.  The exported replay grid then materialized its packed grid and cloned
it through another full inverse rotation.  The staged affine adapter
(`gptqmodel/quantization/gsq_training_affine.py`) similarly built full offset
and replacement candidate planes during export and module construction.

Reference rotations now process bounded row chunks in place on a fresh chunk
buffer, preserving the exact per-rotation rounding order.  The clean/noisy
cross subtracts chunk-wise into one difference plane instead of a separate clean
plane, the replay grid is built and inverse-rotated in bounded chunks, and
affine export/recovery and candidate adjustment use bounded row chunks.  All
affected operations are per-row, so outputs are bitwise identical.

| Contract field | GSQ Paro basis, replay and affine export |
| --- | --- |
| Operation | Reference Paro rotation of teacher weights and calibration inputs, clean/noisy cross-moment assembly, packed-grid inverse rotation for the pseudo weight, and W2/W3/W4 affine export plus training-adapter candidate adjustment |
| Regimes | Quantization-time calibration from 1 token through 2048+ tokens; layer shapes from 4096x4096 through 14336x4096 and 4096x14336; group sizes 32/64/128, krot 0/4/8 and FP16/BF16/FP32/FP64 work and export dtypes |
| Dispatch domain | All `paro_gsq_basis` and `refine_paro_export` calls; `prepare_affine_export` GPTQ and W4 AWQ GEMM packings; `GSQAffineTrainingModule` W2/W3/W4 construction. Chunking selects row slices only and does not change the arithmetic path |
| Layouts | `[out, in]` teacher/packed weights, `[tokens, in]` activations, `[krot, in]` permutation metadata, `[krot, in/2]` angles, `[out, groups]` scales and zeros; outputs keep the original shapes, dtypes and contiguity |
| Numerics | Bitwise identical to the prior full-plane expressions: reference rotations run the same per-rotation cos/sin multiply and add in work dtype, the cross uses the same FP32 matmul operands and order, and affine code recovery uses the unchanged packer formula |
| Determinism | Per-row elementwise work with no reductions or atomics; fixed row order and operation order; repeated runs are bitwise identical on CPU and CUDA |
| Arch coverage | Measured on SM 8.9 (RTX 4090) with torch 2.15.0+cu132; CPU parity tests run without CUDA; ROCm and other architectures were not run |
| Resources | Transient scratch is bounded by row chunks: basis chunk ~4M elements (16 MiB FP32 per plane) and affine export chunk ~2M elements; no persistent scratch, cache or dense weight copy is added |
| Runtime contract | Quantization-time only; no host sync added beyond the existing finite/equality checks (accumulated on-device across chunks); no graph-capture, stream or inference kernel change |
| Selectability | Internal scratch policy only; no config or environment switch and no change to call signatures or outputs |

The diagrams, before/after measurements and regression evidence are in
[GSQ Paro basis and affine export scratch](kernel-scratch-lifecycle.md#gsq-paro-basis-and-affine-export-scratch).
The regression tests live in
[tests/test_gsq_memory_lifecycle.py](../tests/test_gsq_memory_lifecycle.py).

## Native dispatch gate

`ParoLinear` advertises `group_size=16` because its CPU, ATen and dense paths
support it. The native AWQ CUDA GEMM does not:
`validate_awq_gemm_args` in
`gptqmodel_ext/awq/quantization/gemm_cuda_gen.cu` requires uint4b codes, a group
size divisible by 32, an output width divisible by the 64-column CTA tile, and
an output width divisible by that group size. Dispatch therefore asks the
kernel's own shape contract before calling it, instead of letting the kernel
raise from inside a forward.

```mermaid
flowchart TD
    A["ParoLinear.forward"] --> B["_forward_cuda_awq_kernel(rotated)"]
    B --> C["_cuda_awq_kernel_supported(compute_dtype)"]
    C --> D{"HIP build or non-CUDA packed weight?"}
    D -- Yes --> R["return None: portable path"]
    D -- No --> E{"group_size % 32 == 0?"}
    E -- No --> R
    E -- Yes --> F{"out_features % 64 == 0 and out_features % group_size == 0?"}
    F -- No --> R
    F -- Yes --> G{"BF16 activation on SM below 8.0?"}
    G -- Yes --> R
    G -- No --> H["Native AWQ GEMM"]
    R --> I["_forward_cpu_avx512 / _forward_cpu_aten / _forward_dense"]
    style R fill:#fee,stroke:#c00
```

The group size is derived from the packed tensors the kernel actually reads
(`in_features // scales.size(0)`), not from the config value: `group_size=-1`
packs one scale row per input channel, which the kernel turns into
`in_features / scaling_factors.size(0)`.

### Previous behavior

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| CUDA dispatch | Called the native GEMM for every CUDA tensor | Gated on the native validator's shape and device contract |
| `group_size=16` (advertised by `CONSTRAINTS.group_sizes`) | `RuntimeError: Group size should be a multiple of 32` | Dense fallback |
| Narrow output width, e.g. 8 | `RuntimeError: OC is not multiple of cta_N = 64` | Dense fallback |
| ROCm | `RuntimeError: The native AWQ JIT extension is CUDA-only and cannot be built by hipcc` | Portable path |
| FP16/BF16 activation beside the reconstructed FP32 grid | `RuntimeError: input dtypes must be the same` | Operands promoted to FP32, one cast at the end |

The gate is a capability query, not a configuration switch: there is no
environment override and no new public option.

### Dense fallback dtype contract

`linear_wide_bias` uses `torch.mm(..., out_dtype=torch.float32)` only when both
operands already share a low-precision dtype, which keeps them narrow and the
reduction wide. A mismatched pair (FP16 activation, FP32 reconstructed weight)
is promoted to at least FP32 before the matmul, so the fallback never narrows a
weight or an activation below FP32; the previous `.float()` arithmetic is
preserved bit for bit for same-dtype operands.

### Validation

Measured with torch 2.16.0.dev20261102+cu130 on an RTX 4090 (SM 8.9) and
torch 2.16.0.dev20261025+rocm10.1 on an R9700 (gfx1201). The oracle is the
independent FP32 packed-grid dequantization in
`tests/kernels/test_paro.py::_fp32_awq_oracle`.

| Configuration | Native gate | Result |
| --- | --- | --- |
| `in=16, out=8, group_size=16` | rejected (group size 16) | dense fallback, FP16 `65024` matches the oracle exactly |
| `in=16, out=8, group_size=-1` | rejected (output width 8) | dense fallback |
| `in=128, out=64, group_size=16` | rejected (group size 16) | dense fallback |
| `in=32, out=64, group_size=32` | admitted | native kernel, unchanged |
| `in=128, out=128, group_size=-1` | admitted (derived group size 128) | native kernel, unchanged |
| `in=256, out=128, group_size=128` | admitted | native kernel, unchanged |
| ROCm, `in=32, out=64, group_size=32` | rejected (HIP build) | dense fallback, matches the oracle |

Repeated fallback forwards keep only the packed `int32` buffers; the test
asserts that no `(in_features, out_features)` tensor is retained by the module.

## Triton plan autotuning by row count

With autotuning enabled, the first eager call for a workload benchmarks the
fused and dense plans. Decode uses one cached plan. Prefill previously reused
one plan at every length. It now measures calls with up to 64 flattened rows
and calls with more than 64 rows separately. The cache holds at most three
plans. A traced call uses its bucket's eager result if present or the default
fused plan.

```mermaid
flowchart TD
    A["_select_plan with autotuning enabled"] --> B{"Decode or prefill?"}
    B -->|Decode| C["Decode entry"]
    B -->|Up to 64 prefill rows| D["Short prefill entry"]
    B -->|More than 64 prefill rows| E["Long prefill entry"]
    C --> F{"Entry measured?"}
    D --> F
    E --> F
    F -->|Yes| G["Reuse cached plan"]
    F -->|No and tracing| H["Use default fused plan"]
    F -->|No and eager| I["Benchmark and cache plan"]
```

## Native prefill dispatch and wide offsets

Two independent 32-bit assumptions ended an NVIDIA or ROCm prefill once a
single forward produced more than 2^31 output elements (`rows x
out_features`), or the activation itself passed `rows x in_features > 2^31`:

* `ParoLinear` fed the native split-K AWQ GEMM for every row count. The
  underlying store is 64-bit since the AWQ wide-offset fix, but the kernel
  still allocates one FP32 partial slab per split, so a long prefill also paid
  `split_k` x the output in transient memory.
* `paro_gemm_kernel` computed `K * offsets_am` (A rows) and
  `N * offs_cm` (C rows) from int32 vectors, so the same shapes wrapped the
  address and faulted with `cudaErrorIllegalAddress` /
  `hipErrorIllegalAddress`.

#5164 fixed the first by dequantizing and calling cuBLAS above a global
640-row threshold. That threshold was tuned only on Qwen2.5-0.5B shapes
(K/N = 896/4864 and 4864/896). Issue #5210 measured 7-8B projections and
found the native kernel still faster up to roughly 1500-2500 rows, so the
641-2000 row band regressed by 1.1-2.1x per layer. Issue #5260 then found
that the #5210 fit's 2048-row floor regressed the 1024-2047 row band of
small wide projections (896x4864, 2048x8192, 1536x8960), where dequantize +
cuBLAS wins from roughly 800-960 rows on SM 8.9. The dispatch is now
shape-aware and size-aware.

```mermaid
flowchart TD
    A["ParoLinear.forward"] --> B["_forward_cuda_awq_kernel(rotated)"]
    B --> C["_cuda_awq_kernel_supported(compute_dtype)"]
    C --> D{"native shape and device contract?"}
    D -- "No" --> Z["portable paths: AVX512 / ATen / dense"]
    D -- "Yes" --> E{"rows >= paro_awq_dense_min_rows(in_features, out_features)?"}
    E -- "No" --> F["native split-K AWQ GEMM"]
    E -- "Yes" --> G["_forward_dense_batch: dequantize + cuBLAS, FP32 reduce, one cast"]
    F --> H["output"]
    G --> H
    Z --> H
    classDef wide fill:#e8f4ff,stroke:#36c,color:#111
    class G wide
```

```mermaid
flowchart LR
    A["ParoTritonLinear prefill"] --> B["paro_gemm_kernel"]
    B --> C["offsets_am = pid_m.to(int64) * BLOCK_SIZE_M"]
    B --> D["offs_cm = pid_m.to(int64) * BLOCK_SIZE_M"]
    C --> E["a_ptrs = K * offsets_am + offsets_k"]
    D --> F["c_ptrs = N * offs_cm + offs_cn"]
    E --> G["64-bit A row address"]
    F --> H["64-bit C row address"]
```

| Mechanism | Previous behavior | Current behavior |
| --- | --- | --- |
| `ParoLinear` CUDA dispatch | Native split-K GEMM for every row count (`paro.py`), one FP32 slab per split, 3.6x the output size transient | Above a shape- and size-aware crossover (768-4096 rows), dequantize the packed grid and call cuBLAS with an FP32 reduction and one output cast |
| `paro_gemm_kernel` A offsets | `K * offsets_am` with an int32 row vector | `offsets_am` is int64, so `rows x in_features > 2^31` no longer wraps |
| `paro_gemm_kernel` C offsets | `N * offs_cm` with an int32 row vector | `offs_cm` is int64, so `rows x out_features > 2^31` no longer wraps |
| Storage | Dequantized weight retained? | The reconstructed weight exists only for the dispatched call; the module keeps the packed INT4 buffers |

### Shape-aware crossover

The dense route pays a dequantize cost proportional to
`in_features * out_features` (the dequantized weight bytes), plus a GEMM
whose per-row cost is lower than the native split-K kernel's. The native
route pays `split_k` FP32 partial slabs. The measured crossover also depends
on the output width: cuBLAS loses tile efficiency on narrow outputs, and the
native kernel's relative advantage changes with the aspect ratio. The fit is
anchored at 1342 rows for 4096x4096:

```
size = in_features * out_features / 4096**2
aspect = in_features / out_features
rows = 1342 * aspect**0.304
            * (size**0.357 if size >= 1 else size**-0.098)
            * max(1, 2048 / out_features)**0.219
       clamped to [768, 4096]
```

The size term is a V-shape in log size. Below the 4096x4096 anchor, small
layers pay a fixed cuBLAS small-M penalty, so the threshold grows as the
layer shrinks; above it, the dequantize work grows with the weight bytes and
the threshold grows with the layer size. The narrow-output term raises the
threshold below 2048 output columns. The 768-row floor keeps #5210's
641-row native choice for every shape, and the 4096-row ceiling keeps
#5096's wide-prefill escape. `paro_awq_dense_min_rows` is a host-side
integer decision, so the same shape always selects the same path.

Measured crossovers on SM 8.9 (RTX 4090, torch 2.15.0+cu132, FP16,
group_size 128, synthetic g128 layers), both routes interleaved in one
process, min of nine to forty-one blocks, and the resulting threshold:

| K/N | Measured crossover (rows) | `paro_awq_dense_min_rows` |
| --- | --- | --- |
| 896/4864 | ~800 | 916 |
| 1536/8960 | ~870 | 800 |
| 2048/8192 | ~960 | 880 |
| 4096/14336 | ~1340 | 1434 |
| 4096/4096 | ~1490 | 1342 |
| 2048/2048 | ~1900 | 1537 |
| 14336/4096 | ~2300 | 3072 |
| 4864/896 | ~2300 | 3070 |
| 8192/2048 | ~2000 | 2045 |
| 8960/1536 | ~3100 | 2491 |

The fit reproduces the wide and square projection crossovers within about
10%. The narrow tall projections (4864/896, 8960/1536, 8192/2048) are noisier
because cuBLAS switches kernels between adjacent row counts; their
thresholds are conservative heuristics. The 896/4864 threshold (916) is
about 115 rows above its measured crossover, so the 641-914 band stays
native; the absolute cost is under 0.03 ms per layer and the 1024-2047 band
that #5260 reported is on the dense route. On SM 8.9 the 7-8B shapes keep
the native kernel at 641 rows and take the dense route at 4096 rows, which
is the #5210 choice. The #5210 SM 12.0 table (~2400 rows for 4096x4096,
~2050 for 4096x14336) is historical: the new fit is tuned on SM 8.9 and has
not been re-measured on SM 12.0.

### Validation

The #5164 table that set the old 640-row threshold, measured with torch
2.15.0+cu132 on an SM 8.9 device and torch 2.16.0.dev20261029+rocm10.1 on
gfx1201, FP16, group_size 128, synthetic g128 layers (K=896/N=4864 and
K=4864/N=896). It does not describe 7-8B projections. Times are medians of
five calls after three warmups with `torch.cuda.synchronize`; peak is the
allocator delta over the call.

| Rows | K/N | Native split-K ms / peak | Dequantize + cuBLAS ms / peak | Relative error |
| --- | --- | --- | --- | --- |
| 512 | 896/4864 | 0.093 / 52 MiB | 0.086 / 37 MiB | 2.7e-5 |
| 1024 | 896/4864 | 0.217 / 104 MiB | 0.120 / 65 MiB | 1.5e-5 |
| 8192 | 896/4864 | 2.342 / 836 MiB | 1.013 / 464 MiB | 2.6e-5 |
| 32000 | 896/4864 | 8.931 / 3266 MiB | 3.794 / 1790 MiB | 2.6e-5 |
| 1024 | 4864/896 | 0.097 / 19 MiB | 0.115 / 22 MiB | 2.4e-5 |
| 4096 | 4864/896 | 0.387 / 77 MiB | 0.260 / 50 MiB | 2.2e-5 |
| 32000 | 4864/896 | 3.458 / 602 MiB | 1.953 / 336 MiB | 2.2e-5 |

The #5210 per-layer table below is the same synthetic-layer harness on SM
12.0 (RTX 5090, torch 2.15.0+cu132). Modes are interleaved round-robin,
min of six blocks of ten calls, one process. `current` is the #5164
`>640` behaviour; `new` is the #5250 fit. Ratios are against
the pre-#5164 always-native route; peak is the allocator delta.

| dtype | K/N | M | native ms | current ms (x) | new ms (x) | native peak / new peak |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | 4096/4096 | 641 | 0.164 | 0.326 (2.00x) | 0.165 (1.01x) | 50 / 50 MiB |
| FP16 | 4096/4096 | 768 | 0.193 | 0.332 (1.72x) | 0.194 (1.01x) | 60 / 60 MiB |
| FP16 | 4096/4096 | 1024 | 0.260 | 0.393 (1.51x) | 0.261 (1.00x) | 80 / 80 MiB |
| FP16 | 4096/4096 | 2048 | 0.566 | 0.574 (1.01x) | 0.567 (1.00x) | 160 / 160 MiB |
| FP16 | 4096/4096 | 4096 | 1.239 | 0.936 (0.76x) | 0.935 (0.76x) | 320 / 160 MiB |
| FP16 | 4096/14336 | 641 | 0.630 | 1.117 (1.77x) | 0.630 (1.00x) | 175 / 175 MiB |
| FP16 | 4096/14336 | 768 | 0.757 | 1.133 (1.50x) | 0.757 (1.00x) | 210 / 210 MiB |
| FP16 | 4096/14336 | 1024 | 1.047 | 1.303 (1.24x) | 1.048 (1.00x) | 280 / 280 MiB |
| FP16 | 4096/14336 | 2048 | 2.230 | 2.001 (0.90x) | 1.999 (0.90x) | 560 / 336 MiB |
| FP16 | 4096/14336 | 4096 | 4.481 | 3.316 (0.74x) | 3.321 (0.74x) | 1120 / 560 MiB |
| FP16 | 14336/4096 | 641 | 0.521 | 1.101 (2.12x) | 0.522 (1.00x) | 50 / 50 MiB |
| FP16 | 14336/4096 | 768 | 0.633 | 1.120 (1.77x) | 0.634 (1.00x) | 60 / 60 MiB |
| FP16 | 14336/4096 | 1024 | 0.828 | 1.277 (1.54x) | 0.829 (1.00x) | 80 / 80 MiB |
| FP16 | 14336/4096 | 2048 | 1.676 | 1.963 (1.17x) | 1.695 (1.01x) | 160 / 160 MiB |
| FP16 | 14336/4096 | 4096 | 3.380 | 3.242 (0.96x) | 3.019 (0.89x) | 320 / 240 MiB |

BF16 follows FP16 within 2% on every shape and M. The `down_proj` peak
regression from #5164 is gone in the band: 14336/4096 at 641 rows is 50 MiB
on both the old and new dispatch, against 154 MiB for `current`.

Issue #5260 re-measured the per-layer crossover on the same synthetic harness
on an SM 8.9 RTX 4090 (torch 2.15.0+cu132, FP16, group_size 128). The host
was shared with other tenants, so both routes were timed in one process,
interleaved round-robin, and the table reports the minimum over nine to
forty-one blocks. `native` is the split-K GEMM; `dense` is dequantize +
cuBLAS; `chosen` is the route `paro_awq_dense_min_rows` selects. Times are
ms; peak is the allocator delta over the call.

| K/N | M | native ms / peak | dense ms / peak | chosen |
| --- | --- | --- | --- | --- |
| 896/4864 | 641 | 0.102 / 59 MiB | 0.144 / 32 MiB | native |
| 896/4864 | 1024 | 0.205 / 95 MiB | 0.164 / 46 MiB | dense |
| 896/4864 | 1536 | 0.347 / 142 MiB | 0.202 / 65 MiB | dense |
| 896/4864 | 2047 | 0.516 / 190 MiB | 0.274 / 84 MiB | dense |
| 896/4864 | 2048 | 0.579 / 190 MiB | 0.303 / 84 MiB | dense |
| 896/4864 | 3072 | 0.980 / 285 MiB | 0.499 / 122 MiB | dense |
| 896/4864 | 4096 | 1.117 / 380 MiB | 0.560 / 160 MiB | dense |
| 2048/8192 | 641 | 0.364 / 100 MiB | 0.485 / 72 MiB | native |
| 2048/8192 | 1024 | 0.626 / 160 MiB | 0.518 / 96 MiB | dense |
| 2048/8192 | 1536 | 1.058 / 240 MiB | 0.747 / 128 MiB | dense |
| 2048/8192 | 2047 | 1.401 / 320 MiB | 0.946 / 160 MiB | dense |
| 2048/8192 | 2048 | 1.448 / 320 MiB | 0.995 / 160 MiB | dense |
| 2048/8192 | 3072 | 1.829 / 480 MiB | 1.149 / 224 MiB | dense |
| 2048/8192 | 4096 | 2.446 / 640 MiB | 1.448 / 288 MiB | dense |
| 1536/8960 | 641 | 0.310 / 110 MiB | 0.440 / 70 MiB | native |
| 1536/8960 | 1024 | 0.538 / 175 MiB | 0.507 / 96 MiB | dense |
| 1536/8960 | 1536 | 0.874 / 262 MiB | 0.692 / 131 MiB | dense |
| 1536/8960 | 2047 | 1.196 / 350 MiB | 0.875 / 166 MiB | dense |
| 1536/8960 | 2048 | 1.198 / 350 MiB | 0.875 / 166 MiB | dense |
| 1536/8960 | 3072 | 1.835 / 525 MiB | 1.119 / 236 MiB | dense |
| 1536/8960 | 4096 | 2.446 / 700 MiB | 1.396 / 306 MiB | dense |
| 4096/4096 | 641 | 0.212 / 50 MiB | 0.435 / 52 MiB | native |
| 4096/4096 | 1024 | 0.363 / 80 MiB | 0.477 / 64 MiB | native |
| 4096/4096 | 1536 | 0.587 / 120 MiB | 0.559 / 80 MiB | dense |
| 4096/4096 | 2047 | 0.883 / 160 MiB | 0.842 / 96 MiB | dense |
| 4096/4096 | 2048 | 0.804 / 160 MiB | 0.807 / 96 MiB | dense |
| 4096/4096 | 3072 | 1.266 / 240 MiB | 0.898 / 128 MiB | dense |
| 4096/4096 | 4096 | 1.723 / 320 MiB | 1.137 / 160 MiB | dense |
| 4096/14336 | 641 | 0.916 / 175 MiB | 1.484 / 182 MiB | native |
| 4096/14336 | 1024 | 1.504 / 280 MiB | 1.689 / 224 MiB | native |
| 4096/14336 | 1536 | 2.289 / 420 MiB | 2.174 / 280 MiB | dense |
| 4096/14336 | 2047 | 3.114 / 560 MiB | 2.515 / 336 MiB | dense |
| 4096/14336 | 2048 | 3.074 / 560 MiB | 2.493 / 336 MiB | dense |
| 4096/14336 | 3072 | 4.601 / 840 MiB | 3.301 / 448 MiB | dense |
| 4096/14336 | 4096 | 6.115 / 1120 MiB | 4.098 / 560 MiB | dense |
| 14336/4096 | 641 | 0.873 / 50 MiB | 1.952 / 132 MiB | native |
| 14336/4096 | 1024 | 1.233 / 80 MiB | 1.747 / 144 MiB | native |
| 14336/4096 | 1536 | 2.453 / 120 MiB | 2.602 / 160 MiB | native |
| 14336/4096 | 2047 | 2.773 / 160 MiB | 2.839 / 176 MiB | native |
| 14336/4096 | 2048 | 2.575 / 160 MiB | 3.049 / 176 MiB | native |
| 14336/4096 | 3072 | 4.054 / 240 MiB | 3.970 / 208 MiB | dense |
| 14336/4096 | 4096 | 5.734 / 320 MiB | 5.026 / 240 MiB | dense |
| 2048/2048 | 641 | 0.069 / 25 MiB | 0.121 / 21 MiB | native |
| 2048/2048 | 1024 | 0.114 / 40 MiB | 0.125 / 24 MiB | native |
| 2048/2048 | 1536 | 0.156 / 60 MiB | 0.161 / 32 MiB | native |
| 2048/2048 | 2047 | 0.254 / 80 MiB | 0.195 / 40 MiB | dense |
| 2048/2048 | 2048 | 0.249 / 80 MiB | 0.191 / 40 MiB | dense |
| 2048/2048 | 3072 | 0.430 / 120 MiB | 0.245 / 56 MiB | dense |
| 2048/2048 | 4096 | 0.638 / 160 MiB | 0.337 / 72 MiB | dense |

The 1536/8960 row at 1024 is the #5260 regression case: the #5210 fit put
the threshold at 1843, so it chose native and paid 0.538 ms against 0.507 ms.
The new fit chooses dense. The 4096/14336 and 14336/4096 rows keep the
#5210 choice at 641 and 4096 (native at 641, dense at 4096).
The 2048/2048 1536-row entry is a 41-round re-measure: the nine-round sweep
caught a contention burst in the native block (0.242 ms) while the dense
block was clean, so the re-measured native/dense pair is 0.156/0.161 ms.

A 16-layer, hidden-2048, intermediate-8192, GQA 32/8 x 64 stack of real
`ParoLinear` layers (identity rotation, so rotation cost is constant across
modes) gives the equivalent end-to-end check. One prefill through the stack,
FP16, modes interleaved, min of five blocks of five forwards:

| Seq | native ms | current ms (x) | new ms (x) |
| --- | --- | --- | --- |
| 512 | 9.59 | 9.63 (1.00x) | 9.69 (1.01x) |
| 768 | 14.40 | 23.53 (1.63x) | 14.41 (1.00x) |
| 1024 | 19.40 | 25.23 (1.30x) | 19.33 (1.00x) |
| 1536 | 30.41 | 31.70 (1.04x) | 30.26 (1.00x) |
| 2048 | 42.14 | 40.12 (0.95x) | 37.54 (0.89x) |
| 4096 | 95.28 | 73.80 (0.77x) | 73.77 (0.77x) |

Regressions live in `tests/kernels/test_paro.py`: the Triton cases build
`rows x out_features` and `rows x in_features` just above 2^31 with only the
tail rows nonzero, the layer cases assert the dispatched route and oracle
agreement, and the #5210/#5260 cases pin the shape-aware crossover, the 7-8B
choice at 641 and 4096 rows, and the small-wide 1024-2047 band. The
wide-prefill case now uses 4096 rows so it still exercises the dense route
for its 896x4864 layer.

## Output width alignment

An output width is packable only in multiples of eight. `pack_awq` writes eight
INT4 codes per `int32`, and Paro reuses that packed layout for every
inference path (CPU ATen, the dense fallback, the AWQ CUDA GEMM and Triton), so
the alignment belongs to the format rather than to one kernel. Both the
selection-time check and the constructor read the same module constant
`PARO_OUT_FEATURES_ALIGN`:

```mermaid
flowchart TD
    A["ParoLinear.validate()<br/>inherited BaseQuantLinear._validate"] --> B["BaseQuantLinear._validate_shape_constraints()"]
    B --> C{"out_features divisible by CONSTRAINTS.out_features_divisible_by, which is [8]?"}
    C -- "No, for example 9" --> R1["False + NotImplementedError<br/>must be divisible by [8]"]
    C -- "Yes" --> D["ParoLinear.__init__"]
    D --> E{"out_features % PARO_OUT_FEATURES_ALIGN == 0?"}
    E -- "No, direct construction" --> R2["ValueError before super().__init__ allocates buffers"]
    E -- "Yes" --> F["AwqTorchLinear.pack(source, scales, zeros)"]
    F --> G["pack_awq(intweight, zeros, bits=4)"]
    G --> H{"iweights.shape[-1] % 8 == 0 and izeros.shape[-1] % 8 == 0?"}
    H -- "No" --> R3["ValueError from pack_awq<br/>defense in depth, unreachable through the public path"]
    H -- "Yes" --> I["qweight / qzeros int32 buffers"]
    classDef blocked fill:#fce8e6,stroke:#a33,color:#111
    class R1,R2,R3 blocked
```

`CONSTRAINTS.out_features_divisible_by` and the constructor guard both read the
single module constant `PARO_OUT_FEATURES_ALIGN`, so the declaration the
backend selector consumes, the constructor, and `pack_awq` cannot drift apart.
`ParoMlxQuantLinear` already declared `[8]` for the same layout; this change
makes the CUDA/CPU class agree with it.

### Previous behavior

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| Declaration consumed by selection | `CONSTRAINTS.out_features_divisible_by = [1]` at `gptqmodel/nn_modules/qlinear/paro.py:104` (pre-fix) | `[PARO_OUT_FEATURES_ALIGN]` = `[8]` at `paro.py:117` |
| Selection-time validation | `BaseQuantLinear._validate_shape_constraints` at `gptqmodel/nn_modules/qlinear/__init__.py:731-733` computed `out_features % 1`, so 9 passed | The same code computes `out_features % 8`, so 9 fails with `NotImplementedError` |
| Direct construction | `ParoLinear.__init__` (`paro.py:115-138` pre-fix) had no width check; 9 failed at `AwqTorchLinear.pack` (`torch_awq.py:141`) | `ParoLinear.__init__` raises `ValueError` at `paro.py:155-161`, before `super().__init__` |
| Auto-padding | `no KERNEL_FEATURE.AUTO_PADDING` at `paro.py:102` (pre-fix), so selection never padded | Unchanged `False` at `paro.py:110`; no unpad exists, so the width is constrained |
| `pack_awq` on an unaligned width | `ValueError: INT4 AWQ packing requires ... divisible by 8` at `packing_utils.py:42-43` | Unchanged; now defense in depth, unreachable through the public path |

This is fail-closed rather than padded: `KERNEL_FEATURE.AUTO_PADDING` is `False` and
no unpad step exists in any Paro forward, so padding the output width would
require changing packing and all four inference paths together. Declaring the
real alignment keeps every accepted width round-trippable.

### Validation

| Test | Invariant |
| --- | --- |
| `test_paro_output_width_declaration_matches_the_packer` | Declaration is `[8]`; `validate` rejects 9 and accepts 8, 16, 64 |
| `test_paro_constructor_rejects_an_unpackable_output_width` | Direct construction of width 9 raises before packing; width 8 still constructs |
| `test_paro_pack_and_forward_round_trips_at_the_packer_alignment` | Width 8 packs, forwards, and matches `_fp32_awq_oracle` exactly |

## Transformers loading

Paro checkpoints are loaded with `GPTQModel.load`. They are not supported
by `transformers.AutoModelForCausalLM.from_pretrained`, because Paro has
its own packed layout and kernel (`ParoLinear`), not a GPTQ layout.

Before issue #4074, `gptqmodel/__init__.py` registered the Paro quant method as
an alias for transformers' `GPTQConfig` and `GptqHfQuantizer`. That path
renamed the method to `gptq`, so optimum kernel
selection then rejected the checkpoint with:

```text
ValueError: Unsupported format: `FORMAT.PARO` for quantization method `METHOD.GPTQ`
```

The alias was removed. `transformers` now fails cleanly with
`Unknown quantization type, got paro`, which names the actual problem
instead of a FORMAT/METHOD mismatch, and `GPTQModel.load` continues to load
Paro checkpoints with `ParoLinear`.

## Fused rotation scale range

The fused rotation loads 16-bit activations into an FP32 shared workspace and
widens channel scales to FP32 before the multiply. The store to the activation
dtype happens once after the Givens sweep, matching
`apply_paro_rotation_reference`. Narrowing an FP32 scale to the activation dtype
first can overflow a representable FP16 product to `inf`/`NaN` or underflow it
to zero (#10239).

| Contract | Invariant |
| --- | --- |
| Scale operand | `channel_scales` is widened to FP32 before multiplication; an FP32 scale tensor is read without narrowing, and the activation-dtype cast happens only at store |
| Test | `tests/test_paro_rotation_scale_dtype_10239.py` covers both FP16 scale-range ends, BF16 scale precision, forward/autograd, and every `cta_m`/`row_pad`/`krot`/`reverse` launch layout |

## Fused rotation backward

When the rotation angles train, `_ParoRotateTensorFunc.backward` runs
`rotate_pair_grad` (`gptqmodel_ext/paro/rotation.cu`). The op sweeps the
rotations in reverse. It rotates the saved output and the incoming gradient
back by `-theta[r]` in shared memory, and records each rotation's angle
gradient from the swept pair. A second launch, `rotate_grad_reduce_kernel`,
folds the per-granule (or per-chunk, above the partial budget) partials.

```mermaid
flowchart TD
    A["load x_grp = y, g_grp = g_out (CTA_M rows, one group)"] --> B["__syncthreads()"]
    B --> C["r = KROT-1 .. 0"]
    C --> D["apply_one(x_grp, -theta[r]); apply_one(g_grp, -theta[r])<br/>thread owns pair (i, j) of rotation r"]
    D --> E["read back own columns i, j for each 4-row granule<br/>partial = sum g_i x_j - g_j x_i"]
    E --> F["__syncthreads() after the readback"]
    F --> C
    F --> G["store x_grp, g_grp"]
    G --> H["rotate_grad_reduce_kernel: fold granules in ascending order"]
    D -. "rotation r-1 rewrites columns another thread still reads" .-> X["write-after-read race (#4461), closed by the barrier at F"]
    classDef blocked fill:#fce8e6,stroke:#a33,color:#111
    class X blocked
```

After the swept step, `x` is the rotation's input and `g = R^T g_out` is the
gradient with respect to that input. For `R = [[c, s], [-s, c]]`,
`dR/dtheta = R J` with `J = [[0, 1], [-1, 0]]`. The angle gradient is
therefore `g_out^T R J x = g^T J x = sum(g_i x_j - g_j x_i)`, with no
sin/cos factor.

| Contract | Before | Now |
| --- | --- | --- |
| Shared-memory ordering | One barrier between `apply_one` and the readback (`rotation.cu:417` at 4bc0413). Nothing ordered the readback of rotation `r` before the `apply_one` writes of rotation `r-1`, so the gradient was sporadically wrong (up to 4.2 on ROCm and 1.7 on CUDA at 2048 features). | The barrier comes after the readback (`rotation.cu:471`). It orders both the write-after-read and the read-after-write between rotations. A thread reads back only columns it wrote itself, so the readback needs no barrier of its own. |
| Launch-plan invariance | One partial per `CTA_M`-row tile (`rotation.cu:436`, `:516`). The autotune picks `CTA_M` by timing, so two cold runs could sum in different orders. Llama-3.2-1B picked 8 vs 16 for its 2048x2048 weight shape, and the checkpoints diverged from layer 0. | One partial per fixed 4-row granule (`kRotatePairGradRowGranule`), or one per launch-plan-independent chunk above the 16 MiB partial budget, folded in ascending order. The result is bit-identical for every `cta_m`/`row_pad`. `cta_m=4` results did not change. |
| Angle gradient | `A cos(theta) - B sin(theta)` on the input-side gradient (`rotation.cu:436`, `paro.py:1143`). This is exact only at `theta == 0`: the error against fp64 autograd was 0.7 / 7.1 / 18.5 for \|theta\| up to 0.05 / 0.25 / 1.0. | `A = sum(g_i x_j - g_j x_i)` in `rotate_pair_grad`, `grad_theta` and the torch fallback. These now match fp64 autograd and the unfused optimizer path. |

The `grad_theta` op is reached only when `rotate_pair_grad` is unavailable.
It still folds its batch chunks with `atomicAdd`, so it is not bitwise
reproducible when the batch has more than 32 rows.

### Validation

| Test | Invariant |
| --- | --- |
| `test_paro_pair_grad_sweep_is_race_free` | 20 launches at 2048 features are bit-identical for every `cta_m`/`row_pad`, and the gradient matches fp64 autograd |
| `test_paro_pair_grad_is_launch_plan_invariant` | x, gradient and angle gradient are bit-identical across all 6 launch plans (1, 1000 and 1001 rows) |
| `test_paro_fused_rotation_theta_grad_matches_autograd` | `rotate_pair_grad`, `grad_theta` and the torch fallback, with and without channel scales, match fp64 autograd for \|theta\| up to 0.8 |
| `test_paro_pair_grad_reduce_folds_tiles_in_ascending_order` | The granule fold equals adding the per-4-row results one at a time |

### Bounded rotation-gradient partials

The per-granule FP32 partials used to grow with the token count
(`[KROT, ceil(rows / 4), hidden / 2]`), reaching 256 MiB for an 8192-row,
8192-hidden prefill.  The sweep now caps that buffer at 16 MiB and 256 chunk
slots.  When the granule count exceeds the cap, one CTA owns a slot of at
least four 4-row granules, loops over its row tiles, and folds each rotation's
granule sums in registers in ascending granule order before writing one partial
per slot; the reduce kernel folds the slot partials in ascending order.  Chunk
boundaries depend only on the granule and slot counts, so the angle gradient
stays bit-identical across `cta_m`/`row_pad` plans.  The flow and before/after
measurements are in
[Paro rotation-gradient partials](kernel-scratch-lifecycle.md#paro-rotation-gradient-partials).

| Test | Invariant |
| --- | --- |
| `test_paro_pair_grad_chunked_partials_match_per_slot_fold` | A chunked sweep is bit-equal to summing the non-chunked per-slot calls in ascending order, and a sub-cap sweep is bit-equal to summing the per-granule calls |
| `test_paro_pair_grad_chunked_launch_plan_invariant` | A chunked shape is bit-identical across all six `cta_m`/`row_pad` plans |
| `test_paro_pair_grad_chunked_matches_fp64_oracle` | A chunked angle gradient matches fp64 autograd within 1e-4 relative / 1e-3 absolute |
| `test_paro_pair_grad_chunked_scratch_is_bounded` | A 2048x4096 prefill keeps the peak at or below 80 MiB (base: 96.06 MiB, bounded: 72.06 MiB) |

| Field | `rotate_pair_grad` |
| --- | --- |
| Operation | Reverse Givens sweep of saved activation `x` and incoming gradient `g`, producing rotated outputs and `dL/dtheta = sum_rows(g_i x_j - g_j x_i)` for every rotation |
| Regimes | Training backward for FP32 and FP16 CUDA activations; decode rows 1-16 and prefill rows 512-8192+; `krot` 1 or 8, group size 128 |
| Dispatch domain | `gptqmodel_paro::rotate_pair_grad` on CUDA, FP32/FP16, `krot` 1/8, `group_size` 128, `cta_m` 4/8/16, `row_pad` 0/2; zero rows return empty outputs without a launch; other dtypes fall back to the Torch backward in `gptqmodel/utils/paro.py` |
| Layouts | Contiguous `x`/`g` `[rows, hidden]`, `idx_ij` int16 `[krot, hidden]`, `theta` `[krot, hidden/2]`, `out_x`/`out_g` same shape/dtype as input (`out_x` is an empty placeholder when `write_x=False`), `grad_theta` FP32 `[krot, hidden/2]` |
| Numerics | Shared-memory Givens sweep in the operand dtype; FP32 per-granule angle-gradient sums folded in ascending slot then granule order; non-chunked results are bitwise identical to the per-granule kernel; chunked results differ only in FP32 summation association (measured max drift 2.6e-4, fp64 oracle within 1e-4 relative / 1e-3 absolute); output dtype follows the input dtype |
| Determinism | Fixed ascending slot and granule order, no atomics; bit-identical across repeated runs and all six `cta_m`/`row_pad` plans, including the chunked path |
| Arch coverage | NVIDIA RTX 4090 (SM 8.9) benchmarked and tested; RTX 5090 (SM 12.0) passed the 30-case regression suite; other CUDA architectures and ROCm/HIP were not built or run here |
| Resources | Shared memory `2 * ROW_STRIDE * 128` elements for `x_grp`/`g_grp`; transient partials at most 16 MiB and 256 slots (`kRotateGradPartialBudgetBytes`, `kRotateGradMaxChunks`); `write_x=False` omits the full-plane `out_x` allocation and store; no persistent scratch or cache |
| Runtime contract | Launch shape comes from the existing `cta_m`/`row_pad` selection; no host sync or data-dependent host branch; unchanged stream and graph-capture behaviour; zero-row calls skip the launch |
| Selectability | `cta_m`/`row_pad` overrides or autotune via `KernelConfig`; the Torch fallback is reached by `_fused_rotate_pair_grad_op` returning `None` (unsupported dtype/device); no new environment switch |

### Bounded backward gradient planes

The autograd wrapper does not consume the inverse-rotated activation returned
by `rotate_pair_grad`, so it passes `write_x=False` and skips that full-plane
allocation and store. Its Python backward saves only the operands its enabled
gradients need, reuses the fresh input-gradient buffer for the FP32 channel
scale product when the input gradient is not requested, fills the FP32 product
in 8 MiB row chunks when operand dtypes differ, and multiplies or chunk-casts
the input gradient in place. The channel-scale `sum(0)` still runs on the same
assembled FP32 plane, so every gradient stays bit-identical to the previous
out-of-place formula.

The old/new diagrams, measurements and regression evidence are in
[Paro rotation backward scratch](kernel-scratch-lifecycle.md#paro-rotation-backward-scratch).

| Test | Invariant |
| --- | --- |
| `test_paro_rotate_pair_grad_skips_unused_activation_output` | `write_x=False` returns an empty activation placeholder and bit-identical input gradient and angle gradient across every launch plan and dtype |
| `test_paro_rotate_pair_grad_skip_omits_activation_plane_peak` | Skipping the store removes one full activation plane from the native call's peak |
| `test_paro_rotation_backward_peak_bounded` | Rotation-stage, all-gradient, angle-only and channel-scale-only backward peaks stay below their bounds (base fails all four) |
| `test_paro_rotation_backward_scale_reuse_matches_out_of_place` | In-place and chunked gradient planes are bit-identical to the out-of-place formula across FP32/FP16/BF16 and scale dtypes |
| `test_paro_rotation_backward_gradients_match_fp64_oracle` | Input, angle and channel-scale gradients match an independent FP64 reference |
| `test_paro_rotate_pair_grad_skip_handles_empty_batch` | Zero-row calls return empty outputs without launching and keep the angle-gradient shape and zero fill |
| `test_paro_rotate_pair_grad_meta_honours_write_x` | Fake-tensor tracing reports the empty activation placeholder and full gradient shapes |

### Bounded fallback tile planes

`apply_paro_rotation` reaches `apply_paro_rotation_vectorized` when the fused
CUDA rotation cannot serve the call (for example `group_size != 128`, a
different `krot`, or a CPU tensor). The fallback splits rows into 8 MiB work
tiles, but each Givens stage used to clone the whole tile into `next_out` and
materialize full-size multiply, add and `where` planes. It also retained the
previous tile until the next loop assignment, so a 64 MiB FP16 output at
`8192 x 4096` kept 44.2 MiB of live scratch.

The inference path now reuses one half-width result plane and one product
plane, scatters both column halves back into the owned work plane, releases
the gathered operands after each stage, and deletes each finished tile after
its output copy. A single-tile call converts one rotation row of `pairs` and
`theta` at a time, avoiding full int64/FP32 table copies beside small decode
work planes; multi-tile prefill converts the tables once and reuses them.
Differentiable calls keep the previous out-of-place stage expressions, so
autograd graphs and gradients stay bitwise identical to the reference.

The old/new diagrams, A/B measurements and red/green evidence are in
[Paro rotation fallback scratch](kernel-scratch-lifecycle.md#paro-rotation-fallback-scratch)
and [Paro rotation fallback tile plane reuse](kernel-scratch-lifecycle.md#paro-rotation-fallback-tile-plane-reuse).

| Test | Invariant |
| --- | --- |
| `test_paro_rotation_fallback_matches_reference_cpu` / `_cuda` | FP16, BF16 and FP32 fallback outputs are bitwise equal to the independent reference across group sizes and scale presence |
| `test_paro_rotation_fallback_handles_padded_pairs` | Fully and partially padded rotation rows leave padded columns unchanged bitwise |
| `test_paro_rotation_fallback_autograd_matches_reference` | Differentiable fallback output and gradients stay bitwise equal to the reference path |
| `test_paro_rotation_fallback_tile_scratch_bounded_cpu` / `_cuda` | 2048 and 8192-row FP16 prefill keep tile scratch below 30 MiB (base fails at 44.2 MiB) |
| `test_paro_rotation_fallback_decode_scratch_bounded_cuda` | Decode rows 1, 4, 8 and 16 stay below 0.20/0.35/0.55/0.95 MiB scratch (base fails all four) |
| `test_paro_rotation_fallback_inference_does_not_mutate_inputs` | Inference fallback leaves activation and scale inputs unchanged |
| `test_paro_compiled_cpu_fallback_matches_eager` / `test_paro_cuda_graph_fallback_replays_changed_input` | Compiled and captured fallback outputs stay bitwise equal after input changes |

| Field | `apply_paro_rotation_vectorized` fallback |
| --- | --- |
| Operation | Per-group Givens rotation with optional channel scale; FP32 accumulation and one final cast for FP16/BF16 inputs |
| Regimes | Any row count, including decode rows 1-16 and prefill rows 512-8192+; group sizes other than 128, `krot` outside 1/8, CPU tensors, or unavailable native extension |
| Dispatch domain | Reached from `apply_paro_rotation` when `_rotation_kernel_ready` or `_rotation_extension_ready_for_call` is false; no AUTO or config change |
| Layouts | Activation `[..., hidden]`, int16 `pairs` `[krot, hidden]`, floating `theta` `[krot, hidden/2]`, optional channel `scales` `[..., hidden]`; output preserves shape and input dtype |
| Numerics | Same operation order as `apply_paro_rotation_reference`: FP32/FP64 work plane, per-stage rounding contract, one activation-dtype store; bitwise equal across dtypes and padding |
| Determinism | Fixed group/rotation iteration order and per-slot scatter; no atomics or random ordering; bitwise identical across CPU/CUDA and compiled/graph replay |
| Arch coverage | CPU and CUDA/ROCm through Torch ops; measured on NVIDIA RTX 4090 (SM 8.9); native CUDA extension path unchanged |
| Resources | One 8 MiB work tile plus one reusable result plane and one product plane (half tile width each); per-stage operands released; no persistent scratch or cache |
| Runtime contract | Shape and dtype metadata gates only; CPU padding skip retains its eager-only check; graph capture and `torch.compile` fallback keep eager parity; differentiable calls stay on the out-of-place path |
| Selectability | Forced by an ineligible group size/`krot`, CPU input, or native extension unavailability; no environment switch or persistent dense cache |

### Bounded differentiable fallback

`apply_paro_rotation_autograd` used to fall back to
`apply_paro_rotation_reference` whenever the fused CUDA rotation could not
serve the call. That reference builds a Python autograd graph that clones the
whole work plane for every Givens stage, and the angle gradient keeps every
stage's gathered operands alive, so the transient peak grew as `krot` times
the activation size. This is the path taken by `ParoLinear` training on CPU
and by `optimize_paro_linear` with the default `fused_rotation=True` when the
native kernel is unavailable, as well as by CUDA layers with a non-128 group
size or an unsupported `krot`.

`_ParoRotationFallbackFunction` now runs the tiled forward and computes the
backward per row tile. Each tile retains at most `krot + 1` stage planes
within a 16 MiB budget and sweeps the gradient in place with the same
expressions as the reference. When only the input needs a gradient, the
backward skips the stage rebuild entirely. When the channel scales need a
gradient, one full-row product plane feeds a single row-axis reduction so the
scale gradient stays bitwise identical to the reference. Forward outputs stay bitwise
identical to the reference; the angle gradient follows the same per-stage
expressions with a bounded row summation order. `dynamo_is_compiling()` keeps
the reference path so traced graphs do not see the Python tile loop.

The old/new diagrams, A/B measurements and red/green evidence are in
[Paro rotation autograd fallback scratch](kernel-scratch-lifecycle.md#paro-rotation-autograd-fallback-scratch).

| Test | Invariant |
| --- | --- |
| `test_paro_rotation_autograd_fallback_matches_reference_cpu` | Forward is bitwise equal and all gradients match the reference within dtype tolerance across FP64/FP32/FP16/BF16, group sizes and scale presence |
| `test_paro_rotation_autograd_fallback_padded_pairs_and_empty_rows` | Padded rotation rows leave outputs unchanged and get zero angle gradients; zero-row batches return shaped empty outputs and zero parameter gradients |
| `test_paro_rotation_autograd_fallback_noncontiguous_and_zero_pairs` | Non-contiguous activations and gradients work, and an empty pair set reduces to channel scaling |
| `test_paro_rotation_autograd_fallback_cpu_peak_bounded` / `_cuda_peak_bounded` | 1024x1024 CPU and 512x2048 CUDA FP32/FP16 full-gradient steps stay below 48 MiB (base fails at 67.8-69.9 MiB CPU and 64.4-66.5 MiB CUDA) |

### Module training path

The backward above is only reachable when the layer calls the autograd
wrapper. `ParoLinear._rotate_inputs` now does so whenever a gradient is
needed (`torch.is_grad_enabled()` and the input, `theta` or `channel_scales`
requires grad), which is the same condition the Paro optimizer already used.
Otherwise it keeps the plain rotation, so inference numerics are unchanged:
the wrapper's forward runs the same fused kernel and returns a bitwise
identical tensor.

The matmul needs the same treatment. The native AWQ GEMM
(`gptqmodel_awq::gemm_forward` and `gemm_forward_fp32_reduce`) and the fused
Triton decode/prefill plans are raw kernel launches with no autograd kernel,
so a gradient taken through them is dropped even when the rotation is
differentiable. `ParoLinear._forward_cuda_awq_kernel` therefore returns
`None` when the rotated operand requires a gradient and lets the dense
reference serve the call, and `ParoTritonLinear` already selects its
differentiable dense plan through `_needs_dense_autograd`.

| Path | Before | Now |
| --- | --- | --- |
| Rotation | `apply_paro_rotation` always, including in train mode | `apply_paro_rotation_autograd` when a gradient is needed; the fused forward stays bitwise identical |
| Native AWQ GEMM | Ran in train mode; `x.grad`, `theta.grad` and `channel_scales.grad` were all `None` on CUDA | Inference keeps the native kernel; a gradient-bearing operand takes the dense reference |
| Upstream parameters | Every parameter before a Paro projection trained on a gradient that missed the projection's residual-stream contribution | The projection contributes its share; a parameter ahead of the layer gets a finite, nonzero gradient |

| Test | Invariant |
| --- | --- |
| `test_paro_linear_cuda_training_gradients_match_reference` | FP16 and BF16 CUDA training gradients for the input, `theta` and `channel_scales` match a dense FP32 reference within the single output rounding |
| `test_paro_triton_linear_cuda_training_gradients_match_reference` | The same contract through `ParoTritonLinear`'s dense plan |
| `test_rotation_dispatch_keeps_the_inference_path` | The autograd wrapper is used only when a gradient is needed; eval and `no_grad` forwards keep the plain and vectorized paths |
| `test_cuda_awq_gemm_is_reserved_for_inference` | The native AWQ GEMM still serves `no_grad` forwards and is skipped only for a gradient-bearing operand |

## Compiled inference and CUDA graphs

`ParoTritonLinear` declares `COMPILE_LEVEL.CUDAGRAPH`: a non-identity layer
traces with `torch.compile(fullgraph=True)`, lowers with Inductor and captures
under `mode="reduce-overhead"`. Two paths used to break that contract (#5225).

- `_resolve_rotation_launch` enters the rotation autotune disk lock and may
  read the launch cache from disk. Dynamo cannot trace a `threading.Lock`
  context manager, so the lock is now checked before it is taken and the
  resolution is trace-safe: while compiling, the process-local launch cache is
  read without a lock, and a cold shape falls back to the native legacy launch
  config instead of touching disk.
- The fused `gptqmodel_paro` rotation ops are CUDA-only. `rotation.cu` now
  registers Meta implementations for `rotate`, `rotate_pair`,
  `rotate_pair_grad` and `grad_theta`, so fake-tensor tracing gets output
  metadata instead of `Operator does not support running with fake tensors`.

A normal eager warmup (or the first eager forward after loading a checkpoint)
loads the JIT extension and resolves the shape into the process-local cache.
If a trace starts cold, the extension is not JIT-built inside the graph and the
reference rotation is used instead, which keeps the trace clean. Measured on
RTX 5090, torch 2.15.0+cu132: a non-identity layer traces to one graph with
zero breaks, and a four-layer model under `optimize(backend="inductor")` goes
from 14 breaks / 4 graphs / 0.47x eager to 0 breaks / 1 graph / 1.34x eager.

| Test | Invariant |
| --- | --- |
| `test_nonidentity_layer_traces_with_zero_graph_breaks` | A non-identity rotation traces with zero breaks and matches eager under `eager`, `aot_eager` and `inductor` |
| `test_nonidentity_layer_reaches_declared_cudagraph_level` | `compile_probe` reaches the declared `CUDAGRAPH` level and captures a CUDA graph |
| `test_fused_rotate_ops_have_fake_tensor_implementations` | `rotate`, `rotate_pair_grad` run under `FakeTensorMode` and report the CUDA metadata |
| `test_optimize_compiles_a_tiny_paro_model_without_breaks` | Model-level `optimize()` installs a forward with zero graph breaks |

## Calibration step batching

Paro's optimizer replays the sampled calibration rows for
`opt_rotation_epochs` + `opt_finetune_epochs` epochs, one optimizer step per
`opt_batch_size` rows. #5175 made every module replay the full row budget
(`opt_train_samples + opt_validation_samples`, 2112 rows with the defaults),
which restored the accuracy the pre-#5175 first-batch fallback had lost but
also multiplied the step count by `ceil(2112 / opt_batch_size)`.

That step loop is launch-bound, not math-bound: each step issues ~40 host
launches (rotation forward/backward, the fused quantize/dequantize STE, the
loss and `AdamW`) over a weight-sized tensor, while the per-step GPU work is a
few hundred microseconds. Wall time therefore tracks the number of steps
almost exactly, and the number of steps is `ceil(train_rows / opt_batch_size)`
per epoch.

The default `opt_batch_size` is 64, so the 2048-row training budget is
replayed in 32 steps per epoch; a 128-row step batch halves that to 16. Every
row is still visited exactly once per epoch: `_chunk_rows` slices the sampled
rows contiguously and concatenating its chunks reproduces the input order. A
larger step batch trades no calibration data for the lower launch count; it
only changes how many rows share one optimizer step.

Because one step covers `opt_batch_size` rows, the step batch also changes how
far a single update moves the parameters. `_stage_learning_rates()` scales the
three stage LRs by `max(1, opt_batch_size / 64)` so the per-epoch update stays
constant, and every scope (`module`, `grouped`, `layer`) applies the scaled
values. Raising the step batch is therefore a pure speed knob: without the
scaling, `opt_batch_size=128` at the old LR cost Llama-3.2-1B about 1% PPL
(#5306).

| Step batch | Steps/epoch | Qwen2.5-0.5B quantize | wikitext-2 PPL |
| --- | --- | --- | --- |
| 64 (default) | 32 | 148.9 s | 20.08 |
| 128 | 16 | 100.5 s | 19.94 |
| 160 | 13 | 87.7 s | 19.97 |
| 256 | 8 | 61.8 s | 20.19 |

The wall times come from #5175. The PPL column was measured before the LR
scaling landed, i.e. with the raw LRs at every step batch; re-measuring it with
the scaling is still open.

| Test | Invariant |
| --- | --- |
| `test_paro_chunk_rows_covers_every_row_exactly_once` | Concatenating the step chunks reproduces the full sampled row set in order, for divisible, ragged and oversized step batches |
| `test_paro_stage_runs_one_step_per_chunk_and_covers_each_epoch` | A stage runs exactly `ceil(rows / batch_size)` steps per epoch and each epoch replays every training row once |
