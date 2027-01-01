# Iterative-GPTQ

[Documentation index](README.md) · [Preprint](https://doi.org/10.5281/zenodo.25743846) · [Reference code](https://github.com/bryanzhang/Iterative-GPTQ)

Iterative-GPTQ refines a symmetric GPTQ solution independently for each output
row. It fits the scales of all groups in the row together, keeping cross-group
correlations. It spends extra time during quantization and adds no iterative
work to inference. Export settings can still change which kernel a runtime selects.

## Configuration

```python
from gptqmodel import GPTQConfig, IterativeGPTQConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    act_group_aware=True,
    desc_act=False,
    iterative=IterativeGPTQConfig(),
)
```

Pass this configuration to the usual calibrated GPTQ workflow.
`GPTQConfig(iterative=True)` is shorthand for the defaults above.
For a bounded run with fixed zero points, use
`GPTQConfig(iterative=IterativeGPTQConfig(max_rounds=3, mode="symmetric"))`.

| `max_rounds` | Per-row behavior |
| --- | --- |
| `None` (default) | Continue until the codes stop changing or the stored grid stops improving. |
| `0` | Disable refinement, as when omitting `iterative` or setting it to `False`. |
| `1` | Refit the initial scales once. Keep the original codes. |
| `2` or more | Count the initial fit and each subsequent attempt toward the cap. Rows can stop earlier. |

Dynamic rules use the same key. For example,
`dynamic={"proj": {"iterative": None}}` disables refinement for matching
projections. The saved quantization metadata uses `meta.iterative` with
`max_rounds` and `mode`.

On NVIDIA CUDA, the [JIT kernels](#cuda-scoring-and-refinement) are
required for supported operations. The first build needs a working CUDA
toolchain. CPU quantization does not load this extension.

Use W3 or W4, complete contiguous groups of 128, dynamic group fitting,
group-aware ordering, and a linear layer on a device with FP64 support
(CPU or CUDA). Both modes use symmetric initialization. Asymmetric starting
grids, global activation order, static groups, padding and simultaneous solver
refinements such as JointQ or OSAQ are unsupported. Use GPTQ or GPTQ v2 storage.
Mid-quantization checkpoint recovery is unavailable for this refinement.

## Choosing an export mode

Set `IterativeGPTQConfig(mode="symmetric")` to keep the midpoint fixed. The default is `mode="mirror"`.

| Mode | Saved `sym` | Behavior for a negative scale |
| --- | --- | --- |
| `"mirror"` (default) | `false` | Reflect both the code and zero point. Reconstructed weights are unchanged. Select a backend that reads per-group zero points. |
| `"symmetric"` | `true` | Keep the midpoint. Negate the centered codes and re-evaluate any unrepresentable endpoint. Useful for kernels requiring symmetric weights. |

For a stored code `q`, zero point `z`, negative scale `s`, and
`M = 2**bits - 1`, the mirror identity is
`((M - q) - (M - z)) * abs(s) = (q - z) * s`. The zero point changes
from 8 to 7 for W4 and from 4 to 3 for W3. Positive scales pass through.
If any enabled rule uses mirror export, the whole checkpoint declares
explicit zero points, even for layers that only use the midpoint.

With a fixed midpoint, negating W4 code −8 would require +8, outside
the range [−8, 7]. For W3 the same issue arises at −4. For an affected
row the symmetric exporter tries saturation with the current scales and
saturation with a joint refit, keeping the old positive scale wherever the
refit returns a negative one. It scores both complete rows after rounding
the steps to FP16. The best symmetric result starts at the GPTQ solution
and changes only on strict improvement. This preserves the signed search
trajectory while providing a valid rollback point. The two modes can
therefore produce different weights and perplexities.

## Quantization flow

Ordinary GPTQ hands its solution directly to replay and packing. With the
option enabled, the same warm start feeds the following per-row loop.
The score is the calibration mean squared output error, computed using
the original undamped input Gram matrix. Damping affects GPTQ's code
proposal. The fit uses FP64 and a CPU fallback for singular or out-of-range
systems. The solver retains the last accepted row on ties.

Before selecting the packing backend, [the model](../gptqmodel/models/base.py)
resolves the zero-point policy for the entire checkpoint.
[The GPTQ processor](../gptqmodel/looper/gptq_processor.py) restores
symmetric initialization for each module and selects
[IterativeGPTQ](../gptqmodel/quantization/iterative_gptq.py) for enabled projections.

```mermaid
flowchart TD
    V{validate_iterative_gptq} -->|Unsupported| X[Raise ValueError]
    V -->|Valid| A[GPTQ._quantize_guarded]
    A --> B{Refinement enabled and calibrated?}
    B -->|No| P[Use original GPTQ handoff]
    B -->|Yes| F[_fit_scales and round to FP16]
    F --> D{Changed grid and strictly lower _row_loss?}
    D -->|No| E[Stop and keep best exportable row]
    D -->|Yes| U[Update signed row in _refine_rows]
    U -->|symmetric| S[_symmetric_candidate]
    S --> T{Better complete row?}
    T -->|No| K[Retain previous symmetric row]
    T -->|Yes| H[Replace symmetric row]
    U -->|mirror| C{Attempt cap reached?}
    K --> C
    H --> C
    C -->|No| G[Re-encode using cached ordering or _FixedGrid]
    G --> J{Codes changed?}
    J -->|Yes| F
    J -->|No| E
    C -->|Yes| E
    E --> R[_export_grid and finalize_replay_pack]
    P --> W[GPTQ replay and packing]
    R --> W
    classDef reject fill:#fde2e2,stroke:#982020,color:#461313
    classDef success fill:#dcfce7,stroke:#166534,color:#062f18
    class X,K reject
    class W success
```

The saved tensors remain `qweight`, `qzeros`, `scales` and `g_idx`.
For FP16 steps and G128 the unpadded storage per weight is
`bits + (bits + 16) / 128` bits plus the shared group indices.
There is no additional sign tensor or inference-time solver.
Check the selected backend on the target hardware before comparing latency.

### Output-row scheduling

The initial GPTQ pass runs once. CUDA refines all output rows together
when the estimated workspace fits. Smaller batches reduce peak memory
but repeat block updates. Changing the row count can also change GEMM
rounding during error propagation and lead to different codes.
Each row stops independently and each scale covers 128 input columns.

The solver widens the weight slice to FP64 for its norm and matrix product.
On CUDA, it releases the original FP32 Hessian after forming the FP64
Gram matrix. Re-encoding reuses the warm-start factor and column order
when possible. If the fixed-grid solver needs a private FP32 Hessian,
it doubles the Gram entries in FP64 before narrowing them.

After allocating shared buffers, `_cuda_workspace_bytes` budgets half the
driver's free bytes plus half the unused PyTorch reservation on the
projection's device. For input width `d` and `m = d / 128` groups, allow
`64*d + 32*m*m` bytes per row for live vectors and FP64 system scratch.
This is a heuristic. Concurrent allocations and fragmentation can change
the usable space. CPU slices retain the 256-row limit.

```mermaid
flowchart TD
    A[GPTQ warm start and shared buffers] --> B[_cuda_workspace_bytes]
    B -->|CUDA| C[Fit as many rows as the estimate allows]
    B -->|CPU| D[Up to 256 rows]
    C --> E[_refine_rows with private counters]
    D --> E
    E -->|Success| F[Commit rows and counters once]
    E -->|Failure| G{CUDA allocation failure with multiple rows?}
    G -->|Yes| H[Halve count and restart at first unfinished row]
    H --> E
    G -->|No| X[Propagate original error]
    F -->|Rows left| E
    F -->|Complete| P[finalize_replay_pack]
    classDef reject fill:#fde2e2,stroke:#982020,color:#461313
    class X reject
```

On an allocation failure during refinement, retry only the unfinished
rows from the original GPTQ solution and keep the smaller batch limit.
A single-row failure, a failure to allocate shared buffers or a numerical
error propagates to the caller. The retry never changes damping, the round
limit or the storage policy. A proposal with the same integer codes and
FP16-rounded scales stops the row even if changing the batch dimension
shifts the FP64 loss by a rounding unit.

### Bounded refinement scratch

The warm-start replay is converted once to INT8 codes in 512-row slices, so
the full FP32 replay is released before row batches start. A CPU-resident FP32
Hessian is likewise dropped after the FP64 Gram is formed; the solver rebuilds
the FP32 working matrix from the Gram when a row batch retries or re-encodes.

On CUDA, `_fit_scales` contracts the symmetric group system in 1024-column
windows (eight G128 groups). The native group-dot kernel reads each projected
column block independently, so the windowed result is bitwise identical to the
full projection while the transient FP64 scratch is bounded by
`rows x 1024 x 8` bytes. The eager fallback widens one group at a time and
subtracts the original weight in place.

The cached re-encode path reconstructs the permuted FP32 Hessian in 512-row
slices, computes the damped inverse factor once per projection on the first
re-encode, and processes weight rows in 1024-row chunks that write INT8 codes
directly. The factor is released before the final row-loss pass. This avoids
holding a full FP32 decoded weight and a second full permuted copy while the
packed weight and FP64 Gram remain live. The full scratch flow and measured
peak-memory comparison are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#iterative-gptq-refinement-scratch).

## Verification

`tests/test_iterative_gptq_solver.py` checks projected errors against
direct calibration inputs, endpoint handling, stopping and rollback.
`tests/test_iterative_gptq_e2e.py` covers model quantization, saving,
reloading, logits and another save. To isolate the two representations
on one Torch backend, run
`PYTHONPATH=. python tests/benchmark/benchmark_iterative_gptq.py`.
This synthetic benchmark uses exactly representable reflections and reports
median forward times for one and 128 tokens. It does not benchmark automatic
kernel selection or end-to-end generation.

To measure quantization separately, run
`PYTHONPATH=. python tests/benchmark/benchmark_iterative_gptq.py --solver --device cuda --width 2048 --repeats 4`.
Add `--mode symmetric` to measure fixed-midpoint export. The solver
benchmark excludes calibration capture, warms up once, and reports median
time, peak allocated CUDA memory and calibration loss for up to three rounds.
It includes the initial GPTQ pass. Scale fitting computes one triangle of
the symmetric group system. After the first fit, rows whose codes did not
change stop before another solve.
`tests/test_iterative_gptq_cuda.py` also pins the bounded column-window
scale-fit scratch (native and eager) and compares the windowed system against
a direct pairwise FP64 reference.

### CUDA scoring and refinement

On NVIDIA CUDA, Iterative-GPTQ requires its JIT kernels and uses them
automatically for supported operations. The first eligible operation loads
the cached extension or builds it with the CUDA toolchain. A build or load
failure stops quantization and reports the error. CPU runs need no CUDA
toolchain. The initial build can outweigh savings on a single projection.
The solver keeps its per-row stopping decisions and bounded fallback in
Python and uses PyTorch for matrix multiplication and linear solves.

`tests/test_iterative_gptq_cuda.py` checks the native operations and compares
the complete solver against the eager path with both export modes.

| Property | Iterative-GPTQ scale search |
|---|---|
| Inputs | NVIDIA CUDA FP32 weight rows of 128 columns, W3/W4 affine candidates, squared error, optional per-column weights and finite code bounds |
| Output | Contiguous FP32 normalized squared residuals for one candidate chunk, on the input device and current stream |
| Numerics | Round to nearest even, separate multiply and subtract, preserve PyTorch reduction order and first-minimum selection |
| Fallback | Use the eager scorer on unsupported layouts, devices or exponents |

During refinement, the dense group-dot kernel contracts each contiguous FP64
projection with its corresponding 128 signed INT8 codes. Each warp reduces
four adjacent products per lane in FP64, then combines lanes at offsets
16, 8, 4, 2 and 1. The result is one FP64 number per row and group. The
eager multiply and sum remain the reference for other layouts and devices.

### Reusing the scale fit for row comparisons

For a symmetric Gram matrix `G`, the scale fit already computes
`A = Bᵀ G B` and `b = Bᵀ G w`, where `B` contains the grouped codes.
NVIDIA CUDA compares the rounded scales using `sᵀ A s − 2 sᵀ b`.
The omitted term `wᵀ G w` is constant across all proposals for a row,
including proposals with different codes. This avoids a full-width FP64
matrix multiplication for each score.

A rounding margin uses the absolute row sums of `G`, the input width,
and bounds on the weight and reconstruction norms. Close comparisons,
nonfinite differences and rows with unconstrained groups are checked
directly on both residuals. Symmetric export switches to direct scoring
for the rest of the batch if a negative step could require clipping.
The reported loss always uses the full residual and the undamped Gram.
CPU and nonsymmetric Gram inputs use direct scoring throughout.

### Lossless CUDA workspace compression

On NVIDIA CUDA, the solver attempts to pack the FP32 weight copy as NF28 and the
FP64 weight–Gram product as NF57. Both use the eight-value layouts from
`gptqmodel_nfx`. These are private scratch buffers. Checkpoint tensors
and inference formats stay unchanged.

| Operation | Input and output contract |
|---|---|
| Pack | Contiguous FP32 or FP64 G128 rows, with a bounded table of raw bits for groups outside the exponent window |
| NF28 read | Decode selected rows into FP32 for re-encoding, FP64 for multiplication, or directly into the FP64 reconstruction error |
| NF57 contraction | Decode four values per lane and multiply by signed INT8 codes using the same FP64 reduction order as the dense kernel |

Each operation uses the input device and current CUDA stream. The escape
budget is one group per 32 groups for NF28 and one per 100 for NF57,
with a minimum of one. For NF57 matrices with at least 65,536 groups,
the solver samples about 4,096 groups at an odd stride. If more than 2%
contain exponents below the sample window, it keeps the dense matrix.
This heuristic can skip a compressible matrix. Every attempted pack
still checks the full escape count. If a table would overflow or packing runs out
of memory, the solver keeps that matrix dense. Row batches can share
the packed weights and escape table. The FP64 product belongs to one
batch. The implementation reuses the warm-start factor and group order
when available and returns a full-batch result without an extra copy.

### Capture and diagnostics

When shared-input deduplication is enabled, compatible Iterative-GPTQ projections
such as Q, K and V accumulate one calibration Hessian. Each solver receives
its own working copy. FEED-augmented experts follow GPTQ's calibration threshold
policy throughout refinement, including fixed-grid retries.

After quantization, inspect `model.iterative_gptq_diagnostics["layers"]` by
module name. DeepSeek V4.1 Flash and ERNIE 5.5 projection reports include
`iterative_gptq_diagnostics` for each enabled group.

- `tried` and `accepted` count rows per round. Empty lists mean no refinement ran.
- `nf28` and `nf57` count packing outcomes by batch. Missing counters are zero.
  `packed` indicates success. Dense storage reasons are `unsupported`, `predicted_overflow`, `overflow`
  and `oom`. CPU execution uses the dense path.
- `escape_groups` counts groups requiring raw storage, including overflow attempts.
  Skipped packs do not contribute an escape count.
  `dense_bytes` and `allocated_bytes` sum source and retained payload sizes across
  completed batches, including reserved escape capacity. These totals do not
  measure peak VRAM.

Run `PYTHONPATH=. python tests/benchmark/benchmark_iterative_nfx.py` on CUDA to
compare a single exponent window with independent 1024-row and 256-row windows.
The benchmark checks bitwise reconstruction and times packing, including copies
of dense fallback tiles. Production uses one window per packed matrix.
