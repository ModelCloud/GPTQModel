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
group-aware ordering and a linear layer. Quantization requires
CPU or NVIDIA CUDA with FP64 support.
All modes use symmetric initialization. Asymmetric starting
grids, global activation order, static groups, padding and simultaneous solver
refinements such as JointQ or OSAQ are unsupported. Positive-scale exports
support GPTQ and GPTQ v2 storage.
Mid-quantization checkpoint recovery is unavailable for this refinement.

## Choosing an export mode

The default is `mode="mirror"`. Choose a fixed-midpoint mode only when the target backend supports its scale convention.

| Mode | Saved `sym` | Behavior for a negative scale |
| --- | --- | --- |
| `"mirror"` (default) | `false` | Reflect both the code and zero point. Reconstructed weights are unchanged. Select a backend that reads per-group zero points. |
| `"symmetric"` | `true` | Keep the midpoint. Negate the centered codes and re-evaluate any unrepresentable endpoint. Useful for kernels requiring symmetric weights. |
| `"signed"` (experimental) | `true` | Keep both the original integer codes and the sign of each FP16 scale at the fixed midpoint. Torch on CPU or NVIDIA CUDA. W4 also supports explicit Marlin inference in FP16. |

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
trajectory while providing a valid rollback point. Mirror and symmetric
export can therefore produce different weights and perplexities.

### Native signed scales

```python
from gptqmodel import BACKEND, GPTQConfig, IterativeGPTQConfig, PlacementConfig
from gptqmodel.quantization import FORMAT

config = GPTQConfig(
    bits=3, group_size=128, sym=True, format=FORMAT.GPTQ_V2,
    placement=PlacementConfig(device="cpu"), iterative=IterativeGPTQConfig(mode="signed"),
)
backend = BACKEND.TORCH
```

Quantize with Torch. For NVIDIA CUDA, set `placement=PlacementConfig(device="cuda:0")` in the config.
On reload, pass `placement=PlacementConfig(device="cpu")` or
`placement=PlacementConfig(device="cuda:0")` to `GPTQModel.load`.
AUTO selects TorchLinear on both devices, including the export shell
used when saving a reloaded model.

| Reload backend | Device | Signed format |
| --- | --- | --- |
| `BACKEND.TORCH` or `BACKEND.AUTO` | CPU or NVIDIA CUDA | W3 and W4, Torch |
| `BACKEND.MARLIN` | Supported NVIDIA CUDA device | W4 only, explicit `dtypes=DtypeConfig(compute=torch.float16)` |

For Marlin, load the signed W4 checkpoint with FP16 compute. The loader
checks the original zero points before replacing them with the kernel's
implicit midpoint. It permutes the signed scales along with the packed
weights. BF16 compute can round an FP16 step, so the signed Marlin path
rejects that request. Use Torch for W3 or BF16. The Hugging Face bridge
rejects signed metadata. Third-party readers may ignore the marker. Use
mirror when the target runtime reads explicit zero points but has no
verified signed-scale support.

The checkpoint uses GPTQ v2 with int32 packed words, a fixed midpoint
`z = 2**(bits - 1)` and contiguous groups. It declares
`meta.gptq_signed_scales=true` if any enabled rule requires signed storage.
The writer also records `gptq_signed_scales="true"` in the safetensors header.
Dynamic rules may choose ordinary symmetric GPTQ or symmetric export for
other projections. Mirror requires a different checkpoint-wide zero-point
policy and cannot be mixed with signed export. Zero rounds disables
refinement, so that rule does not request signed storage.

[The signed packer](../gptqmodel/nn_modules/qlinear/_signed_scales.py)
recovers `q = round(Wpack / s) + z` in FP32 and verifies the exact
reconstruction in the source dtype before packing. The explicit-code
path requires finite FP16 steps with magnitude in
`[2**-24, 65504 / z]`, including the case `q = 0`. Loading checks the
original midpoint and contiguous group map. A mismatched zero point
fails validation before the first forward.

On NVIDIA CUDA, TorchLinear uses the existing packed CUDA decoder when
eligible. It multiplies the centered code by the signed step in FP32
before narrowing. Other layouts use eager Torch. In W3, eager BF16
decoding can round the scale before multiplication, so outputs can
differ slightly across these paths. Use one activation dtype per instance.

The CUDA solver comparisons below cover the two positive-scale exports.

### Signed export and reload

| Decision on `0e02132a6` | Previous behavior | With `mode="signed"` |
| --- | --- | --- |
| `quantization/iterative_gptq.py:163` | Export positive magnitudes | Keep the signed step and fixed midpoint |
| `nn_modules/qlinear/__init__.py:3164` | Explicit codes require positive steps | Check the signed grid before writing buffers |
| `models/loader.py:4188` | Normal backend selection | Use Torch on CPU or NVIDIA CUDA, or request W4 FP16 Marlin on CUDA |
| `utils/model.py:3418` | Repair symmetric W4 zero points | Validate the original signed layer's zero points |

```mermaid
flowchart TD
    A{"GPTQConfig.uses_signed_scales()"} -->|No| B[Existing export policy]
    A -->|Yes| C{"signed_scale_backend on CPU or NVIDIA CUDA?"}
    C -->|Unsupported| X[Raise ValueError]
    C -->|Torch or AUTO| D["_export_grid keeps q, z and s"]
    D --> E{"recover_signed_codes and validate_signed_grid"}
    E -->|Invalid| X
    E -->|Valid| F["pack_with_codes and save"]
    F --> G{"GPTQModel.load checks metadata and backend"}
    G -->|Mismatch| X
    G -->|Torch| H{"TorchLinear.post_init checks original grid"}
    G -->|Explicit CUDA W4 FP16| J{"MarlinLinear.post_init checks original grid"}
    J -->|Invalid| X
    J -->|Valid| K["Repack weights and permute signed scales"]
    H -->|Invalid| X
    H -->|Valid| I["TorchLinear._forward_dequantized"]
    classDef reject fill:#fde2e2,stroke:#982020,color:#461313
    classDef success fill:#dcfce7,stroke:#166534,color:#062f18
    class X reject
    class I,K success
```

The signed path supports both decode and prefill with no token-count
threshold. For a linear projection with shape `[out, in]`, the logical scale
table has shape `[in / 128, out]`. There is no padding or extra sign tensor.
The eager path only expands weights for the current operation. Marlin
uses its existing packed kernel. Other specialized kernels, graph capture,
compiled Torch inference and accelerator offload are unverified.

### Signed Marlin checkpoint validation

Signed W4 G128 checkpoints store a fixed midpoint of 8. Marlin expands the zero points to INT32 to validate the original signed grid before modifying checkpoint tensors. After validation the symmetric kernel uses the implicit midpoint. Releasing the decoded table at that boundary avoids overlapping it with the native weight repack allocation.

| Stage | Before | After |
|---|---|---|
| Validate signed grid | Check original scales, zero points and group indices | Unchanged |
| Invalid grid | Raise before repacking | Unchanged |
| Repack valid weights | Retain decoded zero points until post-init returns | Release decoded zero points before repacking |

```mermaid
flowchart LR
    A[Expand zero points] --> B[Validate signed grid] --> C[Repack weights] --> D[Release decoded zeros]
```

```mermaid
flowchart LR
    A[Expand zero points] --> B[Validate signed grid] --> C[Release decoded zeros] --> D[Repack weights]
```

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
    U -->|mirror or signed| C{Attempt cap reached?}
    K --> C
    H --> C
    C -->|No| G[Re-encode using cached ordering or _FixedGrid]
    G --> J{Codes changed?}
    J -->|Yes| F
    J -->|No| E
    C -->|Yes| E
    E --> R[_export_grid and finalize_replay_pack]
    P --> W[GPTQ replay and packing]
    R -->|mirror or symmetric| W
    R -->|signed| Q[Check integer recovery and fixed midpoint]
    Q -->|Valid| A1[Pack explicit codes and signed FP16 scales]
    Q -->|Invalid| X
    classDef reject fill:#fde2e2,stroke:#982020,color:#461313
    classDef success fill:#dcfce7,stroke:#166534,color:#062f18
    class X,K reject
    class W,A1 success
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
projects it over a bounded row window while keeping the full column width, so
each dot product preserves the full-row reduction order. The weight–Gram
product and the direct row loss also process bounded row windows, and subtract
the original weight in place.

The cached re-encode path reconstructs the permuted FP32 Hessian in 512-row
slices, computes the damped inverse factor once per projection on the first
re-encode, and processes weight rows in 1024-row chunks that write INT8 codes
directly. The factor is released before the final row-loss pass. This avoids
holding a full FP32 decoded weight and a second full permuted copy while the
packed weight and FP64 Gram remain live. The full scratch flow and measured
peak-memory comparison are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#iterative-gptq-refinement-scratch)
and [residual row scratch](kernel-scratch-lifecycle.md#residual-gptq-fallback-and-iterative-gptq-row-scratch).

## Verification

`tests/test_iterative_gptq_solver.py` checks projected errors against
direct calibration inputs, endpoint handling, stopping and rollback.
`tests/test_iterative_gptq_e2e.py` covers model quantization, saving,
reloading, logits and another save. To compare symmetric and mirror exports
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
the complete solver against the eager path with both positive-scale modes.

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

The native packer reserves the full bounded escape capacity before the live
escape count is known. The wrapper releases that reserve before returning:
when at least 2 MiB of reserved storage would be freed, the live escape rows
are copied into an exact allocation and the full reserve is dropped. Smaller
reserves stay attached to the logical view because their copy launch costs
more than the allocation saves. The wire layout and decoded values are
unchanged; the scratch comparison is in
[Iterative-GPTQ NFX escape-table retention](kernel-scratch-lifecycle.md#iterative-gptq-nfx-escape-table-retention).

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
  completed batches. `allocated_bytes` counts the escape storage actually
  retained, including a small reserve left attached to a logical view. These
  totals do not measure peak VRAM.

Run `PYTHONPATH=. python tests/benchmark/benchmark_iterative_nfx.py` on CUDA to
compare a single exponent window with independent 1024-row and 256-row windows.
The benchmark checks bitwise reconstruction and times packing, including copies
of dense fallback tiles. Production uses one window per packed matrix.
