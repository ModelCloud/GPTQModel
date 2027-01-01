# CDQuant

CDQuant is a calibrated weight-only quantization method that fits an affine
integer grid per output row and input group, then refines the codes against the
calibration Hessian.

## Quantization and load flow

| Stage | Existing quantizer paths | CDQuant path |
| --- | --- | --- |
| Quantize | The run plan selects the processor for the configured method. | `CDQuantProcessor` uses GPTQ's capture hooks and runs the affine-grid solver. |
| Save and load | Each kernel declares its checkpoint tensors. | `CDQuantLinear` validates and stores the affine payload. `GPTQModel.load` resolves it through the same method/format registry. |
| Inference | The selected kernel owns decode and the linear epilogue. | `CDQuantLinear` decodes output-row tiles and adds FP32 bias before the output cast. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["CDQuantProcessor"]
    B --> C["CDQuant.quantize"]
    C --> D{"Below fallback threshold?"}
    D -->|Yes| E["Use identity Hessian"]
    D -->|No| F{"Calibration rows captured?"}
    F -->|Yes| G["Merge FP64 Gram sums"]
    F -->|No| H["Raise calibration error"]
    E --> I["solve_cdquant_weight"]
    G --> I
    I --> J{"Storable affine grid available?"}
    J -->|No| K["Raise scale error"]
    J -->|Yes| L["CDQuantLinear.pack"]
    L --> M["GPTQModel.save"]
    M --> N["GPTQModel.load"]
    N --> O["CDQuantLinear.post_init"]
    O --> P["CDQuantLinear.forward"]
```

## Method

For each output row and input group, the stored grid is
`w ~= scale * code + offset` with `code` in `0 .. 2**bits - 1`. The group size
controls the affine parameters per group; `-1` uses one group over the full
input width. Supported widths are 2, 3 and 4 bits.

The calibration stages are:

1. **OWC** - Optimal Weight Clipping chooses a clipping strength from the
   `j / 50` grid for `j = 1 .. 50`, producing the per-group scale and offset.
2. **OWC-CD** - greedy coordinate descent over the group clipping choices
   against the undamped calibration Hessian.
3. **CD** - greedy coordinate descent over the integer codes against the
   damped Hessian. Near-zero improvements are verified in double precision.
4. **BCD** - randomized block coordinate descent over the integer codes with a
   deterministic seed and replayable block partitions.

The default solver starts with `init_mode="local"` OWC-CD and then runs CD and
BCD. `damping` is the relative Hessian damping for the code stages, and
`damping_space` selects weight-space or code-space damping. `cd_steps` and
`bcd_steps` default to the number of input columns.

The implementation follows [CDQuant v3](https://arxiv.org/html/2406.17542v3)
for the affine residual and greedy coordinate updates. GPT-QModel defines
the packed storage, FP16 grid rounding, and damping options. Both
`scale_rounding` modes filter candidates for FP16 storage. `stored` scores
their FP16-rounded grids and `exact` scores the valid grids in solver
precision. The final projection error uses the decoded stored grid.
Low-sample fallback uses an identity Hessian. With calibration, weighted rows
contribute `X.T @ diag(row_weights) @ X` in FP64.

## Quantization scratch

The solver keeps transient work bounded by row chunks of at most 16M candidate
elements. Candidate construction writes each `[rows, gammas, group_width]`
residual in place and does not retain per-candidate code planes: selected codes
are recomputed from the chosen scale, offset and source weight while assembling
the grid. Equal-width groups are built and assembled as one contiguous stacked
plane, and their initial and refinement scoring runs in bounded group batches
whose extra product plane is at most a quarter of the stored residual plane.
Small shapes fall back to one group per batch so their peak does not grow.
OWC-CD updates all accepted rows across groups in one vectorized scatter instead
of looping over groups with a host synchronization per group.

Damping keeps the initial objective's transient Hessian clone separate from the
OWC-CD candidate planes, then builds one shared Hessian clone with `lambda`
added on the diagonal after the candidates are released and reuses it for the
post-refinement objective, CD and BCD instead of cloning per call. The
objective pair uses one residual plane for both the loss and projection terms.
The weight is cast and, when needed, dead-column masked per row chunk instead
of copying the full weight. Each row chunk writes directly into preallocated
packed, scale, offset and decoded output tensors, and FP64 projection and
calibration-energy sums run in bounded row chunks (`_DECODE_CHUNK_ELEMENT_BUDGET`,
`_PROJECTION_CHUNK_ELEMENT_BUDGET` and `_ENERGY_CHUNK_ELEMENT_BUDGET`). No
scratch is cached between calls.

The codec bounds its own scratch. `pack_codes` and `unpack_codes` convert at most
4M int32 code or byte elements per row chunk instead of materializing a full
int64 padded plane. `encode_affine` writes codes from one owned quotient plane
using grouped broadcasts, with a row/group fallback for non-divisible group
widths. `decode_affine` and `decode_cdquant_weight` unpack into bounded row
chunks and copy codes into the preallocated output before group-broadcast
multiply/add in place, with the same non-divisible fallback. Inference tile
decoding uses the same bounded helper and stays bitwise identical.

Codes, scales, offsets and decoded weights are bitwise unchanged from the
uncached formulation; only FP64 scalar projection and energy sums can round
across chunk boundaries, and diagnostic FP32 loss scalars can differ within
float32 reduction order. See
[CDQuant and ReCast quantization scratch](kernel-scratch-lifecycle.md#cdquant-and-recast-quantization-scratch)
and
[CDQuant codec and candidate scratch](kernel-scratch-lifecycle.md#cdquant-codec-and-candidate-scratch)
for the old/new tensor lifecycles and measurements.

The CDQuant processor also moves the solver payload to CPU before building the
optional EoRA `w - wq` difference and computes that difference in one FP32
plane with `to(copy=True)` plus `sub_` instead of materializing both FP32
operands and the result together. The diff, `wq` snapshot and assigned weight
remain bitwise equal to the original expression. See
[ReCast and CDQuant processor replay scratch](kernel-scratch-lifecycle.md#recast-and-cdquant-processor-replay-scratch)
for the old/new flow and measurements.

## Checkpoint layout

The persisted layout is `cdquant-affine-v1`:

* `cdquant_codes`: `uint8`, row-major packed unsigned codes, low bits first,
  continuous across byte boundaries; unused high padding bits at the end of a
  row are zero.
* `cdquant_scales`: `float16`, one positive scale per row and group.
* `cdquant_offsets`: `float16`, one offset per row and group.

The safetensors header records the method, checkpoint format, layout version,
default bit width, and group size. Per-layer bit-width overrides are recorded
in the quantization config.

With `K = in_features`, `N = out_features`, and `G` equal to the effective
group size, each projection stores `N * (ceil(K * bits / 8) + 4 * ceil(K / G))`
payload bytes. Use `G = K` for `group_size=-1`. For widths divisible by 128
with group size 128, the payload uses 2.25, 3.25, or 4.25 bits per weight.
These figures include both FP16 group parameters. Compute the exact
projection BPW as `8 * payload_bytes / (K * N)`. Bias, file headers, and
other model tensors are separate.

The model keeps only these packed tensors and the canonical linear bias. During
inference, output rows are decoded in bounded tiles in wide precision, the
reduction runs in FP32, the bias is added once in the wide accumulator, and the
result is cast back to the input dtype.

| Kernel contract | Portable Torch backend |
| --- | --- |
| Operation | Decode `scale * code + offset`, multiply by the input rows, and add the canonical bias once. |
| Dispatch | `METHOD.CDQUANT` and `FORMAT.CDQUANT` select `BACKEND.CDQUANT_TORCH` with AUTO or explicit backend selection. CPU, CUDA and ROCm are supported. |
| Shapes | Positive input and output widths with arbitrary alignment. All batch sizes use the same path. Empty batches bypass decoding. Inputs may be strided. |
| Layout | Row-major UINT8 codes, low bit first, plus FP16 group scales and offsets. `post_init` validates padding and group parameters. |
| Numerics | FP32 decoded weights, reduction and bias addition across FP16, BF16 and FP32 activations. The FP32 epilogue disables ambient autocast. The result uses the input dtype. Torch reduction order can vary with matrix shape. |
| Resources | Decoded weight tiles target at most 1,048,576 FP32 values, with a minimum of one output row. Decoding also uses temporary codes and affine operands. Multi-tile output is staged directly into one output buffer in the activation dtype after the wide bias addition, so tiles are not retained for concatenation and the result is not cast again. Pack and checkpoint initialization validate the stored buffers. Direct state-dict loading clears that validation, so the first nonempty forward checks the new payload before decoding. Forward tiles reuse the validated buffers without host scalar reads. Standalone decode validates its input by default. The module retains only the packed payload and bias. |
| Runtime | Eager Torch operations use the current stream. Graph capture and training are unsupported. Device movement and offload follow the weight-only module path. |

## Configuration

Use `CDQuantConfig` with `bits` in `{2, 3, 4}` and a positive `group_size` or
`-1`. `sym` and `desc_act` are not supported. `damping`, `damping_space`,
`owc_cd`, `init_mode`, `cd_steps`, `bcd_steps`, `block_size`, `seed`,
`analytical`, and `scale_rounding` control the solver. Per-layer `dynamic`
overrides may only change `bits`. `layout_version` is fixed at
`cdquant-affine-v1`.

The checkpoint format is not compatible with Transformers or vLLM runtime
loaders; load it with `GPTQModel.load`. Dense export is not provided.
