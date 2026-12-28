# CDQuant

CDQuant is a calibrated weight-only quantization method that fits an affine
integer grid per output row and input group, then refines the codes against the
calibration Hessian.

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

## Checkpoint layout

The persisted layout is `cdquant-affine-v1`:

* `cdquant_codes`: `uint8`, row-major packed unsigned codes, low bits first,
  continuous across byte boundaries; unused high padding bits at the end of a
  row are zero.
* `cdquant_scales`: `float16`, one positive scale per row and group.
* `cdquant_offsets`: `float16`, one offset per row and group.

Each projection stores `out_features * (ceil(in_features * bits / 8) +
ceil(in_features / group_size) * 4)` bytes: packed codes plus two FP16 values
per group. With group size 128 this is 2.25, 3.25, or 4.25 stored bits per
weight at 2, 3, or 4 bits before any row-end packing padding; the exact BPW is
`8 * payload_bytes / (in_features * out_features)`.

The model keeps only these packed tensors and the canonical linear bias. During
inference, output rows are decoded in bounded tiles in wide precision, the
reduction runs in FP32, the bias is added once in the wide accumulator, and the
result is cast back to the input dtype. The portable Torch decoder runs on CPU,
CUDA, and ROCm.

## Configuration

Use `CDQuantConfig` with `bits` in `{2, 3, 4}` and a positive `group_size` or
`-1`. `sym` and `desc_act` are not supported. `damping`, `damping_space`,
`owc_cd`, `init_mode`, `cd_steps`, `bcd_steps`, `block_size`, `seed`,
`analytical`, and `scale_rounding` control the solver. Per-layer `dynamic`
overrides may only change `bits`. `layout_version` is fixed at
`cdquant-affine-v1`.

The checkpoint format is not compatible with Transformers or vLLM runtime
loaders; load it with `GPTQModel.load`. Dense export is not provided.
