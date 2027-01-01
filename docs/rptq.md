# RPTQ

RPTQ (Reorder and Quantize, [arXiv:2304.01089v4](https://arxiv.org/abs/2304.01089v4))
clusters input channels by their calibration activation ranges, reorders the
input channels so each cluster is contiguous, and fits one asymmetric affine
grid per output row and input cluster. GPT-QModel's implementation is
clean-room from the paper; no code was copied from the authors' repository.

## Method

For a linear layer with weight `W` shaped `[out, in]`, calibration inputs `X`,
and channel ranges `X_min`, `X_max`, RPTQ:

1. Clusters input channels by their `(min, max)` calibration features with a
   deterministic CPU FP64 K-Means. Cluster identifiers follow the first
   occurrence in original channel order; channels inside a cluster keep their
   original order. Empty clusters are deterministically reassigned.
2. Permutes the weight columns into cluster order. The stored permutation is
   `new -> old`; `forward` gathers input channels with it and the decoded
   weight is restored to the original input order.
3. Fits one FP16 scale and INT16 zero point per output row and cluster using
   the paper's affine equations:

   `s = (h - l) / 2^k`, `z = -round((h + l) / (2s))`,
   `q = clamp(round(x / s) + z, -2^(k-1), 2^(k-1) - 1)`,
   `x_hat = s * (q - z)`.

   Rounding is round-half-to-even. Scales are rounded to FP16 before the zero
   point is computed, and the encoder uses the stored scale. Constant clusters
   use `s = max(|v|, 1e-4) / 2^(k-1)`; scales are bounded to `[1e-4, 1e4]`.
   Near-constant large offsets widen the scale to keep the zero point inside
   INT16; an offset that still cannot be stored raises an error.
4. Optional GPTQ error feedback (`solver="gptq"`, default) quantizes columns in
   cluster order. `hessian_mode="full"` uses the full-layer Hessian with each
   column's own cluster grid; `hessian_mode="block"` factorizes each cluster's
   diagonal block independently. Blocks never cross a cluster boundary, and
   each cluster's grid is refitted from the current error-adjusted weights when
   that cluster is entered, mirroring group-grid refitting in GPTQ. The
   propagated error is divided by the pivot of the upper Cholesky factor of
   the inverse damped Hessian before
   being applied to later columns and blocks. Dead Hessian diagonals are
   replaced with 1 and their weight columns are zeroed. When a cluster
   contains a dead column, the affine grid spans `min(low, 0) .. max(high, 0)`
   over `2^k - 1` steps before scale rounding, with an exact zero for the
   dead column. Factorization failure raises instead of falling back
   to RTN.
5. Activation quantization is enabled when `activation_bits < 16`. With
   `activation_dynamic=True` (default), every activation row derives its own
   FP32 affine grid per cluster from that row's channel range. The grid uses
   a positive scale floor, and fake-quantized values stay within the finite
   FP32 range. With `activation_dynamic=False`, the
   calibrated per-cluster activation range produces one FP16 scale and INT16
   zero point per cluster. At inference the gathered activation rows are
   fake-quantized per cluster before the matrix multiply.

## Calibration replay

| Stage | Before review | Current flow |
| --- | --- | --- |
| Activation grids | Fit a stored static grid for every activation mode | Fit a static grid only for calibrated low-bit static activation |
| Subset and layer replay | Run a dense source-dtype linear on fake-quantized inputs | Run the packed projection with its deployment arithmetic |
| Checkpoint validation | Expand the entire code stream | Inspect the unused high bits of each row's last byte |

```mermaid
flowchart TD
    A["RPTQ.add_batch captures calibration rows"] --> B["RPTQ.quantize creates packed payload"]
    B --> C["RPTQProcessor.process installs temporary RPTQLinear"]
    C --> D["RPTQLinear.forward supplies subset and layer replay"]
    D --> E["prepare_layer_post_quantize removes the temporary projection"]
    E --> F["submodule_finalize packs and publishes the permanent projection"]
```

The optional fallback uses RTN when calibration samples are below the fallback
threshold or absent. Without samples, clustering uses the weight column ranges
as a proxy for activation ranges.

## Checkpoint layout

The persisted layout is `rptq-cluster-v1`:

* `rptq_codes`: `uint8`, packed signed codes in cluster order, little-endian
  bit stream across input columns. For 4-bit codes the even column occupies
  the low nibble and the odd column the high nibble; unused padding bits are
  zero.
* `rptq_scales`: `float16`, one positive scale per output row and cluster.
* `rptq_zeros`: `int16`, one zero point per output row and cluster.
* `rptq_perm`: `int32`, `new -> old` input-channel permutation.
* `rptq_bounds`: `int32`, `clusters + 1` cumulative cluster boundaries.
* `rptq_act_scales`, `rptq_act_zeros`: `float16` / `int16` per cluster.
  Dynamic and 16-bit activation modes write unit scales and zero points of 0.
* Optional `bias`: `float32`.

Checkpoint metadata records the bit widths, activation mode (`rptq_activation_dynamic`),
cluster count, solver and Hessian mode alongside the layout identifier.

With `O = out_features`, `C = in_features`, `G = clusters`, and `k = bits`,
the projection payload is
`O * ceil(C * k / 8) + 4 * O * G + 4 * G + 4 * C + 4 * (G + 1)` bytes, plus
`4 * O` for a bias. For `O = C = 4096`, `G = 32`, `k = 4`, this is 8,929,540
bytes or 4.2578 bits per weight. File headers, dense tensors and runtime
buffers are excluded.

## Configuration and limitations

Use `RPTQConfig` with `bits` in `{2, 3, 4, 8}` and `activation_bits` in
`{3, 4, 8, 16}`. `activation_dynamic` defaults to `True`; static calibrated
activation grids can be selected with `activation_dynamic=False`. `group_size`
must be `-1`, `sym` and `desc_act` must be `False`. `clusters` defaults to 32
and must satisfy `1 <= clusters <= in_features`. `solver` is `gptq` or `rtn`;
`hessian_mode` is `full` or `block`. `damp_percent` defaults to 0.01. Per-layer
`dynamic` rules may override `bits` and `activation_bits` only.

This release covers linear layers only. It does not reorder LayerNorm,
attention heads, output rows or KV cache, and does not fuse adjacent layers.
The portable Torch kernel runs on CPU, NVIDIA CUDA and AMD ROCm. Graph capture
and training are unsupported. Checkpoints are GPT-QModel-only; load them with
`GPTQModel.load`. Dense export is refused because the packed payload is the
authoritative layout.

## Scratch lifecycle

Packed codec packing/unpacking, `RPTQLinear` weight-tile decode and the
`solve_rptq_weight` solver stage their full-width temporaries in bounded row
chunks rather than materializing whole-projection INT64, FP32 or FP64 planes.
The forward path gathers activation columns before casting to FP32 and applies
dynamic activation fake-quantization in place on its owned FP32 plane. The
solver owns one permuted weight and Hessian buffer, reuses them for the GPTQ
loop, and accumulates the FP64 MSE and projection statistics in bounded chunks.
The EoRA FP32 weight difference is filled in row chunks, replay buffers are
copied directly into pre-moved buffers, decode reuses one scale/zero column
plane at a time, activation fake-quant rounds and rescales one cluster plane in
place, finite and code-range checks scan bounded row slices, and the GPTQ
solver releases its permuted Hessian after computing the inverse-Cholesky
factor. No dense or expanded weight cache is retained. See
[RPTQ scratch lifecycle](kernel-scratch-lifecycle.md#rptq-scratch-lifecycle) and
[RPTQ residual processor, decode and solver scratch](kernel-scratch-lifecycle.md#rptq-processor-decode-and-solver-residual-scratch)
for the before/after flows, measured peaks and the scratch contract.

## Kernel contract

| Field | Portable Torch backend |
| --- | --- |
| Operation | Gather input columns, optionally fake-quantize each cluster's activations with per-row or calibrated grids, decode weight tiles as `scale * (code - zero)`, multiply in FP32, add bias once in FP32, cast to the input dtype. |
| Regimes | Any batch size and token count; linear dimensions with arbitrary alignment. |
| Dispatch | `METHOD.RPTQ`, `FORMAT.RPTQ`, `BACKEND.RPTQ_TORCH`; AUTO selects the same class on CPU, CUDA and ROCm. |
| Layouts | Packed UINT8 codes, FP16 scales, INT16 zeros, INT32 permutation and bounds, FP16/INT16 activation parameters. No padding alignment requirement. |
| Numerics | FP32 weight decode and reduction; FP32 bias epilogue under disabled autocast. Output dtype equals input dtype (FP16, BF16 or FP32). Torch reduction order may vary by shape. |
| Determinism | Clustering and codes are deterministic for identical calibration inputs; reduction order follows the backend. |
| Arch coverage | CPU, CUDA and ROCm through PyTorch operations; no native kernel. |
| Resources | Decoded weight tiles target at most 1,048,576 values, decoded rows in 1M-value chunks (one chunk per forward tile), codec row chunks at 1M values, and solver staging at 524,288 values. No persistent dense weight copy is kept. |
| Runtime | Eager operations on the current stream; graph capture and training are not supported. |
| Selectability | Use `backend="rptq_torch"` to force the portable path. |
