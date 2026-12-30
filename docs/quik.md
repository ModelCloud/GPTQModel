# QUIK

QUIK (arXiv:2310.09259v2) is a clean-room implementation of mixed-precision
weight and activation quantization. It keeps the input columns with the
largest calibration activation magnitude in full precision and applies
GPTQ-style error feedback only to the remaining columns. The full-precision
columns absorb the residual error from the low-bit body.

## Quantization and load flow

| Stage | QUIK path |
| --- | --- |
| Capture | `QuikProcessor` inherits GPTQ activation capture and Hessian accumulation, and records the per-input maximum activation magnitude. |
| Solve | `QUIK` sorts activation scales with a stable ascending order, moves the largest columns to the full-precision tail, fits symmetric row scales on the low-bit columns, and runs GPTQ feedback into the tail. |
| Save and load | `QUIKLinear` declares the `quik-v1` payload and restores it through the method/format registry. |
| Inference | `QUIKLinear` decodes packed low-bit rows in tiles. With 16-bit activations it performs a direct FP32 matmul; with 4-bit activations it quantizes each token, uses an integer-style dot product with the stored row scales, and applies the stored static row sum and full-precision tail. |

## Method

Let `W` be the `[out_features, in_features]` weight, `X` calibration rows, and
`H = 2 X^T X` the captured Hessian. The input columns are ordered by the
calibration activation `amax`; the largest `F` columns are kept in full
precision and the remaining `L = K - F` columns form the low-bit body. Dead
Hessian columns are zeroed in the working weight and their diagonal is
replaced with one before damping. Damping is `damp_percent * mean(diag(H))`.

Each output row uses a symmetric grid with scale
`s = max(abs(w_low)) / (2**(bits-1) - 1)` and zero point fixed at zero. Codes
are rounded to nearest-even and clipped to `[-2**(bits-1), 2**(bits-1)-1]`.
An all-zero row uses `1 / (2**(bits-1) - 1)` as its scale. Supported weight
widths are 4 and 8 bits. Supported activation widths are 4 and 16 bits; 16
means weight-only inference.

The per-token 4-bit activation path uses
`m = min(x_low)`, `d = max((max(x_low) - m) / 15, 1e-6)`, and
`u = clamp(round((x_low - m) / d), 0, 15) - 8`. The output is corrected with
`(m + 8 d) * sum_i(s_i * code_i)`, which is stored once per output row as
`quik_rows_sum`.

## Checkpoint layout

The persisted layout is `quik-v1`:

* `quik_qweight`: `int32` words, shape
  `[out_features, ceil(bits * (in_features - kept_columns) / 32)]`. Low
  nibbles hold even columns and high nibbles hold odd columns for 4-bit codes;
  8-bit codes occupy one byte each. Unused tail bits are zero.
* `quik_scales`: model storage dtype (`float16`, `bfloat16`, or `float32`),
  shape `[out_features]`, strictly positive.
* `quik_kept_weight`: model storage dtype, shape
  `[out_features, kept_columns]`, full-precision tail in permuted order.
* `quik_perm`: `int32`, shape `[in_features]`, stable ascending activation
  order.
* `quik_inv_perm`: `int32`, shape `[in_features]`, inverse permutation.
* `quik_rows_sum`: model storage dtype, shape `[out_features]`, static sum of
  decoded low-bit weights.
* `bias`: optional canonical linear bias, preserved at its source dtype.

For `N = out_features`, `K = in_features`, `F = kept_columns`, and storage
width `S` bytes, the payload is
`N * ceil(B * (K - F) / 8) + 2 N F + 2 N S + 8 K` bytes (plus optional bias),
excluding container headers. For `N = K = 4096`, `F = 256`, `B = 4`, and
`S = 2`, this is 10,010,624 bytes, or 4.7734375 bits per original weight.
