# QUIK

QUIK (arXiv:2310.09259v2) is a clean-room implementation of mixed-precision
weight and activation quantization. It keeps the input columns with the
largest calibration activation magnitude in full precision and applies
GPTQ-style error feedback only to the remaining columns. The full-precision
columns absorb the residual error from the low-bit body.

* [QUIK: Towards End-to-End 4-Bit Inference on Generative Large Language
  Models](https://arxiv.org/abs/2310.09259v2) by Saleh Ashkboos, Ilia Markov,
  Elias Frantar, Tingxuan Zhong, Xincheng Wang, Jie Ren, Torsten Hoefler,
  and Dan Alistarh. [Citation and BibTeX](citations.md#citations)
* Reference implementation [IST-DASLab/QUIK](https://github.com/IST-DASLab/QUIK)
  ([commit 9558d71](https://github.com/IST-DASLab/QUIK/tree/9558d7121c698174fc93940e0b52c38c746c97ea), Apache-2.0).
* GPT-QModel implements QUIK in `gptqmodel/quantization/quik.py`,
  `gptqmodel/quantization/quik_codec.py`, `gptqmodel/nn_modules/qlinear/quik.py`,
  and `gptqmodel/looper/quik_processor.py`.

## Quantization and load flow

| Stage | QUIK path |
| --- | --- |
| Capture | `QuikProcessor` inherits GPTQ Hessian accumulation. `QUIK` records a per-input activation maximum on each capture device and merges the maxima on the solve device. |
| Solve | `QUIK` sorts activation scales with a stable ascending order, moves the largest columns to the full-precision tail, fits symmetric row scales on the low-bit columns, and runs GPTQ feedback into the tail. |
| Save and load | `QUIKLinear` declares the `quik-v1` payload and restores it through the method/format registry. |
| Inference | `QUIKLinear` decodes packed low-bit rows in tiles. With 16-bit activations it performs a direct FP32 matmul; with 4-bit activations it quantizes each token, uses an integer-style dot product with the stored row scales, and applies the stored static row sum and full-precision tail. |

The quantizer and loader resolve the same tail width from the run config and
the matching dynamic rule. An explicit `kept_columns` wins over `keep_ratio`
in the same rule. A ratio in a dynamic rule overrides the run-level count.
Set `kept_columns` to zero to disable the tail, or to `None` to use the ratio.
The ratio times the input width is rounded half up.

```mermaid
flowchart LR
    A["QuikConfig and dynamic rule"] --> B["resolve_quik_kept_columns"]
    B --> C["QUIK solve and QuikProcessor packing"]
    C --> D["quik-v1 checkpoint"]
    B --> E["QUIKLinear construction"]
    D --> F["quik_tensor_rules"]
    E --> F
    F --> G["QUIKLinear forward"]
```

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

For each token, the 4-bit activation path computes `m = min(x_low)` and
`r = max(max(x_low) - m, 15e-6)` in FP64. The unsigned grid code is
`q = clamp(round(15 * (x_low - m) / r), 0, 15)`, with rounding to nearest-even.
The grid spacing is `d = r / 15`. The A4 path selects the integer grid origin
`z = clamp(round(-15 m / r), 0, 15)`, which places `o = m + z d` as close to
zero as the grid allows within the token's range, and the centered codes are
`e = q - z`. The origin is computed as `(15 m + z r) / 15` in FP64
before conversion to FP32. The low-bit contribution is then
`o * quik_rows_sum + (e @ codes.T) * (d * scale)`, where `quik_rows_sum` is
the static sum of decoded low-bit weights for each output row. Combining the
centered integer dot before scaling keeps the large offset term from
cancelling against a fixed `8 d` correction in FP32.

This Torch implementation uses max-absolute weight scales, while the QUIK
paper describes a weight-clipping search. It supports both A4 and weight-only
A16 and uses Torch matmul in FP32 for the low-bit dot product. The published
INT4 kernels, their performance results, and their weight format are specific
to the paper's implementation. [QUIK paper](https://arxiv.org/html/2310.09259v2#S3)

| Runtime property | QUIK Torch |
| --- | --- |
| Selection | AUTO for the QUIK method and format, or explicit `BACKEND.QUIK_TORCH` |
| Inputs | FP16, BF16 or FP32 on CPU, CUDA and ROCm, for decode and prefill. W4 or W8, with A4 or A16. Projection widths need no alignment. |
| Reduction | FP32 dot product and canonical bias, rounded to the activation dtype on output. |
| Scratch | Codec, quantization and forward scratch use bounded row chunks, and decoded weight or code tiles are released each forward. A16 input casts are capped at 2²⁵ values, A4 row chunks at 2²³ values and A4 activation sub-chunks at 2²² values; output-column tile budgets are 2²⁰ and 2²² values with a minimum of one output row. The solver clones at the storage dtype, writes each decoded chunk over that source plane after scoring, releases the working-plane views before payload loss, mutates one FP64 `quantize_codes` copy in place, and chunks full-layer `unpack_codes`; `dequantize_weight` decodes directly into the requested dtype. The processor builds the EoRA `w - wq` difference in one FP32 plane and reuses the live replay weight instead of holding a host copy. See [QUIK codec, forward and quantization scratch](kernel-scratch-lifecycle.md#quik-codec-forward-and-quantization-scratch), [QUIK replay-plane reuse, full-layer unpack and in-place rounding scratch](kernel-scratch-lifecycle.md#quik-replay-plane-reuse-full-layer-unpack-and-in-place-rounding-scratch), and [QUIK processor replay and EoRA diff scratch](kernel-scratch-lifecycle.md#quik-processor-replay-and-eora-diff-scratch). |
| Execution | Eager Torch using the current stream. Graph capture is unsupported. |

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
* `quik_rows_sum`: FP32, shape `[out_features]`, static sum of decoded
  low-bit weights. The loader also accepts FP16 and BF16 row sums.
* `bias`: optional canonical linear bias, preserved at its source dtype.

For `N = out_features`, `K = in_features`, `F = kept_columns`, and storage
width `S` bytes, the payload is
`4 N ceil(B * (K - F) / 32) + N F S + N S + 4 N + 8 K` bytes, plus optional
bias and excluding container headers. For `N = K = 4096`, `F = 256`,
`B = 4`, and `S = 2`, this is 10,018,816 bytes, or 4.77734375 bits per
original weight.
