# AAAC

AAAC is a calibrated weight-only quantization method with two shared 4-bit
codebooks selected per activation-weighted group. GPT-QModel implements the
published algorithm clean-room and defines its own `aaac-v1` checkpoint layout;
it does not claim byte compatibility with any reference implementation.

## Method

Each weight group of size `g` (`16` or `128`) stores a positive scale and one
4-bit index per weight. A smaller selection group `S` (a positive divisor of
`g`) chooses between the two shared codebooks. The calibration objective is the
activation-weighted diagonal error

`J = sum_{row,col} I_col * (W[row,col] - s * T[sigma, code])^2`,

where `I_col = sum_t X[t,col]^2` is accumulated in FP64 from calibration inputs.
Scales are `absmax(W_group) / 7` rounded to FP16 for `g = 128`, or
`absmax(W_group) / 6` rounded to E4M3FN for `g = 16`. Zero groups use scale 1.

The solver initializes the two tables from FP64 quantiles of the normalized
weights, then alternates for `outer_iters` rounds: each selection group picks
the table with lower weighted error, and each table is updated by
`inner_iters` weighted k-means steps. Ties choose table 0 and the lowest code
index. Tables are rounded to BF16, then selection and codes are recomputed
against the rounded tables. Input columns beyond the last padded group are
excluded from learning and scoring and store zero codes.

## Storage and decode

For `N` output rows and `K` input columns padded to `K'`, the `aaac-v1` payload
contains:

* `aaac_indices`: `uint8`, shape `(N, K'/2)`, low nibble first.
* `aaac_scales`: `uint8`, shape `(N, K'/g, d)` with `d = 2` for FP16 and `d = 1`
  for E4M3FN, little-endian.
* `aaac_tables`: `bfloat16`, shape `(2, 16)`.
* `aaac_selection`: `uint8`, only stored when `S < g`; a row-major bitmap of
  the table choices with high padding bits zero.
* optional `bias`: `float32`, shape `(N,).

When `S == g`, the table choice is stored in the scale sign bit and cleared
before decoding the magnitude. The payload budget for a matrix is
`P/2 + d*P/g + 64 + [S<g]*ceil(P/(8S))` bytes with `P = N*K'`, i.e. about
4.5 stored bits per weight for `g = S = 16` and 4.125 for `g = S = 128`.

`AAACLinear` keeps only these packed buffers. Forward decodes bounded output
row tiles in FP32, performs the reduction in FP32, adds the FP32 bias once, and
casts to the activation dtype. No dense decoded weight cache is kept.

## Configuration

```python
from gptqmodel import AAACConfig

AAACConfig(
    bits=4,
    group_size=128,
    selection_group_size=16,
    outer_iters=3,
    inner_iters=10,
    scale_type="auto",
    layout_version="aaac-v1",
)
```

`group_size` must be 16 or 128 and `selection_group_size` must divide it.
`scale_type="auto"` resolves to `fp16` for 128 and `e4m3fn` for 16. `desc_act`
and `sym` must be false; `activation` and GPTQ-only options are rejected.
Per-layer `dynamic` overrides may set `bits`, `group_size`,
`selection_group_size`, `outer_iters`, `inner_iters`, and `scale_type`.

AAAC checkpoints are native to GPT-QModel and are loaded with `GPTQModel.load`;
Transformers, vLLM, and SGLang do not read the `aaac` format.
