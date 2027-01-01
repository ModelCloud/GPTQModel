# AAAC

AAAC is a calibrated weight-only quantization method with two shared 4-bit
codebooks selected per activation-weighted group. GPT-QModel implements the
[AAAC v2 algorithm](https://arxiv.org/abs/2605.08692v2) and defines the
`aaac-v1` checkpoint layout.

## Method

Each weight group of size `g` (`16` or `128`) stores a positive scale and one
4-bit index per weight. A smaller selection group `S` (a positive divisor of
`g`) chooses between the two shared codebooks. The reported reconstruction loss
is the activation-weighted diagonal error

`J = sum_{row,col} I_col * (W[row,col] - s * T[sigma, code])^2`,

where `I_col = sum_t X[t,col]^2` is accumulated in FP64 from calibration inputs.
Scales are `absmax(W_group) / 7` rounded to FP16 for `g = 128`, or
`absmax(W_group) / 6` rounded to E4M3FN for `g = 16`. Zero groups use scale 1.

The solver initializes the two tables from FP64 quantiles of the normalized
weights. Following the paper, table assignment and each of the
`inner_iters` Lloyd updates minimize activation-weighted error in normalized
coordinates (`W / s`). The solver records the normalized objective through
`outer_iters` rounds and reports the final reconstruction loss in weight
coordinates. Ties choose table 0 and the lowest code index. Tables are rounded
to BF16, then selection and codes are recomputed against the rounded tables.
Padded columns are excluded from learning and scoring and store zero codes.

## Calibration and replay

```mermaid
flowchart LR
    A["AAACProcessor.preprocess"] --> B["AAAC.quantize"]
    B --> C{"Activation importance"}
    C -->|positive| D["AAACLinear packed replay"]
    D --> E["AAACProcessor.submodule_finalize"]
    C -->|zero| F["Dense projection and checkpoint exclusion"]
```

The temporary packed replay uses the inference reduction and bias epilogue
while later projections collect calibration data. Finalization installs the
packed projection for inference.

## Storage and decode

For `N` output rows and `K` input columns padded to `K'`, the `aaac-v1` payload
contains:

* `aaac_indices`: `uint8`, shape `(N, K'/2)`, low nibble first.
* `aaac_scales`: `uint8`, shape `(N, K'/g, d)` with `d = 2` for FP16 and `d = 1`
  for E4M3FN, little-endian.
* `aaac_tables`: `bfloat16`, shape `(2, 16)`.
* `aaac_selection`: `uint8` row-major bitmap of table choices when `S < g`,
  with high padding bits zero. An empty tensor represents the sign-bit layout.
* optional `bias`: `float32`, shape `(N,).

When `S == g`, the table choice is stored in the scale sign bit and cleared
before decoding the magnitude. With `P = N*K'`, the weight payload is
`P/2 + d*P/g + 64 + [S<g]*ceil(P/(8S))` bytes. Multiply by 8 and divide
by `N*K` for stored bits per weight. For wide aligned projections, the rates
approach 4.5 for `g = S = 16`, 4.125 for `g = S = 128`, and 4.1875 for
`g = 128, S = 16`. Bias adds `4*N` bytes when present. File headers and
configuration are outside these payload counts.

`AAACLinear` keeps only these packed buffers. Forward decodes bounded output
row tiles in FP32 on CPU, CUDA, and ROCm. The reduction and bias addition use
FP32, and the output is cast to the FP16, BF16, or FP32 activation dtype.
Each tile unpacks only its own bitmap rows and discards decoded weights after
the reduction.

## Scratch lifecycle and validation

Quantization and inference keep every intermediate plane bounded by a row or
output tile: calibration accumulates squared columns in 2M-element FP64 chunks,
scale encoding fills 2M-element row chunks into the preallocated payload, the
solver selects its quantile ranks through a 16,384-bin histogram and collects
only the target bins, table assignment keeps one distance plane at a time, and
final codes are packed straight into uint8 nibbles.  The final decode and
objective reuse bounded row tiles, and `AAACLinear.forward` writes the
activation-dtype output directly from bounded output-row tiles without a full
FP32 output plane.  The packed payload, decoded weight and forward results stay
bitwise identical to the full-plane path.  See
[AAAC solver, capture and linear scratch](kernel-scratch-lifecycle.md#aaac-solver-capture-and-linear-scratch)
for the old/new flow diagrams and before/after measurements.

`tests/test_aaac_scratch_memory.py` pins the bounded peak storage and bitwise
parity; `scripts/bench_aaac_scratch.py` reproduces the peak-memory and latency
measurements for solver, calibration capture and decode/prefill forwards.

The solver also reads its normalized weights as bounded row chunks of the
source weight and scales instead of retaining a full FP64 normalized matrix.
The processor's temporary calibration replay is allocated directly on the
layer device, and the dense decoded weight, FP32 EoRA residual and CPU replay
copy are materialized only when EoRA requests them: the residual is built in
one owned FP32 plane and the CPU copy is written directly from bounded payload
tiles.  See
[AAAC processor replay and normalized solver scratch](kernel-scratch-lifecycle.md#aaac-processor-replay-and-normalized-solver-scratch)
for the old/new flow and measurements.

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
and `sym` must be false. `activation` and `fallback` are unsupported.
Per-layer `dynamic` overrides may set `bits`, `group_size`,
`selection_group_size`, `outer_iters`, `inner_iters`, and `scale_type`.
An override of `group_size` also selects its corresponding scale encoding.

Load AAAC checkpoints with `GPTQModel.load`.
