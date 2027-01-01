# Two-stage grid optimization (TSGO)

TSGO is a calibrated, Hessian-based weight quantizer for GPT-QModel's GPTQ
layout. It adds two grid steps around the ordinary GPTQ error-feedback pass:

1. choose a per-row, per-group affine grid from a coarse `beta` ladder;
2. freeze that grid and run GPTQ error feedback;
3. refine each group's scale against the Hessian objective, optionally with
   the measured input-drift term.

- Paper: [Two-Stage Grid Optimization for Group-wise Quantization of LLMs](https://arxiv.org/abs/2602.02126)
  (arXiv:2602.02126v1) by Junhan Kim, Gukryeol Lee, Seungwoo Son, Jeewook Kim,
  and Yongkweon Jeon.
- Implementation: `gptqmodel/quantization/tsgo.py` and `TSGOConfig` in
  `gptqmodel/quantization/config.py`.
- Clean-room note: the paper publishes the algorithm; no official or
  third-party implementation was used or copied. The implementation follows
  the paper and GPT-QModel's existing GPTQ packing contract. The arXiv paper is
  distributed under CC BY-NC-ND 4.0; this code is an independent
  implementation of the published algorithm and does not reproduce paper text
  or reference code.

TSGO is a GPTQ-family method. Its exported tensors are ordinary GPTQ tensors:
`quant_method` is `gptq`, `method` is `tsgo`, and the solver settings are kept
under `meta` for provenance and reload. It therefore loads through GPT-QModel
and external GPTQ readers that support the selected GPTQ layout, bit width,
and group size.

## Algorithm

For one linear layer, let `W` be the weight matrix, `H` the calibration
Hessian, and `X`/`F` the quantized-prefix and full-precision calibration
inputs. The solver accumulates

```
H = (2 / N) sum X^T X
R = (2 / N) sum (X - F)^T X
```

so that `0.5 (Q - W)^T H (Q - W) + W^T R (Q - W)` equals the paper's layer
objective up to a constant. Without the native capture pass, `R` is zero and
the drift term is omitted.

### Stage 1: grid selection

Each row and each group is evaluated independently. For bits `b`, `M = 2^b - 1`.
The candidate ladder is `beta = 1 - j / 100` for `j = 0 .. beta_steps - 1`.

The default practical affine grid takes the group range `l = min(0, min W)` and
`h = max(0, max W)` and tests

```
scale = beta * (h - l) / M
zero  = clip(round(-l / scale), 0, M)
code  = clip(round(W / scale) + zero, 0, M)
```

The literal paper grid is opt-in with `literal=True`: it uses
`scale = beta * (max W - min W) / M`, `zero = 0`, and codes in `[0, M]`.
Non-constant one-sided groups (`min W >= 0` or `max W <= 0`) use the
zero-anchored affine grid above. The affine range allows negative decoded
weights and includes the positive endpoint before applying `beta`. The
selected candidate can still clip endpoints. Mixed-sign groups
retain the literal grid, and constant groups start with unit scale and zero
point `0`.
Symmetric mode uses a zero-centered range and the midpoint zero point.

Every candidate scale is rounded to FP16 before codes and loss are scored,
matching the checkpoint's scale storage. Candidates are scored with
`(decode - W)^T H_gg (decode - W)`; the earliest candidate wins ties. A group
with zero span starts with a unit scale. `FitLimits` clamps decoded
values to the module's representable range.

### Frozen-grid GPTQ feedback

The chosen `scale` and `zero` stay fixed while GPTQ error feedback assigns the
integer codes. `H` is damped with `damp_percent * mean(diag(H))` and factored
to `U^T U = (H + lambda I)^-1`. The block sweep mirrors GPTQ: within a block
the remaining columns receive the error update, and the block error is
propagated to later columns. Both updates use errors divided by their
diagonal pivots. Calibration-dead columns receive a diagonal placeholder
during factorization. Grid scoring and scale refinement use the measured
Hessian.

If the damped factorization fails, codes are rounded directly on the frozen
grid and the solver records `factor_failure`. A module with zero samples or
zero calibration energy uses RTN on its source weights.

### Stage 2: scale refinement

The integer codes and zero points are frozen. Groups are visited left to right
and the reconstruction is updated immediately. For group `i`, with code vector
`u_i`, the continuous step is

```
D = u_i^T H_ii u_i
B = u_i^T H_i,: (W - Q) - W^T R_:,i u_i
scale_i <- scale_i + B / D
```

`D` must exceed `1e-12 * max(diag(H)) * ||u_i||^2`; otherwise the old scale is
kept. The continuous solution is projected onto positive finite FP16 values
and capped by the value limit. The old scale, the projected scale, and its two
adjacent FP16 values are scored on the same objective, and a candidate is
accepted only when it strictly decreases the objective. `sweeps` repeats the
left-to-right pass.

## Configuration

```python
from gptqmodel import OffloadConfig, TSGOConfig

config = TSGOConfig(
    bits=4,
    group_size=128,
    beta_steps=50,      # beta = 1 - j/100, j = 0 .. beta_steps - 1
    sweeps=1,           # left-to-right refinement passes
    literal=False,      # opt-in literal paper grid; incompatible with sym=True
    use_drift=True,     # add the (X - F) X^T term when native capture is present
    stage1=True,        # disable to fit the ordinary affine grid on the source groups
    stage2=True,        # disable to skip post-GPTQ scale refinement
    drift_device="cpu", # staging device for native inputs: auto, cpu, or a device
    sym=False,          # asymmetric affine grid by default
    offload=OffloadConfig(enabled=False),
)
```

Supported bit widths are 2 through 8. The method shares GPTQ's export formats
and backends. `desc_act`, `static_groups`, `act_group_aware`,
`damp_auto_increment`, `mock_quantization`, activation quantization, GPTAQ,
FOEM, G2PTQ, JointQ, MoEQuant, GSQ, and non-default `mse` are rejected because
TSGO does not apply them.

## Flow

```mermaid
flowchart TD
    A["GPTQProcessor.preprocess"] --> B["NativeProcessor captures F when refinement uses drift"]
    B --> C["TSGO.add_batch accumulates H and optional R"]
    C --> D{"Calibration signal and fallback threshold"}
    D -->|"No signal"| E["RTN on source weights"]
    D -->|"Below threshold"| F["Configured fallback"]
    D -->|"Calibrated"| G["Fit input-aware or standard affine grid"]
    G --> H["assign_codes_gptq"]
    H -->|"Factorization failed"| I["Round codes on frozen grid"]
    H -->|"Factorized"| J{"stage2 enabled"}
    I --> J
    J -->|"Yes"| K["refine_scales with H and optional R"]
    J -->|"No"| L["Reconstruct selected codes"]
    K --> L
    L --> M["Validate loss and finalize replay and packing"]
    E --> N["Write standard GPTQ tensors"]
    F --> N
    M --> N
    classDef fallback fill:#ffd6d6,stroke:#c00000,color:#000
    class E,F,I fallback
```

The solver publishes per-module diagnostics on `model.tsgo_diagnostics`,
including `drift_norm`, stage statuses, refinement acceptance count, and the
objective before and after refinement. `avg_loss` is the mean squared
calibration output error per token, summed over output channels.

## Scratch lifecycle

TSGO keeps every solver plane call-local and bounds transient scratch without
changing exported codes, scales, zeros, replay or `avg_loss`:

- Finiteness and integrality validation stream bounded row chunks instead of
  materializing full-size `isfinite` and `round` planes.
- The beta ladder reuses two `[rows, group]` planes across candidate steps.
- Hessian inversion releases the damped matrix before `cholesky_inverse` and
  drops each factor plane after use.
- `assign_codes_gptq` writes the block propagation product into the unused
  `codes` tail, and the solver skips the reconstruction plane it discards.
- Scale refinement keeps only the residual during sweeps, rebuilds the
  reconstruction from the final grid, and scores objectives in bounded row
  chunks; drift and codes are released before the final loss and Hessian
  release precedes replay packing.

See [TSGO quantization scratch](kernel-scratch-lifecycle.md#tsgo-quantization-scratch)
for the before/after tensor flows, measured peaks and contract table. The
regression suite is [tests/test_tsgo_memory.py](../tests/test_tsgo_memory.py).

## Failure contracts

- Non-finite weights, Hessians, drift, scales, or codes raise `ValueError`.
- Missing calibration signal forces RTN. Positive coverage below the configured
  threshold uses the selected fallback strategy.
- A failed damped factorization falls back to frozen-grid rounding and records
  `factor_failure` instead of raising.
- Stage 2 never accepts a candidate that increases the objective; a guarded
  or non-improving group keeps its previous scale.
- Checkpoint resume is rejected because the solver state is not resumable
  across layer boundaries.

## Extension points

- `fit_stage1_grid`, `assign_codes_gptq`, and `refine_scales` are independent
  helpers used by tests and by the solver; callers can score a custom beta
  ladder without touching GPTQ packing.
- `TSGOConfig.stage1` and `stage2` control grid initialization and post-GPTQ
  refinement independently. Both settings retain GPTQ code assignment. With
  `stage1=False`, the ordinary affine fit runs independently on the source
  groups before feedback.
- `drift_device` selects where full-precision inputs are staged; routed
  experts and weighted attention-sink rows do not provide a pair-able native
  input, so they fall back to the no-drift path or raise for weighted rows.
