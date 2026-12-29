# QuantEase weight quantization

QuantEase is a calibrated, Hessian-based weight-only quantizer for linear
layers. It minimizes the same reconstruction objective as GPTQ, but replaces
GPTQ's single greedy column sweep with cyclic coordinate descent that can revisit
every column for several rounds.

- Paper: [QuantEase: Optimization-based Quantization for Language Models](https://arxiv.org/abs/2309.01885v2)
- Reference implementation: [linkedin/QuantEase](https://github.com/linkedin/QuantEase/blob/e8c7d715c915e907ef9d57e477927bccee6be9ea/method/quantease.py)
- GPT-QModel implementation: `gptqmodel/quantization/quantease.py` (clean-room
  implementation from the paper; no reference code is copied)

## Objective and update

For one linear layer with weight `W` shaped `[out, in]` and calibration rows
`X` shaped `[tokens, in]`, the objective is

```
minimize ||X (W - Wq)^T||_F^2
subject to Wq[i, j] on the fitted affine grid for its group.
```

With `H = X^T X`, the closed-form unconstrained minimizer for column `j` while
the other columns stay fixed is

```
u = B[:, j] - ((B - W) H)[:, j] / H[j, j]
```

and the column is replaced by the nearest grid point of `u` (round-to-even
before adding the zero point). Each update is applied before the
next column. The solver starts with `B = W` and maintains the residual product
`(B - W) H` with a rank-one update per column. This keeps small residual updates
representable even when `B H` and `W H` are large.

`QuantEaseConfig` defaults to 25 rounds and enables the reference implementation's relaxation
schedule: on zero-based rounds `1 mod 3` up to round 25, except the final round,
live columns are updated continuously without projection. The final round always
projects, so the returned weights lie on the grid. Set `relax_projection=False`
for strict projected coordinate descent.

A calibration-dead column (zero Hessian diagonal) is not divided by zero; it
takes its own round-to-nearest projection onto the fitted grid.

## Bit widths, groups and checkpoint layout

`QuantEaseConfig` accepts 2-8 bits and reuses GPTQ packing, kernels and
checkpoint formats (`gptq`, `gptq_v2`, `gptq_p`, `marlin`, `bitblas`). The
checkpoint publishes `quant_method: gptq` so existing runtimes read it as GPTQ,
and records `method: quantease`, `rounds` and `relax_projection` in metadata.

`group_size=-1` fits one grid per output row; positive group sizes fit one grid
per input group. `desc_act=True` uses the same stable Hessian-diagonal ordering
as GPTQ and restores the original column order and `g_idx` mapping before
returning. `static_groups` and `act_group_aware` are rejected; each group's grid
is fitted once from the source weight before the sweep, matching the paper's
fixed-grid solver.

Damping defaults to zero, the unregularized paper objective. A positive
`damp_percent` adds `damp_percent * mean(diag(H)[live])` to the working Hessian diagonal;
`damp_auto_increment` is rejected because QuantEase does not run GPTQ's
incremental damp-recovery grid. Activation-stream quantization and nested GPTQ
refiners (`gptaq`, `foem`, `g2ptq`, `gsq`, `jointq`) are not supported.

The shared capture supplies `H = 2 X^T X / tokens`. The loss reported by
QuantEase is `0.5 * tr((Wq - W) H (Wq - W)^T)`, with the optional damping
included in `H`. With zero damping this equals squared output error per
captured token, using the rows that entered the Gram calculation.

## Solver and fallback flow

| Stage | GPTQ | QuantEase |
| --- | --- | --- |
| Calibration | Capture the input Gram in `GPTQProcessor` | Reuse the same capture and normalization |
| Solve | Factor the damped Hessian and quantize in a greedy sweep | Fit grids once and revisit columns with `quantease_solve` |
| Save | Pack the solver's output with the selected GPTQ packer | Pack with the same layout and persist solver settings in metadata |

```mermaid
flowchart TD
    Capture["GPTQProcessor captures the input Gram"] --> Task["QuantEase._quantize_impl"]
    Task --> Eligible{"Enough calibration for the sweep?"}
    Eligible -->|No| GPTQ["GPTQ handles the configured fallback"]
    Eligible -->|Yes| Grid["Mask dead weights and damp a working Hessian"]
    Grid --> Solve["Fit grids and run quantease_solve"]
    Grid -->|Accelerator allocation fails| Retry["Repeat from the original capture and weights on CPU"]
    Solve -->|Accelerator allocation fails| Retry
    Solve -->|Completed| Result{"Finite result?"}
    Retry -->|Completed| Result
    Result -->|Yes| Replay["Restore column order and finalize_replay_pack"]
    Result -->|No| RTN["Quantize with the GPTQ RTN fallback"]
    GPTQ --> Pack["GPTQ packer"]
    Replay --> Pack
    RTN -->|Finite weights| Pack
    RTN -->|Non-finite weights| Error["Report failure"]
    Solve -->|Other exception| Error
    Retry -->|Exception| Error
```

The implementation uses an eager rank-one sweep. The paper also describes a
partial-update acceleration. Its plain experiments use per-row grids, while
GPT-QModel supports GPTQ group grids and emits GPTQ checkpoints. Format and
bit-width combinations depend on the selected packer.

## Outlier-aware variant

The paper's outlier-aware QuantEase keeps a sparse set of unquantized weights
and requires an extra residual payload and decoder. That representation is not
implemented here; the supported method is the plain QuantEase solver that
reuses GPTQ's integer grid and checkpoint contract.

## Example

```python
from gptqmodel import QuantEaseConfig, Quantize

qcfg = QuantEaseConfig(bits=4, group_size=128, sym=False, rounds=25)
Quantize(qcfg, model="/path/to/model", data=["calibration text"]).Run().save("/path/to/output")
```
