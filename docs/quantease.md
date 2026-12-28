# QuantEase weight quantization

QuantEase is a calibrated, Hessian-based weight-only quantizer for linear
layers. It minimizes the same reconstruction objective as GPTQ, but replaces
GPTQ's single greedy column sweep with cyclic coordinate descent that can revisit
every column for several rounds.

- Paper: [QuantEase: Optimization-based Quantization for Language Models](https://arxiv.org/abs/2309.01885v2)
- Reference implementation: [linkedin/QuantEase](https://github.com/linkedin/QuantEase)
- GPT-QModel implementation: `gptqmodel/quantization/quantease.py` (clean-room
  implementation from the paper; no reference code is copied)

## Objective and update

For one linear layer with weight `W` and calibration inputs `X`, the objective is

```
minimize ||(W - Wq) X||_F^2
subject to Wq[i, j] on the fitted affine grid for its group.
```

With `H = X^T X`, the closed-form unconstrained minimizer for column `j` while
the other columns stay fixed is

```
u = B[:, j] - ((B - W) H)[:, j] / H[j, j]
```

and the column is replaced by the nearest grid point of `u` (round-to-even in
code space). Columns are visited in order and each update is applied before the
next column. The solver maintains `B H` with a rank-one update per column.

`QuantEaseConfig` defaults to 25 rounds and enables the paper's relaxation
schedule: on zero-based rounds `1 mod 3` up to round 25, except the final round,
the column is updated continuously without projection. The final round always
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
`damp_percent` adds `damp_percent * mean(diag(H))` to the Hessian diagonal;
`damp_auto_increment` is rejected because QuantEase does not run GPTQ's
incremental damp-recovery grid. Activation-stream quantization and nested GPTQ
refiners (`gptaq`, `foem`, `g2ptq`, `gsq`, `jointq`) are not supported.

## Outlier-aware variant

The paper's outlier-aware QuantEase keeps a sparse set of unquantized weights
and requires an extra residual payload and decoder. That representation is not
implemented here; the supported method is the plain QuantEase solver that
reuses GPTQ's integer grid and checkpoint contract.

## Example

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantEaseConfig

qcfg = QuantEaseConfig(bits=4, group_size=128, sym=False, rounds=25)
model = GPTQModel.load("/path/to/model", quant=qcfg)
model.quantize(CalibrationConfig(dataset=["calibration text"]))
model.save("/path/to/output")
```
