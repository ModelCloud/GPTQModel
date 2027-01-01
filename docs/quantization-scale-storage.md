<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GPT-QModel quantization scale storage

GPTQ group scales are packed as FP16. Near-dead weight groups need a scale of
at least `2**-24`, the smallest positive FP16 subnormal, before integer codes
and affine zero points are computed. Applying the bound only to the selected
scale would change the reconstruction after quantization. MSE searches must
score bounded candidates too, including candidates that cross the bound while
shrinking an otherwise representable initial range.

`Quantizer.find_params(..., weight=True)` applies this bound to initial ranges
and MSE candidates. Activation ranges and ternary endpoints retain their own
semantics. An exactly zero range uses the existing sentinel range; a nonzero
range whose division underflows to zero instead receives the storage bound.

## MSE objective normalization

The shrink grid minimizes `sum_j |deq_j - x_j| ** norm` per row, with `norm`
set by `MSEConfig.norm` (the default `2.4`, historically `2`). Raising a small
residual to a high `norm` underflows: in FP32 the largest residual that still
survives `norm = 16` is about `1e-45 ** (1 / 16) ~ 1.6e-3` of the row's step.
Every candidate then scores exactly `0`, and the first-minimum rule keeps the
unshrunk incumbent. The selected scale therefore depends on the row's absolute
magnitude rather than on the shape of its error distribution, and a uniformly
rescaled row can select a different candidate.

`_mse_normalizer` divides every candidate's residuals by one per-row power of
two before the power:

```mermaid
flowchart TD
    F["Quantizer.find_params"] --> G["_mse_shrink_grid<br/>scales: [n_candidates, rows]"]
    G --> N["_mse_normalizer:<br/>largest positive candidate step,<br/>rounded up to 2**k"]
    N --> D["per chunk:<br/>|deq - x| / 2**k"]
    D --> P["pow_(norm)"]
    P --> S["sum over the row"]
    S --> A["argmin ... first minimum"]
    A --> O["scale, zero"]
    style N fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

The normalizer is one positive constant per row for all candidates, so
`(r / 2**k) ** norm = r ** norm / 2 ** (k * norm)` is strictly increasing in
`r`: the same candidate wins and the first-minimum tie break is unchanged. A
power of two makes the division exact, so an already-zero error stays zero and
equal candidates stay equal. Because the reference is the row's largest
candidate step, the normalized residual stays within `maxq` code steps and the
power cannot overflow where the unnormalized score did not; a candidate that
still overflows to `+inf` is simply never selected, which is the existing
strict-`<`/NaN behavior.

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| Residual before the power | Raw absolute residual | Absolute residual divided by `2**k`, one `k` per row |
| `norm = 16`, `x` scaled by `1e-3` | Every objective underflows to `0`; candidate `0` wins | Objectives stay finite; candidate `6` wins, matching an FP64 oracle |
| Zero-error candidate | Exactly `0` | Exactly `0` (the division is exact) |
| Equal candidates | First minimum wins | First minimum wins |
| Candidate chunking | Same winner at every budget | Same winner at every budget |

`tests/test_find_params_mse_grid.py` pins this with an independently written
FP64 reconstruction and score over the same representable FP32 candidate
parameters, at `norm = 2.4` and `norm = 16`, across input multipliers
`1`, `1e-3`, `2**-10` and `2**10`, with both a single-candidate and a
full-grid chunk budget, plus explicit zero-error and tie-order controls.

Scope: one constant per row removes the magnitude dependence and matches the
FP64 oracle through `norm = 32`. It is not equivalent to a log-domain scorer
for arbitrary exponents. Beyond about `norm = 40`, terms of a row whose
normalized residual is below `1` still underflow individually once raised to
that power, so a candidate can tie at `0` again. A fully exponent-independent
score needs `log2`/`logsumexp` evaluation, which rounds the default `norm =
2.4` selection differently and is a separate change. Selections for `norm`
`2.0`, `2.4` and `8.0` are bit-identical to the previous code across `bits`
`2`, `3`, `4`, `8` and both symmetric and asymmetric grids; only `norm = 16`
changes, and only for the small-magnitude rows this section describes.

## Shrink-grid candidate workspace

`MSEConfig.grid_budget` bounds the candidate work plane of
`Quantizer._mse_shrink_grid`. An unset budget previously resolved to 16 MiB on
CPU and 256 MiB on GPU, so a small grouped weight slice could allocate a
quarter-gigabyte candidate plane. The shrink grid now resolves an unset
`grid_budget` to 16 MiB on CPU and 32 MiB on GPU; explicit budgets, including
`0`, are unchanged. The AWQ clip grid (`clip_grid_budget`) keeps its previous
16 MiB CPU / 256 MiB GPU default. The selected scale, zero and code bounds are
bitwise identical at every budget because candidate order and the strict
first-minimum rule do not depend on the chunk boundary.

`_mse_normalizer` folds the candidate axis in chunks. The shrink-grid path
targets a quarter of the resolved search budget for the mask and masked values
in each chunk, clamped between 256 KiB and 8 MiB. A single candidate that exceeds
the target is processed on its own. The reduction also holds per-row vectors.
The larger chunks reduce launches on wide grids, and the per-row power-of-two
normalizer remains bitwise identical. See
[Quantizer shrink-grid workspace](kernel-scratch-lifecycle.md#quantizer-shrink-grid-workspace)
for the measured peaks and regression evidence.

## SmoothMSE residual overflow

The SmoothMSE shrink search (`mse_optimal_quant` in
`gptqmodel/quantization/fallback_smooth.py`) scores
`sum_j weights_j * (deq_j - x_j) ** 2`. Both the span that builds a candidate
scale and the squared residual are evaluated in the work dtype. A finite row
whose weights approach that dtype's finite maximum overflows twice: the
subtraction `max_val - min_val` can exceed the maximum before the `maxq`
division, and an individual squared residual can already be `+inf` even when
the residual itself is finite. Every candidate then scores `+inf` and the
strict `<` comparison keeps the unshrunk incumbent, so a uniformly rescaled row
silently selects a different grid. The returned scale stays finite, so nothing
downstream can tell the objective was destroyed.

Two guards restore scale invariance without changing any representable result:

- The span divides by `maxq` per term before subtracting, and the original
  expression is kept verbatim unless it went non-finite from finite bounds, so
  ordinary spans keep their exact rounding.
- Each row's residual is divided by one power of two derived from the row's
  largest magnitude before the square.

```mermaid
flowchart TD
    S["mse_optimal_quant"] --> R["_overflow_safe:<br/>max_val / maxq - min_val / maxq,<br/>fallback only when the raw span is inf"]
    R --> C["candidate scale, zero, codes"]
    C --> D["residual = deq - x"]
    D --> N["_residual_normalizer:<br/>row magnitude rounded up to 2**k"]
    N --> P["(residual / 2**k) ** 2, times weights"]
    P --> A["strict < ... argmin"]
    A --> O["scale, zero"]
    style N fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

Both guards are one positive per-row constant, so the selected candidate is the
same one the exact objective picks. The divisor is a power of two, so the
division is exact: an exact reconstruction still scores exactly zero and equal
candidates keep their first-minimum order. Ordinary inputs are bit-identical to
the previous code across symmetric and asymmetric grids, `maxshrink` `0.2`,
`0.5` and `0.8`, weighted and unweighted objectives.

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| Candidate span | `(hi - lo) / maxq` | `(hi / maxq - lo / maxq)`, only when the raw span overflowed |
| Residual before the square | Raw `deq - x` | `(deq - x) / 2**k`, one `k` per row |
| Seed 904 rescaled by `2**65`, unweighted | 15/16 rows changed; FP64 SSE 22.70 vs 18.30 baseline (about +24%) | 0/16 changed; SSE matches baseline |
| Returned scale | Finite, so the failure was invisible | Finite; the objective stays finite |
| Zero-error candidate | Exactly `0` | Exactly `0` (the division is exact) |

`tests/test_smooth_mse_saliency_criterion.py` pins the per-element and
Hessian-diagonal forms with a float64 dense-grid bound and an exact
power-of-two rescale check; the last row of that table is the fixed defect.
Scope: this bounds the residual of a representable row. It does not claim a
scale outside the storage grid becomes storable; an unrepresentable scale is a
separate storage defect.

```mermaid
flowchart TD
    Q["Quantizer.find_params"] --> W{"Integer weight quantization?"}
    W -->|No| A["Activation or ternary range arithmetic"]
    W -->|Yes| F["_floor_scale_for_storage(raw scale, scale_min)"]
    F --> Z["Compute affine zero point from bounded scale"]
    Z --> M{"MSE enabled?"}
    M -->|No| C["Quantizer.quantize"]
    M -->|Yes| G["Quantizer._mse_shrink_grid:<br/>bound every scale1 before zero1 and scoring"]
    G --> T["_mse_shrink_grid:<br/>first minimum in candidate order"]
    T --> C
    C --> P["PackableQuantLinear pack methods"]
    P --> V["_scales_for_storage"]
    V --> R{"Finite and representable FP16 cast?"}
    R -->|Yes| S["Packed integer weights and FP16 scales"]
    R -->|No| E["ValueError naming invalid scales"]
    style E fill:#fee,stroke:#c33
```

Fallback strategies obey the same storage contract. `SmoothMSE` passes the
storage bound as `eps` to both candidate scoring and final reconstruction in
`mse_optimal_quant`. `SmoothRowCol` temporarily normalizes rows or columns;
its scale bound is divided by the restoring factor in the normalized domain.
Thus multiplying by that factor after code selection preserves a packable
scale in the original weight domain. `Quantizer.find_params` accepts this
per-row bound through `scale_min` for RTN, including RTN's optional MSE search.

The `mse_optimal_quant` search also bounds its transient planes: a one-dimensional
saliency vector is normalized once and broadcast, and output rows are evaluated
in 2M-element chunks with tensor value limits aligned on the row axis. The
per-row search and selected grid are bitwise identical to the full-plane path.
See [quantization helper scratch](kernel-scratch-lifecycle.md#quantization-helper-scratch).

## Finite reconstruction range

A packable scale is not the only constraint on the selected code. A symmetric
grid stores `zero = 2 ** (bits - 1)` and `scale = 2 * amax / (2**bits - 1)`,
so the group's negative endpoint rounds to code `-2 ** (bits - 1)` and
reconstructs `2**bits * amax / (2**bits - 1)`, which is strictly larger than
`amax`. Weight-only RTN quantizes an FP32 copy and then narrows the
reconstruction back to the source weight dtype for replay. At
`amax = 61440` the INT4 negative endpoint reconstructs `-65536`; narrowing
that to FP16 stores `-inf` in the replay weight even though every source
parameter was finite, and the non-finite value then feeds the next layer's
calibration capture.

The grid and its ties-to-even rounding are correct. What is missing is a
bound on which codes the grid may select: the reconstruction for a chosen
code has to stay inside the finite range of the dtype it is narrowed to.
`Quantizer.find_params(..., value_limit=...)` therefore derives an inclusive
code range from the fitted `scale`/`zero`:

```
steps = floor(value_limit / scale)      # one step down if the product rounds up
lo    = clamp(zero - steps, 0, maxq)
hi    = clamp(zero + steps, 0, maxq)
```

`value_limit` is the source dtype's `finfo(dtype).max`, divided by any
smoothing factor that is restored after quantization, and it is aligned with
the fitted lane axis (trailing for a `[rows]` grid and the MSE candidate axis,
leading for the `[rows, candidates, 1]` shrink workspace). The MSE shrink grid
and the SmoothMSE ternary search score each candidate with its own bounded
code range, so the winner is the grid that will actually be packed rather than
an endpoint that overflows on the way out. `None` keeps the grid's natural
`[0, maxq]` (or `[-maxq, maxq]` for a signed grid) and leaves every existing
caller bitwise unchanged.

The narrowed tensor is never clamped after the cast, and the live module keeps
its own dtype; only the selected codes move, so the replay weight and the
codes the packers recover from it agree.

```mermaid
flowchart TD
    R["RTN.quantize"] --> D{"Source dtype floating?"}
    D -- no --> N["value_limit = None"]
    D -- yes --> F["value_limit = finfo(dtype).max<br/>/ restored smoothing factor"]
    N --> P["Quantizer.find_params"]
    F --> P
    P --> S["Fit scale / zero<br/>and MSE candidates"]
    S --> B["_finite_code_bounds:<br/>steps = floor(value_limit / scale)"]
    B --> C["Quantizer.quantize with<br/>code_lo / code_hi"]
    C --> O["Narrow to the source dtype"]
    O --> V{"Finite?"}
    V -- yes --> W["Replay weight and pack codes<br/>come from the same grid"]
    V -- no --> E["Unchanged grid endpoint exceeded the dtype"]
    style W fill:#d1e7dd,stroke:#0f5132,color:#0f5132
    style E fill:#fee,stroke:#c33
```

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| INT4 symmetric, `amax = 61440`, FP16 | Negative endpoint code `0`, replay `-inf` | Code `1`, replay `-57344` |
| INT4 symmetric, `amax = 61408`, FP16 | Code `0`, replay `-65504` | Unchanged |
| Ordinary weight ranges | Natural `[0, maxq]` codes | Unchanged (bounds resolve to the natural range) |
| Scale / zero point | Fitted range | Unchanged |
| Packing source | Recovered from the replay weight | Same codes, same recovery |

### The GPTQ solvers

RTN is not the only consumer of the narrowed grid. Every GPTQ-family solver
(`GPTQ.quantize`, the ungrouped pre-pass, static groups, the embedding block,
the CPU-fallback refits, and the eager per-column/group path) fits its grid on
an FP32 copy and then calls `GPTQ._narrow_reconstruction` to write the
reconstruction back into the module's weight dtype. The fused 128-column CUDA
block update makes the same choice inside the kernel, so it has to receive the
same code range as the eager path or replay and packing diverge.

All of those fits now go through `GPTQ._fit_weight_params`, which passes
`value_limit = _finite_value_limit(module.weight.dtype)`. Smoothed refits divide
that limit by the restored smoothing factor inside `FitLimits` (`max_abs_value`). The
bounded range travels to the fused kernel as two optional
`block_update(..., code_lo, code_hi, ...)` tensors on the same `[groups, rows]`
layout as `scale`/`zero`; a null pair keeps the natural `[0, maxq]` grid, so an
unbounded caller is bitwise unchanged. A launch that would mix bounded and
unbounded groups raises instead of silently dropping the bound.

```mermaid
flowchart TD
    A["GPTQ weight fit"] --> B{"_finite_value_limit<br/>weight dtype"}
    B -- "FP32 / integer" --> C["value_limit = None"]
    B -- "FP16 / BF16" --> D["value_limit = finfo(dtype).max"]
    C --> E["_fit_weight_params"]
    D --> E
    E --> F["find_params(value_limit=...)"]
    F --> G["code_lo / code_hi"]
    G --> H{"Fused block?"}
    H -- yes --> I["block_update(code_lo, code_hi)"]
    H -- no --> J["Quantizer.quantize(code_lo, code_hi)"]
    I --> K["_narrow_reconstruction"]
    J --> K
    K --> L["Finite replay weight;<br/>packer recovers the same codes"]
    style L fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| GPTQ INT4 symmetric, `amax = 61440`, FP16 | Negative endpoint code `0`, replay `-inf` | Code `1`, replay `-57344` |
| GPTQ INT4 symmetric, `amax = 65504`, FP16 | Code `0`, replay `-inf` | Finite endpoint, `-61152` |
| GPTQ INT4 symmetric, `amax = 61408`, FP16 | Code `0`, replay `-65504` | Unchanged |
| GPTQ fused block update | `[0, maxq]` clamp | Same clamp, optionally bounded per `(group, row)` |
| GPTQ unbounded caller (FP32, activation fit) | `[0, maxq]` | Bitwise unchanged |

The source weight is never rewritten, the live module keeps its own dtype, and
the narrowed tensor is never clamped after the cast: only the selected codes
move. Replay sampling, the next layer's capture, and the codes the packers
recover from the replay weight therefore all come from the same bounded grid.

`RTN.quantize` follows the same contract as `GPTQ._fallback_quantize`: its
`SmoothMSE` branch passes `eps=SCALE_STORAGE_FLOOR`, and its `SmoothRowCol`
branch passes `scale_min = SCALE_STORAGE_FLOOR / scale_factor` to
`Quantizer.find_params`. The previous RTN path used the `1e-8` default, which
underflows to zero when the restored scale is stored as FP16.

```mermaid
flowchart TD
    R["RTN.quantize"] --> M{"SmoothMSE?"}
    M -- yes --> E["mse_optimal_quant(eps=SCALE_STORAGE_FLOOR)"]
    M -- no --> S["smooth_block"]
    S --> F{"scale_factor restored?"}
    F -- yes --> D["scale_min = SCALE_STORAGE_FLOOR / scale_factor"]
    F -- no --> U["scale_min = SCALE_STORAGE_FLOOR"]
    D --> P["find_params(..., scale_min=...)"]
    U --> P
    P --> O["scale * scale_factor is FP16-representable"]
    E --> O
    style O fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

### The QQQ solvers

QQQ carries its own `Quantizer` and its own strategy fallback, so the finite
range contract has to be wired into both. The main path fits each group on the
FP32 copy and narrows `Q` back to the module's weight dtype; the fallback
`_affine_quantize` fits the strategy's range directly. The symmetric INT4 grid
uses `maxq = 15`, `zero = 8` and `scale = 2 * amax / 15`, so code zero
reconstructs `-16 * amax / 15`. At `amax = 61440` that is `-65536`, which
narrows to `-inf` in FP16.

`QQQ.Quantizer.find_params(..., value_limit=...)` now derives `code_lo` /
`code_hi` from `_finite_code_bounds`, and `quantize` clamps to them. The main
path passes `FitLimits.for_module(self.layer).max_abs_value` to every weight
fit, including static groups, the CPU refit, and the eager and fused block
loops. The fused kernel receives the same `[groups, rows]` bounds as GPTQ. The
fallback threads the limit through `_affine_quantize` and `mse_optimal_quant`;
row/column smoothing divides it by the factor restored after the fit.

```mermaid
flowchart TD
    Q["QQQ weight fit"] --> L{"FitLimits.for_module<br/>weight dtype"}
    L -- "FP32" --> N["value_limit = None"]
    L -- "FP16 / BF16" --> F["value_limit = finfo(dtype).max<br/>/ restored smoothing factor"]
    N --> P["Quantizer.find_params"]
    F --> P
    P --> B["_finite_code_bounds:<br/>code_lo / code_hi"]
    B --> E{"Eager or fused block?"}
    E -- eager --> C["quantize(..., code_lo, code_hi)"]
    E -- fused --> K["block_update(..., code_lo, code_hi)"]
    C --> O["Narrow to the weight dtype"]
    K --> O
    O --> V{"Finite?"}
    V -- yes --> W["Packer recovers the same codes"]
    V -- no --> X["Unchanged grid endpoint exceeded the dtype"]
    style W fill:#d1e7dd,stroke:#0f5132,color:#0f5132
    style X fill:#fee,stroke:#c33
```

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| QQQ INT4 symmetric, `amax = 61440`, FP16 | Negative endpoint code `0`, replay `-inf` | Code `1`, replay `-57344` |
| QQQ INT4 symmetric, `amax = 65504`, FP16 | Code `0`, replay `-inf` | Code `1`, replay `-61152` |
| QQQ fallback strategies | Natural `[0, maxq]` clamp | Same strategies, bounded codes |
| QQQ fused block update | `[0, maxq]` clamp | Bounded per `(group, row)` |
| QQQ unbounded caller (FP32, activation fit) | Natural grid | Bitwise unchanged |

The MLX QQQ implementation uses its own kernel grid and is not exercised by
this change; it remains a separate path.

## Asymmetric SmoothMSE zero points

An affine code range only represents zero points in `[0, maxq]`. The MSE search
therefore fits a range that contains zero; otherwise the derived zero point is
outside the code range for any group whose values do not cross zero.

```mermaid
flowchart TD
    A["mse_optimal_quant(block, sym=False)"] --> B["min_val = row min, max_val = row max"]
    B --> C["min_val = min(min_val, 0), max_val = max(max_val, 0)"]
    C --> D["Ternary search over shrink factors"]
    D --> E["zero = round(-min_val * shrink / scale)"]
    E --> F{"0 <= zero <= maxq?"}
    F -- Yes --> G["Representable grid"]
    F -- No --> H["Out-of-range zero point: packer stores a different grid"]
    G --> I["pack_block writes codes and zero points"]
    style H fill:#fee,stroke:#c00
```

Including zero keeps `-min_val / (max_val - min_val)` inside `[0, 1]`, so
`zero` is always representable for any shrink factor and every group keeps full
coverage. The pre-pack dequantization and the packed grid then agree.

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| Asymmetric range fit | Raw row minimum and maximum | Range expanded to include zero |
| Zero point for a positive-only group | Negative (for example `-5`) | `0` |
| Zero point for a negative-only group | Above `maxq` (for example `20`) | `maxq` |
| Packed weights vs the scored grid | Shifted by more than one step (about 1.57 for a `[0.5, 2.0]` group) | Agree within checkpoint scale rounding |

The symmetric branch is unchanged: its zero point is the fixed midpoint
`(maxq + 1) / 2`.

## SmoothMSE endpoint candidates

`mse_optimal_quant` searches the shrink factor `p` but must treat the unshrunk
range (`p = 1`) as a candidate, not as an unchecked initialization. The ternary
probes are computed from interior thirds of `[maxshrink, 1]`, so none of them
equals `1`; a search seeded with `p = 1` and `best_err = inf` let the first
interior probe replace the incumbent before `p = 1` was ever scored. The
refinement then only searched near that probe.

The endpoint scores and the final reconstruction are float32 while the tensor
is stored at checkpoint precision, so a float64 oracle can still report a
relative difference around `1e-5`. That is scoring rounding, not a worse
selection: the incumbent is the same expression the search scores.

### Importance-weighted objective

Scoring `p = 1` exposed a second problem: the uniform mean squared weight
error is the wrong objective for a trained transformer. Clipping a row's
largest weight is nearly free under that mean — one element's error buys a
smaller step for the other 127 elements — but those large weights dominate the
row's dot product, so the layer output error rises while the weight MSE falls.
#5221 therefore made SmoothMSE worse end-to-end (Qwen2.5-0.5B-Instruct 4-bit
symmetric PPL 25.363 before it, 26.188 after it) even though it made the
weight-MSE contract exact.

The search now minimizes an importance-weighted error:

| Consumer | Weight for each squared error | Source |
| --- | --- | --- |
| GPTQ / QQQ fallback | `H[j, j]` | Captured Hessian diagonal: exact input-channel activation energy for the diagonal approximation of the layer output error |
| Calibration-free RTN | `abs(w[i, j]) + mean_j(abs(w[i, :]))` | Weight magnitude: a large weight dominates its row's dot product, so its relative error is more visible at the layer output |

Both weightings are per-row normalized before the reduction. The unshrunk
`p = 1` grid is still scored with the same weights and remains the incumbent,
so a clipped grid is accepted only when it lowers the *weighted* error. The
uniform weight MSE is no longer the contract: it can rise slightly while the
weighted output error falls.

`_normalize_weights` scales each row by its largest positive weight before it
sums. The sum itself is accumulated in the work dtype and can overflow to
`+inf` even though every supplied saliency is finite; `finite / inf` is then
zero, so the whole row silently scored every candidate with zero weights and
the search kept the unshrunk grid. A common rescale of all 128 saliencies from
`1` to `1e38` turned a scale of `0.1083531305193901` (FP64 MSE
`2.0778878098365143e-4`) into `0.13333334028720856` (MSE
`1.137153072955355e-3`, 5.47x). Dividing by the row maximum is one positive
factor per row, so it cannot change the argmin, and the scaled sum is bounded
by `columns`. An all-zero row still falls back to the uniform weight, and
negative or nonfinite entries are still cleared first.

```mermaid
flowchart TD
    S["mse_optimal_quant(block)"] --> W["weights = Hessian diagonal<br/>or |w| + mean(|w|)"]
    W --> B["_eval_mse at p = maxshrink and p = 1"]
    B --> I["incumbent = lower-error endpoint"]
    I --> T["Ternary iterations over interior midpoints"]
    T --> R["Refine around the incumbent"]
    R --> C{"Refined error < incumbent error?"}
    C -- Yes --> N["Adopt refinement"]
    C -- No --> K["Keep incumbent"]
    N --> O["Final quantization at best_p"]
    K --> O
    style O fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| Objective | Uniform mean squared weight error | Per-row importance-weighted error (Hessian diagonal or weight magnitude) |
| `p = 1` scoring | Never evaluated; `best_err` started at `inf` | Scored together with `p = maxshrink` before the search |
| First interior probe | Always replaced the unscored incumbent | Only replaces an endpoint with a strictly lower measured error |
| Refinement | Argmin over the refinement set only | Compared with the incumbent error |
| Result vs the unshrunk grid | Could be worse (for example a constant row returned `0.9979189634` instead of the exact grid) | Rejected when its weighted error is not lower than the `p = 1` score |

`tests/test_smooth_mse_endpoint_baseline.py` pins this with an independent
float64 endpoint oracle for normal, negative-constant, all-zero and mixed-sign
rows, in symmetric and asymmetric modes, through the direct search and the
`rtn.py`, `gptq.py` and `qqq.py` fallback consumers.
`tests/test_smooth_mse_saliency_criterion.py` pins the weighting itself: a
heavy-tail row that the uniform mean clips must stay on the unshrunk grid, the
Gaussian control must still clip, and the GPTQ fallback must protect the
channel marked by the Hessian diagonal. It also pins the normalization
invariant: a common positive scale (`1`, `1e36`, `1e38`) of a 1-D Hessian
diagonal or 2-D per-element saliency must leave the returned weights summing to
one and the selected scales, codes and reconstruction bit-identical, across
uniform, sparse and nonuniform rows and through the GPTQ fallback.

```mermaid
flowchart TD
    F["GPTQ._fallback_quantize"] --> M{"SmoothMSE?"}
    M -->|Yes| O["mse_optimal_quant:<br/>eps = SCALE_STORAGE_FLOOR"]
    M -->|No| B["smooth_block"]
    B --> R{"Restoring scale_factor?"}
    R -->|Yes| N["scale_min = SCALE_STORAGE_FLOOR / scale_factor"]
    R -->|No| I["scale_min = SCALE_STORAGE_FLOOR"]
    N --> C["RTN or centered strategy:<br/>bound scales before zero points and codes"]
    I --> C
    C --> U["Restore scale_factor when present"]
    U --> P["Scale and quantized-weight outputs"]
    O --> P
    P --> V["_scales_for_storage at packing"]
    V --> E["Invalid scales raise ValueError"]
    style E fill:#fee,stroke:#c33
```

| Mechanism at the original #3820 head (`032c5665f`) | Corrected behavior |
| --- | --- |
| `quantization/quantizer.py:367` enters MSE search after bounding only the initial scale; `:426` builds raw candidates | Each candidate is bounded before computing its zero point and objective. |
| `quantization/gptq.py:1466` calls `mse_optimal_quant` with its smaller default `eps` | Candidate and final scales use the FP16 storage bound. |
| `quantization/gptq.py:1537` restores smoothing factors after independently bounding normalized scales | The normalized-domain bound accounts for the factor that will be restored. |
| `quantization/quantizer.py:30` bounds only strictly positive scales | Arithmetic underflow to zero is bounded too; negative and nonfinite inputs remain visible to validation. |

Paths above are relative to `gptqmodel/`. The packing guard continues to reject
invalid externally supplied scales; flooring does not hide overflow or NaNs.

`tests/test_quant_scale_overflow.py` checks FP16, BF16 and FP32 weight inputs,
INT2/INT4/INT8 codes, symmetric/asymmetric zero points, MSE on/off, exact
half-steps and their input-dtype neighbors, arithmetic underflow, unchanged
activation scaling, and complete packed words against independent FP64/Torch
and Python-integer oracles. `tests/test_find_params_mse_grid.py` compares
candidate selection with a separate sequential oracle, including ranges that
cross the storage bound. `tests/test_fallback.py` checks all five fallback
strategies with no smoothing, MSE, row normalization and column normalization.
`scripts/gil0_api_probe.py --only 'GPTQ weight scale floor'` exercises the bound
and MSE selection concurrently with explicit worker device selection.

Introduced while reviewing [#3820](https://github.com/ModelCloud/GPTQModel/pull/3820).

Validation on 2026-11-13 checked `(32, 128)` weight matrices against FP64
reconstructions and Python-integer packed-word writers. On both CUDA and ROCm,
all 228 boundary/fallback cases matched exactly: zero packed-code mismatches,
zero adjudicated tie mismatches, and zero maximum absolute/relative drift in
scales, zero points and reconstructed weights. The separate MSE-grid suite
also checks `(96, 512)` weights against a sequential Torch oracle with exact
selected scales/zero points. These are quantizer and packing measurements;
they do not measure inference kernel arithmetic or performance.

## Finite symmetric AWQ export grids

AWQ's symmetric grid decodes code `c` as `c * stored_scale` in the kernel's
decode dtype. The RTN stage fits that grid as `amax / max_code`, and the
division rounds to the *nearest* representable scale. A finite `amax` can
therefore select a scale whose top code is not finite: FP16 `65504 / 7`
rounds up to `9360`, and `7 * 9360 == 65520` is the value FP16 rounds to
infinity. Staging used to clamp the overflowing product back to `65504`, so
the staged tensor and the checkpoint disagreed: the packer still kept code
15, `qweight` was `0xffffffff`, and a narrow decode returned `inf`.

The staged grid, the stored scale and the code the packer recovers must name
one grid point in the dtype the kernel decodes. That dtype is the checkpoint
scale width, not the source weight width: GEMM and Marlin keep an FP16 or
BF16 source scale and otherwise store FP16, while GEMV and GEMV-fast always
store FP16.

```mermaid
flowchart TD
    A["symmetric RTN: amax = |w|max"] --> B["scale = (amax / max_code).to(source dtype)"]
    B --> C{"max_code * scale.to(decode dtype) finite?"}
    C -- "yes (ordinary group)" --> D["keep scale unchanged"]
    C -- "no (rounding artefact)" --> E["scale = largest decode-dtype scale whose top code is finite"]
    D --> F["codes = round(w / scale)"]
    E --> F
    F --> G["bound = floor(decode_max / scale); codes = clamp(codes, -bound, bound)"]
    G --> H["staged = codes * scale"]
    H --> I["packer stores scale and codes"]
    I --> J["kernel decodes c * stored_scale finitely"]
    style E fill:#d1e7dd,stroke:#0f5132,color:#0f5132
    style J fill:#d1e7dd,stroke:#0f5132,color:#0f5132
```

Only a group whose amplitude is representable but whose *top product* is not
is repaired, so an ordinary group keeps its exact previous scale and its grid
is bit-identical. A group whose amplitude is itself outside the decode dtype
has already given up its top codes through the clip decision, so its selected
interval is preserved and only the codes that cannot be exported are capped.
The bound uses the finite maximum itself rather than a `1 - eps` margin: a
product at or below the maximum rounds back into range, and a margin would
discard a code that fits (it would turn `7 * 9352` into code 6).

The clip search scores candidates on the same grid. Its in-place
pseudo-quantize path repairs the scale and clamps the codes before writing the
reconstruction, so a candidate is never judged on a grid the packer would not
store.

| Mechanism | Previous behavior | New behavior |
| --- | --- | --- |
| FP16 `amax = 65504`, `bits = 4`, symmetric | scale `9360`, staged `65504`, stored code 15 decoding `65520 -> inf` | scale `9352`, staged `65472`, stored code 15 decoding `65472` |
| FP16 `amax = -65504` | same overflowing scale, `inf` | scale `9352`, signed code `-7`, decoding `-65472` |
| Ordinary representable group | `amax / max_code` grid | Same grid, bit-identical |
| Amplitude outside the decode dtype (for example STDCLIP `180000`) | Selected interval kept, top codes clamped | Selected interval kept, top codes clamped (unchanged) |
| Clip-search candidate scoring | Scored on the unrepaired scale | Scored on the exported grid |
| GEMV-fast / LLM-AWQ offset layouts | Offset `-8 * scale` stored, `inf` | `scaled_zero_offset` still rejects the pack: the offset bound is stricter, so no scale is lowered on its behalf |

The offset layouts are deliberately left fail-closed rather than repaired.
Their checkpoint stores `-2 ** (bits - 1) * scale` as an FP16 offset, and
`-8 * 9360` overflows FP16 even though the top code alone would fit. Lowering
the scale enough to represent that offset would reduce the range from `65472`
to about `57312` and lose real precision on ordinary groups. Those layouts
therefore keep `scaled_zero_offset` as their guard and reject the pack before
writing a corrupt checkpoint.

`tests/test_awq_symmetric_grid_finite.py` pins the chain from staging through
packing to decoding: `65504`, `-65504`, `65472` and `60000` in GEMM and GEMV
layouts, exact `qweight`/`qzeros` words, the in-place candidate-search parity,
the offset layouts' rejection, an FP32 source narrowed to FP16 storage, a
subnormal-scale control, and a bit-identical ordinary-range control.

Final AWQ symmetric staging also reuses the bounded row-tile helper rather
than materializing full magnitude, quotient, bound and guard planes. Its
before/after peak and latency measurements are recorded in
[AWQ final symmetric staging scratch](kernel-scratch-lifecycle.md#awq-final-symmetric-staging-scratch).

## AWQ affine clip range validation

The affine clip search validates the source magnitude once. Every candidate
clamps those weights, so the same conservative bound applies to every
candidate chunk. If the bound is too wide to prove a finite code grid, each
candidate uses the existing affine range repair. The prior scorer always read
the candidate repair verdict back to the host, even with a safely bounded weight.

```mermaid
flowchart TD
    A["AWQProcessor._compute_best_clip"] --> B{"Asymmetric weights within the safe bound?"}
    B -- yes --> F["_awq_affine_qparams<br/>use the proven finite grid"]
    B -- no --> R["_awq_affine_qparams<br/>check and repair if required"]
    F --> C["Score candidate reconstructions"]
    R --> C
```

## Asymmetric AWQ scaled offsets in GEMV_FAST and LLM-AWQ

These formats store the affine zero as an FP16 offset. Rounding that offset
can leave a small residual even when a code equals the logical zero point.
The native decoder uses a half-precision FMA with the stored scale and offset.
AWQ scale and clip simulations now use that same weight reconstruction.
Previously they scored an integer-zero grid and could rank a candidate using
a different weight than its checkpoint decoded.

```mermaid
flowchart TD
    A["Fit asymmetric AWQ integer codes"] --> C{"Scaled-offset format?"}
    C -- no --> Z["Decode integer-zero grid"]
    C -- yes --> F["_awq_scaled_offset_replay<br/>reconstruct the native FP16 grid"]
    F --> R["Replay and score"]
    C -- yes --> P["Retain original code grid for packing"]
    P --> K["Pack the existing codes, scale, and rounded offset"]
```

The asymmetric scaled-offset path uses the existing temporary packing-weight
handoff to preserve the exact preselected code when replay values include the
rounded offset. The packed checkpoint stores only its original payload.
