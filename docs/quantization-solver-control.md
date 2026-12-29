<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Solver control: tune, select and inspect

**Status:** revision 0.19, 2026-12-27. The weighted scale search and EXL3's solver
settings are implemented; [section 7](#7-what-exists-today) lists what is and is not.
[`RecipeMix`](quantize-api.md) exists for one method per run. Everything else here is a
proposal, including `tune()` and the reports.

The format decides what is stored. The solver decides how good the stored values
are. This document gives solver settings the same reach as formats in a
[recipe mix](quantization-recipe-mixes.md): any part, layer, expert or projection.
It adds three things:

- `tune()` changes solver settings without repeating the format.
- `BestOf` tries several settings for each module and keeps the best one.
- Every setting and every choice can be inspected before and after the run.

## 1. Where settings live

A recipe has three slots for solving. Each setting belongs to exactly one:

| Slot | Decides | Examples |
| --- | --- | --- |
| `solver` | How codes are chosen | Damping, column order, error feedback, tile solver, seed |
| `scale_solver` | How scales are fitted | Search range, tolerance, error exponent, error weighting |
| `fallback` | What happens when too little calibration data reaches a module | Threshold, replacement method, smoothing |

All three are typed objects with autocomplete and construction-time checks. No slot
accepts a string name with a dictionary of options.

| Method | `solver` type | Main settings |
| --- | --- | --- |
| GPTQ | `GPTQSolverConfig` | `order`, `damping`, static groups, and a variant: GPTAQ, FOEM, G2PTQ or JointQ |
| AWQ | `AWQSolverConfig` | Scale and clip search |
| ADMM-Q | `ADMMQSolverConfig` | Iterations, penalty schedule, pair swaps |
| VPTQ | `VPTQSolverConfig` | K-means, damping, error-feedback tile |
| Paro | `ParoSolverConfig` | Rotation and fine-tuning stages |
| EXL3 | `LDLQSolverConfig` | `damping`, `seed`, [`tile`](quantization-config-design.md#trellis-formats-and-tile-solvers) |

One concept has one name everywhere. `damping` replaces `damp_percent`, `percdamp`
and EXL3's internal `sigma_reg`. It takes a number, or
`Damping(start=0.05, step=0.01)` where a method supports retries. The
values keep each method's own definition, so equal numbers do not promise equal
effects across methods.

## 2. Tune without repeating the format

```python
T = DynamicModuleTargeting

mix = (
    RecipeMix(
        MCGFormat(rate=4),
        experts=Q4NXFormat(rate=2.5),
        shared_experts=Mul1Format(rate=3.5),
        router=KEEP,
        defaults=EXL3Defaults(solver=LDLQSolverConfig(damping=0.025)),
    )
    .tune(T.experts(), solver=LDLQSolverConfig(damping=0.05))
    .tune(T.layers([30]).experts().proj("down"), solver=LDLQSolverConfig(damping=0.1))
)
```

- **The format never changes.** Swapping `q4nx` for `r4nx` with `but()` keeps the
  tuning. The automatic tile solver follows the new codebook.
- **Narrower wins,** as everywhere in a mix. A solver written inside a full config
  counts as a setting for that config's target. A wide `tune()` therefore cannot
  overwrite a narrower recipe that chose its own solver. On an equal target,
  `tune()` wins.
- **Setting one target twice fails** if the two disagree, because call order never
  matters. Remove the earlier one first with `mix.without(target)`.
- **Objects are replaced whole.** To change one field of a shared solver, derive it:
  `dataclasses.replace(shared, damping=0.1)`.
- **Each slot is separate.** `tune(target, scale_solver=...)` leaves `solver` alone.
- **Methods must match.** Tuning GPTQ modules with `LDLQSolverConfig` fails and names
  them. Parts set to `KEEP` are skipped. A target with nothing to tune fails.

## 3. Try several settings and keep the best

No damping value suits every module. `BestOf` lets each module choose:

```python
searched = mix.without(T.experts()).tune(    # replaces the earlier experts setting
    T.experts(),
    solver=BestOf(
        LDLQSolverConfig(damping=0.01),
        LDLQSolverConfig(damping=0.025),
        LDLQSolverConfig(damping=0.1),
    ),
)

# The same candidates, written as a grid.
solver = LDLQSolverConfig.grid(damping=(0.01, 0.025, 0.1))
```

`BestOf` is accepted wherever a `solver` or `scale_solver` is. Its candidates share
one type, and each must be valid for the format. Rates and codebooks are not
candidates: they change the file size, so they belong to
[bit allocation](quantization-config-design.md#shared-scaledweight-and-scale_solver).

### How a winner is chosen

1. Calibration samples are split once, by sample ID, into a fitting part and a
   checking part. `BestOf(..., check=HeldOut(fraction=0.2))` is the default.
2. Every candidate is solved on the fitting part.
3. Each result is scored on the checking part. The score is the output error
   estimated from the undamped Hessian. A damped score would favour whichever
   damping was used to compute it.
4. The winner is solved again on all samples and installed. Ties keep the
   earlier candidate.

A Hessian is a sum over samples. The two parts are accumulated separately and added
for step 4, so the model still runs only once. The cost is one extra solve per
candidate plus the final one, and memory for a second Hessian per module in flight.
Held-out scoring streams bounded FP64 tiles rather than materializing full FP64
Hessian and weight-difference copies; see
[EXL3 held-out scoring scratch](kernel-scratch-lifecycle.md#exl3-held-out-scoring-scratch).
The preview states both.

### Why held-out data is the default

Choosing on the same samples used for fitting can be worse than not choosing. This
matters most for rarely used experts. A synthetic GPTQ test compared the true error
of each strategy with the best candidate for that module:

| Calibration rows, for 96 inputs | Fixed 0.01 | Fixed 0.025 | Fixed 0.05 | Chosen on the same data | Chosen on held-out data |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 1.24x | 1.13x | 1.09x | 1.40x | 1.02x |
| 96 | 1.07x | 1.03x | 1.02x | 1.09x | 1.02x |
| 192 | 1.02x | 1.04x | 1.06x | 1.00x | 1.03x |
| 768 | 1.03x | 1.06x | 1.10x | 1.00x | 1.02x |
| 4,096 | 1.03x | 1.06x | 1.10x | 1.00x | 1.00x |

1.00x is the best of eight damping values; 0.05 is GPTQ's current default. With plenty of
data, both ways of choosing work. With little data, only the held-out choice does. The test used 3-bit weights and random
correlated inputs, 12 trials per row. It supports the default, not a claim about any
real model.

### Limits

- A better score for one module does not prove a better model. Compare saved models
  with the [independent evaluation](quantization-plan-api.md#evaluation-follows-saving).
- A module with too few samples to split uses the first candidate and is reported.
  One below the `fallback` threshold uses the fallback instead.
- Later layers see only the installed winner. `BestOf` does not search combinations
  of layers.
- A method must declare a score that is comparable between its candidates.
  Without one, `BestOf` fails during compilation.

## 4. Weight the scale search by input importance

Some input channels carry far more signal than others. A scale search can use that:

```python
LpScaleSolverConfig(p=2, weighting=InputEnergy(), candidates=200, min_scale=0.2)
```

`InputEnergy()` multiplies each weight's error by the mean square of its input. GPTQ
already has these values on its Hessian diagonal, so they cost no extra model run.
Methods without a Hessian must record them.

The default is automatic: methods whose solver has the energy search with `p=2` and
`InputEnergy()` at up to 4 bits. Wider codes and other methods do not search, because
the search made 8-bit weights worse. This is implemented for GPTQ, GPTAQ and FOEM through today's `MSEConfig`; see
[input-weighted scale search](input-weighted-scale-search.md) for the settings,
measurements and cost. `BestOf` over scale solvers remains proposed.

## 5. Inspect everything

**Before the run,** `explain(settings=True)` lists the settings of each group of
modules, and where each came from:

```text
experts > layers 30 > down       384 weights   exl3 q4nx 2.5
  solver.damping        0.1          tune(layers 30 > experts > proj down)
  solver.seed           787          default
  solver.tile           beam 128     automatic for q4nx 2.5
  scale_solver.tol      0.01         default
  fits per module       1
```

`LDLQSolverConfig.describe()` lists every field with its meaning, allowed values and
default. It also says whether installed kernels can use other values, such as a
different beam width. Requesting one they cannot use fails during compilation.

**After the run,** `run.report()` records for each module:

- The settings used, including the winner and the score of every `BestOf` candidate.
- The damping that finally worked, if retries raised it.
- The chosen scale, the sample count, and whether the fallback ran.

The report is saved as provenance. `run.report().as_mix()` turns the winners into
fixed settings, so a later run gets the same choices without searching again.

## 6. Add a solver

A solver is a registered type with its fields, the formats it accepts, the statistics
it needs, its devices and, optionally, a score for `BestOf`. A registered solver works
in `tune()`, `BestOf`, previews and files with no change to the coordinator. Files
refer to registered names only and never load code.

## 7. What exists today

This branch, on top of main `44c31cf85`:

| Capability | Implemented | Missing |
| --- | --- | --- |
| GPTQ damping and retries | `damp_percent`, `damp_auto_increment`; per module through `dynamic` | Typed form |
| EXL3 damping and seed | [`LDLQSolverConfig`](exl3-solver-settings.md); per module through `dynamic` | `tune()` |
| EXL3 scale-search range and tolerance | `GoldenSectionScaleSolverConfig`; per module through `dynamic` | `tune()` |
| EXL3 beam widths | Compiled into the kernels | New kernels |
| Error exponent for scales | `MSEConfig.norm` | Typed form |
| Input-weighted scale search | Automatic for GPTQ, GPTAQ and FOEM at up to 4 bits | G2PTQ, QQQ, ADMM-Q, OSTQuant |
| Low-sample fallback | `Fallback`; GPTQ can also set it per module through `dynamic` | Same reach for every method |
| Per-module results | EXL3 reports error, scale and damping | One report for all methods |
| Selection between settings | `BestOf` for EXL3's damping and seed, split by batch | Split by sample ID; other methods; `scale_solver` candidates |

## 8. Acceptance criteria

Proposed checks, not test results.

| ID | Check |
| --- | --- |
| SC1 | `tune()` never changes a format, rate or target selection. |
| SC2 | The narrower solver setting wins, whether it came from `tune()` or a full config. Call order never matters. Partial overlaps that disagree fail. |
| SC3 | After a codebook change, tuned settings remain and automatic tile solvers match the new codebook. |
| SC4 | Every `BestOf` candidate is validated against the format before data is read. The error names the candidate. |
| SC5 | Selection scores use undamped statistics from samples that no candidate was fitted on. The split does not depend on batch size, device count or sharding. |
| SC6 | The installed winner equals a normal run with that candidate on all samples, within the method's declared numerical tolerance. |
| SC7 | One candidate pass uses one model run. The preview's solve count and extra memory match the run. |
| SC8 | Modules with too few samples follow the documented path and are reported. |
| SC9 | `explain(settings=True)` lists every effective setting and its origin. Unsupported values fail and are never ignored. |
| SC10 | `run.report().as_mix()` reproduces the selected settings without searching. |
| SC11 | On real models, `BestOf` with held-out checking is compared with fixed defaults on independent evaluation before any preset uses it. |
