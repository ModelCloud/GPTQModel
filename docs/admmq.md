# ADMM-Q weight quantization

ADMM-Q is a calibrated, Hessian-based weight quantizer for post-training
quantization of large language models. It minimizes the same layer objective as
GPTQ and produces the same packed INT tensors, but replaces GPTQ's one-pass
column sweep with an ADMM split between a continuous Hessian-weighted update
and the discrete grid projection.

- Paper: [ADMM-Q: An Improved Hessian-based Weight Quantizer for Post-Training
  Quantization of Large Language Models](https://arxiv.org/abs/2605.11222) by
  Ryan Lucas, Mehdi Makni, Xiang Meng, Adam Deng, and Rahul Mazumder
  (COLM 2026).
- Reference implementation: [mazumder-lab/admm-q](https://github.com/mazumder-lab/admm-q).
- GPT-QModel implementation: `gptqmodel/quantization/admmq.py` (clean-room
  implementation from the paper's algorithm; no reference code is copied).

ADMM-Q is a drop-in replacement for the GPTQ weight solve. Rotation, smoothing,
fallback strategies, calibration capture and packing are shared with the GPTQ
family, so an ADMM-Q checkpoint is an ordinary GPTQ checkpoint.

## Objective

For one linear layer with weight `W` and calibration inputs `X`:

```
minimize  0.5 * tr((W - Wq) H (W - Wq)^T)
subject to Wq ∈ G, the per-group quantization grid
H = X^T X + damp_percent * mean(diag(X^T X)) * I
```

`H` is the layer Hessian up to a constant. The grid is fitted per group with the
same scale and zero-point search GPTQ uses, including the MSE shrink search
when it is enabled. The search is on by default for 3-bit models and off for
4-8 bit models; an explicit `mse` setting overrides that.

## Bit-width support

`ADMMQConfig` accepts 3–8 bits. Pure weight-only 2-bit is not supported: it is
below the usable range for the GPTQ family, so `ADMMQConfig(bits=2)` and a
`dynamic` rule that selects 2 bits are rejected at construction.

The paper's 2-bit results use SpinQuant W2A4KV4, which combines rotation with
activation and KV-cache quantization. `ADMMQConfig` rejects `activation`, and
this repository's ADMM-Q path is weight-only, so that pipeline is not
reproducible here. On a WikiText-2 spot check (SmolLM2-135M,
`group_size=128`, symmetric, MSE shrink search off, 24 x 2048 calibration
tokens and 32768 evaluation tokens), pure weight-only 2-bit measured 72,934
perplexity for GPTQ and 9,455 for ADMM-Q; neither is usable. 3 bits is the
lowest supported width.

Checkpoints saved with 2-bit ADMM-Q before this change are rejected on load;
re-quantize them at 3 bits or higher.

ADMM-Q already accepts the GPTQ model-wide `rotation` option, but the
repository's `activation` stream is a GPTQ INT4 W4A feature: it requires
4-bit weights and FP8 or NVFP4 activations, and it does not quantize the KV
cache. It is therefore not the paper's W2A4KV4 pipeline.

## Algorithm

`ADMMQ` subclasses `GPTQ` and overrides only the weight solve, so Hessian
capture, dead-column neutralization, tensor-parallel padding, dtype narrowing
and replay stay on the GPTQ contract. With `hessian.dedup_shared_inputs`
enabled, projections in the same subset share a capture when their inputs
are explicitly shared and their capture settings match. Each solver receives
its own Hessian for damping and activation ordering.

1. Damp `H` once and precondition it by its diagonal:
   `Sigma = diag(H)^(-1/2)`, `H' = Sigma H Sigma`, `W' = W Sigma^(-1)`.
2. Factorize `H'` once per successful layer attempt with a float64 symmetric eigendecomposition
   (`H' = Q Lambda Q^T`). The adaptive-penalty and PairSwap gates read the
   float64 spectrum before it is cast to the weight dtype. The iteration runs
   in the weight dtype.
3. Fit the configured grid per quantization group and initialize `D` with its
   RTN projection. With `grid_search="fallback"` (the default), retry the
   other standard grid when this start falls back to RTN or fails
   numerically. `grid_search="always"` runs both standard starts and keeps
   the lower final objective. A non-standard explicit `mse` is a single start.
4. Repeat for `max_iter` iterations:
   - Solve the continuous subproblem in closed form:
     `B' = (W' H' + rho D - V) Q (Lambda + rho I)^(-1) Q^T`.
   - Project the scaled target `B' + V / rho` onto the fitted grids.
   - Update the scaled dual: `V <- V + rho (B' - D)`.
   - Grow the penalty: `rho_t = rho * rho_update^(t // update_iter)`, capped at
     `1e6`.
   - On an ill-conditioned layer, replace the configured penalty with the
     paper's adaptive schedule before the first iteration: `rho = 0.05` above
     a preconditioned condition number of `5e4` (`0.01` above `3e5`) and
     `rho_update = 1.05`.
   - Stop early from `switch_iter` onward if the relative change of `D` falls
     below `early_stop_tol` before the iteration cap. Measure the change after
     any accepted grid refresh.
5. When `D` stagnates over `stagnation_window` iterations, refit the grids on
   the current continuous iterate using the selected start's grid family and
   accept the refresh only when it lowers the projection objective by
   `refresh_accept_rel`. The dual absorbs the accepted change, and at most one
   refresh is attempted per layer.
6. Project the final iterate onto the fitted grid. PairSwap is eligible with
   at least one configured round and two columns. For each sampled pair, score
   the four sign combinations of a one-cell move. Apply the best improving pair
   using its updated integer codes and update the gradient with the resulting
   rank-2 correction.
7. Keep the RTN projection if the result is non-finite or has a higher
   reconstruction objective than the RTN initialization.
8. If the float64 eigendecomposition raises `LinAlgError`, returns a
   non-finite spectrum, produces a non-finite continuous iterate, or leaves a
   non-finite reconstruction loss, stop the layer solve and keep the GPTQ
   family's RTN quantization for that layer. The run continues; only a
   non-finite RTN fallback is an error.

Both grid starts share the configured Hessian damping. The FP32 diagonal
mean supplies the ordinary damping value. If its internal sum overflows,
`ADMMQ._admm_weight_solve` recovers the damping from a FP64 diagonal mean.
The solve still receives FP32 Hessian storage. Previously the initial
reduction could introduce infinity before either grid reached eigensolve.

### Grid preparation and retry

| Stage | Before | After |
| --- | --- | --- |
| Successful factorization | Every grid start prepared and factorized the same damped Hessian | Subsequent starts reuse the successful preparation for this solve attempt |
| Failed factorization | The alternate grid could attempt another factorization | A failed preparation leaves the next attempt free to retry |
| Candidate selection | The lower final objective wins | The lower final objective wins |

```mermaid
flowchart TD
  A["_admm_weight_solve damps the Hessian"] --> B["_admm_solve_with_norm selects a grid start"]
  B --> C{"Has prepare_system succeeded?"}
  C -- No --> D["_prepare_admm_system"]
  D -- Success --> E["Retain the prepared system for this attempt"]
  D -- Failure --> F["Record failed start and try the alternate if eligible"]
  F -- Alternate --> B
  F -- Exhausted --> G["Existing RTN fallback"]
  C -- Yes --> H["Fit and solve candidate with shared system"]
  E --> H
  H -- Next grid --> B
  H -- Complete --> I["Return the eligible result with lowest objective"]
```

With `pairswap_mode="auto"`, the condition number uses the full preconditioned
spectrum. A zero eigenvalue gives an infinite condition number and enables
PairSwap; a positive eigenvalue is used without a floor. This also covers
rank-deficient calibration when a small damping increment rounds away. The
condition number is computed from the float64 eigenvalues, before the cast to
the working dtype, so rounding cannot move a layer across the `5e4` or `3e5`
gate.

The adaptive penalty schedule is enabled by default and applies independently
of `pairswap_mode`. Set `adaptive_penalty=False` to keep the configured
`rho`/`rho_update` schedule on every layer, for example for an ablation.

The solve factorizes the preconditioned Hessian with a float64
`torch.linalg.eigh`. CPU and CUDA/HIP provide that op; device families that do
not (MPS, XPU and NPU) run the solve on the host instead. The reconstruction
returns to the source module device for replay.

The factorization is `O(K^3)` for a layer with `K` columns and can dominate on
wide layers. Each layer sums the elapsed times of all float64 factorization
attempts, including failed attempts and CPU retries, as `eigh_seconds`.
The timer starts after Hessian preparation. On CUDA and ROCm, timing uses
events on the current stream instead of host synchronizations. The run summary
reports the sum, median and maximum of the per-layer timings.

If activation ordering or the solve runs out of accelerator memory, retry the
layer on CPU once using the original Hessian diagonal and source weights.

The solve returns the GPTQ eight-tuple `(quantized, scale, zero, g_idx,
duration, avg_loss, damp, nsamples)`, so `GPTQProcessor` finalization, packing
and writing are unchanged.

## Grid start selection

The amax grid divides each group maximum by the code count. A rounding-level
change in one source weight, such as loading a checkpoint in FP16 instead of
FP32, moves the scale and can flip the codes near a decision boundary. The ADMM
iteration is non-convex, so two nearby starts can converge to local solutions
with materially different reconstruction error.

The standard MSE shrink grid is the argmin of a per-group scale search and is
stable under that change, but it is not always the better final basin for model
quality. On SmolLM2-135M (4-bit, group 128, 24 x 2048 calibration tokens,
WikiText-2), always running both starts lowered the per-layer reconstruction
objective but raised perplexity from 16.50 to 16.81 (+1.87%). The default
policy therefore retries the alternate start only when the configured start
fails to produce an ADMM result.

| `grid_search` | Starts | When |
| --- | --- | --- |
| `"off"` | Configured grid only | Single-start behavior |
| `"fallback"` (default) | Configured grid, then the other standard grid | The configured start falls back to RTN or raises a numerical failure |
| `"always"` | Both standard grids | Every layer; keeps the lower final layer objective |

Both starts use the same source weights and the same Hessian, damped once
before either start runs. Each grid fit keeps the configured MSE workspace
budget. Selection compares finite final objectives, including zero, and keeps
the configured start on a tie. If every start fails numerically, the layer
uses the GPTQ RTN fallback.

| Aspect | Before | After |
| --- | --- | --- |
| Initial grid | Configured `mse` only | Configured `mse`, with the other standard grid available |
| Solve starts | One | One on healthy layers; two after a fallback (or always with `"always"`) |
| Source-rounding sensitivity | A tiny amax change can select a worse local solution | A failed start retries the stable MSE grid |
| Cost | One iteration | One iteration on healthy layers; two after a fallback |
| Default model PPL | 16.50 on SmolLM2-135M | 16.50 on the measured run (no fallback) |

```mermaid
flowchart TD
    A["_admm_weight_solve damps the Hessian once"] --> B["_admm_solve_with_norm runs the configured start"]
    B --> C{"Retry allowed and requested?"}
    C -->|"always, or fallback after RTN or failure"| F["Run the other standard start"]
    C -->|no| G
    F --> G{"Any finite result?"}
    G -->|yes| I["Publish the lowest objective and its diagnostics"]
    G -->|no| H["_quantize_impl uses GPTQ RTN"]
```

## Flow

### Before this change

```mermaid
flowchart TD
    A["QuantizeConfig method=gptq"] --> B["QuantizationRunPlan.build"]
    B --> C["ProcessorStep.GPTQ"]
    C --> D["GPTQProcessor.preprocess"]
    D --> E{"gptq / gptaq / foem"}
    E -->|gptaq| F["GPTAQ solver"]
    E -->|foem| G["FOEM solver"]
    E -->|gptq| H["GPTQ column sweep"]
    F --> I["pack + write GPTQ tensors"]
    G --> I
    H --> I
```

### With ADMM-Q

```mermaid
flowchart TD
    A["QuantizeConfig method=admmq"] --> B["QuantizationRunPlan.build"]
    B --> C["ProcessorStep.GPTQ"]
    C --> D["GPTQProcessor.preprocess"]
    D --> E{"method"}
    E -->|admmq| P["ADMMQ._quantize_impl"]
    E -->|gptq| G["GPTQ column sweep"]
    P -->|calibrated| V{"source device cpu or cuda?"}
    P -->|insufficient calibration| T["GPTQ data-independent fallback"]
    T --> M
    V -->|yes| F["Order Hessian and solve"]
    V -->|no| S["Move Hessian to host"]
    S --> F
    F --> G2["_admm_weight_solve evaluates grid starts"]
    G2 -->|accelerator allocation failure| R["Retry on CPU from original inputs"]
    G2 -->|all starts fail numerically| Y["GPTQ RTN fallback for this layer"]
    G2 -->|other error| X["Propagate error"]
    G2 -->|finite candidate| M["Return GPTQ eight-tuple"]
    R --> G2
    Y --> M
    G --> M
    M --> O["pack + write GPTQ tensors"]
```

### Solver loop and failure exits

The state machine below runs once per evaluated grid. The
`_admm_weight_solve` wrapper compares the finite candidates, including any
finite RTN projections, and publishes the selected start's diagnostics.

```mermaid
stateDiagram-v2
    [*] --> Precondition
    Precondition --> Factorize: scale the damped Hessian by diag(H)^-1/2
    Factorize --> Iterate: one float64 eigh
    Factorize --> Failed: eigh raises or non-finite spectrum
    Iterate --> Iterate: closed-form B, project D, dual update, grow rho
    Iterate --> Refresh: D stagnates
    Refresh --> Iterate: resume with selected grid
    Iterate --> Failed: non-finite iterate
    Iterate --> FinalProject: max_iter or early stop
    FinalProject --> PairSwap: decode selected pairs on the grid
    PairSwap --> Candidate: objective finite and within RTN baseline
    PairSwap --> Candidate: use RTN projection if its objective is finite
    PairSwap --> Failed: non-finite RTN objective
    Candidate --> [*]
    Failed --> [*]
```

A failed start leaves the other eligible grid available. The per-start RTN
projection uses that start's initial grid. If all starts fail, the layer
uses the GPTQ RTN fallback.

| Failure | Detection point | Result |
| --- | --- | --- |
| `eigh` raises `LinAlgError` | factorization | reject the start |
| Non-finite eigenvalues | factorization | reject the start |
| Non-finite continuous iterate (including corrupted eigenvectors) | checked iteration chunk | reject the start |
| Non-finite reconstruction objective after trying the start's RTN projection | after the solve | reject the start |
| Every attempted start fails numerically | grid selection | use the GPTQ RTN fallback |
| The RTN projection is also non-finite | after the RTN fallback | raise; do not publish a corrupt checkpoint |

### Penalty schedule selection

Before this change the solver always used the configured `rho`/`rho_update`.
The adaptive schedule now replaces that choice per layer before the first
iteration:

```mermaid
flowchart TD
    A["Preconditioned condition number"] --> B{"> 3e5?"}
    B -->|yes| C["rho = 0.01, rho_update = 1.05"]
    B -->|no| D{"> 5e4?"}
    D -->|yes| E["rho = 0.05, rho_update = 1.05"]
    D -->|no| F["configured rho / rho_update"]
    C --> G["ADMM iterations"]
    E --> G
    F --> G
```

`adaptive_penalty=False` bypasses the two override branches and keeps the
configured schedule on every layer.

| Situation | Before (GPTQ family) | After (ADMM-Q) |
| --- | --- | --- |
| Method dispatch | `METHOD.GPTQ` only | `METHOD.ADMMQ` joins the run-plan and calibrated-method sets, and reuses `ProcessorStep.GPTQ` |
| Per-module solver | `GPTQ` / `GPTAQ` / `FOEM` | `ADMMQ` when the resolved method is `admmq` |
| Weight update | One forward column sweep, decisions final | Many ADMM iterations over the whole matrix, decisions revisable |
| Grid fitting | Per group, before the sweep | Per group, plus at most one guarded refit per layer |
| Local refinement | None | PairSwap over adjacent grid cells |
| Penalty schedule | Configured `rho`/`rho_update` on every layer | Ill-conditioned layers use the paper's smaller penalty and slower growth; `adaptive_penalty=False` keeps the configured schedule |
| Hessian factorization failure | GPTQ retries its damp grid, then uses RTN | ADMM-Q keeps the RTN projection for that layer |
| Non-finite ADMM iterate or reconstruction loss | Not applicable (GPTQ has no ADMM iterate) | ADMM-Q stops the solve and keeps the RTN projection for that layer |
| Failure exit | GPTQ RTN fallback for low sample counts | GPTQ RTN fallback for low sample counts, plus RTN when the ADMM objective is non-finite or worse |
| Solve device | CUDA/HIP solve, with a CPU retry only after an allocation failure | CPU and CUDA/HIP solve on the source device; MPS, XPU and NPU move the Hessian to the host first |
| Accelerator allocation failure in solve | GPTQ retries on CPU | ADMM-Q restarts the solve on CPU with the original inputs |
| Checkpoint | GPTQ packing | Identical GPTQ packing; `method` stays `admmq` and solver settings live in `meta` |

## Configuration

```python
from gptqmodel import PlacementConfig
from gptqmodel import ADMMQConfig, Quantize

qcfg = ADMMQConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    max_iter=300,
    rho=0.1,
    rho_update=1.1,
    update_iter=3,
    switch_iter=30,
    early_stop_tol=1e-6,
    pairswap_mode="always",
    pairswap_rounds=5,
)
job = Quantize(qcfg, model="Qwen/Qwen2.5-0.5B-Instruct", data=calibration_texts, placement=PlacementConfig(device="cuda"))
job.Run().save("qwen-admmq-4bit")
```

| Field | Default | Meaning |
| --- | --- | --- |
| `bits` | `4` | 3–8 bits; 2-bit weight-only is not supported (see [Bit-width support](#bit-width-support)); 5/6/7 bits use the planar `FORMAT.GPTQ_P` layout. |
| `group_size` | `128` | Group width; `-1` fits one grid for the whole row. |
| `sym` | `True` | Symmetric grid when true, affine grid otherwise. |
| `desc_act` | `False` | Act-order permutation by Hessian diagonal before the solve. |
| `damp_percent` | `0.01` | Hessian damping, tighter than GPTQ's default. |
| `max_iter` | `300` | Maximum ADMM iterations. |
| `rho` | `0.1` | Initial penalty. |
| `rho_update` | `1.1` | Multiplicative penalty growth, greater than 1. |
| `adaptive_penalty` | `True` | Use the paper's smaller penalty and slower growth on ill-conditioned layers. |
| `update_iter` | `3` | Iterations between penalty updates. |
| `switch_iter` | `30` | Earliest iteration that may trigger the early exit. |
| `early_stop_tol` | `1e-6` | Relative `D` change that triggers the early exit. |
| `stagnation_window` | `4` | Iterations compared for stagnation. |
| `stagnation_tol` | `1e-3` | Relative flatness that triggers the grid refresh. |
| `refresh_on_stagnation` | `True` | Enables the single guarded grid refresh. |
| `refresh_accept_rel` | `0.0` | Required relative projection improvement to accept it. |
| `grid_search` | `"fallback"` | Grid-start policy: `"off"`, `"fallback"` (retry the other standard grid after an RTN fallback or numerical failure), or `"always"` (compare both starts on every layer). |
| `pairswap_mode` | `"always"` | `"always"`, `"auto"` (condition-number gate) or `"off"`. |
| `pairswap_rounds` | `5` | PairSwap rounds. |
| `pairswap_pairs` | `64` | Disjoint pairs scored per batch. |
| `pairswap_batch` | `64` | Batches per round. |
| `pairswap_seed` | `0` | Pair sampling seed. |
| `pairswap_condition_threshold` | `5e4` | Condition number above which `"auto"` runs PairSwap. |
| `mse` | `None` (bit-adaptive) | MSE shrink-grid clipping search. `None` enables `MSEConfig(norm=2.0)` at 3 bits and disables it at 4-8 bits. The 4-bit WikiText-2 rows below were measured with the search off. At 3 bits the search is a model-dependent trade-off: it lowers SmolLM2-135M but raises Qwen2.5-0.5B-Instruct (see the low-bit table below). Set `0` to start with amax or `MSEConfig(norm=2.0)` to start with the shrink grid. Set `grid_search="off"` to run only that start. The automatic choice follows the run-level `bits`; a `dynamic` rule that changes `bits` should set `mse` explicitly. |

`ADMMQConfig` rejects `activation`, `gptaq`, and `foem` configs. It also
rejects enabled `mock_quantization`, `g2ptq`, `gsq`, `gsq_training`,
`static_groups`, and `act_group_aware`. ADMM-Q damps the Hessian once with
`damp_percent` and requires `damp_auto_increment=0`. The same restrictions
apply to per-module `dynamic` rules.

## Diagnostics

Each solver records one `admmq_diagnostics` mapping on the `ADMMQ` task. The
mapping records how the solve ended, which fallback the layer used, and what
the grid refresh and PairSwap passes did.

| Field | Meaning |
| --- | --- |
| `status` | `"solved"` for an attempted ADMM solve and `"skipped"` for embeddings or a calibration fallback. |
| `converged` | `True` when the relative iterate change triggered an early stop before `max_iter`. |
| `stop_reason` | `"early_stop"`, `"max_iter"`, `"skipped"`, or `"fallback"` when a numerical failure interrupted the solve or invalidated its loss. |
| `iterations` / `max_iter` | Iterations actually run and the configured cap. |
| `condition_number` | Preconditioned Hessian condition number; may be infinite. |
| `eigh_seconds` | Sum of elapsed times for the layer's float64 eigendecomposition attempts, or `None` if none ran. |
| `refresh_attempts`, `refresh_accepted`, `refresh_improvement` | The single guarded grid refresh. |
| `pairswap_ran`, `pairswap_flips` | Whether PairSwap searched and how many improving row-pair moves survived the solver's objective check. |
| `fallback_strategy`, `fallback_to_rtn` | The selected fallback strategy, if any, and whether it was RTN. |
| `fallback_reason` | The trigger for fallback, such as a numerical failure, an objective worse than RTN, or insufficient calibration. |
| `initial_objective`, `final_objective` | Reconstruction objective before and after the solve. |
| `grid_candidates` | MSE exponents attempted for this layer, starting with the configured exponent. |
| `grid_selected`, `grid_mse_norm` | The selected start's MSE exponent. |
| `grid_selection_gain` | Relative improvement over the configured start's final objective when it is finite and positive. Otherwise zero. |
| `grid_final_objectives` | Finite final objectives by start, including exact zero. |
| `grid_failed_starts` | MSE exponent and numerical failure reason for each failed start, when applicable. |

`GPTQProcessor` aggregates the per-module records and publishes them on the
model after `quantize()`:

```python
model.quantize_config.method is METHOD.ADMMQ
diagnostics = model.admmq_diagnostics
summary = diagnostics["summary"]

print(summary["early_stop_layers"])   # modules that converged early
print(summary["max_iter_layers"])     # modules that hit max_iter
print(summary["rtn_fallback_layers"]) # modules that kept the RTN projection
print(summary["condition_number"])    # finite min/median/max
print(summary["eigh_seconds"])        # finite min/median/max
print(summary["grid_selected_layers"]) # modules where the alternate start won
```

`summary` also reports `refresh_attempted`, `refresh_accepted`,
`pairswap_layers`, `pairswap_flips`, the finite min/median/max `iterations`,
and the finite min/median/max and total `eigh_seconds`. Non-finite condition
numbers are counted under
`summary["condition_number_nonfinite"]` instead of poisoning the statistics.
If an iteration fails, the summary includes the condition number measured before
the failure and any grid refresh already performed.
The full per-module records stay in `model.admmq_diagnostics["layers"]` for the
live session.

The payload is runtime-only: it is not written to `quantize_config.meta`, so
the checkpoint config stays lightweight and does not grow with the module
count. A reloaded checkpoint starts with `model.admmq_diagnostics = None`.
For a resumed quantization, the mapping covers modules processed during the
current invocation. A fully restored run has no new diagnostics.

`GPTQProcessor` emits one info line with the total, median and maximum float64
`eigh` time for the run, so the factorization cost is visible without a
profiler. It emits one aggregate warning only when at least one module was
skipped, fell back to RTN, or produced a non-finite condition number.

## Measured quality

WikiText-2 perplexity, 4-bit, `group_size=128`, symmetric, no activation
quantization. Calibration is 24 x 2048 tokens from the train split; evaluation
is 32768 tokens from the test split. Both solvers see identical calibration and
evaluation windows, and every quantized checkpoint is reloaded before scoring.

| Model | FP16 | RTN | GPTQ | ADMM-Q (60 iters) | ADMM-Q (default) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 13.770 | 18.503 | 14.990 | 15.062 | **14.834** |
| SmolLM2-135M | 14.711 | 22.322 | 18.836 | 16.707 | **16.591** |

Against GPTQ, the default solver is 1.0% lower on Qwen2.5-0.5B-Instruct and
11.9% lower on SmolLM2-135M. The 60-iteration budget is not enough on the larger
model, where it lands 0.5% above GPTQ, but it already beats GPTQ by 11.3% on the
smaller one, so the default budget matters most for the wider model.

### Adaptive penalty ablation

The 4-bit table above was measured with the MSE search off. The rows below
isolate the schedule on the current solver with the same 24 x 2048 calibration
and 32768-token evaluation windows.

SmolLM2-135M, `group_size=128`, symmetric, weight-only:

| Bits | MSE search | `adaptive_penalty=False` | `adaptive_penalty=True` | Change |
| ---: | --- | ---: | ---: | ---: |
| 3 | off | 29.140 | **27.982** | -4.0% |
| 3 | on (3-bit default) | **24.887** | 25.359 | +1.9% |
| 4 | off (4-bit default) | 16.666 | **16.636** | -0.2% |

Qwen2.5-0.5B-Instruct, 3-bit, MSE search on:

| `adaptive_penalty=False` | `adaptive_penalty=True` | Change |
| ---: | ---: | ---: |
| **22.460** | 23.042 | +2.6% |

The schedule is not uniformly better on this fixture. It helps when the grid is
fitted without the MSE search and hurts at 3 bits once the MSE search is on, on
both models. Quantization time grows slightly (3-bit 77.3 s -> 80.5 s, 4-bit
72.5 s -> 75.2 s) and peak device memory stays at 0.22-0.24 GiB.

`adaptive_penalty=True` stays the default because it is the paper's component
and the 4-bit default path is neutral, but a run that regresses can restore the
configured schedule with `adaptive_penalty=False`.

Quantization cost on the same runs: GPTQ takes 15 s and 0.59 GiB peak on
Qwen2.5-0.5B-Instruct, while ADMM-Q takes 81 s and 1.50 GiB. The extra time is
the ADMM iterations; the extra memory is the float64 factor.

### Low-bit MSE default

The 4-bit table above was measured with the MSE search off. At 3 bits the search
is not uniformly better. With the same 24 x 2048 calibration and 32768-token
evaluation:

| Model (3-bit) | MSE off | MSE `norm=2.0` | Change |
| --- | ---: | ---: | ---: |
| SmolLM2-135M | 29.140 | **24.887** | -14.6% |
| Qwen2.5-0.5B-Instruct | **20.826** | 22.460 | +7.8% |

The bit-adaptive default follows the paper and the SmolLM2-135M result. A model
that regresses can restore the previous behavior with `mse=0` or
`MSEConfig(norm=0)`.

Reproduce with:

```bash
python scripts/benchmark_admmq_ppl.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,gptq,admmq-60,admmq \
    --calibration-rows 24 --calibration-seq-len 2048 \
    --eval-rows 16 --eval-seq-len 2048

# 3-bit MSE comparison; repeat with `--mse-norm 0` for the off row and with
# `--model HuggingFaceTB/SmolLM2-135M` for the smaller model.
python scripts/benchmark_admmq_ppl.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --bits 3 --configs admmq --mse-norm 2 \
    --calibration-rows 24 --calibration-seq-len 2048 \
    --eval-rows 16 --eval-seq-len 2048
```

Add `--admmq-adaptive-penalty off` to reproduce the adaptive-penalty control.

## Checkpoint contract

An ADMM-Q save publishes:

- `quant_method: "gptq"` — the packing contract and the runtime integration.
- `method: "admmq"` — the GPT-QModel method, preserved so a reload restores
  `ADMMQConfig` and its solver settings.
- `format` — `gptq`, `gptq_v2`, `gptq_p`, `marlin` or `bitblas`.
- `meta` — every solver field above.

Kernel selection, packing, the writer and the loader resolve the export method
through `ADMMQConfig.export_quant_method()`, which returns `METHOD.GPTQ`. A
loaded ADMM-Q checkpoint therefore runs on any GPTQ kernel and remains loadable
by Transformers, vLLM and SGLang as a standard GPTQ artifact.

## Transient memory

The solve is quantization-time scratch: it retains no Hessian, eigenvector or
iterate after the layer returns, and `_quantize_impl` clears `self.H` in its
`finally` block. The FP64 Hessian is filled from bounded FP32 row chunks after
the `W'` and `W' H'` planes are deferred until factorization completes. The
iteration reuses one set of full-shape buffers, double-buffers the discrete
iterate, and passes caller-owned scratch into the objective, projection and
early-stop computations. The RTN projection is recomputed only when the
fallback is selected. PairSwap keeps integer codes in `INT16` and scores at
most 128 pairs at a time while preserving its first-winner tie and NaN rules.
Its initial gradient now preallocates the gradient plane and builds
`(weight - quantized) @ hessian` from row chunks bounded by `_WORK_CHUNK_BYTES`
instead of materializing a second full residual plane. On an 8192 x 2048 FP32
PairSwap call this lowered the CUDA peak from 232.25 MiB to 200.25 MiB (-13.8%)
with identical output digest and flip count; across two interleaved rounds on
a shared host the latency ranged 3.06-5.66 ms before and 2.99-3.17 ms after.
The detailed
tensor lifetimes, failure paths and before/after measurements are in
[ADMM-Q solve scratch](kernel-scratch-lifecycle.md#admm-q-solve-scratch).

## Cost and limitations

- One float64 symmetric eigendecomposition per layer. On a 4096-wide layer it
  takes about 0.5 s on a current NVIDIA GPU and about 1.1 s on a current AMD
  GPU, with a solve peak of about 0.75 GiB; the peak and the runtime grow with the
  square and cube of the width respectively. Very wide layers (tens of
  thousands of input features) need the memory for the float64 factor.
- Each iteration is two dense matrix products per chunked row block. The default
  `max_iter=300` trades time for quality; lower it for large models or quick
  experiments.
- `grid_search="fallback"` adds one alternate start only when the configured
  start falls back to RTN or fails numerically. `grid_search="always"` runs
  both standard starts on every layer, so the solve time roughly doubles.
- On MPS, XPU and NPU the float64 factorization and the solve run on the host,
  so quantization is much slower than on a qualified accelerator.
- PairSwap evaluates four sign combinations per sampled pair; `pairswap_mode`
  and the pair/batch budgets bound that work.
- ADMM-Q is a weight-only method. It does not quantize activations or the KV
  cache, and the quantization-protocol compiler accepts only `gptq`, `awq` and
  `gguf` weight targets. The paper's 2-bit results depend on the missing
  rotation plus activation/KV pipeline, so pure weight-only 2-bit is not
  accepted (see [Bit-width support](#bit-width-support)).
- Definitions with their own projection quantizer (for example DeepSeek V4.1
  Flash) keep their existing GPTQ/EXL3 gate.

### PairSwap host decision

`ADMMQ._pairswap` draws the seeded pair permutations for one round on the
host and stages that round's table on the device in one transfer. Each batch
selects and applies its winning pair entirely on the device, so the only
per-round host read checks whether the round applied any pair; one final read
returns the flip count.

```mermaid
flowchart LR
    A["Seeded CPU pair table"] --> B["Stage one round on device"]
    B --> C["Score and apply each batch on device"]
    C --> D["Read round activity once"]
    D --> E{"Any pair applied?"}
    E -->|yes| F["Stage next round"]
    E -->|no| G["Read final flip count"]
```

### PairSwap grid workspace

| Step | Previous | Current |
| --- | --- | --- |
| Initialize codes | Build four full-width scale, zero and code-bound tensors | Broadcast per-group scales and zeros into an INT16 code buffer in bounded group blocks |
| Score sampled pairs | Index full-width grid metadata and score the whole batch | Map sampled columns to their groups and score at most 128 pairs per chunk |
| Apply a winning pair | Decode with the selected entries of the full-width scales and zeros | Decode with the scales and zeros from the selected groups |

```mermaid
flowchart TD
    Groups[_pairswap receives compact fitted grids] --> Init[Broadcast scales and zeros into the code buffer]
    Init --> Samples[Draw seeded pairs and look up their groups]
    Samples --> Gain{A pair decreases the objective}
    Gain -- yes --> Apply[Update the selected codes and decode them using group metadata]
    Gain -- no --> Continue[Continue with the next batch or finish]
    Apply --> Continue
```

## Citation

If you use ADMM-Q, cite the original paper:

```bibtex
@inproceedings{lucas2026admmq,
  title     = {{ADMM-Q}: An Improved Hessian-based Weight Quantizer for Post-Training Quantization of Large Language Models},
  author    = {Lucas, Ryan and Makni, Mehdi and Meng, Xiang and Deng, Adam and Mazumder, Rahul},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2026},
  eprint    = {2605.11222},
  archivePrefix = {arXiv}
}
```

Introduced in [PR #6063](https://github.com/ModelCloud/GPTQModel/pull/6063).
