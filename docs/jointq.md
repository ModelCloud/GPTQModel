# JointQ joint scale-and-integer refinement

[Documentation index](README.md) · [Project overview](../README.md)

JointQ is an opt-in refinement of a GPTQ solution. GPTQ chooses each group
scale from the weight range before it assigns any integer in that group, and
never revisits the scale afterwards. JointQ instead treats the per-group
scales and the integer codes as coupled variables: it keeps a GPTQ warm start,
builds a clipping-based second candidate, refits every candidate's scales
jointly with its integers fixed, and then runs a block-coordinate local search
that re-scores each candidate move with the best-response scale of the affected
group.

The checkpoint layout does not change. JointQ still writes GPTQ
`qweight`/`qzeros`/`scales`/`g_idx` tensors with the fixed zero point
`2**(bits - 1)`, so the existing kernels, loaders and writers are reused. The
option is recorded in `meta.jointq`; `quant_method` remains `gptq`.

Reference: Keiji Kimura and Yuma Ichikawa, *JointQ: Joint Scale-and-Integer
Quantization for Large Language Models*, [arXiv:2611.20384](https://arxiv.org/abs/2611.20384)
(2026), Fujitsu Limited.

`gptqmodel/quantization/jointq.py` is a clean-room implementation written from
the paper. No code was copied from the authors' reference implementation in
[FujitsuResearch/OneCompression](https://github.com/FujitsuResearch/OneCompression).

## Usage

JointQ is nested inside `GPTQConfig` exactly like `foem` and `gptaq`:

```python
from gptqmodel import GPTQConfig, Quantize
from gptqmodel.quantization import JointQConfig

job = Quantize(
    GPTQConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        damp_percent=0.01,
        jointq=JointQConfig(),
    ),
    model="Qwen/Qwen3-0.6B",
    data=calibration,
)
job.Run().save("Qwen3-0.6B-JointQ-4bit")
```

`jointq` accepts a `JointQConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. To change it for some modules, use a
[recipe mix](quantize-api.md#different-settings-for-different-parts):

```python
from gptqmodel import GPTQConfig, RecipeMix, T
from gptqmodel.quantization import JointQConfig

mix = RecipeMix(GPTQConfig(bits=4, jointq=JointQConfig())).override(
    T.layers([0]).attn().proj("v"),
    GPTQConfig(bits=4, jointq=JointQConfig(regularization=0.15, dtype="float32")),
)
```

The option serializes to `meta.jointq` in `config.json`, reloads through both
config factories, and is re-validated after every per-module override.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `regularization` | `"paper"` | Layer-type strength from the paper's Table 6, or a non-negative float. `0` disables the regularized objective. |
| `eta` | `0.5` | Exponent of the diagonal regularization weight `(h_ii / mean(h)) ** eta`. |
| `adaptive_retry` | `None` | Re-run layers whose resolved `regularization` is `0` when the relative weight error reaches `retry_ratio`. `None` follows the paper: enabled for 3-bit and above, disabled for 2-bit. |
| `retry_ratio` | `0.2` | Relative weight error that triggers the adaptive retry. |
| `retry_regularization` | `0.01` | Regularization strength used by the retry. |
| `tolerance` | `1e-12` | Strict-improvement and scale-solve acceptance tolerance. |
| `inner_stall_fraction` | `0.1` | Integer search stops when more than this fraction of rows has no improving move above the tolerance. |
| `outer_active_fraction` | `0.1` | Local search stops when fewer than this fraction of rows remain active. |
| `re_solve_low` | `0.2` | Rows whose group-change count is below `re_solve_low * T` are re-solved. |
| `re_solve_high` | `0.6` | Rows whose group-change count is above `re_solve_high * T` are re-solved. |
| `max_iterations_per_group` | `None` | Cap on best-improvement moves per group; `None` uses `10 * group_size`. |
| `max_passes` | `100` | Maximum block-coordinate passes. |
| `device` | `"auto"` | Solver device. `"auto"` follows the Hessian device; `"cpu"` is the memory escape hatch. |
| `dtype` | `"float64"` | Solver dtype, `"float64"` or `"float32"`. FP64 is probed at runtime and falls back to FP32 when the device lacks FP64 linear algebra. |

The GPTQ warm start inherits the run's `damp_percent`, `mse`, `desc_act` and
`act_group_aware` settings. A paper reproduction uses `damp_percent=0.01`,
`mse=0`, `desc_act=False` and `act_group_aware=False`; the defaults here follow
the repository's GPTQ defaults instead of silently overriding the caller.

## Algorithm

When a per-row scale system fails its undamped solve or exceeds the scale
bound, `_solve_scales` retries only that row's Gram system with diagonal
damping. The accepted systems keep their undamped values.

| Damped scale retry | Before | After |
| --- | --- | --- |
| Some rows fail | Dampen and solve the entire batch again | Gather and solve the failed rows, then write those answers back |
| All rows pass | Keep the original solve | Keep the original solve |

```mermaid
flowchart TD
    A["_solve_scales: solve the request"] --> B{"All rows pass?"}
    B -- Yes --> C["Return the undamped values"]
    B -- No --> D["Gather failed rows and add diagonal damping"]
    D --> E["Solve the failed rows and write them back"]
    E --> F["Return values and validity mask"]
```

For one output row `w`, groups `G_t`, centered integers `q_j` and group scales
`s_t`, JointQ minimizes

```text
phi(s, q) = (w - sum_t s_t a_t) H~ (w - sum_t s_t a_t)^T,
```

where `a_t` is the zero-padded integer vector of group `t`, `H = X X^T`
and `H~ = H + n * lambda * R`. GPTQ capture stores `H_gptq = 2 H / n`.

1. **Warm start.** GPTQ uses a private FP32 copy of `H_gptq + 2 * lambda * R`.
   Its reconstruction supplies the first candidate and the initial `g_idx`
   layout. JointQ restores the paper's unnormalized Hessian units for the
   refinement tolerances. Modules with no usable calibration energy use
   fallback quantization.
2. **Clip-Optimize candidate.** Each group starts from the min-max scale
   `max|w_G| / (L - 1)` and the best-improvement `+-1` integer search of
   Algorithm 2. Every candidate move is scored with the group's best-response
   scale

   ```text
   sigma = max(a_t H~ r_t^T, 0) / (a_t H~ a_t^T),
   ```

   where `r_t` is the residual left by the other groups. The search accepts
   only strict improvements, prefers `+1` on ties, and recomputes the final
   `beta`/`gamma` from the returned integers.
3. **Joint scale solve.** With the integers fixed, Theorem 3.1 gives the
   globally optimal active scales

   ```text
   s_I = w H~ A_I^T (A_I H~ A_I^T)^(-1),
   ```

   and zero for inactive groups. Singular or FP16-unrepresentable rows are
   retried with diagonal damping. A nonpositive active scale is also rejected:
   the row is retried damped and, if it still fails, keeps its previous scales.
   A candidate is installed only when it lowers that row's objective.
4. **Candidate selection.** Both candidates are refit with step 3 and compared
   per output row on the exact row objective. The clipping candidate wins ties.
5. **Local search (Algorithm 1).** Groups are visited in order. Each group runs
   the best-response integer search. If any row changes an integer, the group
   installs and counts each changed pair that preserves or lowers its row
   objective. With all integers fixed, scale updates go through the joint
   refit and its acceptance threshold. Rows whose
   change count falls outside `[re_solve_low, re_solve_high] * T` are re-solved
   with the full joint system. A pass ends when fewer than
   `outer_active_fraction` of the rows improved.
6. **Regularization and retry.** `R = diag((h_ii / mean(h)) ** eta)` and the
   layer-type strengths come from Table 6. Layers assigned `lambda = 0` whose
   relative weight error reaches `retry_ratio` are re-run once with
   `retry_regularization`; the paper disables this retry for 2-bit.
7. **Storage.** The GPTQ warm start's codes are recovered with the packer's
   FP32 arithmetic, `round((W + zero * scale) / scale)`. JointQ reconstructs
   replay weights using the FP16 scales that packing stores. Zero-scale groups
   use the fixed zero code and a scale of `2**-24`. Groups with unstorable
   or nonpositive scales use their GPTQ candidate. For FP16 replay, scale
   rounding respects the finite range of the selected codes.

The paper allows `s_t` in the reals (Section 3.1), but the symmetric GPTQ grid
and its packer require finite, strictly positive scales. JointQ therefore
solves the nonnegative restriction of each best-response scale, rejects
nonpositive active entries from the joint system, and falls back to the GPTQ
scale when a candidate cannot be stored as a positive FP16 value.

### Integer-search execution

The best-improvement `+-1` search of Algorithm 2 is latency-bound on
accelerators: each round is a small amount of arithmetic, so reading the stop
decision back to the host dominates. `_integer_search` keeps that decision on
the device and fuses rounds into blocks.

| Area | Before | After |
| --- | --- | --- |
| Stop decision | Host reads `(improvement < tolerance).sum()` and `bool(move.any())` every round (`gptqmodel/quantization/jointq.py:304,307` at the base revision) | `_integer_search_step` accumulates a device-side `stopped` flag; the host reads it once per `_INTEGER_SEARCH_BLOCK` rounds (`:308`) |
| Row update | `move.nonzero` selects the moving rows, so the update shape follows the data | Dense `scatter`/`where` updates keep the shape static (`:316`) |
| Block execution | One round per Python iteration | `_integer_search_block_body` runs 16 rounds; CUDA FP64 runs it through `torch_compile` (`:347`, `:381`) |
| Fallback | None | Compiled block unavailable, FP32, or non-CUDA: the eager block still batches the host read |
| Results | - | Bit-identical; later rounds are no-ops once `stopped` is set |

Old flow (one host round-trip per round):

```mermaid
flowchart TD
    A["Round: score +1 and -1 candidates"] --> B["improvement = best - kappa"]
    B --> C["Host reads (improvement < tolerance).sum()"]
    C --> D{"stalled?"}
    D -- Yes --> Z["Stop"]
    D -- No --> E["move = improvement > tolerance"]
    E --> F["Host reads bool(move.any())"]
    F --> G{"any move?"}
    G -- No --> Z
    G -- Yes --> H["Scatter moving rows and update cache"]
    H --> A
```

New flow (the stop flag stays on the device):

```mermaid
flowchart TD
    A["_integer_search: stopped = device false"] --> B{"iteration < cap and not stopped?"}
    B -- No --> Z["Recompute sigma from final codes"]
    B -- Yes --> C{"CUDA and float64?"}
    C -- No --> E["Eager block: 16 rounds"]
    C -- Yes --> D["_integer_search_block"]
    D --> D1{"compile available?"}
    D1 -- Yes --> D2["Compiled block: 16 rounds"]
    D1 -- No --> E
    D2 --> F["_integer_search_step: stopped stays on device"]
    E --> F
    F --> G["Host reads stopped once per block"]
    G --> B
```

The tail with fewer than `_INTEGER_SEARCH_BLOCK` rounds left runs
`_integer_search_step` directly. A stalled or move-free round sets `stopped`
and clears the round's moves, so the block returns the same codes, scale and
cache as the original early exit.

### Group-plan and Gram construction

The group plan and joint scale solve run once per candidate and again at each
local-search pass, so repeated device reads and Hessian gathers dominate small
groups. The plan validates `g_idx` on the host in one transfer, caches group
offsets and the grouped column order, and reuses contiguous Hessian views when
the layout is already in natural order.

| Area | Before | After |
| --- | --- | --- |
| Group-plan validation | Read `g_idx` bounds, counts, and empty groups as separate device scalars (`_build_group_plan`) | Copy `g_idx` to the host once, validate and sort there, then move the grouped order back to the device |
| Local-search decisions | `bool(moved.any())`, `changed.nonzero()`, `accept.nonzero()`, `bool(selected.any())`, and `selected.nonzero()` per group/pass | One `changed.nonzero()` per group and one `selected.nonzero()` per pass; accepted rows use masked updates |
| Joint scale solve | Per-row-chunk Python double loop with `hessian.index_select`, `projection.index_select`, and per-pair Gram assignment | Cache grouped layout and Hessian slices; batch the Gram block multiply and reduction across groups |
| Results | - | Bit-identical on CPU and CUDA for uniform, permuted, and irregular group layouts |

The local-search loop still resolves the per-group changed-row list and the
per-pass refit list on the host, but no longer performs a separate
`moved.any()` decision or an accepted-row `nonzero()` gather:

```mermaid
flowchart TD
    A["Group proposal: integer search"] --> B["changed = moved or scale differs"]
    B --> C["changed_rows = changed.nonzero()"]
    C --> D{"changed_rows empty?"}
    D -- Yes --> H["Next group"]
    D -- No --> E["Evaluate row objective and accept mask"]
    E --> F["Masked code, scale, mu, phi, reconstruction update"]
    F --> H
    H --> I{"All groups done?"}
    I -- No --> A
    I -- Yes --> J["selected_rows = selected.nonzero()"]
    J --> K{"selected_rows empty?"}
    K -- Yes --> L["Check active-row fraction"]
    K -- No --> M["_joint_scale_solve on selected rows"]
    M --> L
```

### Memory and scratch

JointQ's refinement runs once per layer, but its elementwise full-width planes
used to coexist with the working weight, reconstruction and Hessian. The solver
now writes those planes in `_SCRATCH_ROWS = 512` row tiles and releases full
temporaries as soon as their consumer finishes. The tile width does not change
results: each operation inside a tile is elementwise or row-independent, and
GEMM shapes (`row_chunk=512` in `_joint_scale_solve`, `chunk_rows=512` in
`_row_objectives`) are unchanged.

| Area | Before | After |
| --- | --- | --- |
| Code recovery (`_codes_from_reconstruction`) | Full FP32 reconstruction cast, expanded scale, zero mask, safe scale and final `torch.where` planes | Allocates only the INT64 output; processes 512-row tiles and pins zero-scale lanes in place |
| Dequantization (`_dequantize`) | Full centered and expanded-scale planes beside the result | Fills the output plane in place, one 512-row tile at a time |
| Local search | Full `difference` plane retained through the integer search; full `updated` plane retained after the row objective | Releases each plane after its consumer; keeps the working reconstruction |
| Joint scale solve | Chunk projection and reconstruction planes live through the solve and candidate check | Releases chunk temporaries after the Gram and solve, before the candidate reconstruction |
| Warm start and replay (`_refine`) | GPTQ reconstruction held for the whole refinement; full FP64 reconstruction allocated before casting to the module dtype | Clears the warm-start candidate list, releases the GPTQ reconstruction after code recovery, and fills the module-dtype reconstruction in tiles |
| Storage finalization (`_finalize_storage`) | Full boolean masks and replacement code planes | One output code plane with per-tile fallback and zero-scale masks; inputs are not mutated |
| Relative error and loss (`_relative_weight_error`, `_row_objectives`) | Full FP32 casts and normalized/difference planes | One FP32 terms plane with tiled casts; optional per-chunk reconstruction cast for the final loss |

The full before/after flowcharts, measured peaks and scratch contract are in
[JointQ solver scratch](kernel-scratch-lifecycle.md#jointq-solver-scratch).
The regression in [tests/test_jointq_memory.py](../tests/test_jointq_memory.py)
checks the peak bounds and bitwise parity with a 2- or 3-row tile.

## Flow

The module looper passes the compiled projection roles to the JointQ task.
For paper regularization, a single declared role selects its table entry.
Fused projections with several roles and projections without a role remain
untuned. Standalone tasks without a model plan can use the legacy or
canonical leaf name.

| Setting | Before | After |
| --- | --- | --- |
| Paper regularization on a bundled projection | Look up its raw leaf in a table of historical names | Use the role declared by the model plan |
| Explicit numeric regularization | Use the configured number | Use the configured number |

```mermaid
flowchart TD
    A["ModuleLooper obtains ModulePlan.roles for the leaf"] --> B["JointQ._resolve_regularization"]
    B --> C{"Paper setting?"}
    C -- No --> D["Use configured scalar"]
    C -- Yes --> E{"One role, or legacy standalone name?"}
    E -- Yes --> F["Read role value from paper_regularization"]
    E -- No --> G["Use zero for untuned role"]
```

The processor selects JointQ after GPTAQ, G²PTQ, FOEM and ADMM-Q, and before plain GPTQ:

```mermaid
flowchart TD
    A["preprocess(module)"] --> B{"gptaq set?"}
    B -->|yes| C["GPTAQ"]
    B -->|no| D{"g2ptq set?"}
    D -->|yes| E["G²PTQ"]
    D -->|no| F{"foem set?"}
    F -->|yes| G["FOEM"]
    F -->|no| K{"method == ADMMQ?"}
    K -->|yes| L["ADMM-Q"]
    K -->|no| H{"jointq set?"}
    H -->|yes| I["JointQ"]
    H -->|no| J["GPTQ"]
```

The solver pipeline and its retry boundary:

```mermaid
flowchart TD
    A["JointQ.quantize()"] --> B{"Enough samples?"}
    B -->|no| C["GPTQ fallback"]
    B -->|yes| D{"Any live Hessian columns?"}
    D -->|no| C
    D -->|yes| E["_run: GPTQ warm start on normalized Hessian"]
    E --> F["Restore raw Hessian units and build Clip-Optimize candidate"]
    F --> G["joint scale solve for both candidates"]
    G --> H["per-row candidate selection"]
    H --> I["_local_search builds the layer reconstruction"]
    I --> P["Score group proposals and copy accepted values"]
    P --> J["Refit selected scales"]
    J --> K{"Pass budget and active row threshold met?"}
    K -->|yes| Q["Decode refitted rows from current codes and scales"]
    Q --> P
    K -->|no| L["_finalize_storage: reconstruct on FP16 grid"]
    L --> M{"retry enabled and error >= ratio?"}
    M -->|yes| E
    M -->|no| N["compute calibration loss and restore replay layout"]
```

The local search derives its working reconstruction from the current codes
and scales. Decoding refitted rows directly preserves small scale values that
can disappear when added as an increment to a much larger reconstruction.

| Local search stage | Previous reconstruction | Current reconstruction |
| --- | --- | --- |
| Group proposals | Decode the entire layer before each group | Decode at search entry and copy accepted group values |
| Joint scale refit | Decode the entire layer at the next group | Decode the refitted rows from their codes and new scales before the next pass |

### Before and after

| Area | Before | After (JointQ enabled) |
| --- | --- | --- |
| Processor selection | `gptaq -> g2ptq -> foem -> admmq -> gptq` | `gptaq -> g2ptq -> foem -> admmq -> jointq -> gptq` |
| Hessian capture cohort | GPTAQ, FOEM or GPTQ signature | Adds `("jointq", columns, accumulation settings)`; the cohort shares `H` only and never joins a plain GPTQ group |
| Group scales | fixed from the pre-quantization range | re-solved jointly with the integers |
| Integer assignment | one greedy column pass | warm start plus best-improvement `+-1` search |
| Reported layer loss | diagonal approximation | squared output error per calibration token |
| Checkpoint metadata | `meta.foem` / `meta.gptaq` | Adds `meta.jointq` |
| Diagnostics | `foem_*` state | `state["jointq_diagnostics"]` |

JointQ resolves the working dtype once per quantized layer on the concrete
refinement device. An adaptive retry uses the same precision and changes the
regularization. Previously both attempts executed the same checked FP64
capability probe, synchronizing the CUDA solve stream twice. The adaptive-retry
relative weight error normalizes its peak on the device and reads the final
ratio once, instead of synchronizing separately for the peak and the ratio.

## Compatibility

- **Supported:** symmetric integer GPTQ at 2–8 bits, any `group_size` the GPTQ
  layout supports (`-1` for per-channel), `desc_act` and `act_group_aware`
  on or off, dense linear projections, MoE expert linears, and adapters/EoRA
  applied after quantization.
- **Rejected with a clear error:** `sym=False`, `static_groups=True`,
  `mock_quantization`, `gptaq`, `g2ptq`, `foem`, enabled per-linear GSQ, staged GSQ
  training, embeddings, tensor-parallel padded projections, EXL3 and
  weight-only formats, and the DeepSeek V4.1 projection port. Sequential
  checkpoint continuation also rejects JointQ enabled by a dynamic rule.
- **Memory:** the solver keeps an FP64 `p x p` Hessian (twice the FP32 copy)
  plus FP64 `m x p` reconstruction and per-group difference tensors. Elementwise
  code recovery, dequantization, storage finalization, relative-error scoring
  and the final module-dtype cast are bounded to 512-row tiles; see
  [memory and scratch](#memory-and-scratch). This is intended for 7B–14B-class
  layers; `device="cpu"` and `dtype="float32"` trade speed for memory on very
  wide projections.
- **Search quality:** the local search maintains or lowers the row objective
  on the working grid. Rounding scales to the checkpoint grid can change the
  realized loss. The solver tests reproduce the paper's separation example
  (Proposition 3.5).

## Validation

```bash
pytest tests/qcfg/test_jointq_config.py tests/test_jointq_solver.py tests/test_jointq_e2e.py
format/check.sh
```

`tests/test_jointq_e2e.py` quantizes a tiny Llama through the full pipeline, saves
and reloads it, and checks the GPTQ layout, `meta.jointq`, reloaded logits and
greedy generation. The solver tests use independent oracles: a closed-form scale solution, the
paper's separation-instance bound, a direct objective evaluation, and the
packer's own code-recovery arithmetic.

## Citation

```bibtex
@article{kimura2026jointq,
  title   = {JointQ: Joint Scale-and-Integer Quantization for Large Language Models},
  author  = {Kimura, Keiji and Ichikawa, Yuma},
  journal = {arXiv preprint arXiv:2611.20384},
  year    = {2026}
}
```

The method was introduced by Keiji Kimura and Yuma Ichikawa at Fujitsu
Limited. This repository's implementation is independent and was written from
the paper; the authors' MIT-licensed reference implementation is the JointQ
quantizer in the [OneComp library](https://github.com/FujitsuResearch/OneCompression).
See [attributions and citations](citations.md) for the full credit list.
