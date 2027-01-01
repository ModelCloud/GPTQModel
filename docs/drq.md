# DRQ distributionally robust code refinement

[Documentation index](README.md) · [Project overview](../README.md)

DRQ is an optional post-quantization refinement stage for GPTQ and AWQ. It
changes only the integer codes of an already quantized weight matrix, keeping
the base quantizer's scales, zero points, grouping, `g_idx`, checkpoint
format, and inference kernels. It adds no `METHOD`, `FORMAT`, kernel, or
persistent tensor: the packed checkpoint layout and expected stored bits per
weight stay unchanged, and the settings are recorded under `meta.drq`.

Reference: Yanlong Zhao, Xiaoyuan Cheng, Huihang Liu, Baihua He, Xinyu Zhang,
Harrison Bo Hua Zhu, Wenlong Chen, Li Zeng, and Zhuo Sun, *When Lower
Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM
Quantization*, [arXiv:2610.11226v1](https://arxiv.org/abs/2610.11226v1)
(2026). GPT-QModel implements the refinement in
`gptqmodel/quantization/drq.py` from the paper; no author reference code was
located, so reference revision, license, and byte parity are UNKNOWN.
[BibTeX](citations.md).

## Quantization flow

| Stage | Base quantization | With DRQ |
| --- | --- | --- |
| Calibration | GPTQ collects Hessians and AWQ collects rows for scale and clip search. | GPTQ also keeps a bounded row reservoir. AWQ reuses its captured rows after scale folding. |
| Weight reconstruction | The base quantizer stages its reconstruction for replay and packing. | DRQ recovers the base codes, scores candidates on the checkpoint grid and stages the selected codes. |
| Save and reload | The base packer writes the checkpoint tensors. | The same packer writes the same tensor layout. |

```mermaid
flowchart TD
    G["GPTQ._apply_drq"] --> GS["Recover codes on fitted grid and round scales for storage"]
    A["AWQProcessor._apply_drq_to_module"] --> AS["Recover codes on stored grid and reuse folded inputs"]
    GS --> R["refine_drq"]
    AS --> R
    R --> C{"Lower objective and all reconstruction checks pass?"}
    C -->|Yes| U["Accept the best passing prefix"]
    C -->|No| K["Keep the last accepted codes or base codes"]
    U --> P["Check code recovery and stage replay"]
    K --> P
    P --> B["Base packer writes checkpoint tensors"]
```

## Usage

DRQ is nested inside `GPTQConfig` or `AWQConfig`, and the backward-compatible
`QuantizeConfig` factory accepts it too:

```python
from gptqmodel.quantization import DRQConfig
from gptqmodel.quantization.config import QuantizeConfig

qcfg = QuantizeConfig(
    bits=3, group_size=128, desc_act=False, act_group_aware=True,
    drq=DRQConfig(alpha=0.3, beta=0.25, rounds=3, search_size=512,
                  check_size=256, shortlist=8, tolerance=None, dtype="float64", seed=42),
)
assert qcfg.method.value == "gptq"
assert qcfg.drq.dtype == "float64"

awq_cfg = QuantizeConfig(
    method="awq", bits=4, group_size=128,
    drq=DRQConfig(dtype="float32"),
)
assert awq_cfg.method.value == "awq"
```

Pass the config to `GPTQModel.load(..., quantization=qcfg)` and run quantization with
calibration data. `drq` accepts a `DRQConfig`, a plain `dict`, `True` for the
defaults, or `False`/`None` to disable it. A `dynamic` rule can set or override
`drq` for matched modules, including `False`/`None` to disable a run-level
setting. DRQ requires calibration rows; it is not available on the weight-only
RTN lifecycle.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `alpha` | `0.3` | Non-negative weight on the worst-case distribution term. `0` reduces the search to reconstruction loss only. |
| `beta` | `0.25` | Identity weight in `C = (1 - beta) H + beta I`; must be in `(0, 1]`. |
| `rounds` | `3` | Maximum number of accepted refinement rounds (1 to 10). |
| `search_size` | `512` | Maximum calibration rows used to build `H`, `C`, and `J`. |
| `check_size` | `256` | Maximum rows in each of the two checking subsets. |
| `shortlist` | `8` | Single-code replacements retained per row for pair search (1 to 64). |
| `tolerance` | `None` | Allowed reconstruction-loss increase relative to the initial solution. `None` resolves to `0.03` for GPTQ and `0.01` for AWQ; an explicit value must be non-negative and below `1`. |
| `dtype` | `"float64"` | Solver precision: `"float64"` or `"float32"`. `"float32"` trades scoring precision for cheaper evaluation. |
| `seed` | `42` | Non-negative seed for deterministic calibration-row selection and splitting. |

The defaults are the paper's tested values where applicable; no hyperparameter
tuning is performed. The same defaults are stored in `meta.drq`, including
`tolerance: null` when the base-method default is used.

## Algorithm

For a linear weight `W` and its decoded quantized weight `Q`, let
`E = Q - W`, and let `X` be the `n` calibration rows with `d` input columns.
DRQ uses the uncentered second moment

```text
H = X^T X / n
C = (1 - beta) H + beta I
L(Q) = tr(E H E^T) = ||E X^T||_F^2 / n
J(Q) = L(Q) + alpha * sigma_max(E C^(-1/2))^2
```

Only the search subset builds `H`, `C`, and `J`. The solver keeps the base
grid fixed: scales, zero points, group assignment, and `g_idx` never change,
and no new grid is fitted.

### Direction and local objective

Cholesky-factorize `C = R R^T` (with a small jitter retry if numerical
Cholesky fails), form `B = E R^(-T)`, and take the right singular vector `v`
of the largest singular value of `B`. The worst-case direction is
`u = R^(-T) v`, which satisfies `u^T C u = 1`, and the worst-case term is
`alpha * sigma_max(B)^2 = alpha * sigma_max(E C^(-1/2))^2`.

For the current direction `u`, the proposal objective uses

```text
A = H + alpha u u^T
```

so that candidate updates can be scored without rebuilding `C` for every
row. Changing a code at column `j` by `c -> c'` produces
`delta_j = s_i,g * (c' - c)` on row `i`, and the single-code and cross-column
pair loss increments are

```text
D_j  = 2 delta_j (e_i A)_j + delta_j^2 A_jj
D_jk = D_j + D_k + 2 delta_j delta_k A_jk
```

where `e_i` is row `i` of `E`. Each row keeps the `shortlist` single-code
replacements with the smallest single-code increments, enumerates pairs of
those replacements in different columns (including single-code updates),
keeps the best negative increment, and applies at most one update per row.
Individually unhelpful replacements are not discarded before pairing. Rows
are ordered by improvement, and candidate prefixes are evaluated at
fractions `1/32, 1/16, 1/8, 1/4, 1/2, 1` of the active rows (rounded up,
deduplicated, and capped at the active-row count).

### Acceptance and rounds

For each prefix, the candidate is re-scored with its own worst-case direction
and `J` is recomputed. A candidate is accepted only when:

- its `J` is strictly lower than the current `J`;
- the search loss and each existing checking subset's loss remain at most
  `(1 + tolerance)` times that subset's initial loss (if an initial loss is
  zero, any nonzero candidate loss is rejected); and
- all evaluated losses are finite.

Among accepted prefixes, the solver keeps the one with the smallest `J` and
continues, up to `rounds` accepted rounds. If no candidate passes, it stops
and returns the best solution found, including the initial solution.

### Calibration rows

GPTQ retains up to `search_size + 2 * check_size` rows. The reservoir
ranks rows by a seeded priority derived from the calibration batch index and
position within that batch. Concurrent completion order has no effect. Untagged
rows use stream position. AWQ splits the rows already retained by its normal
calibration policy, so DRQ leaves the scale and clip search budgets intact.

`DRQCapture.add` ranks incoming rows on the CPU before reading their values.
When the reservoir would exceed capacity, it gathers only the winning new rows
on the input device and copies those rows to the CPU. It merges the winning old
and new rows in priority order, with equal priorities keeping their prior order.
The reservoir promotes its dtype across batches, including batches with no
winning rows.

```mermaid
flowchart LR
    A["GPTQ.add_batch"] --> B["DRQCapture.add: rank CPU priorities"]
    B --> C["Gather incoming winners on the input device"]
    C --> D["Copy winning rows to CPU and merge with retained rows"]
    D --> E["DRQCapture.finalize: return rows in priority order"]
    E --> F["refine_drq: split calibration rows"]
```

A seeded permutation orders the retained rows. For three or more rows, each
checking subset receives up to one quarter of the rows, subject to
`check_size`. The split can grow the checking subsets to respect
`search_size` while keeping at least one search row. A row left over after
applying the caps may remain unused. The default split with at least 1,024
available rows is 512 search rows and two 256-row checking subsets.

With one or two rows, the search uses up to `search_size` rows without
checking subsets. With zero rows, the solver uses `H = C = I` and
`L = ||E||_F^2`, starting from the base quantizer's codes.

The reservoir priority, seed, and sparse split policy are local implementation
choices. The paper gives the default subset sizes and the sparse-expert policy.

### Numerical solver

The solve uses the configured precision even under autocast. MPS runs the
linear algebra on the host and returns the reconstruction to the source device.

For matrices with `min(rows, cols) <= 256`, DRQ computes an exact SVD.
On CPU, consecutive identical rows are combined before calling LAPACK.
A run of `n` copies of a row `r` becomes one row `sqrt(n) * r`. This preserves
the contribution to the Gram matrix and avoids a process abort observed in
LAPACK on repeated rows during packed-code replay. The tie tolerance still
uses the original matrix dimensions.

For larger matrices it uses a deterministic Lanczos estimate from two fixed starts
(the first nonzero matrix row and a seeded random vector), with up to 48
steps per start. Repeated singular values use a deterministic tie break: the first
nonzero coordinate basis vector is projected onto the maximum right-singular
subspace and normalized.

The paper allows numerical estimates of the worst-case direction and does not
specify the solver, tie break, start vectors, or iteration budget. Those
details are implementation choices, and the large-matrix path is an estimate,
not an exact singular-value guarantee.

## Supported scope

DRQ is exposed only through `GPTQConfig` and `AWQConfig`:

- GPTQ and AWQ GEMM support 2-, 3-, and 4-bit codes. AWQ GEMV, GEMV_FAST,
  and LLM_AWQ support 4-bit codes.
- Both symmetric and asymmetric grids use the selected packer's group-size
  and shape constraints.
- GPTQ `act_group_aware=True` and `act_group_aware=False`; DRQ does not
  change the base GPTQ default.
- GPTQ formats: `FORMAT.GPTQ` and `FORMAT.GPTQ_V2`.
- AWQ formats: `FORMAT.GEMM`, `FORMAT.GEMV`, `FORMAT.GEMV_FAST`, and
  `FORMAT.LLM_AWQ`.
- Modules: `nn.Linear` and Transformers `Conv1D`. Embeddings keep the base
  quantizer's result without DRQ.

Configuration validation rejects:

- other configs or methods, including RTN (which does not expose `drq`) and
  ADMM-Q;
- GPTQ combinations with `desc_act=True`, `static_groups=True`, `gptaq`,
  `qep`, `lpcd`, `foem`, `rescomp`, `g2ptq`, `jointq`, `magr`, `qronos`,
  `moequant`, enabled `gsq` or `gsq_training`, `mock_quantization`, or a W4A
  activation stream;
- AWQ combinations with `desc_act=True`, `static_groups=True`,
  `act_group_aware=True`, `moequant`, enabled `gsq` or `gsq_training`,
  `mock_quantization`, or a W4A activation stream;
- bits outside 2/3/4 or unsupported checkpoint formats; and
- weighted calibration rows in GPTQ (attention-sink weighting or MoEQuant
  AGQ).

Per-module `dynamic` overrides are normalized and re-validated against the
same rules.

## Stored grid and storage accounting

DRQ never refits scales, zero points, groups, or `g_idx`, and it adds no
checkpoint tensor. The packed layout and expected stored bits per weight are
unchanged; `meta.drq` is configuration metadata, not a weight payload.

Scoring and replay use the values the base packer stores. GPTQ recovers the
initial codes using the fitted scale, then stages the refined reconstruction and
its rounded FP16 scale together. AWQ GEMV_FAST and LLM_AWQ also use the stored
FP16 zero-point offset when scoring and replaying. Their packers still recover
the selected codes from a reconstruction using the integer zero point.
Candidate codes must remain finite in the replay dtype and round-trip through
the base packer.

In the one-layer Llama round-trip fixture, seven projections contain 34,816
source weights. With four-bit codes and group size 32, GPTQ uses 22,048 tensor
bytes (5.066 bits per weight) and AWQ GEMM uses 20,128 bytes (4.625 bits per
weight) with and without DRQ. This counts packed codes, scales, zero points
and GPTQ's group map. The denominator covers only those projections, and the
byte count excludes file headers and sidecar metadata.

DRQ follows the [deterministic ordering
contract](../contracts/quantization/deterministic-ordering.md): reservoir
selection, shortlist selection, row ordering, and pair selection use stable
ordering (`stable=True` and `deterministic_topk` where applicable), so equal
scores resolve by position on every device.

Diagnostics such as `initial_j`, `final_j`, per-subset losses, accepted
`rounds`, `changed_codes`, row counts, and Cholesky jitter are exposed at
runtime as `drq_diagnostics` on the module state. They are not saved as
checkpoint tensors.

## Memory and scratch

`refine_drq` runs offline and keeps no scratch across calls, but it works on
one full layer at a time. Scales, zero points, code bounds and stored offsets
stay at their group shape `[out_features, groups]`; the solver expands them
only inside an 8 MiB-bounded row chunk when decoding, refreshing the error
plane, validating inputs or scoring candidate updates. Code copies, changed
code counting, finiteness checks and the final decoded weight fill also run in
row chunks. Codes are stored in `int8`; covariance is built and factorized in
one reusable square buffer, the triangular inverse reuses the identity buffer,
and each round rebuilds `a_mat` from the search rows instead of retaining a
Hessian plane. `e_a` is computed in 8 MiB row blocks, one candidate basis is
updated incrementally across nested prefixes in 8 MiB row chunks, and
projection and sparse-delta updates reuse their working buffers in place.

The measured before/after peaks, flowcharts, contract and regression test are
documented in [DRQ refinement scratch](kernel-scratch-lifecycle.md#drq-refinement-scratch).

## Limitations and UNKNOWN

- No quality or speed improvement is claimed here. The paper reports gains
  for some models and datasets and also reports settings that do not improve
  or slightly regress (for example, its W3 GPTQ WikiText-2 perplexity moves
  from 18.65 to 17.64 on 1B but from 8.60 to 8.61 on 8B). Treat those numbers
  as paper-reported examples.
- The checking subsets are used during acceptance, so they are not a held-out
  test set and must not be reported as final quality data.
- No author reference implementation was located. Its revision, license, and
  stored-byte parity are UNKNOWN.
- The calibration-row split policy, seed handling, solver, tie break, and
  iteration budget are implementation choices where the paper is
  unspecified or allows numerical estimation.
- DRQ runs offline before packing and adds no inference operator; its
  per-call scratch is bounded as above, while end-to-end model quantization
  memory and runtime remain outside the measured scope.

## Source map

- `gptqmodel/quantization/drq.py::DRQCapture` and
  `gptqmodel/quantization/drq.py::refine_drq` implement the reservoir,
  objective, bounded-scratch decode, proposal search, and acceptance checks.
- `gptqmodel/quantization/config.py::DRQConfig` defines the options,
  validation, `meta.drq` payload, and checkpoint reload.
- GPTQ integration calls `_apply_drq` before the existing packer and checks
  code round-trip in `gptqmodel/quantization/gptq.py`.
- AWQ integration resolves DRQ per module and calls `refine_drq` in
  `gptqmodel/looper/awq_processor.py` before AWQ packing.
