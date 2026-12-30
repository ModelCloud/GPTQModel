# OSAQ outlier self-absorption preprocessing

[Documentation index](README.md) · [Project overview](../README.md)

OSAQ is an opt-in preprocessing stage for calibrated GPTQ and AWQ weight
quantization. Before the selected backend chooses codes, OSAQ adds a
low-curvature correction to a working copy of each linear weight. The
correction targets rows whose largest-magnitude entries dominate the
quantization grid without adding an inference transform. The checkpoint
layout does not change: OSAQ reuses the selected GPTQ or AWQ packing, loaders
and kernels. Its settings are recorded under `meta.osaq`; `quant_method`
remains `gptq` or `awq`.

Reference: Zhikai Li, Zhen Dong, Xuewen Liu, Jing Zhang, and Qingyi Gu, *OSAQ:
Outlier Self-Absorption for Accurate Low-bit LLM Quantization*,
[ICML 2026](https://proceedings.mlr.press/v306/li26aj.html), [arXiv:2605.04738v2](https://arxiv.org/abs/2605.04738v2).
GPT-QModel implements the published algorithm clean-room. No author reference
repository, revision, license, or released byte stream was located; byte
compatibility with an author implementation is UNKNOWN. See
[BibTeX](citations.md).

## Usage

OSAQ is nested inside `GPTQConfig` or `AWQConfig`:

```python
from gptqmodel.quantization import GPTQConfig, OSAQConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    act_group_aware=False,
    osaq=OSAQConfig(),
)
assert config.osaq.solver == "gptq"
assert config.to_dict()["meta"]["osaq"]["gamma"] == 1e-4
```

Run it through the normal calibrated quantization flow. OSAQ requires
calibration activations and does not run on the weight-only RTN lifecycle;
select RTN quantization through the GPTQ path with
`OSAQConfig(solver="rtn")`. The `rtn` solver applies the OSAQ correction and
then fits the grid without inverting the Hessian.

`osaq` accepts an `OSAQConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. Per-module `dynamic` rules may replace or disable
it, and the effective configuration is re-validated for each module.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `gamma` | `1e-4` | Fraction of Hessian spectral energy in `(0, 1)` used to select the low-curvature basis. |
| `temperature` | `0.1` | Softmax temperature for the row magnitude weights. |
| `mu1` | `1e-3` | Positive ridge term on the correction coefficients. |
| `mu2` | `1e-3` | Positive penalty on the correction's row sum. |
| `dtype` | `"float64"` | Solver precision: `"float64"` or `"float32"`. |
| `device` | `"auto"` | Solver device. `"auto"` follows the Hessian device. |
| `solver` | `"gptq"` | Downstream solver for GPTQ configs. Both `"gptq"` and `"rtn"` reuse the selected GPTQ checkpoint layout. AWQ uses its affine grid fit. |

The defaults follow the published parameter grid; no per-layer tuning is
performed. The same values are written to `meta.osaq`.

## Algorithm

For a linear weight `W` with `M` output rows and `N` input columns, let `X`
be the calibration rows and `H = X^T X / T`. The correction is restricted to
the lowest-curvature eigenspace of the symmetrized Hessian. In FP64, sort the
eigenvalues by `|lambda|` in ascending, stable order and include the smallest
modes until their absolute-energy sum reaches `gamma` times the total energy.
If a boundary eigenvalue is repeated, include the whole cluster. A zero
spectrum skips the correction; non-finite inputs and an obviously negative
spectrum raise an error.

With `U = V[:, :K]^T` (`K x N`), the row-wise objective is

```text
s = softmax(|w| / temperature)
v = U 1_N
A = U diag(s) U^T + mu1 I + mu2 v v^T
rho = U diag(s) w
A b = -rho
W' = W + B U
```

`s` is computed once per row from the original weight. Each row's Cholesky
solve is independent. A factorization failure reports the condition number
and refuses to silently increase regularization. The objective is
non-increasing by construction; this does not by itself guarantee a smaller
quantization error or a lower row range.

The spectral decomposition uses the original Gram matrix without GPTQ
damping. For the calibrated GPTQ solver, the subsequent GPTQ compensation uses
`H + 0.01 * mean(diag(H)) * I` and the natural column order. GPTQ's activation
reordering (`desc_act` and `act_group_aware`) and static groups are disabled
when OSAQ is active. The RTN solver skips the Hessian inverse.

For AWQ, the correction uses the module's captured inputs after AWQ scale
folding and the working weights after clipping. In both GPTQ and AWQ, OSAQ
uses only the original input columns. Tensor-parallel padding stays zero
during preprocessing and remains available to the downstream quantizer.

| Method | Base flow | With OSAQ |
| --- | --- | --- |
| GPTQ | Finalize Hessian, fit the grid, compensate rounding error | Correct the working copy in the original input width before fitting the grid. The RTN option skips Hessian inversion. |
| AWQ | Fold scales, clip weights, fit the affine grid | Build the Gram from folded capture rows and correct the working copy before fitting the grid. |

```mermaid
flowchart TD
    G["GPTQ.quantize: finalize Hessian"] --> P["GPTQ._osaq_preprocess_weight"]
    A["AWQProcessor.apply_quant: folded captures and clipped weights"] --> Q["AWQProcessor._apply_osaq_to_module"]
    P --> S["osaq_preprocess: solve on original input columns"]
    Q --> S
    S --> O{"Solver outcome"}
    O -->|"Correction or zero-energy skip"| B["GPTQ block pass, RTN, or AWQ affine grid"]
    O -->|"Invalid inputs or row factorization failure"| E["Raise diagnostic error"]
```

## Compatibility

OSAQ is exposed only through `GPTQConfig` and `AWQConfig`. It cannot be
combined with other solver refinements (`gptaq`, `foem`, `g2ptq`, `jointq`,
`magr`, `qronos`, `drq`, `qep`, `lpcd`, `rescomp`), GSQ, MoEQuant calibration,
mock quantization, W4A activation streams, `desc_act`, `static_groups`, or
`act_group_aware`. GPTQ configs default `act_group_aware` to `False` when OSAQ
is enabled; an explicit `True` is rejected. Per-module `dynamic` overrides are
normalized and validated against the same rules. A dynamic-only GPTQ rule
that inherits the default ordering saves `act_group_aware=False` on that
rule so it keeps natural order when reloaded.

Embeddings are not preprocessed. The live module weight stays unchanged while
OSAQ works on a temporary copy; only the existing quantization path updates
the module or checkpoint. No `U`, `B`, `H`, permutation, or dense expanded
weight is written to a checkpoint or retained for inference.

Diagnostics such as the selected `k`, spectral energies, residual and skipped
status are recorded at runtime as `osaq_diagnostics` in module state. They are
not saved as checkpoint tensors.

## Memory and scratch

The solver's row work is chunked by a 16 MiB internal byte budget, and
production calls leave auxiliary tensors disabled. The Hessian is
symmetrized into its lower triangle through bounded row blocks instead of
materializing a second full FP64 matrix, and finiteness checks on the Hessian,
weights, eigenvectors, basis and output use 4 MiB tiles instead of full-size
boolean planes. One row-chunk work plane holds the in-place softmax and is
reused for the correction before copying directly into the source dtype.

Public `osaq_preprocess` calls keep a new output tensor and never mutate their
arguments. The GPTQ hook transfers its disposable working weight as the output
buffer, and the AWQ hook transfers its disposable FP64 Gram to the solver, so
neither path keeps a duplicate full weight or Hessian plane. MPS runs the
float64 spectral and row arithmetic on the host and returns the corrected copy
to the source device; for MPS inputs, AWQ builds its FP64 Gram on the CPU in
chunks. Optional FP64 basis and coefficient tensors stay on the CPU.

The FP64 `eigh` workspace still scales with the Hessian order and dominates
the peak for wide projections; on CUDA the row correction also uses PyTorch's
fixed cuBLAS GEMM workspace. The measured before/after peaks, latency and
scratch contract are in
[OSAQ spectral and row scratch](kernel-scratch-lifecycle.md#osaq-spectral-and-row-scratch).

## Source map

- `gptqmodel/quantization/osaq.py::osaq_preprocess` implements the spectral
  selection and row-wise Cholesky solve.
- `gptqmodel/quantization/config.py::OSAQConfig` defines options, validation,
  `meta.osaq`, and checkpoint reload.
- `gptqmodel/quantization/gptq.py::_osaq_preprocess_weight` hooks GPTQ and its
  RTN fallback after Hessian finalization and before grid fitting.
- `gptqmodel/looper/awq_processor.py` resolves OSAQ per module and applies it
  after AWQ scale folding and before AWQ grid fitting.
- Tests: `tests/test_osaq.py`, `tests/test_osaq_solver_contract.py`,
  `tests/test_osaq_codec_oracle.py`, `tests/test_osaq_awq.py`,
  `tests/test_osaq_quality.py`, `tests/test_osaq_gpu.py`,
  `tests/test_osaq_e2e.py`, `tests/test_osaq_memory.py`, and
  `tests/qcfg/test_osaq_config.py`.
