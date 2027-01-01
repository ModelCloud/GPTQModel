# Astro activation-guided weight preprocessing

[Documentation index](README.md) · [Project overview](../README.md)

Astro is an opt-in preprocessing stage for GPTQ and RTN weight quantization.
Before the quantizer chooses codes, Astro minimizes a Hessian-weighted
reconstruction objective with an activation-guided group l-infinity penalty,
so groups that carry large calibration activations receive stronger outlier
suppression without adding an inference-time transform. The checkpoint layout
does not change: Astro reuses the existing GPTQ or RTN packing, loaders and
kernels. The option is recorded in `meta.astro`; `quant_method` remains `gptq`.

Reference: Xi Chen, Ming Li, Junxi Li, Changsheng Li, Peisong Wang,
Lizhong Ding, Ye Yuan, and Guoren Wang, *Astro: Activation-guided Structured
Regularization for Outlier-Robust LLM Post-Training Quantization*,
[arXiv:2602.07596v1](https://arxiv.org/abs/2602.07596v1) · [BibTeX](citations.md).
GPT-QModel implements the paper independently in
`gptqmodel/quantization/astro.py`.

## Usage

Astro is nested inside `GPTQConfig` like the other GPTQ solver options:

```python
from gptqmodel import GPTQConfig
from gptqmodel.quantization import AstroConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    astro=AstroConfig(),
)
assert config.astro.solver == "gptq"
assert config.to_dict()["meta"]["astro"]["iterations"] == 200
```

Run it with `Quantize(config, model=..., data=calibration).Run().save(path)`.
Astro requires calibration activations, so it is not available on the
weight-only RTN lifecycle; select RTN quantization with
`AstroConfig(solver="rtn")` instead.

`astro` accepts an `AstroConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. To change it for some modules, use a
[recipe mix](quantize-api.md#different-settings-for-different-parts).
A part is replaced as a whole, so a part whose config leaves out `astro` runs
without it.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `beta` | `3e-5` | Coefficient of the activation-guided regularizer in the paper's original objective units (`H = X^T X`). `0` disables preprocessing. |
| `iterations` | `200` | Number of proximal-gradient iterations. |
| `solver` | `"gptq"` | Downstream weight solver: `"gptq"` or `"rtn"`. Both reuse the GPTQ checkpoint layout and kernels. |
| `dtype` | `"float32"` | Iteration precision: `"float32"` or `"float64"`. The spectral step and projection prefix sums use FP64. |
| `device` | `"auto"` | Solver device. `"auto"` follows the Hessian device. MPS uses the CPU solver for the required FP64 arithmetic. |

## Algorithm

For a linear weight `W0` with `n` output rows and `m` input columns, let `X`
be the calibration rows and `H = X^T X` the paper's Hessian. Input columns are
split into contiguous groups `G_k` using the configured quantization group
size. Astro minimizes

```text
J(W) = 1/2 tr((W - W0) H (W - W0)^T)
       + beta * sum_j sum_k alpha_k * ||W[j, G_k]||_inf
```

where `a_k = sqrt(sum_{i in G_k} H_ii)` and
`alpha_k = a_k / mean_i(a_i)`. A partial tail group is counted in the mean.
With `L = lambda_max(H)` and step `eta = 1 / L`, each iteration computes

```text
V = U - eta * (U - W0) * H
U+[j, G_k] = v - Proj_{||.||_1 <= eta * beta * alpha_k}(v)
```

The proximal operator is evaluated through the l1-ball projection: for each
group, a stable descending sort of the magnitudes determines the last prefix
satisfying the ball threshold and clips every magnitude by that threshold.
Equal magnitudes are ordered by their original position.

GPT-QModel captures the normalized Hessian `H_gptq = (2 / N) * X^T X`.
Astro converts it back to the paper's units with `H = (N / 2) * H_gptq` before
computing `L` and the group radii, so the `beta` argument keeps the paper's
original objective units. All calibration batches accumulate into that
Hessian.

When no samples reach a module or the captured Hessian has no energy, Astro
skips preprocessing and the module uses a data-independent grid on the source
weight. The normal calibrated path selects RTN in these cases. A configured
low-coverage fallback keeps its selected grid for positive sample counts and
uses Astro when the Hessian has energy. With `beta=0`, the selected solver
receives the source weight directly. Astro rejects non-finite weights, Hessian
entries, eigenvalues, radii or results, as well as a nonzero Hessian whose
largest eigenvalue is non-positive. The live module weight stays in its source
dtype throughout.

The solver computes the spectrum and normalizes `H / L` in FP64 before
converting the normalized Hessian to the iteration dtype. The in-place
matrix product preserves the iteration dtype under ambient autocast. Projection
prefix sums use FP64, with rescaling for groups near the FP64 limit.
The solver uses GPT-QModel's device transfer policy and returns the
preprocessed copy to the weight's device.

Group size `-1` (and any group size at least as wide as the input row) means
one group per output row. A smaller positive group size splits each row into
contiguous input groups; a final partial group is supported, matching
GPT-QModel's grouped grid handling.

### Solver selection

```mermaid
flowchart TD
    A["Capture calibration Hessian H"] --> B{"Astro configured?"}
    B -- No --> F["Existing quantization path"]
    B -- Yes --> C{"Any samples?"}
    C -- No --> R["RTN grid fit"]
    C -- Yes --> D{"Nonzero H and beta > 0?"}
    D -- Yes --> P["Preprocess a weight copy"]
    D -- No --> S["Keep source weight"]
    P --> L{"Low coverage fallback requested?"}
    S --> L
    L -- Yes --> T["Configured fallback grid"]
    L -- No --> E{"Zero H or RTN solver?"}
    E -- Yes --> R
    E -- No --> G["GPTQ column sweep"]
    F --> H["Existing GPTQ packing and replay"]
    G --> H
    R --> H
    T --> H
```

The `gptq` solver runs the normal GPTQ column sweep and error compensation on
the preprocessed weight. The `rtn` solver fits each group's grid directly
without inverting the Hessian; it rejects `desc_act=True`,
`act_group_aware=True` and `static_groups=True` because those orderings belong
to the GPTQ sweep.

## Memory and scratch

`astro_preprocess` solves output rows in chunks. The Hessian product and the
group l-infinity projection never mix rows. Each chunk's work planes are
bounded, and projection batches are sized so the input, sorted copy and FP64
prefix-sum and active-set temporaries stay within a 10 MiB projection budget.
The projection releases its sorted copy, prefix sum and active-set planes as
soon as they are consumed, and the final chunk copy narrows directly into the
result when the solver and weight share a device.

The full FP64 Hessian remains full-size during the spectral solve because every
row consumes it. The largest-eigenvalue solve no longer materializes a full
FP64 eigendecomposition: above 512 input columns,
`_lanczos_lambda_max` uses a deterministic, fully reorthogonalized Lanczos
recurrence whose basis is a bounded `min(columns, 192) x columns` FP64 plane.
It accepts the largest Ritz value only when the residual meets the working
dtype's tolerance (`1e-9` for FP32 work, `1e-12` for FP64 work). Below 512
columns, on a non-positive or non-finite Ritz value, or when the residual gate
is not reached, `astro_preprocess` falls back to the exact
`torch_linalg_eigvalsh` path, which keeps the previous small-matrix behavior.

After the spectral radius is known, the FP64 copy is released and the
normalized working Hessian is built in bounded row chunks directly from the
source Hessian. The two full `n x n` planes no longer coexist; the peak is the
FP64 spectral plane itself (plus the bounded chunk and the working plane during
staging). The chunked build keeps the exact per-element FP64 division and
narrowing order, so outputs are bitwise unchanged. See
[normalized Hessian staging](kernel-scratch-lifecycle.md#normalized-hessian-staging)
and [Astro preprocessing scratch](kernel-scratch-lifecycle.md#astro-preprocessing-scratch)
for the old and new flows, measurements and regression tests. Astro adds no
persistent inference state.

## Serialization and compatibility

Astro serializes to `meta.astro` in `config.json`, reloads through both config
factories, and is re-validated after every per-module override. It adds no
`METHOD`, `FORMAT`, checkpoint tensor or inference kernel, and it does not
change any packed tensor layout.

Astro cannot be combined with another solver refinement (`gptaq`, `foem`,
`g2ptq`, `jointq`, `qep`, `lpcd`, `qronos`, `drq`, `rescomp`, `feed`),
MagR, GSQ, MoEQuant calibration or mock quantization, and it requires method
`gptq`. The paper's `beta` strength is exposed directly; the quantizer grid
keeps the repository's existing fit controls (`mse` and smoothing).

Source map:

- `gptqmodel/quantization/astro.py::astro_preprocess` and
  `gptqmodel/quantization/astro.py::prox_l_infinity_groups` implement the
  solver; `gptqmodel/quantization/astro.py::_lanczos_lambda_max` computes the
  bounded spectral radius and falls back to
  `gptqmodel/utils/linalg_warmup.py::torch_linalg_eigvalsh` when needed.
- `gptqmodel/quantization/gptq.py::_astro_preprocess_weight` hooks the
  preprocessor after Hessian finalization and before grid fitting or damping.
- `gptqmodel/quantization/quantizer.py` is not modified; downstream code
  selection stays with the existing `Quantizer`.
- Tests: `tests/test_astro.py`, `tests/test_astro_memory.py`,
  `tests/test_astro_gpu.py`, and `tests/qcfg/test_astro_config.py`.
- Benchmark: `scripts/bench_astro_scratch.py`.
