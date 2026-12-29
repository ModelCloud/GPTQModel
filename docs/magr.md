# MagR weight-magnitude preprocessing

[Documentation index](README.md) · [Project overview](../README.md)

MagR is an opt-in preprocessing stage for GPTQ and RTN weight quantization.
Before the quantizer chooses codes, MagR minimizes a Hessian-weighted
reconstruction objective with a group l-infinity penalty, so calibration
activations constrain extreme weight magnitudes without adding an
inference-time transform. The checkpoint layout does not change: MagR reuses
the existing GPTQ or RTN packing, loaders and kernels. The option is recorded
in `meta.magr`; `quant_method` remains `gptq`.

Reference: Aozhong Zhang, Naigang Wang, Yanxia Deng, Xin Li, Zi Yang, and
Penghang Yin, *MagR: Weight Magnitude Reduction for Enhancing
Post-Training Quantization*, [arXiv:2406.00800v2](https://arxiv.org/abs/2406.00800v2)
· [NeurIPS 2024](https://doi.org/10.52202/079017-2702) · [BibTeX](citations.md).
GPT-QModel implements the paper independently in `gptqmodel/quantization/magr.py`.
The authors publish their [reference implementation](https://github.com/AozhongZhang/MagR).

## Usage

MagR is nested inside `GPTQConfig` like the other GPTQ solver options:

```python
from gptqmodel import GPTQConfig
from gptqmodel.quantization import MagRConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    magr=MagRConfig(),
)
assert config.magr.solver == "gptq"
assert config.to_dict()["meta"]["magr"]["iterations"] == 150
```

Run it with `Quantize(config, model=..., data=calibration).Run().save(path)`. MagR requires calibration
activations, so it is not available on the weight-only RTN lifecycle; select
RTN quantization with `MagRConfig(solver="rtn")` instead.

`magr` accepts a `MagRConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. To change it for some modules, use a
[recipe mix](quantize-api.md#different-settings-for-different-parts).
A part is replaced as a whole, so a part whose config leaves out `magr` runs without it.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `alpha` | `None` | Coefficient of the group l-infinity regularizer in the paper's original objective units (`H = X^T X`). `None` selects `1e-3` for one group per output row and `1e-4` for narrower input groups. |
| `iterations` | `150` | Number of proximal-gradient iterations. |
| `solver` | `"gptq"` | Downstream weight solver: `"gptq"` or `"rtn"`. Both reuse the GPTQ checkpoint layout and kernels. |
| `dtype` | `"float32"` | Solver precision: `"float32"` or `"float64"`. |
| `device` | `"auto"` | Solver device. `"auto"` follows the Hessian device; `"cpu"` can be used as a memory escape hatch. |

## Algorithm

For a linear weight `W0` with `n` output rows and `m` input columns, let
`X` be the calibration rows and `H = X^T X` the paper's Hessian. MagR
minimizes

```text
F(U) = 1/2 tr((U - W0) H (U - W0)^T) + alpha * sum_i sum_G ||U[i, G]||_inf
```

where each group `G` is a contiguous slice of input columns. With
`L = lambda_max(H)` and step `eta = 1 / L`, each iteration computes

```text
V = U - eta * (U - W0) * H
U+[i, G] = v - Proj_{||.||_1 <= eta * alpha}(v),  v = V[i, G]
```

The proximal operator of the group l-infinity term is evaluated through the
l1-ball projection: rows inside the ball map to zero; otherwise a stable
descending sort of the magnitudes determines the last prefix satisfying the
ball threshold and clips every magnitude by that threshold. Equal magnitudes
are ordered by their original position.

GPT-QModel captures the normalized Hessian `H_gptq = (2 / N) * X^T X`.
MagR converts it back to the paper's units with `H = (N / 2) * H_gptq` before
computing `L` and the radius, so the `alpha` argument keeps the paper's
original objective units. All calibration batches accumulate into that
Hessian; the implementation does not reproduce the reference script's
last-batch-only `X` overwrite.

When no samples reach a module or the captured Hessian has no energy, MagR
skips preprocessing and the module uses a data-independent grid on the source
weight. The normal calibrated path selects RTN in these cases. A configured
low-coverage fallback keeps its selected grid for positive sample counts and
uses MagR when the Hessian has energy. With `alpha=0`, the selected solver
receives the source weight directly. MagR rejects non-finite weights, Hessian
entries or results, as well as a nonzero Hessian whose largest eigenvalue is
non-positive. The live module weight stays in its source dtype throughout.

The solver evaluates `(U - W0) * (H / L)` in the configured dtype under ambient
autocast. An explicit solver device uses GPT-QModel's device transfer policy
for inputs and returns the preprocessed copy to the weight's device.

Group size `-1` (and any group size at least as wide as the input row) means
one group per output row. A smaller positive group size splits each row into
contiguous input groups; a final partial group is supported, matching
GPT-QModel's grouped grid handling.

### Solver selection

```mermaid
flowchart TD
    A["Capture calibration Hessian H"] --> B{"MagR configured?"}
    B -- No --> F["Existing quantization path"]
    B -- Yes --> C{"Any samples?"}
    C -- No --> R["RTN grid fit"]
    C -- Yes --> D{"Nonzero H and positive alpha?"}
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

## Serialization and compatibility

MagR serializes to `meta.magr` in `config.json`, reloads through both config
factories, and is re-validated after every per-module override. It adds no
`METHOD`, `FORMAT`, checkpoint field or inference kernel, and it does not
change any packed tensor layout.

MagR cannot be combined with another solver refinement (`gptaq`, `foem`,
`g2ptq`, `jointq`, `qep`, `lpcd`), GSQ, MoEQuant calibration or mock
quantization, and it requires method `gptq`. The paper's optional `beta`
step-scaling rule is not exposed: the quantizer grid keeps the repository's
existing fit controls (`mse` and smoothing).

Source map:

- `gptqmodel/quantization/magr.py::magr_preprocess` and
  `gptqmodel/quantization/magr.py::prox_l_infinity` implement the solver.
- `gptqmodel/quantization/gptq.py::_magr_preprocess_weight` hooks the
  preprocessor after Hessian finalization and before grid fitting or damping.
- `gptqmodel/quantization/quantizer.py` is not modified; downstream code
  selection stays with the existing `Quantizer`.
- Tests: `tests/test_magr.py`, `tests/test_magr_gpu.py`,
  `tests/qcfg/test_magr_config.py` and `tests/test_magr_e2e.py`.
