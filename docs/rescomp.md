# ResComp compensation-aware error

[Documentation index](README.md) · [Project overview](../README.md)

ResComp is an opt-in GPTQ-family refinement that extends GPTAQ's calibration
objective. GPTAQ aligns a quantized layer with the full-precision layer by
compensating the input difference `X~ - X`. ResComp also accounts for the
intra-layer discrepancy between the original weight `W0` and the current
compensated working weight `W`.

Reference: Shuaiting Li, Juncan Deng, Kedong Xu, Rongtao Deng, Hong Gu, Minghan
Jiang, Haibin Shen, and Kejie Huang, *Rethinking Residual Errors in
Compensation-based LLM Quantization*, [arXiv:2604.07955](https://arxiv.org/abs/2604.07955)
(ICLR 2026).

`gptqmodel/quantization/rescomp.py` is a clean-room implementation written from
the paper's Algorithm 1 and Eq. (18)–(21). No code was copied from the
authors' reference repository.

## Usage

ResComp is nested inside `GPTQConfig` like `gptaq` and `foem`:

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel
from gptqmodel.quantization import ResCompConfig

model = GPTQModel.load(
    src="Qwen/Qwen3-0.6B",
    quant=GPTQConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        rescomp=ResCompConfig(alpha=1.0, beta=1.0),
    ),
)
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))
```

`rescomp` accepts a `ResCompConfig`, a plain `dict`, `True` for the defaults,
or `False`/`None` to disable it. A `dynamic` rule can use any of these values
and inherits the run-level setting when omitted.

`alpha` weights the GPTAQ input-delta residual `W (X~ - X)`. `beta` weights the
compensation-aware residual `(W0 - W) X~`. The paper's Eq. (21) uses one for
both terms, which is the default here. The authors' reference scripts
hard-code `0.25` for both; select those values explicitly when reproducing
that recipe.

Special cases:

- `alpha > 0, beta = 0`: equivalent to GPTAQ with the same `alpha`.
- `alpha = 0, beta > 0`: GPTQ compensation plus the compensation-aware term.
- `alpha = 0, beta = 0`: equivalent to plain GPTQ.

## Implementation contract

ResComp accumulates the same calibration statistics as GPTAQ:
`H = X X^T` and `D = (X~ - X) X^T`. The second correction uses
`C = H + D = X~ X^T` (not `X X~^T`) and computes
`P2 = beta * triu(C U^T, 1) U`, where `U^T U = (H + lambda I)^-1`.

The block pass keeps the pre-update working weight for the deferred `P1`/`P2`
updates, matching the per-column equations exactly for every block size.
Dead calibration channels are neutralized once, before the original-weight
snapshot is taken and before any `desc_act` or `act_group_aware` permutation.

The exported tensors are ordinary GPTQ `qweight`, `qzeros`, `scales`, and
`g_idx`; no new runtime kernel is required. `quant_method` stays `gptq` and
the solver settings are recorded under `meta.rescomp`.

## Limitations

- Routed MoE experts whose quantized and full-precision token subsets differ
  cannot pair native inputs; they fall back to plain GPTQ for that module.
- ResComp requires native activation capture and cannot be combined with
  `gptaq`, `foem`, `qep`, `lpcd`, `g2ptq`, `jointq`, `moequant`, GSQ, ADMM-Q,
  QQQ, TWLA, or OSTQuant.
- Checkpoint resume (`checkpoint=`) is not supported for ResComp runs.
- The authors' `org`/`allw` cross-block variants are approximations of the
  exact per-column update and are not implemented; this implementation uses
  the pre-update snapshot from Algorithm 1.
