# ResComp compensation-aware error

[Documentation index](README.md) · [Project overview](../README.md)

ResComp is an opt-in GPTQ-family refinement that extends GPTAQ's calibration
objective. GPTAQ aligns a quantized layer with the full-precision layer by
compensating the input difference `X~ - X`. ResComp also accounts for the
intra-layer discrepancy between the original weight `W0` and the current
compensated working weight `W`.

Reference: Shuaiting Li, Juncan Deng, Kedong Xu, Rongtao Deng, Hong Gu, Minghan
Jiang, Haibin Shen, and Kejie Huang, *Rethinking Residual Errors in
Compensation-based LLM Quantization*, [arXiv:2604.07955v1](https://arxiv.org/abs/2604.07955v1)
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
or `False`/`None` to disable it. In a `dynamic` rule, set `rescomp=False`
to disable it for that projection. An omitted or `None` value inherits the
run-level config.

`alpha` weights the GPTAQ input-delta residual `W (X~ - X)`. `beta` weights the
compensation-aware residual `(W0 - W) X~`. The paper's Eq. (21) uses one for
both terms, which is the default here. The [released fake-quantization
recipe](https://github.com/list0830/ResComp/tree/354a96255e1738e4063212599402503e43e2013d/fake_quant)
uses a default `alpha` of 0.25 and a fixed `beta` of 0.25. Set both to
0.25 to match those coefficients.

Special cases:

- `alpha > 0, beta = 0`: equivalent to GPTAQ with the same `alpha`.
- `alpha = 0, beta > 0`: GPTQ compensation plus the compensation-aware term.
- `alpha = 0, beta = 0`: equivalent to plain GPTQ.

## Implementation contract

| Stage | GPTQ and GPTAQ | With ResComp |
| --- | --- | --- |
| `QuantizationRunPlan.build` | GPTAQ requests native input capture for its input-delta correction. | A ResComp run or dynamic rule requests capture if either coefficient is positive. |
| `GPTQProcessor.preprocess` | Resolves per-module settings and selects the quantization task. | Selects ResComp for an enabled, pairable projection. A zero-coefficient rule, routed expert, or embedding table uses plain GPTQ. |
| `GPTAQ._quantize_calibrated` | Updates working weights with quantization error and, for GPTAQ, the input-delta correction. | Retains the initial weight snapshot for compensation-aware updates inside each block and across block boundaries. |

```mermaid
flowchart TD
    Config["GPTQConfig and dynamic rules"] --> Plan["QuantizationRunPlan.build"]
    Plan -->|Any active ResComp| Native["NativeProcessor captures paired inputs"]
    Plan -->|No active correction| Task["GPTQProcessor.preprocess"]
    Native --> Task
    Task -->|Active pairable projection| ResComp["ResComp via GPTAQ._quantize_calibrated"]
    Task -->|Zero coefficients, routed expert, or embedding table| GPTQ["GPTQ"]
    ResComp --> Pack["GPTQ packing and checkpoint export"]
    GPTQ --> Pack
```

ResComp accumulates the same calibration statistics as GPTAQ:
`H = X X^T` and `D = (X~ - X) X^T`. The second correction uses
`C = H + D = X~ X^T` (not `X X~^T`) and computes
`P2 = beta * triu(C U^T, 1) U`, where `U^T U = (H + lambda I)^-1`.

The block pass keeps the pre-update working weight for the deferred `P1`/`P2`
updates, matching the per-column equations exactly for every block size.
Dead calibration channels are neutralized once, before the original-weight
snapshot is taken and before any `desc_act` or `act_group_aware` permutation.

The exported tensors use the GPTQ layout with `qweight`, `qzeros`, `scales`,
and `g_idx`. The checkpoint records `quant_method=gptq`, run-level settings
under `meta.rescomp`, and any per-module settings under `dynamic`. The
reference recipe evaluates fake-quantized weights. GPT-QModel packs its
chosen codes for the existing GPTQ inference kernels.

## Limitations

- Routed MoE experts whose quantized and full-precision token subsets differ
  cannot pair native inputs; they fall back to plain GPTQ for that module.
- ResComp requires native activation capture and cannot be combined with
  `gptaq`, `foem`, `qep`, `lpcd`, `g2ptq`, `jointq`, `moequant`, GSQ, ADMM-Q,
  QQQ, TWLA, or OSTQuant.
- With `mock_quantization`, both coefficients must be zero for any ResComp
  setting that applies. GPT-QModel then selects plain GPTQ mock mode.
- Checkpoint resume (`checkpoint=`) requires the correction to be disabled.
- The authors' `org`/`allw` cross-block variants are approximations of the
  exact per-column update and are not implemented; this implementation uses
  the pre-update snapshot from Algorithm 1.
