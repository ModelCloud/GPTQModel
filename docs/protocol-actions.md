# Protocol actions

The quantization protocol lets a `Rule` carry rule-scoped `actions` such as
`smoothquant(alpha=0.5)`. This page documents the shipped action mechanism: how
an action method is resolved, where it executes relative to config compilation,
how a fold is resolved and verified, and which failure paths are fail-closed.

Introduced by PR #4106 for issue #3781 and hardened by PR #4117. The
user-facing protocol surface is described in
[Quantization protocol](quantization_protocol.md).

## Why actions are a separate stage

`compile_plan_to_quantize_config` turns the plan's `weight` target into a
`QuantizeConfig`. It must not read activations, install hooks, or mutate a model:
the same plan is compiled before a model is loaded and again when a checkpoint is
inspected.

Rule actions are the opposite kind of work. `smoothquant` needs calibration
activations and the live module tree. The shipped split is therefore:

1. compilation resolves every `OperationSpec.method` against `ACTION_REGISTRY`
   and validates its arguments, but never touches a model;
2. `apply_plan_actions` resolves every rule's matches on the live model, then
   runs the registered handlers in stage/rule order.

`compile_and_apply_plan(model, plan, calibration=...)` performs both steps for
one plan and returns `(QuantizeConfig, ActionReport)`.

## Shipped surface

| `OperationSpec.method` | Status | Behavior |
| --- | --- | --- |
| `smoothquant` | implemented | Folds the inverse per-channel scale into the preceding norm and scales every consumer of that norm output. |
| `awq_balance` | not implemented | Raises `NotImplementedError` with the known-method list. |
| `calibrate_router` | not implemented | Raises `NotImplementedError` with the known-method list. |
| anything else | rejected | Raises `NotImplementedError` with the known-method list. |

`smoothquant(alpha=0.5)` is the authoring helper. The registry is
`ACTION_REGISTRY` and `register_action` is the extension point; both live in
`gptqmodel/quantization/protocol.py`.

## Plan flow

Every rule is resolved before any handler runs, and a handler that fails rolls
back every earlier rule.

```mermaid
flowchart TD
    A["ExecutionPlan"] --> B["compile_plan_to_quantize_config"]
    B --> C["compile_rule_actions for every rule"]
    C --> D{"method in ACTION_REGISTRY"}
    D -->|"no"| E["NotImplementedError<br/>known actions listed"]
    D -->|"yes"| F["validate args"]
    F --> G["compile the single weight target"]
    A --> H["apply_plan_actions"]
    H --> I["compile_rule_actions for every rule"]
    I --> J["Rule.matches over model.named_modules"]
    J -->|"no module"| K["ProtocolActionError<br/>rule matched no modules"]
    J --> L["all rules resolved, no model change yet"]
    L --> M["run handlers in stage order"]
    M --> N{"handler raises"}
    N -->|"yes"| O["undo earlier handlers<br/>then re-raise"]
    N -->|"no"| P["ActionReport"]

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#000000;
    class E,K,O fail;
```

## `smoothquant` resolution

The fold source is resolved from the first calibration pass. A norm output is
matched to a consumer by **tensor identity** through a `weakref`, never by a raw
`data_ptr()`: the allocator reuses freed addresses, so a pointer recorded for one
layer's norm output also matched inputs in unrelated layers. A weak reference
dereferences to `None` once the tensor is gone, so a recycled address can never
match, and no activation is pinned.

```mermaid
flowchart LR
    X["block input"] --> N["preceding norm"]
    N --> Q["q_proj<br/>consumer"]
    N --> K["k_proj<br/>consumer"]
    N --> V["v_proj<br/>consumer"]
    Q --> A["attention"]
    K --> A
    V --> A
    A --> O["o_proj<br/>not a norm consumer"]
    N -.->|"weakref identity"| Q
    N -.->|"weakref identity"| K
    N -.->|"weakref identity"| V

    classDef scaled fill:#ddf5dd,stroke:#2e7d32,color:#000000;
    classDef rejected fill:#ffdddd,stroke:#cc0000,color:#000000;
    class N,Q,K,V scaled;
    class O rejected;
```

`q_proj`, `k_proj`, and `v_proj` all read the same norm output, so one scale is
used for the norm output and all three weights are multiplied by it. `o_proj`
reads the attention output; a rule that matches it alone resolves nothing and
raises.

The per-channel scale is `max(abs(x)) ** alpha / max(abs(w)) ** (1 - alpha)`,
clamped away from zero. The fold calls the existing
`gptqmodel.quantization.awq.quantize.scale.scale_ln_fcs`, which also handles
offset-gain norms such as Gemma's `1 + weight`.

## Verified-or-rolled-back contract

A resolved fold is not applied blindly. Before mutating, the handler snapshots
every parameter it will touch. It then:

1. **Refuses structurally** when a consumer's weight is shared with a module that
   does not consume the same norm output - a tied `lm_head` / `embed_tokens`.
2. **Refuses structurally** when a module that consumes the norm output has no
   2-D weight - a fused expert block, a router, a norm-to-norm chain.
3. **Verifies numerically** by replaying the captured calibration call and
   comparing the output with the pre-fold output. The strict bound is
   `1e-3 + 8 * eps(dtype) * max|logits|`. A bf16 fold may exceed it only when
   the drift is still noise-shaped: argmax agreement `>= 0.9`, relative RMS
   diff `<= 5%`, `max |diff| <= 25%` of `max|logits|`, and no isolated outlier
   (the mean row peak/RMS is `<= 8` and the worst row is `<= 16`). fp16 takes
   the same path with a tighter window (agreement `>= 0.9`, RMS `<= 1.5%`,
   max `<= 8%`) because it has 8x the mantissa precision. fp32 keeps the
   strict bound.
4. **Rolls back and raises** on any mismatch, naming the rule, the max
   difference, the argmax agreement, and (for bf16/fp16) the relative RMS diff
   and, for bf16, the row peak/RMS.

Step 3 is what catches a consumer no hook can see: a functional residual, a
fused expert parameter, or a tensor that leaves the module graph. Without it the
model silently returns different logits at argmax agreement 0.000.

Measured fold drift, `alpha=0.5`, wikitext-2, 4x512 tokens. The drift is a
share of `max|logits|`; the two values are RTX 4090 / RTX 5090 where both were
measured:

| model, dtype | rule | max \|diff\| | RMS diff / RMS logits | argmax agreement |
| --- | --- | --- | --- | --- |
| 0.5B bf16 | `q|k|v` | 3.9% | 1.7% | 0.981 |
| 1.5B bf16 | `q|gate` | 7.1% / 8.0% | 1.6-1.7% | 0.978 |
| 7B bf16 | `q` | 3.6% / 11.7% | 1.7-2.3% | 0.985 |
| 0.5B fp16 | `q|k|v` | - / 0.5% | 0.2% | 0.999 |
| 1.5B fp16 | `q|gate` | - / 0.7% | 0.2% | 0.997 |
| 7B fp16 | `q` | 1.3% / 0.7% | 0.2% | 0.998 |
| 8B fp16 | `q` | 1.6% / 2.9% | 0.2% / 0.4% | 1.000 |
| 1.5B fp32 | `q|gate` | 4e-6 | 2e-6 | 1.000 |

The old `8 * eps` bound was calibrated on 0.5B bf16. On real bf16 checkpoints
the rounding of the rescaled norm and consumer weights accumulates over layers,
and the drift is kernel-dependent (7B `q` is 11.7% on RTX 5090, 3.6% on
RTX 4090). What stays stable is its shape: the drift is spread over the
vocabulary (RMS 1.7-2.3% of output RMS) and does not flip predictions
(agreement 0.978-0.985).

A missed consumer is a systematic rescaling, not noise. Dropping one consumer
of a `q|k|v` group moves the output by 94% max / 122% RMS at agreement 0.017.
A 30% functional-residual leak is 9.8% max / 12.8% RMS at agreement 0.938. A
consumer that moves one logit instead keeps agreement and the global RMS small,
so the window also measures the shape of the drift: a correct fold moves most
logits in every row and its worst-row peak/RMS is 7.9-9.8, while a one-logit
move is 32 at a 1024 vocabulary. The bf16 window keeps a 2.1x margin above the
correct 7B GPU drift (2.3% RMS vs 5%, 11.7% max vs 25%). A CPU bf16 run of the
same 7B `q` fold measured 14.1% max / 3.4% RMS (row peak/RMS 4.6), so the RMS
headroom on that kernel is 1.5x, not 2.1x.

The window is a bound on the observed drift, not a proof: a *dense* leak below
the RMS bound still passes. A 10% functional-residual leak on Qwen2.5-1.5B is
6.7% max / 4.8% RMS at agreement 0.999, inside the 5% RMS window, although the
strict bound rejects it. The window trades that sensitivity for accepting
correct bf16 folds; an isolated move, a larger leak, or a dropped consumer
stays outside.

fp16 has 8x the mantissa precision of bf16, so it gets a tighter window:
agreement `>= 0.9`, RMS `<= 1.5%`, max `<= 8%`. The worst correct fp16 drift
measured is Llama-3.1-8B `q` at 2.9% max / 0.37% RMS (RTX 5090), so the window
keeps 2.7x max and 4.1x RMS headroom. The tightest wrong fold fp16 must reject
is a 10% dense functional-residual leak: 10.2% max / 2.75% RMS on 1.5B (50% /
39% on 8B), 1.3x / 1.8x outside the window. A 30% leak on 10% of tokens is
7.6% max / 5.4% RMS and is rejected by the RMS bound. fp16 therefore rejects
the 10% dense leak that bf16 accepts; a 5% dense leak (1.3% RMS on 1.5B) is
the residual risk for both dtypes. fp32 folds are exact (4e-6 of
`max|logits|`) and stay on the strict bound.

The window is calibrated on wikitext-2. A highly repetitive calibration text
can round differently: a repeated sentence on Llama-3.1-8B measured 21.6% max /
3.6% RMS at agreement 1.000 and still rolls back. That drift is larger than the
10% leak, so accepting it would also accept the leak.

## Failure contract

| Situation | Result |
| --- | --- |
| Unknown action method | `NotImplementedError` naming the method and listing `smoothquant`. |
| Invalid or unknown action argument | `ProtocolActionError` at compile time, before any model exists. |
| Rule matches no module | `ProtocolActionError` naming the rule and stage. |
| Rule matches only containers | `ProtocolActionError` naming the first container. |
| Broad rule matches containers and foldable linears | Containers are skipped and recorded in `ActionReport.skipped`. |
| Matched module has no 2-D weight | Skipped when other matches fold; raises when nothing folds. |
| Matched module has no norm predecessor | Skipped when other matches fold; raises when nothing folds. |
| A consumer of the folded norm has no 2-D weight | `ProtocolActionError`; no partial fold. |
| A consumer's weight is shared with a non-consumer | `ProtocolActionError`; no partial fold. |
| Non-finite activation or weight maximum | `ProtocolActionError` before any parameter is divided. |
| Replayed output differs from the pre-fold output | All touched parameters restored, then `ProtocolActionError`. |
| A later rule fails | Every earlier rule's handler is undone, then the error is re-raised. |
| `smoothquant` called without `calibration` | `ProtocolActionError`. |
| `alpha` outside `[0, 1]`, or NaN | `ProtocolActionError`. |

Every one of these paths raises or rolls back. None of them silently skips a
matched module or leaves a partly folded model.

## Scope and limits

- v1 folds only the canonical norm to linear pair. Residual parents, MoE parents,
  and activation-input projections such as `o_proj` and `down_proj` are not
  folded; a rule that resolves only those fails closed.
- Identity resolution requires the consumer to receive the norm output tensor
  itself. A consumer that receives a view of it (for example a sequence slice
  before a tied output head) is not resolved; the rule fails closed.
- Every consumer of the folded norm output must be a module with a 2-D weight.
  A functional consumer is caught by the numeric check, not by resolution, so it
  raises instead of folding.
- The numeric bound scales with the storage dtype. fp32 folds are exact to
  about `1e-5` and stay on the strict bound. bf16 folds on real checkpoints
  drift by up to 14% of `max|logits|`, and fp16 by up to 2.9%, because the
  rescaled tensors are rounded and the error accumulates over layers. A bf16
  fold is accepted past the strict bound only when the drift is noise-shaped
  (agreement `>= 0.9`, RMS `<= 5%`, max `<= 25%`, mean row peak/RMS `<= 8`,
  worst row `<= 16`); an fp16 fold uses the same shape test with tighter
  bounds (agreement `>= 0.9`, RMS `<= 1.5%`, max `<= 8%`). An isolated move, a
  dropped consumer, or a leak larger than the RMS window stays outside; a
  dense leak just under 5% RMS can still pass.
- Verification replays the captured calibration call, so the model must run
  deterministically: put it in `eval()` mode. A training-mode model with dropout
  fails the determinism precondition and the fold is refused.
- `awq_balance` and `calibrate_router` are deliberately out of scope. They keep
  raising `NotImplementedError` with the known-method list.
- Aliases and `stop` remain unsupported by config compilation.

## Example

```python
from gptqmodel.quantization.protocol import (
    ExecutionPlan,
    QuantizeSpec,
    Rule,
    Stage,
    TargetSpec,
    compile_and_apply_plan,
    smoothquant,
)

plan = ExecutionPlan(
    version=2,
    stages=(
        Stage(name="balance", rules=(Rule(match=r".*self_attn\.q_proj$", actions=(smoothquant(0.5),)),)),
        Stage(
            name="ptq",
            rules=(
                Rule(
                    match="*",
                    weight=TargetSpec(quantize=QuantizeSpec(method="gptq", args={"bits": 4})),
                ),
            ),
        ),
    ),
)

config, report = compile_and_apply_plan(model, plan, calibration=lambda: model(input_ids))
```

`calibration` must run one or more forward passes through the model root. It is
called under the hooks that capture the first pass's data flow and the
per-channel activation maxima; no activation tensor is retained afterwards.
