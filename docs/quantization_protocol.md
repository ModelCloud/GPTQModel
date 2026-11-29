# Quantization Protocol

## Overview

This document proposes a next-generation quantization configuration protocol for `gptqmodel`.

The protocol is designed to be:

- clean and concise for humans
- pipeline / stage based
- explicit about matching and override behavior
- flexible about quantization method vs exported representation
- future-proof for weight, activation, output, and KV-cache quantization

The user-facing protocol root is intentionally shallow. It consists of:

- `version`
- `stages`

It may be authored through:

- a Python DSL
- YAML / JSON serialization of the same protocol

The Python and YAML forms below describe the same protocol.
Python is the ergonomic builder API.
YAML is the portable serialized form.


## Design Goals

1. One matching system only.
   Rules match model objects. Stages do not rematch. Actions do not rematch the whole model in normal use.

2. Keep the common case short.
   The common case should need only:
   - `match`
   - `weight` / `input` / `output` / `kv_cache`
   - `prepare`
   - `quantize`
   - `export`

3. Make overrides readable.
   A narrower rule should be able to skip quantization, replace defaults, or stop later rules without confusing `+` / `-` syntax.

4. Make partial overrides cheap.
   A narrower rule should be able to override only `bits`, `group_size`, or another single leaf field without restating the full quantizer configuration.

5. Separate quantization from representation.
   `quantize` answers how quantized values are produced.
   `export` answers how those values are encoded into final tensors and metadata.

6. Keep backend-specific terms internal.
   Terms such as `*input_quantizer`, `*weight_quantizer`, or packer-specific tensor names should not be the primary user-facing API.


## Protocol Root

Python:

```python
version = 2

stages = [
    Stage(
        name="ptq",
        rules=[
            Rule(
                match="*",
                aliases=None,
                actions=[],
                stop=False,
                weight=None,
                input=None,
                output=None,
                kv_cache=None,
            ),
        ],
    ),
]
```

YAML:

```yaml
version: 2
stages:
  - name: ptq
    rules:
      - match: "*"
        aliases: null
        actions: []
        stop: false
        weight: null
        input: null
        output: null
        kv_cache: null
```

A stage is an ordered execution boundary.
A rule is the only normal matcher.
Each rule may configure one or more tensor targets.


## Match Selectors

`Rule.match` may be either:

- a single selector string
- a list of selector strings

Selector prefixes:

- no prefix or `+:` means positive/include
- `-:` means negative/exclude

This lets one rule express "match everything except ..." without adding a second skip rule.

Python:

```python
Rule(
    match=["*", "-:.*layer2.*"],
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq"},
    },
)
```

YAML:

```yaml
- match:
    - "*"
    - "-:.*layer2.*"
  weight:
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq
```

Recommended semantics:

- a rule matches if at least one positive selector matches
- any matching negative selector removes that module from the rule
- `*` is a special match-all shorthand
- every other selector string is interpreted as regex by default
- for exact module-name matches, use an anchored escaped regex such as `^model\.layers\.0\.self_attn\.q_proj$`


## Internal Implementation

An implementation may compile the user-facing protocol into an internal typed object such as:

```python
Plan(version=2, stages=[...])
```

That internal root object is for parser/runtime organization.
It should not be required in user-facing examples or config files.
Normal user configs have one protocol root for one quantization run or artifact, not multiple user-facing plans.


## Authoring Surfaces

The protocol should support both of these as first-class authoring surfaces:

- Python DSL for programmatic authoring, helpers, and composition
- YAML for checked-in configs, serialization, export metadata, and non-Python tooling

Example equivalence:

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq"},
    },
)
```

YAML:

```yaml
match: "*"
weight:
  quantize:
    method: gptq
    bits: 4
    sym: true
    group_size: 128
  export:
    format: gptq
```


## Stages

A `Stage` exists to define:

- execution order
- calibration / replay boundary
- save / emit boundary

A stage does not introduce a second targeting system.

Example:

Python:

```python
stages = [
    Stage(
        name="balance",
        rules=[
            Rule(
                match=r".*self_attn\.q_proj$",
                actions=[smoothquant(alpha=0.5)],
            ),
        ],
    ),
    Stage(
        name="ptq",
        rules=[
            Rule(
                match="*",
                weight={
                    "quantize": gptq(bits=4, sym=True, group_size=128),
                    "export": {"format": "gptq"},
                },
            ),
        ],
    ),
]
```

YAML:

```yaml
stages:
  - name: balance
    rules:
      - match: '.*self_attn\.q_proj$'
        actions:
          - method: smoothquant
            alpha: 0.5
  - name: ptq
    rules:
      - match: "*"
        weight:
          quantize:
            method: gptq
            bits: 4
            sym: true
            group_size: 128
          export:
            format: gptq
```


## Rules

A `Rule` contains:

- `match`: the only normal matcher
- optional `aliases`: named references relative to the matched object
- optional `actions`: rule-scoped operations
- optional tensor-target sections:
  - `weight`
  - `input`
  - `output`
  - `kv_cache`
- optional `stop`: stop applying later rules to the same matched object

Fields omitted by a narrower rule inherit from earlier matching rules unless an explicit replace mode is used.

Recommended shape:

Python:

```python
Rule(
    match="*",
    aliases=None,
    actions=[],
    stop=False,
    weight={...},
    input={...},
    output={...},
    kv_cache={...},
)
```

YAML:

```yaml
match: "*"
aliases: null
actions: []
stop: false
weight: {}
input: {}
output: {}
kv_cache: {}
```


## Matching

Recommended match forms:

- exact module path: `"model.layers.0.self_attn.q_proj"`
- wildcard / glob: `"*"` or `"*.q_proj"`
- regex: `".*self_attn$"`

Rules are evaluated top-to-bottom inside a stage.

There is no stage-level matcher and no normal action-level global matcher.


## Aliases

`aliases` is optional.

It exists only to name reusable relative references under the matched object.
It is not a second model-wide matching language.

Example:

Python:

```python
Rule(
    match=".*self_attn$",
    aliases={"proj": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    actions=[
        record_stats(targets="@proj"),
        inspect_outliers(targets="@proj"),
    ],
)
```

YAML:

```yaml
match: ".*self_attn$"
aliases:
  proj:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
actions:
  - method: record_stats
    targets: "@proj"
  - method: inspect_outliers
    targets: "@proj"
```

Use `aliases` only when the same relative subset must be reused.
If the action naturally operates on the matched object, omit `aliases`.


## Actions

`actions` is a rule-scoped list of operations that run in the context of the rule match.

Examples:

- `smoothquant(alpha=0.5)` — implemented
- `awq_balance(ratio=0.7)` — not implemented yet
- `calibrate_router(...)` — not implemented yet

Default behavior:

- an action operates on the current rule match
- an action does not rematch the whole model
- if an action needs a reusable relative subset, it may use rule `aliases`
- actions should prefer the canonical structure of the matched object over user-written sub-matching in the common case

Important:

- `actions` are for rule-scoped or cross-target behavior
- `prepare` is for target-local pre-quant behavior

This keeps placement clear:

- SmoothQuant or AWQ-like balancing: `actions`
- local weight clip / pad / smoother: `weight.prepare`

### Shipped behavior

Action methods are resolved through `ACTION_REGISTRY` in
`gptqmodel/quantization/protocol.py`. `smoothquant` is the only registered
method today; build it with the `smoothquant(alpha)` helper. `awq_balance`,
`calibrate_router`, and any other method raise `NotImplementedError` with the
known-method list, both at config-compilation time and at execution time.

One plan carries both steps: an action stage that folds norms, and the weight
stage that supplies the quantizer configuration. `compile_and_apply_plan` runs
both and returns the config plus an `ActionReport`:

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

`compile_plan_to_quantize_config(plan)` on the same plan returns the
`GPTQConfig` and validates every action's method and arguments; it never
executes one. `apply_plan_actions(model, plan, calibration=...)` runs the action
stage alone. Both accept multi-stage plans as long as exactly one rule carries a
`weight` target, and its weight target still requires a global match (`"*"` or
`["*", "-:..."]`).

### Compilation validation

`compile_plan_to_quantize_config` is the pure config stage: it validates action
methods and arguments but never executes an action. Two fail-closed checks keep
the plan from silently losing user intent (issue #4560):

- A rule that requests `input`, `output`, or `kv_cache` is rejected with
  `NotImplementedError`, even when the same rule also carries a `weight` target.
  The initial compiler only emits weight configuration; activation and KV-cache
  targets belong to later action stages. The error names the unsupported
  targets.
- `weight.quantize` keys are allow-listed per method. GPTQ accepts `bits`,
  `group_size`, `sym`, `desc_act`, and `act_group_aware`; AWQ accepts `bits`,
  `group_size`, `sym`, and `desc_act`; GGUF accepts `bits`. Any other key
  (`act_order`, `damp_percent`, `symmetric`, `group-size`, `mse`,
  `true_sequential`, ...) raises `ValueError` that names the unsupported keys
  and lists the supported ones. Nothing is silently ignored.
- Every key above `weight.quantize` is allow-listed too (issue #4939). The
  accepted sets are `version`/`stages` at the root, `name`/`rules` in a stage,
  `match`/`aliases`/`actions`/`stop`/`weight`/`input`/`output`/`kv_cache` in a
  rule, `mode`/`prepare`/`quantize`/`export` in a target, and
  `format`/`variant`/`impl`/`version`/`options` in `export`. An unknown key
  raises `ValueError`, names the key, suggests the closest accepted key
  (`varient` -> `variant`, `stopp` -> `stop`, `prepair` -> `prepare`), and lists
  the whole accepted set, so a typo cannot silently compile to the default
  GPTQ v1 config.
- `sym`, `desc_act`, `act_group_aware`, and `stop` must be real booleans
  (issue #4939). A quoted YAML/JSON `"false"` (or `0`, `"0"`) raises `TypeError`
  naming the field instead of being coerced to `True` by `bool(...)`; write the
  bare `false`.
- `weight.export.options` and `weight.export.version` raise
  `NotImplementedError` while no compiler reads them (issue #4939); dropping a
  requested layout version or exporter knob would change the artifact without
  saying so. `weight.export.impl` stays accepted: it names the load-time
  runtime implementation, which is chosen by the backend and is orthogonal to
  the encoded layout.

```mermaid
flowchart TD
    A["compile_plan_to_quantize_config"] --> B["normalize plan"]
    B --> C{"rule has input, output,<br/>or kv_cache?"}
    C -- "yes" --> X["NotImplementedError<br/>names the unsupported targets"]
    C -- "no" --> D["validate rule.actions"]
    D --> E{"weight target?"}
    E -- "no" --> F["skip rule"]
    E -- "yes" --> G["_validate_weight_quantize_args<br/>per method allow-list"]
    G -- "unknown key" --> Y["ValueError<br/>unsupported + supported keys"]
    G -- "known keys" --> H["_compile_weight_target"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y failure;
```

| Old mechanism on `c280dfeba` | New contract |
| --- | --- |
| `if rule.weight is None:` guarded the non-weight target check (`protocol.py:268-273`) | The check runs for every rule and names the requested targets (`protocol.py:268-277`) |
| `_compile_quantize_config_weight_target` read five keys and discarded the rest (`protocol.py:1116-1157`) | `_validate_weight_quantize_args` rejects unknown keys before reading them (`protocol.py:1112-1128`) |
| `_compile_gguf_weight_target` read only `bits` and discarded the rest (`protocol.py:1088-1113`) | GGUF uses the same allow-list (`protocol.py:1138`) |

`calibration` must run one or more forward passes through the model root.
`smoothquant(alpha)` derives a per-channel scale from those activations, folds
its inverse into the preceding norm, and multiplies every consumer of that norm
output by the same scale.

### Resolution and verification

`smoothquant` resolves the fold from the first calibration pass:

- A norm output is matched to a consumer by **tensor identity** through a weak
  reference, not by a raw address. The allocator reuses freed addresses, so an
  address match also fired for unrelated layers; a weak reference dereferences
  to `None` once the tensor is gone, so a recycled address can never match.
- Every consumer of the folded norm output must be a module with a 2-D weight.
  One that is not raises, because the fold would change its input and it cannot
  be rescaled.
- A consumer whose weight is shared with a module that does not consume the same
  norm output (a tied `lm_head` / `embed_tokens`) raises, because scaling one
  would silently change the other.
- The 2-D `attention_mask` is recorded on **every** calibration pass, not only
  the first. Each pass excludes its own padding before accumulating the channel
  maxima, and a pass without a usable mask clears the holder so a stale mask
  cannot leak forward (issue #4559).

```mermaid
sequenceDiagram
    participant C as calibration
    participant R as model root pre-hook
    participant M as _accumulate_max
    C->>R: pass 1 input_ids + mask A
    R->>M: mask_holder = mask A
    C->>R: pass 2 input_ids + mask B
    R->>M: mask_holder = mask B
    M-->>M: batch 2 maxima use mask B
```

- The fold is then **verified numerically**: the captured calibration call is
  replayed and the output must match the pre-fold output within
  `1e-3 + 8 * eps(dtype) * max|logits|`. A bf16 fold may exceed that bound when
  the drift is still noise-shaped (argmax agreement `>= 0.9`, relative RMS diff
  `<= 5%`, max diff `<= 25%` of `max|logits|`, mean row peak/RMS `<= 8`, worst
  row `<= 16`), because bf16 rounding of the rescaled tensors accumulates on
  real checkpoints. The row peak/RMS rejects a consumer that moves one logit
  while leaving agreement and the global RMS intact. fp16 takes the same path
  with tighter bounds (agreement `>= 0.9`, RMS `<= 1.5%`, max `<= 8%`): the
  measured correct drift is at most 2.9% max / 0.37% RMS (Llama-3.1-8B `q`),
  while a 10% dense functional-residual leak is 10.2% max / 2.75% RMS. fp32
  folds stay on the strict bound (measured 4e-6 of `max|logits|`). The window
  is calibrated on wikitext-2; a highly repetitive calibration text can drift
  further (21.6% max / 3.6% RMS on Llama-3.1-8B with a repeated sentence) and
  still roll back. Anything larger - a functional residual, a fused expert
  parameter, a consumer the resolver cannot see - rolls the fold back and
  raises.

A broad match such as `match="*"` also matches containers (`ModuleList`,
`Qwen2DecoderLayer`, ...). Those are skipped and recorded in
`ActionReport.skipped`; a rule that resolves no foldable `norm -> linear` pair
raises instead. Matching the parent attention block alone therefore fails closed;
match the linear that consumes the norm.

Every rule's action methods, arguments, and matches are resolved before the first
handler runs, and a handler that fails rolls back every earlier rule, so a plan
is never partly applied. See [Protocol actions](protocol-actions.md) for the
diagrams, the failure contract, and the v1 scope limits.

### Quality note

SmoothQuant is an activation-balancing transform, not a quality improvement for
weight-only quantization. On Wikitext-2 with Qwen2.5-0.5B, rule
`q_proj|gate_proj`, `alpha=0.5`, fp16 (the unquantized baseline is 18.548 with and
without SmoothQuant, as the fold preserves the function):

| | without SmoothQuant | with SmoothQuant |
| --- | --- | --- |
| GPTQ 4-bit | 20.92 | 21.31 |
| RTN 4-bit | 24.82 | 25.96 |
| AWQ 4-bit | 24.01 | 23.69 |

Weight-only perplexity gets slightly worse, which is expected: the benefit of
SmoothQuant appears when activations are also quantized.

## Tensor Targets

The protocol supports these first-class tensor targets:

- `weight`
- `input`
- `output`
- `kv_cache`

This makes the protocol future-proof for:

- weight-only quantization
- activation quantization
- output quantization
- cache quantization


## Target Sections

Each tensor target may define:

- `prepare`
- `quantize`
- `export`

Recommended shape:

Python:

```python
weight={
    "prepare": [...],     # optional
    "quantize": ...,      # optional
    "export": ...,        # optional
}
```

YAML:

```yaml
weight:
  prepa []
  quantize: null
  export: null
```


### `prepare`

`prepare` is for target-local pre-quant transformations.

Examples that belong in `weight.prepare`:

- `clip.mad(k=2.75)`
- `clip.percentile(percentile=99.5)`
- `pad.columns(multiple=4, semantic=True)`

Examples that belong in `input.prepare`:

- `clamp.range(min=-6, max=6)`
- `normalize.rms(eps=1e-5)`

Placement rule:

- local target-only modification -> `prepare`
- cross-target or rule-context modification -> `actions`


### `quantize`

`quantize` defines how the target is quantized.

Examples:

- `gptq(bits=4, sym=True, group_size=128)`
- `rtn(bits=4, sym=True)`
- `mxfp4(mode="dynamic", block_size=32, scale_bits=8)`
- `int8(calibration=observer("max"))`
- `skip()`

`skip()` is target-scoped.
It does not remove `prepare` and it does not disable other targets.

Important:

- `quantize` is a structured object, not a replace-only scalar
- later rules may patch only specific quantizer fields
- omitted fields inherit from earlier matching rules

Example base quantizer:

```yaml
weight:
  quantize:
    method: gptq
    bits: 4
    sym: true
    group_size: 128
```

Example narrower override:

```yaml
weight:
  quantize:
    bits: 8
```

The override changes only `bits`.
It does not require restating `method`, `sym`, or `group_size`.


### `quantize.fallback`

`fallback` belongs inside `quantize`.

It is not:

- an `action`
- a `prepare` step
- an `export` setting

It is a quantizer-local fallback policy for methods that depend on calibration or activation evidence and may not have enough usable samples for every matched unit.

This is the right place because fallback changes how the quantizer solves a target when evidence is insufficient.
It does not change which modules are matched, and it does not change the exported format family.

Primary use cases:

- GPTQ with too few Hessian / activation samples for a module
- AWQ with missing or too-sparse captured activations for a layer group
- future activation-aware weight quantizers
- MoE routing cases where some experts receive little or no calibration traffic

Recommended protocol shape:

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": {
            "method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "fallback": {
                "strategy": "rtn",
                "threshold": "0.5%",
            },
        },
        "export": {
            "format": "gptq",
        },
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    quantize:
      method: gptq
      bits: 4
      group_size: 128
      sym: true
      fallback:
        strategy: rtn
        threshold: 0.5%
    export:
      format: gptq
```

Recommended fields:

- `strategy`: fallback quantization strategy
- `threshold`: minimum evidence threshold before fallback triggers
- `smooth`: optional smoothing used only inside the fallback path

Example:

```yaml
weight:
  quantize:
    method: awq
    bits: 4
    group_size: 128
    fallback:
      strategy: rtn
      threshold: 1.0%
      smooth:
        type: mad
        k: 2.75
```

Recommended threshold semantics:

- integer / float: absolute minimum observed samples or tokens
- percent string such as `"0.5%"`: minimum observed coverage relative to expected calibration traffic
- `true`: enable quantizer default threshold
- `false` or `null`: disable fallback

Disabling the threshold fallback does not disable the GPTQ-family safety
guards. A module that received zero calibration rows is always quantized with
the data-independent RTN grid (`GPTQ._quantize_impl` zero-sample guard), and a
non-invertible Hessian always uses the shared
`GPTQ._rtn_fallback_after_hessian_failure` path. Those are structural
conditions, not threshold decisions: without the guard a zero Hessian makes
`_neutralize_dead_columns` zero the entire weight. Both paths log a WARN that
names the module. See [Quantizer calibration flows](quantizer-moe.md#4-hessian-failure-and-zero-sample-fallback-chain).

Initial runtime contract:

- GPTQ: evaluate fallback per matched module
- AWQ: evaluate fallback at the quantizer's natural scaling group or layer subgroup
- future methods: evaluate fallback at the quantizer's natural solve unit

The protocol should not force one global fallback scope.
Fallback should use the quantizer's native solve scope.

Important separation:

- `quantize.method = gptq` with `fallback.strategy = rtn` means:
  GPTQ is still the primary method
- if the module or group is under-sampled, fallback quantization uses RTN-like weight-only solving
- the rule's `export` still controls the final encoded representation

Example:

```yaml
weight:
  quantize:
    method: gptq
    bits: 4
    fallback:
      strategy: rtn
      threshold: 0.5%
  export:
    format: gptq
```

This does not mean "export as RTN".
It means:

- primary solve path: GPTQ
- low-evidence fallback solve path: RTN
- final export family: GPTQ

That matches current `gptqmodel` behavior more closely than treating fallback as a separate stage or a weight-only top-level config.

Patch-first override behavior should apply here too.

Example base rule:

```yaml
- match: "*"
  weight:
    quantize:
      method: gptq
      bits: 4
      group_size: 128
      fallback:
        strategy: rtn
        threshold: 0.5%
```

Example narrower MoE override:

```yaml
- match: ".*experts\\.[0-9]+\\..*"
  weight:
    quantize:
      fallback:
        threshold: 2.0%
```

Effective result for expert modules:

- `method = gptq`
- `bits = 4`
- `group_size = 128`
- `fallback.strategy = rtn`
- `fallback.threshold = 2.0%`

This is how fallback should fit into the new protocol:

- nested under `target.quantize`
- inherited and patchable like other quantizer fields
- supported only for quantizers that actually depend on calibration / activations
- independent from `export`


### `export`

`export` defines the final encoded representation for the target.

The canonical form of `export` should be a structured object.
String export should be treated only as shorthand for very simple cases.

Canonical fields:

- `format`: logical exported family such as `gptq`, `awq`, `fp8`, `fp4`, `gguf`, `native`
- `variant`: family-specific subtype such as `gemm`, `gemv`, `e4m3fn`, `e5m2`, `nvfp4`, `mxfp4`, `q4_k_m`
- `impl`: concrete exporter or runtime implementation such as `default`, `llm_awq`, `marlin`, `transformer_engine`, `modelopt`
- `version`: exporter layout / schema version
- `options`: exporter-specific knobs that should not be promoted to top-level DSL fields

Python:

```python
weight={
    "export": {
        "format": "awq",
        "variant": "gemm",
        "impl": "llm_awq",
        "version": 2,
    },
}
```

YAML:

```yaml
weight:
  export:
    format: awq
    variant: gemm
    impl: llm_awq
    version: 2
```

Examples:

- `{"format": "gptq"}`
- `{"format": "awq", "variant": "gemm"}`
- `{"format": "awq", "variant": "gemv"}`
- `{"format": "fp8", "variant": "e4m3fn", "impl": "transformer_engine"}`
- `{"format": "fp4", "variant": "nvfp4", "impl": "modelopt"}`
- `{"format": "gguf", "variant": "q4_k_m"}`

Shorthand:

- `"gptq"` == `{"format": "gptq"}`
- `"native"` == `{"format": "native"}`

If omitted, the engine may use the quantizer's native export.

Like `quantize`, `export` should be patchable by narrower rules.

Example:

```yaml
- match: "*"
  weight:
    export:
      format: awq
      variant: gemm
      impl: llm_awq
      version: 2

- match: ".*small_proj$"
  weight:
    export:
      variant: gemv
```

Effective result for `small_proj`:

- `format = awq`
- `variant = gemv`
- `impl = llm_awq`
- `version = 2`


## Patch-First Override Model

Rules should be treated as patches over an accumulated effective configuration.

This is the main simplification for dynamic overrides.

Common case:

- a broad rule defines defaults
- a narrower rule patches only the fields it wants to change
- unchanged fields inherit automatically

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq"},
    },
)

Rule(
    match=".*down_proj$",
    weight={
        "quantize": {"bits": 3},
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq

- match: ".*down_proj$"
  weight:
    quantize:
      bits: 3
```

Effective result for `down_proj`:

- `method = gptq`
- `bits = 3`
- `sym = true`
- `group_size = 128`
- `export.format = gptq`

This is the intended replacement for the current `gptqmodel` dynamic override style where a base rule applies to all modules and narrower matches override only selected fields.


## Advanced Replace Mode

Patch merging should be the default.
Explicit replacement should be available only as an escape hatch.

Recommended advanced control:

- `mode: replace`

Python:

```python
Rule(
    match="layer0.qkv",
    weight={
        "mode": "replace",
        "prepare": [pad.columns(multiple=4, semantic=True)],
        "quantize": skip(),
    },
)
```

YAML:

```yaml
match: "layer0.qkv"
weight:
  mode: replace
  prepa
    - method: pad.columns
      multiple: 4
      semantic: true
  quantize:
    method: skip
```

`mode: replace` is advanced.
Users should not need it for normal per-layer overrides like changing only `bits`.


## Why `export` Is Separate From `quantize`

These are different questions:

1. How is the quantized state computed?
2. How is that state emitted as final tensors and metadata?

Example:

Python:

```python
weight={
    "quantize": rtn(bits=4, sym=True),
    "export": {"format": "gptq", "impl": "default"},
}
```

YAML:

```yaml
weight:
  quantize:
    method: rtn
    bits: 4
    sym: true
  export:
    format: gptq
    impl: default
```

This means:

- use RTN to produce the quantized weight state
- encode that state in GPTQ-style exported tensors

For GPTQ itself:

Python:

```python
weight={
    "quantize": gptq(bits=4, sym=True, group_size=128),
    "export": {"format": "gptq", "impl": "default"},
}
```

YAML:

```yaml
weight:
  quantize:
    method: gptq
    bits: 4
    sym: true
    group_size: 128
  export:
    format: gptq
    impl: default
```

Here, GPTQ packing is part of export realization.
It does not need to be a separate first-class user concept.

Conceptually:

```text
W
  -> quantize(method=GPTQ)
  -> logical quantized state
  -> export("gptq")
  -> qweight + scales + qzeros + g_idx + metadata
```

So `export` is the correct user-facing property, while internal packing details remain backend implementation details.
This is also why the canonical `export` form should be an object rather than a string-only enum.


## Activation Quantization

The protocol should expose activation quantization through tensor targets, not backend-internal names.

Example:

Python:

```python
Rule(
    match="*",
    input={
        "quantize": mxfp4(mode="dynamic", block_size=32, scale_bits=8),
        "export": {
            "format": "fp4",
            "variant": "mxfp4",
            "impl": "modelopt",
        },
    },
)
```

YAML:

```yaml
match: "*"
input:
  quantize:
    method: mxfp4
    mode: dynamic
    block_size: 32
    scale_bits: 8
  export:
    format: fp4
    variant: mxfp4
    impl: modelopt
```

This corresponds conceptually to installing an input activation quantizer on matched modules.

In NVIDIA Model Optimizer terms, this is cleaner than exposing `*input_quantizer` directly.

Important:

- `input` means the activation entering the matched module
- `output` means the activation leaving the matched module
- these are tensor-target concepts, not inserted-submodule names


## Activation-aware GPTQ

If `weight.quantize = gptq(...)` and `input.quantize = ...` coexist, the weight quantizer may need to know whether it should optimize using full-precision or quantized inputs.

Recommended future-proof parameter:

Python:

```python
gptq(
    bits=4,
    sym=True,
    group_size=128,
    activation_mode="ignore",   # or "fake", later possibly "real"
)
```

YAML:

```yaml
method: gptq
bits: 4
sym: true
group_size: 128
activation_mode: ignore
```

Meaning:

- `"ignore"`: classic weight-only GPTQ
- `"fake"`: optimize with fake-quantized inputs active
- `"real"`: reserved for future real low-bit activation flow


## Merge And Override Semantics

Rules compose top-to-bottom within a stage.

Recommended semantics:

- broader rules define defaults
- narrower rules refine or override
- target sections merge recursively by default
- target-local lists such as `prepare` append by default
- quantizer leaf fields such as `bits`, `sym`, and `group_size` are last-match-wins
- exporter leaf fields such as `format`, `variant`, `impl`, and `version` are last-match-wins
- `skip()` is target-scoped
- `stop=True` prevents later rules from changing the same matched object
- if `quantize.method` changes, previous quantizer-specific fields should be discarded unless explicitly repeated
- if `export.format` changes, previous format-specific export fields should be discarded unless explicitly repeated

Example: global default plus narrow skip

Python:

```python
Rule(
    match="*",
    weight={
        "prepare": [pad.columns(multiple=4, semantic=True)],
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
    input={
        "quantize": mxfp4(mode="dynamic", block_size=32, scale_bits=8),
        "export": {
            "format": "fp4",
            "variant": "mxfp4",
            "impl": "modelopt",
        },
    },
)

Rule(
    match="layer0.qkv",
    weight={
        "quantize": skip(),
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    prepa
      - method: pad.columns
        multiple: 4
        semantic: true
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq
      impl: default
  input:
    quantize:
      method: mxfp4
      mode: dynamic
      block_size: 32
      scale_bits: 8
    export:
      format: fp4
      variant: mxfp4
      impl: modelopt

- match: "layer0.qkv"
  weight:
    quantize:
      method: skip
```

Effective result for `layer0.qkv`:

- keep `weight.prepare = [pad.columns(...)]`
- skip `weight.quantize`
- keep default `input.quantize = mxfp4(...)`

Example: base config plus bits-only override

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
)

Rule(
    match=".*(q_proj|k_proj)$",
    weight={
        "quantize": {"bits": 8},
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq
      impl: default

- match: ".*(q_proj|k_proj)$"
  weight:
    quantize:
      bits: 8
```

Effective result for `q_proj` and `k_proj`:

- `method = gptq`
- `bits = 8`
- `sym = true`
- `group_size = 128`

Example: explicit replacement plus stop

Python:

```python
Rule(
    match="layer0.qkv",
    stop=True,
    weight={
        "mode": "replace",
        "prepare": [pad.columns(multiple=4, semantic=True)],
        "quantize": skip(),
    },
)
```

YAML:

```yaml
match: "layer0.qkv"
stop: true
weight:
  mode: replace
  prepa
    - method: pad.columns
      multiple: 4
      semantic: true
  quantize:
    method: skip
```

This means:

- replace inherited weight config with only the fields given here
- do not let later rules change `layer0.qkv`


## Execution Semantics

Within a stage, recommended engine order is:

1. evaluate rules in order
2. resolve matches
3. resolve optional aliases
4. run rule `actions` (shipped as `apply_plan_actions`, a separate stage from config compilation)
5. run target `prepare`
6. collect calibration / replay data required by quantizers
7. run target `quantize`
8. run target `export`
9. emit stage outputs

Stage order then defines the full pipeline order.

In the shipped implementation, `apply_plan_actions` resolves every rule's
matches and actions before running any of them (steps 2-4; aliases remain
unsupported), and rolls every applied action back if a later one fails. The
quantization pipeline performs steps 5-9. `compile_plan_to_quantize_config`
performs the config-compilation part of the plan's single weight target and
validates action methods and arguments without executing them.


## How Rule Actions And Target Config Work Together

This is the intended pattern:

Python:

```python
Rule(
    match=r".*self_attn\.q_proj$",
    actions=[smoothquant(alpha=0.5)],
)

Rule(
    match="*",
    weight={
        "prepare": [clip.mad(k=2.75)],
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
    input={
        "quantize": mxfp4(mode="dynamic", block_size=32, scale_bits=8),
        "export": {
            "format": "fp4",
            "variant": "mxfp4",
            "impl": "modelopt",
        },
    },
)
```

YAML:

```yaml
- match: '.*self_attn\.q_proj$'
  actions:
    - method: smoothquant
      alpha: 0.5

- match: "*"
  weight:
    prepa
      - method: clip.mad
        k: 2.75
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq
      impl: default
  input:
    quantize:
      method: mxfp4
      mode: dynamic
      block_size: 32
      scale_bits: 8
    export:
      format: fp4
      variant: mxfp4
      impl: modelopt
```

Meaning:

- each matched attention block first receives the `smoothquant(...)` action in its own rule context
- later, the global rule supplies default weight and input quantization policy
- submodules that the action touches inside those attention blocks still receive the global defaults from the later rule

The user does not need to add action-level rematching such as `on=[...]` in the normal case.
The rule already defines the scope.


## Recommended Authoring Patterns

### 1. Global weight default

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
)
```

YAML:

```yaml
match: "*"
weight:
  quantize:
    method: gptq
    bits: 4
    sym: true
    group_size: 128
  export:
    format: gptq
    impl: default
```

### 2. Weight and input together

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
    input={
        "quantize": mxfp4(mode="dynamic", block_size=32, scale_bits=8),
        "export": {
            "format": "fp4",
            "variant": "mxfp4",
            "impl": "modelopt",
        },
    },
)
```

YAML:

```yaml
match: "*"
weight:
  quantize:
    method: gptq
    bits: 4
    sym: true
    group_size: 128
  export:
    format: gptq
    impl: default
input:
  quantize:
    method: mxfp4
    mode: dynamic
    block_size: 32
    scale_bits: 8
  export:
    format: fp4
    variant: mxfp4
    impl: modelopt
```

### 3. Rule-scoped balancing action

Python:

```python
Rule(
    match=r".*self_attn\.q_proj$",
    actions=[smoothquant(alpha=0.5)],
)
```

YAML:

```yaml
match: '.*self_attn\.q_proj$'
actions:
  - method: smoothquant
    alpha: 0.5
```

### 4. Skip weight quantization but keep other defaults

Python:

```python
Rule(
    match="layer0.qkv",
    weight={
        "quantize": skip(),
    },
)
```

YAML:

```yaml
match: "layer0.qkv"
weight:
  quantize:
    method: skip
```

### 5. Quantize with one method, export as another format

Python:

```python
Rule(
    match=".*down_proj$",
    weight={
        "quantize": rtn(bits=4, sym=True),
        "export": {"format": "gptq", "impl": "default"},
    },
)
```

YAML:

```yaml
match: ".*down_proj$"
weight:
  quantize:
    method: rtn
    bits: 4
    sym: true
  export:
    format: gptq
    impl: default
```

### 6. Override only one quantizer field

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": gptq(bits=4, sym=True, group_size=128),
        "export": {"format": "gptq", "impl": "default"},
    },
)

Rule(
    match="model.layers.0.self_attn.q_proj",
    weight={
        "quantize": {"bits": 2},
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    quantize:
      method: gptq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: gptq
      impl: default

- match: "model.layers.0.self_attn.q_proj"
  weight:
    quantize:
      bits: 2
```

### 7. Override only one exporter field

Python:

```python
Rule(
    match="*",
    weight={
        "quantize": awq(bits=4, sym=True, group_size=128),
        "export": {
            "format": "awq",
            "variant": "gemm",
            "impl": "llm_awq",
            "version": 2,
        },
    },
)

Rule(
    match=".*small_proj$",
    weight={
        "export": {"variant": "gemv"},
    },
)
```

YAML:

```yaml
- match: "*"
  weight:
    quantize:
      method: awq
      bits: 4
      sym: true
      group_size: 128
    export:
      format: awq
      variant: gemm
      impl: llm_awq
      version: 2

- match: ".*small_proj$"
  weight:
    export:
      variant: gemv
```


## Real Test-Derived Examples

The examples below are translations of real repo tests into the proposed protocol.
They preserve the tested quantization intent, but they do not try to mirror every harness detail such as evaluation tasks, prompt text, or temporary save paths.


### 1. GPTQ with per-module overrides

Source tests:

- `tests/test_dynamic.py`

Current tested behavior:

- base quantization is 4-bit GPTQ
- base group size is 128
- `up_proj` and `gate_proj` are overridden to 8-bit
- `down_proj` keeps 4-bit but overrides group size to 32

Python:

```python
Stage(
    name="ptq",
    rules=[
        Rule(
            match="*",
            weight={
                "quantize": {
                    "method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                },
                "export": {
                    "format": "gptq",
                    "impl": "default",
                },
            },
        ),
        Rule(
            match=".*\\.up_proj.*",
            weight={
                "quantize": {"bits": 8},
            },
        ),
        Rule(
            match=".*\\.gate_proj.*",
            weight={
                "quantize": {"bits": 8},
            },
        ),
        Rule(
            match=".*\\.down_proj.*",
            weight={
                "quantize": {"bits": 4, "group_size": 32},
            },
        ),
    ],
)
```

YAML:

```yaml
stages:
  - name: ptq
    rules:
      - match: "*"
        weight:
          quantize:
            method: gptq
            bits: 4
            group_size: 128
          export:
            format: gptq
            impl: default
      - match: ".*\\.up_proj.*"
        weight:
          quantize:
            bits: 8
      - match: ".*\\.gate_proj.*"
        weight:
          quantize:
            bits: 8
      - match: ".*\\.down_proj.*"
        weight:
          quantize:
            bits: 4
            group_size: 32
```

This is the clearest example of why the protocol uses patch-first override semantics.
The narrower rules change only the leaf fields they care about.


### 2. AWQ GEMM full-model quantization

Source tests:

- `tests/test_awq.py`
- `tests/models/awq/test_llama3_2.py`
- `tests/models/model_test.py`

Current tested behavior:

- method is AWQ
- bits are 4
- group size is 128
- one tested export target is AWQ GEMM
- one tested runtime backend is `BACKEND.TORCH_AWQ`

Python:

```python
Stage(
    name="ptq",
    rules=[
        Rule(
            match="*",
            weight={
                "quantize": {
                    "method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "sym": True,
                },
                "export": {
                    "format": "awq",
                    "variant": "gemm",
                },
            },
        ),
    ],
)
```

YAML:

```yaml
stages:
  - name: ptq
    rules:
      - match: "*"
        weight:
          quantize:
            method: awq
            bits: 4
            group_size: 128
            sym: true
          export:
            format: awq
            variant: gemm
```

In `tests/test_awq.py`, the same pattern is also exercised with other export variants such as:

- `gemv`
- `gemv_fast`
- `llm_awq`

That is exactly why `export` needs to be an object and not just a single string token.


### 3. RTN with weight smoothing and AWQ GEMM export

Source tests:

- `tests/test_weight_only_config.py`

Note:

- the repo currently exercises RTN primarily through weight-only/config and format-conversion tests rather than a `tests/models/*` full-model test case

Current tested behavior:

- method is RTN
- bits are 4
- group size is 128
- smoothing uses `SmoothMAD(k=1.5)`
- export target is AWQ GEMM

Python:

```python
Stage(
    name="weight_only",
    rules=[
        Rule(
            match="*",
            weight={
                "prepare": [
                    {"method": "smooth.mad", "k": 1.5},
                ],
                "quantize": {
                    "method": "rtn",
                    "bits": 4,
                    "group_size": 128,
                },
                "export": {
                    "format": "awq",
                    "variant": "gemm",
                },
            },
        ),
    ],
)
```

YAML:

```yaml
stages:
  - name: weight_only
    rules:
      - match: "*"
        weight:
          prepa
            - method: smooth.mad
              k: 1.5
          quantize:
            method: rtn
            bits: 4
            group_size: 128
          export:
            format: awq
            variant: gemm
```

Related repo test:

- `tests/test_format_conversion_flow.py` also verifies that RTN can export to GPTQ format with `RTNConfig(bits=4, format=FORMAT.GPTQ, offload_to_disk=False)`

That is a concrete existing example of the protocol's `quantize != export` split.


## Migration From Current `gptqmodel`

Current `gptqmodel` configuration is primarily weight-centric.

A straightforward migration path is:

- base `QuantizeConfig` -> broad default rule
- `dynamic` positive override -> narrower rule
- partial `dynamic` override fields -> quantizer patch fields such as `weight.quantize.bits`
- `-:` negative skip -> target-scoped `skip()`
- smoothers / preprocessors -> `weight.prepare`
- method vs output representation split -> `quantize` vs `export`

This keeps current intent while making the protocol ready for activation and cache quantization.


## Non-Goals

The protocol should not make these primary user concepts:

- inserted quantizer submodule names
- internal packer tensor names
- stage-level rematching
- action-level global rematching in normal usage


## Final Shape

The recommended protocol shape is:

Python:

```python
version = 2

stages = [
    Stage(
        name="ptq",
        rules=[
            Rule(
                match=r".*self_attn\.q_proj$",
                actions=[smoothquant(alpha=0.5)],
            ),
            Rule(
                match="*",
                weight={
                    "prepare": [clip.mad(k=2.75)],
                    "quantize": gptq(
                        bits=4,
                        sym=True,
                        group_size=128,
                        activation_mode="fake",
                    ),
                    "export": {"format": "gptq", "impl": "default"},
                },
                input={
                    "quantize": mxfp4(
                        mode="dynamic",
                        block_size=32,
                        scale_bits=8,
                    ),
                    "export": {
                        "format": "fp4",
                        "variant": "mxfp4",
                        "impl": "modelopt",
                    },
                },
            ),
            Rule(
                match="layer0.qkv",
                weight={
                    "quantize": skip(),
                },
            ),
        ],
    ),
]
```

YAML:

```yaml
version: 2
stages:
  - name: ptq
    rules:
      - match: '.*self_attn\.q_proj$'
        actions:
          - method: smoothquant
            alpha: 0.5
      - match: "*"
        weight:
          prepa
            - method: clip.mad
              k: 2.75
          quantize:
            method: gptq
            bits: 4
            sym: true
            group_size: 128
            activation_mode: fake
          export:
            format: gptq
            impl: default
        input:
          quantize:
            method: mxfp4
            mode: dynamic
            block_size: 32
            scale_bits: 8
          export:
            format: fp4
            variant: mxfp4
            impl: modelopt
      - match: "layer0.qkv"
        weight:
          quantize:
            method: skip
```

This keeps the model concise:

- one matcher
- optional aliases
- rule-scoped actions
- first-class tensor targets
- local `prepare`
- explicit `quantize`
- explicit `export`
- readable override and stop semantics
