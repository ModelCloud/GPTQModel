<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Recipe mixes: short to write, fully typed underneath

**Status:** revision 0.20, 2026-12-29. Partly implemented: strings, `RecipeMix` with parts,
`layers()` and `override()`, `KEEP`, and targets for one method per run, through
[`Quantize`](quantize-api.md). `Language(...)`, `tune()`, `but()`, `without()`, `defaults=`,
presets, files, typed formats such as `MCGFormat`, and several methods in one run are
still a proposal.

A model may need five codebooks, three solvers and a different rate per kind of
layer. The typed configuration can express that, but only an expert would want to
write it. This document adds a short form for everyday use. It adds no second
configuration system: every short form becomes the same typed objects before
planning, and the preview and saved recipe show the full result.

The [typed configuration](quantization-config-design.md#trellis-formats-and-tile-solvers)
defines the formats and solvers. The
[composition contract](quantization-composition-targeting.md) defines selectors
and passes.

## 1. From one format to one projection

| You want | You write |
| --- | --- |
| One format for the whole model | A method and a format |
| Different formats for different parts | A `RecipeMix` with named parts |
| Different formats in some layers | `.layers(...)` on the mix |
| One expert, projection or module | `.override(target, recipe)` on the mix |
| Different solver settings, same formats | `.tune(target, solver=...)` on the mix |
| Full control of one recipe | A full method config in any of these places |

Moving down the table never means rewriting what is above it.

### One format

```python
job = Quantize(Language(EXL3Config(MCGFormat(rate=4))).Use(texts), model=model)
```

A format may be passed where the method expects `weights`. The method wraps it in
its default partition, so `EXL3Config(MCGFormat(rate=4))` equals
`EXL3Config(weights=TrellisWeights(format=MCGFormat(rate=4)))`. `GPTQConfig(IntFormat(bits=4))`
works the same way. `scale_solver=` may be given beside the format, and is stored on
the weights. Giving it beside a complete `weights=` object fails, because the
setting would have two owners.

### Different formats for different parts

```python
mix = RecipeMix(
    MCGFormat(rate=4),                      # everything not named below
    attn_out=ThreeInstFormat(rate=5),
    shared_experts=Mul1Format(rate=3.5),
    experts=Q4NXFormat(rate=2.5),
    lm_head=MCGFormat(rate=6),
    router=KEEP,                            # do not quantize the router
)
job = Quantize(Language(mix).Use(texts), model=model)
```

`KEEP` means: do not quantize this part, and save it exactly as it is stored in
the source model. Other steps may not change it indirectly either.

A format alone is enough where only one method uses it, as with EXL3 codebooks.
Several methods use `IntFormat`, so a bare one fails and asks for a method, such as
`GPTQConfig(IntFormat(bits=4))`.

### Settings

Each part can take a full config with as many settings as its method has.
`defaults=` holds settings shared by every part that names only a format:

```python
mix = RecipeMix(
    MCGFormat(rate=4),
    experts=Q4NXFormat(rate=2.5),
    shared_experts=EXL3Config(              # a full config ignores the defaults
        Mul1Format(rate=3.5),
        solver=LDLQSolverConfig(damping=0.01),
        scale_solver=GoldenSectionScaleSolverConfig(tol=0.005),
    ),
    router=KEEP,
    defaults=EXL3Defaults(solver=LDLQSolverConfig(damping=0.05)),
)
```

The shared solver leaves its tile solver automatic, so each codebook still gets
the one it needs. Each method that can be written as a bare format has a matching
`*Defaults` type. Defaults are filled in once and never merged into a full config.

[Solver control](quantization-solver-control.md) goes further: `.tune()` changes the
solver of any target without repeating its format, and `BestOf` tries several
settings per module and keeps the best.

### Specific layers and modules

```python
T = DynamicModuleTargeting

mix = (
    RecipeMix(
        MCGFormat(rate=4),
        experts=Q4NXFormat(rate=2.5),
        shared_experts=Mul1Format(rate=3.5),
        router=KEEP,
    )
    .layers(range(0, 3), MCGFormat(rate=8))                # whole layers
    .layers(range(10, 20), experts=Q4NXFormat(rate=3))     # one part of some layers
    .override(T.layers([12]).experts([3, 17]), Q4NXFormat(rate=3.5))
    .override(T.layers([30, 31]).experts().proj("down"), MCGFormat(rate=4))
)
```

The more specific setting wins, in this order:

1. `.override()`
2. `.layers()`
3. A named part
4. The base recipe

Within one level, a target that lies wholly inside another wins. Two targets that
only partly overlap and disagree fail. The order of the calls never matters.

- `.layers()` takes zero-based layer indexes, a range, or a selector such as
  `T(produces="compressed_kv")`. It accepts the same part names as the mix.
- A recipe for whole layers does not touch parts set to `KEEP`. Name the part to
  quantize it in those layers: `.layers([5], router=MCGFormat(rate=8))`.
- An `.override()` that hits a `KEEP` part fails and names the part.
- An expert whose projections use different codebooks or rates loses the grouped
  expert kernels. The preview says so.

### Targets follow the module tree

A target reads from the outside in, like a module path:

| Target | Example path |
| --- | --- |
| `T.layers([12])` | `layers.12.*` |
| `T.layers([12]).experts([3, 17])` | `layers.12.mlp.experts.{3,17}.*` |
| `T.layers([12]).experts([3, 17]).proj("down")` | `layers.12.mlp.experts.{3,17}.down` |
| `T.layers([12]).shared_experts().proj("down")` | `layers.12.mlp.shared_experts.down` |
| `T.layers([14]).attn().proj("out")` | `layers.14.self_attn.out` |
| `T(path="layers.14.self_attn.out")` | Exactly that module |

Stop at any step to select everything below it. The
[selector contract](quantization-composition-targeting.md#3-selectors) lists every
step and filter.

### Shorthand

Files and quick scripts can use strings instead of typed values:

| Shorthand | Typed value |
| --- | --- |
| `"exl3:q4nx@2.5"` | `Q4NXFormat(rate=2.5)` |
| `"gptq:int4"` | `GPTQConfig(IntFormat(bits=4))` |
| `"gguf:q4_k"` | `GGMLFormat(qtype="q4_k")` |
| `"keep"` | `KEEP` |

A string selects a method, a format and, where the format has one, a rate. It
cannot carry any other setting, so the shorthand never grows into a second
configuration language. `RecipeMix` and authoring files parse it. Method configs
and `Rules` take typed values only.

## 2. Changing a mix

A mix is immutable. `but()` returns a copy with some parts replaced, and
`without()` returns a copy with some parts removed:

```python
for_amd = mix.but(experts=R4NXFormat(rate=2.5))
smaller = mix.but(MCGFormat(rate=3), shared_experts=Mul1Format(rate=2.5))
drafter = mix.without("shared_experts")
```

- A part is replaced as a whole. Fields are never merged, so an old solver
  setting cannot survive next to a new codebook.
- `but()` keeps the mix's layer settings and overrides. The preview lists them,
  so a remaining `q4nx` layer setting in `for_amd` is visible.
- `without()` also accepts a target. It removes the overrides and solver settings
  written for exactly that target, so they can be set again.
- A mix can be used by several components. The main model owns a shared head, so a
  mix with `lm_head=` needs `without("lm_head")` before a drafter can use it.
- A part value may be a `Recipe` with extensions, such as
  `Recipe(GPTQConfig(IntFormat(bits=4))).use(EoRA(rank=32))`.
- Parts may use different methods. The
  [one-pass rules](quantization-composition-targeting.md#2-four-ways-to-compose)
  still decide whether those methods can share a pass.

## 3. Part names

A part is a name for a target. Names follow the
[modeling vocabulary](../MODELING_VOCABULARY.md):

| Part | Target |
| --- | --- |
| `attn` | `T.attn()`: `self_attn` and `cross_attn` |
| `attn_out` | `T.attn().proj("out")` |
| `mlp` | `T.mlp()`, including any experts below it |
| `experts` | `T.experts()`: the routed experts |
| `shared_experts` | `T.shared_experts()` |
| `router` | `T.router()` |
| `lm_head` | `T.lm_head()` |
| `token_embedding` | `T.token_embedding()` |

An adapter can register more. V4.1 would add `kv_compressor` for
`T(produces="compressed_kv")`. An unknown name fails and lists the names this
model supports.

Rules for resolving parts:

- **Narrower wins.** With `mlp=` and `experts=`, experts use the second. Argument
  order never matters.
- **Partial overlap fails** unless both parts request the same recipe.
- **Naming a part selects it** when the component target is `Target.AUTO`. This
  is how `lm_head=` quantizes a head that is not selected by default. Layer settings
  and overrides do the same. With an explicit component target, anything outside it
  fails instead of widening it.
- **`KEEP` needs only an existing part.** Keeping a router that was never selected
  is valid.
- **A target that matches nothing fails.** So does a layer or expert index that
  does not exist, and an `lm_head` that is tied to the embeddings. The error says
  why and suggests a fix.

### Lowering to `Rules`

A mix compiles to one base recipe and a set of rules that never overlap. The
compiler subtracts the more specific target from the wider one:

```python
RecipeMix(
    GPTQConfig(IntFormat(bits=4)),
    attn=GPTQConfig(IntFormat(bits=8)),
    attn_out=MCGFormat(rate=5),
)

# lowers to the base recipe GPTQConfig(IntFormat(bits=4)) and:
Rules().override(
    T.attn() - T.attn().proj("out"),
    Recipe(GPTQConfig(IntFormat(bits=8))),
).override(T.attn().proj("out"), Recipe(EXL3Config(MCGFormat(rate=5))))
```

Layer settings and overrides lower the same way, and `KEEP` lowers to
`Rules.preserve`. `rules=` remains available for generated plans. It beats
everything in the mix except `KEEP`. Hand-written code should need only the mix.

## 4. Presets

A preset is a registered mix with a name and a version:

```python
mix = RecipeMix.preset("vendor/moe-small@1").but(lm_head=MCGFormat(rate=8))
```

- It expands to an ordinary mix that can be printed, changed and saved. The saved
  recipe holds the expansion, plus the preset name as provenance. A later version
  of a preset cannot change an existing recipe.
- Its parts are optional: a preset for MoE models reports `shared_experts` as
  skipped on a model without them. A part set with `but()` is no longer optional.
- It never depends on the machine that runs it. `q4nx` and `r4nx` produce
  different weights, so choosing between them is a recipe decision. If a preset
  is meant for one GPU family, its name says so.
- It ships only with published quality and size measurements on named models.

This proposal defines no built-in presets, because none have been measured.

## 5. Seeing what will run

`mix.explain()` prints the recipes without a model. `job.Compile().explain()` adds
what each part matches. For the part mix in section 1 on DeepSeek V4.1 Flash:

```text
part               weights  recipe            tile solver    scale search
(everything else)      127  exl3 mcg 4        viterbi        viterbi
attn_out                80  exl3 3inst 5      viterbi        viterbi
shared_experts         120  exl3 mul1 3.5     viterbi        viterbi
experts             46,080  exl3 q4nx 2.5     beam 128       beam 16
lm_head                  1  exl3 mcg 6        viterbi        viterbi
router                  40  keep

Solver settings: all automatic. Needs: NVIDIA GPU (q4nx quantization).
```

Counts come from the released index. They assume `Target.AUTO` selects attention
projections, KV compressors, and shared and routed experts. V4.1's definition must
first mark `wo_a` and `wo_b` as `out` projections.

Errors state what was wrong and what to write instead:

| Input | Error |
| --- | --- |
| `MCGFormat(rate=2.5)` | `MCGFormat: rate 2.5 is not available; choose 1, 2, 3, 4, 5, 6, 7, 8` |
| `"exl3:q5nx@4"` | `unknown EXL3 codebook 'q5nx'; choose 3inst, mcg, mul1, q4nx, r4nx` |
| `MCGFormat` with `Q4NXBeamSolverConfig` | `Q4NXBeamSolverConfig cannot encode MCGFormat(rate=4); use ViterbiTileSolverConfig or omit it` |
| `routed_experts=KEEP` | `unknown part 'routed_experts'; this model has attn, attn_out, experts, ..., shared_experts` |
| `T.proj("down").layers([30])` | `.layers() must come before .proj(); targets follow the module tree` |
| `.layers(range(10, 20), experts=a)` and `.layers(range(15, 25), experts=b)` | `layers 10-19 > experts and layers 15-24 > experts overlap on 5,760 modules and disagree` |
| `q4nx` on an AMD machine | `q4nx quantization needs an NVIDIA GPU; r4nx runs on both, but produces different weights` |

The last one is raised during compilation. The compiler never swaps codebooks.

## 6. Files

A part in an authoring file is either a shorthand string or a full recipe. Layer
settings and overrides are lists:

```yaml
schema: gptqmodel.quantize/v1
model: {binding: model}
components:
  - scope: language
    recipe:
      base: exl3:mcg@4
      defaults: {exl3: {solver: {type: ldlq, damping: 0.05}}}
      parts:
        attn_out: exl3:3inst@5
        experts: exl3:q4nx@2.5
        shared_experts:
          method: exl3
          weights:
            type: trellis
            format: {type: mul1, rate: 3.5}
            scale_solver: {type: golden_section, tol: 0.005}
        router: keep
      layers:
        - layers: {start: 10, stop: 20}
          parts: {experts: exl3:q4nx@3}
      overrides:
        - target: {layers: [12], experts: [3, 17]}
          recipe: exl3:q4nx@3.5
        - target: {layers: [30, 31], experts: all, proj: down}
          recipe: exl3:mcg@4
    use: [{dataset: {binding: texts}}]
```

GPT-QModel always writes the expanded, typed form with resolved solvers, never
the shorthand. A change to a default therefore cannot change a saved recipe.

## 7. Alternatives not chosen

| Alternative | Why not |
| --- | --- |
| Regular expressions in a dictionary, as `dynamic` works today | Tied to one model's names, and the result depends on entry order. Still importable. |
| Merge part settings into the base recipe | A solver setting for one codebook could leak into another. |
| Choose the codebook from the current GPU | The same script would produce different weights on different machines. |
| Put solver settings in the shorthand | It would become a second configuration language with its own rules. |
| One `codebook="..."` string and a shared options bag | Invalid pairs would surface in the kernel, or be ignored. |

## 8. Acceptance criteria

Proposed checks, not test results.

| ID | Check |
| --- | --- |
| RM1 | Shorthand, typed Python and file forms of one mix compile to the same recipe identity. |
| RM2 | The order of parts, layer settings and overrides never changes the result. Nested targets resolve to the inner one; partial overlaps that disagree fail. |
| RM3 | A lowered mix contains disjoint rules. `rules=` overrides everything in the mix except `KEEP`. |
| RM4 | `but()` replaces whole parts and leaves the original unchanged. No field of a replaced recipe survives. |
| RM5 | Naming a part extends `Target.AUTO` only. Explicit targets are never widened. |
| RM6 | Unknown parts, empty parts, tied heads and unavailable rates fail with a usable alternative. Preset parts are reported as skipped instead. |
| RM7 | Every codebook and rate resolves to a tile solver and a scale-search solver that accept it. Every other pair fails at construction. |
| RM8 | Saved recipes hold the expansion. Changing a default or a preset version does not change them. |
| RM9 | Codebook choice never depends on the local GPU. An unsupported device fails before data is read. |
| RM10 | One mix resolves on models with different module names through their adapters, without edits. |
| RM11 | An override beats a layer setting, which beats a part, which beats the base. Whole-layer recipes leave `KEEP` parts alone. |
| RM12 | Layer, expert and projection targets select the same modules as their explicit path lists. Missing indexes fail. Steps out of tree order fail with the corrected order. |
| RM13 | `defaults=` reaches every bare format, including those in layer settings and overrides, and no full config. A default that a codebook cannot use fails and names the part. |
| RM14 | Step, part and projection names come from the modeling vocabulary. `attn` and `proj` are the only names that exist only for targeting. |
