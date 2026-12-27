<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Recipe mixes: short to write, fully typed underneath

**Status:** revision 0.16 design proposal, 2026-12-27. Nothing here is
implemented.

A model may need five codebooks, three solvers and a different rate per kind of
layer. The typed configuration can express that, but only an expert would want to
write it. This document adds a short form for everyday use. It adds no second
configuration system: every short form becomes the same typed objects before
planning, and the preview and saved recipe show the full result.

The [typed configuration](quantization-config-design.md#trellis-formats-and-tile-solvers)
defines the formats and solvers. The
[composition contract](quantization-composition-targeting.md) defines selectors
and passes.

## 1. Three levels

| You want | You write |
| --- | --- |
| One format for the whole model | A method and a format |
| Different formats for different parts | A `RecipeMix` with named parts |
| Control over solvers or exact modules | The same objects with solver settings, plus `rules=` |

Moving up a level never means rewriting the level below.

### One format

```python
job = Quantize(Language(EXL3Config(MCGFormat(rate=4))).Use(texts), model=model)
```

A format may be passed where the method expects `weights`. The method wraps it in
its default partition, so `EXL3Config(MCGFormat(rate=4))` equals
`EXL3Config(weights=TrellisWeights(format=MCGFormat(rate=4)))`. `GPTQConfig(IntFormat(bits=4))`
works the same way. A format whose method has no default partition is rejected,
and the error names the weights class to use.

### Different formats for different parts

```python
mix = RecipeMix(
    "exl3:mcg@4",                       # everything not named below
    attention_output="exl3:3inst@5",
    shared_experts="exl3:mul1@3.5",
    routed_experts="exl3:q4nx@2.5",
    lm_head="exl3:mcg@6",
    router="keep",
)
job = Quantize(Language(mix).Use(texts), model=model)
```

No solver is named, because each codebook has a default one. No path or regular
expression is needed, because part names come from the model's adapter.

The strings are shorthand for typed values, and the two can be mixed freely:

| Shorthand | Typed value |
| --- | --- |
| `"exl3:q4nx@2.5"` | `EXL3Config(Q4NXFormat(rate=2.5))` |
| `"gptq:int4"` | `GPTQConfig(IntFormat(bits=4))` |
| `"gguf:q4_k"` | `GGUFConfig(GGMLFormat(qtype="q4_k"))` |
| `"keep"` | `KEEP` |

A string selects a method, a format and, where the format has one, a rate. It
cannot carry any other setting, so the shorthand never grows into a second
configuration language. `RecipeMix` and authoring files parse it. Method configs
and `Rules` take typed values only.

### Full control

```python
solver = LDLQSolverConfig(damping=0.05)     # shared by both recipes below

tuned = mix.but(
    routed_experts=EXL3Config(Q4NXFormat(rate=2.5), solver=solver),
    shared_experts=EXL3Config(Mul1Format(rate=3.5), solver=solver),
)
job = Quantize(
    Language(
        tuned,
        rules=Rules().override(
            DynamicModuleTargeting().experts(type="routed").last(10, per="moe_layer", order_by="expert_id"),
            Recipe(EXL3Config(Q4NXFormat(rate=3.5), solver=solver)),
        ),
    ).Use(texts),
    model=model,
)
```

One solver value serves both codebooks. It leaves its tile solver automatic, so
each recipe still gets the solver its codebook needs. Shared settings are
ordinary Python variables; there is no inheritance between recipes.

## 2. Changing a mix

A mix is immutable. `but()` returns a copy with some parts replaced, and
`without()` returns a copy with some parts removed:

```python
for_amd = mix.but(routed_experts="exl3:r4nx@2.5")
smaller = mix.but("exl3:mcg@3", lm_head="exl3:mcg@5")
drafter = mix.without("lm_head")
```

- A part is replaced as a whole. Fields are never merged, so an old solver
  setting cannot survive next to a new codebook.
- A mix can be used by several components. The drafter needs `without("lm_head")`
  because the main model owns the shared head.
- A part value may be a `Recipe` with extensions, such as
  `Recipe(GPTQConfig(IntFormat(bits=4))).use(EoRA(rank=32))`.
- Parts may use different methods. The
  [one-pass rules](quantization-composition-targeting.md#2-four-ways-to-compose)
  still decide whether those methods can share a pass.

## 3. Part names

A part is a name for a selector. These names are standard:

| Part | Selector |
| --- | --- |
| `attention` | `T(role="attention_projection")` |
| `attention_output` | `T(projection="o")` |
| `mlp` | `T(role="mlp_projection")`, which excludes experts |
| `routed_experts` | `T().experts(type="routed")` |
| `shared_experts` | `T().experts(type="shared")` |
| `router` | `T(role="router")` |
| `lm_head` | `T(role="lm_head")` |
| `embeddings` | `T(role="token_embedding")` |

An adapter can register more. V4.1 would add `kv_compressor` for
`T(produces="compressed_kv")`. An unknown name fails and lists the names this
model supports. Anything without a name uses a selector in `rules=`.

Rules for resolving parts:

- **Narrower wins.** If one part lies wholly inside another, the inner part keeps
  its own recipe. With `attention=` and `attention_output=`, output projections
  use the second. Argument order never matters.
- **Partial overlap fails** unless both parts request the same recipe.
- **Naming a part selects it** when the component target is `Target.AUTO`. This
  is how `lm_head=` quantizes a head that is not selected by default. With an
  explicit target, a part outside it fails instead of widening it.
- **`KEEP` needs only an existing part.** Keeping a router that was never selected
  is valid. `KEEP` lowers to `Rules.preserve`, so it also blocks coupled writes.
- **A part that matches nothing fails.** So does an `lm_head` that is tied to the
  embeddings. The error says why and suggests `without()`.

### Lowering to `Rules`

A mix compiles to one base recipe and one rule per part. For nested parts, the
compiler subtracts the inner selector from the outer one:

```python
T = DynamicModuleTargeting

RecipeMix("gptq:int4", attention="gptq:int8", attention_output="exl3:mcg@5")

# lowers to the base recipe GPTQConfig(IntFormat(bits=4)) and:
Rules().override(
    T(role="attention_projection") - T(projection="o"),
    Recipe(GPTQConfig(IntFormat(bits=8))),
).override(T(projection="o"), Recipe(EXL3Config(MCGFormat(rate=5))))
```

The rules never overlap, so mixes introduce no new precedence. They sit in the
base-recipe tier: an explicit `rules=` override beats a part, as it beats a plain
base recipe. Overriding a part set to `KEEP` fails and suggests `but()`.

## 4. Presets

A preset is a registered mix with a name and a version:

```python
mix = RecipeMix.preset("vendor/moe-small@1").but(lm_head="exl3:mcg@8")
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
what each part matches. For the mix in section 1 on DeepSeek V4.1 Flash:

```text
part               weights  recipe            tile solver    scale search
(everything else)      127  exl3 mcg 4        viterbi        viterbi
attention_output        80  exl3 3inst 5      viterbi        viterbi
shared_experts         120  exl3 mul1 3.5     viterbi        viterbi
routed_experts      46,080  exl3 q4nx 2.5     beam 128       beam 16
lm_head                  1  exl3 mcg 6        viterbi        viterbi
router                  40  keep

Solver settings: all automatic. Needs: NVIDIA GPU (q4nx quantization).
```

Counts come from the released index. They assume `Target.AUTO` selects attention
projections, KV compressors, and shared and routed experts.

Errors state what was wrong and what to write instead:

| Input | Error |
| --- | --- |
| `"exl3:mcg@2.5"` | `MCGFormat: rate 2.5 is not available; choose 1, 2, 3, 4, 5, 6, 7, 8` |
| `"exl3:q5nx@4"` | `unknown EXL3 codebook 'q5nx'; choose 3inst, mcg, mul1, q4nx, r4nx` |
| `MCGFormat` with `Q4NXBeamSolverConfig` | `Q4NXBeamSolverConfig cannot encode MCGFormat(rate=4); use ViterbiTileSolverConfig or omit it` |
| `experts="keep"` | `unknown part 'experts'; this model has attention, ..., routed_experts, router, shared_experts` |
| `q4nx` on an AMD machine | `q4nx quantization needs an NVIDIA GPU; r4nx runs on both, but produces different weights` |

The last one is raised during compilation. The compiler never swaps codebooks.

## 6. Files

Authoring files accept the same two forms:

```yaml
schema: gptqmodel.quantize/v1
model: {binding: model}
components:
  - scope: language
    recipe:
      base: exl3:mcg@4
      parts:
        attention_output: exl3:3inst@5
        shared_experts: exl3:mul1@3.5
        routed_experts: exl3:q4nx@2.5
        lm_head: exl3:mcg@6
        router: keep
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
| RM2 | Part order never changes the result. Nested parts resolve to the inner one; partial overlaps fail. |
| RM3 | A lowered mix contains disjoint rules. `rules=` overrides a part and cannot override `KEEP`. |
| RM4 | `but()` replaces whole parts and leaves the original unchanged. No field of a replaced recipe survives. |
| RM5 | Naming a part extends `Target.AUTO` only. Explicit targets are never widened. |
| RM6 | Unknown parts, empty parts, tied heads and unavailable rates fail with a usable alternative. Preset parts are reported as skipped instead. |
| RM7 | Every codebook and rate resolves to a tile solver and a scale-search solver that accept it. Every other pair fails at construction. |
| RM8 | Saved recipes hold the expansion. Changing a default or a preset version does not change them. |
| RM9 | Codebook choice never depends on the local GPU. An unsupported device fails before data is read. |
| RM10 | One mix resolves on models with different module names through their adapters, without edits. |
