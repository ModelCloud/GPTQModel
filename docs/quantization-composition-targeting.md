<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Composition and targeting for multi-model checkpoints

**Status:** revision 0.17 design proposal, 2026-12-27. Nothing here is
implemented by this PR, and no model was quantized for it.
This document extends the [composer](quantization-composer-api.md) and the
[targeting contract](quantization-plan-api.md#5-automatic-mapped-targets-and-dynamic-module-selection).

One checkpoint can now hold several models: a main decoder, a draft (MTP) model
and a vision tower. The main decoder can mix several attention types, share
state between distant layers, and run some layers more than once per token.
Revision 0.14 could name components and experts, but it had no way to:

- quantize a draft model, or say what it is calibrated on
- select modules by attention type or by the state they write
- give several recipes to one component inside a single calibration pass
- describe layers that run several times per token

This document adds those four things. It introduces one scope (`Draft`), one
recipe extension (`InvocationPolicy`), one composer argument (`rules=`), and
more filters on the existing `DynamicModuleTargeting`.

## 1. What released checkpoints require

Read from released configuration files, safetensors indexes and headers. No
weights were loaded.

| Checkpoint | Models inside | Structure the API must express |
| --- | --- | --- |
| [DeepSeek V4.1 Flash][ds] | Main (40 layers), draft (`mtp.*`, 3 blocks), vision (32 blocks) plus aligner | Four attention behaviours in one stack (section 4), Engram tables at layers 1 and 14, FP4 experts, FP8 projections and dense tensors in one component |
| [Qwen4-35B-A3B][qwen4] | Main (40 layers), draft (`mtp.*`, 1 layer), vision (27 blocks) | 30 recurrent (Gated DeltaNet) layers and 10 attention layers with an indexer, multiple residual streams, n-gram memory in the second layer, experts fused into two tensors per layer |
| [Inkling 2 Mini][ink-mini] | Main (24 layers), draft (separate `mtp.safetensors`, 3 layers), vision (23 blocks) | Layers 6-17 run three times per token, gates that only run from the second pass on, a residual bank read across layers, NVFP4-family expert source |
| [Inkling 2 Small][ink-small] | Main (48 layers), draft (separate `mtp.safetensors`, 5 layers), vision | Same family without a loop |

## 2. Four ways to compose

Each level answers a different question. Only the first two existed in 0.14.

| Need | Spelling | What runs |
| --- | --- | --- |
| Finish one component before the next | `Quantize(Vision(...), Language(...), Draft(...))` | Separate programs, in argument order. |
| Overlap independent components | `Quantize(Parallel(Vision(...), Audio(...)))` | Concurrent programs, joined before the next item. |
| Several recipes in one component, **one pass** | `Language(base, rules=Rules().override(selector, Recipe(...)))` | One dependency-ordered traversal. Each region runs the program of the recipe that owns each module. |
| Several recipes in one component, **separate passes** | `Quantize(Language(a, target=x, name="attention"), Language(b, target=y, name="experts"))` | The second pass observes the installed result of the first. |

For the third row, a [recipe mix](quantization-recipe-mixes.md) is the short form:
`Language(RecipeMix(base, experts=...))` names common parts without writing
selectors.

The last two are different numerical experiments. In one pass, an expert in
layer 3 is fitted before attention in layer 30 has changed. In two passes, all
selected attention is final before any expert is observed. The preview must name
which one was requested; the compiler never turns one into the other.

Rules for both forms:

- Two declarations with the same scope need distinct `name=` values and disjoint
  writes. Overlapping writes fail at compilation. Replacing an earlier result
  needs an explicit `source=`.
- `rules=` accepts the existing [`Rules`](quantization-plan-api.md#5-automatic-mapped-targets-and-dynamic-module-selection)
  value on `Language`, `Vision`, `Draft` and registered scopes, with the same
  priority and preservation semantics as `QuantizeComponent(rules=...)`.
- An override may change the method, not only the bit width. A mixed-method pass
  is legal only if every recipe can consume the pass's observation policy. A
  recipe that needs a different policy fails with a suggestion to use two passes.
- An override cannot split a group that a method must solve together, such as an
  AWQ scale group. It fails and names the group.
- Data requirements are the union over the recipes that own at least one module.
  A data-free override does not remove the calibration needs of the base recipe.

### Fused containers

Qwen4 stores all experts of a layer in two tensors, `gate_up_proj` and
`down_proj`. The [re-fusion contract](../contracts/model/refusion.md) lets a
container be rebuilt only from its own untouched payload, never from newly
quantized modules. A layer with any newly quantized expert is therefore saved per
module and loses its packed declaration, even when every expert uses the same
recipe. Unselected experts keep their original payload. If the requested export
layout requires the fused form, compilation fails. The numerical fit is never
changed to make a merge possible.

V4.1 Flash already stores each expert separately, so this does not apply to it.

### Sharing one traversal between components

A later component may read activations recorded during an earlier component's
pass, so several models can be calibrated from one traversal. This is allowed
only when the recorded value equals what a separate pass would produce: same
installed producer revisions, same samples and positions, same masks and
precision. For example, V4.1's draft model reads the hidden states entering main
layers 37, 38 and 39. In a progressive main pass, the input to layer 37 is
recorded after layers 0-36 are final, so it can serve the draft model directly.
A capture taken from the unquantized source cannot.

The compiler decides this and reports it in the preview. There is no public
switch, because it must not change results.

## 3. Selectors

`DynamicModuleTargeting` keeps its name and immutability. `T` abbreviates it in
the examples. Two kinds of selection combine.

**Steps** follow the module tree from the outside in. Names come from the
[modeling vocabulary](../MODELING_VOCABULARY.md):

| Step | Selects |
| --- | --- |
| `.layers(ids)` | Physical layers by zero-based index, or layers that contain a match for a selector |
| `.attn()` | Attention blocks. `.self_attn()` and `.cross_attn()` select one kind |
| `.mlp()` | Feed-forward blocks, including experts below them |
| `.experts(ids)` | Routed experts: all of them, or the given expert IDs |
| `.shared_experts()`, `.router()` | The other MoE parts |
| `.lm_head()`, `.token_embedding()` | Model endpoints |
| `.proj(name)` | A projection by role: `q`, `k`, `v`, `out`, `gate`, `up`, `down`, or a fused name such as `fused_qkv` |

`T.layers([30, 31]).experts().proj("down")` reads like the path it selects. Steps
may be skipped but not reversed: `T.proj("down").layers([30])` fails and shows the
correct order. `attn` and `proj` are the only step names that are not module names.
`attn` covers `self_attn` and `cross_attn`, which stay separate modules.
`.proj()` matches the role a model definition declares, so `down` finds `w2` in
V4.1. V4.1's definition does not yet mark `wo_a` and `wo_b` as `out`.

**Filters** select by properties that have no place in the tree:

| Filter | Selects | Example |
| --- | --- | --- |
| `component=` | Existing owner filter | `T(component="vision")` |
| `role=` | Adapter-registered roles that have no step below | `T(role="hyper_connection")` |
| `path=` | One exact canonical module path | `T(path="layers.14.self_attn.out")` |
| `layer_kind=` | Layers by behaviour | `T(layer_kind="linear_attention")` |
| `produces=` | Operators that write a named state resource | `T(produces="compressed_kv")` |
| `consumes=` | Operators that read a named state resource | `T(consumes="residual_bank")` |
| `loop=` | Owners inside a named loop | `T(loop="core")` |
| `source_format=` | Owners by their stored representation | `T(source_format="fp4")` |
| `where=` | Adapter-registered axes, with namespaced keys | `T(where={"vendor/axis": "value"})` |

Filters in one selector intersect. A tuple is a union within that filter:
`role=("message_gate", "hyper_connection")`. Selectors combine as sets with `|`, `&` and
`-`. Steps, `.last()` and `.dense()` apply to the set on their left:

```python
T = DynamicModuleTargeting

# Attention projections of every layer that writes shared KV.
kv_writer_attention = T.layers(T(produces="compressed_kv")).attn()

# All dense attention work except the indexers.
attention = T.attn() - T(produces="attention_index")
```

`produces=` and `consumes=` use the same `StateResource` edges that order
execution. A new kind of shared memory therefore becomes selectable as soon as
its adapter declares the resource, without a new filter.

### Names come from behaviour, not from configuration strings

Qwen4's configuration calls its attention layers `full_attention`, although each
one owns an indexer that selects entries. The adapter must report the kind as
`indexed_attention`. Copying configuration strings would make one selector mean
different things on different models.

### Missing modules

Mixed stacks make absence normal, so a missing module needs three outcomes:

| Situation | Result |
| --- | --- |
| The layer's declared topology does not include the operator. V4.1 layer 20 has a compressor without `wgate`, because its ratio is 1. | Not a miss. The preview lists the layers that matched. |
| The topology declares the operator, but the checkpoint lacks its tensors | Compilation fails and names the layer and operator. |
| The checkpoint has tensors that no adapter declares | Reported by `inspect()` as unmapped and never written. |

A selector that matches nothing anywhere still fails, as in 0.14. This replaces
a model-wide tolerance flag such as today's `layer_modules_strict=False`, which
cannot tell the first case from the second.

### Selectors never mean "this pass only"

A looped layer has one set of weights, so `loop=` selects owners. Choosing which
passes contribute observations is a calibration decision and belongs to
`InvocationPolicy` (section 6). `.layers([...])` always takes physical indexes.

## 4. Mixed attention in one stack

V4.1's released schedule gives its main layers four different attention
behaviours:

| Layers | Behaviour | Writes | Reads |
| --- | --- | --- | --- |
| 0, 1 | Sliding window only | Own window | Own window |
| 2, 8, 14, 20 | KV source and index source | `compressed_kv`, `attention_index` | Own window and the state it wrote |
| 24, 28, 32, 36 | Index source only | `attention_index` | KV from layer 20 |
| The other 30 layers | Consumer | Nothing shared | KV and index from the nearest earlier source |

Layer 20 also writes `index_candidates`, which limits what the index sources at
24, 28, 32 and 36 may select. These edges give the ordering rules:

1. Fit and install a source layer's writers before observing its consumers.
2. Regenerate the shared state with the installed writers, at deployment
   precision, including V4.1's FP4 rounding of keys and compressed values.
3. If a writer changes again, all its consumers are stale, however far away.
   Refitting layer 20's compressor invalidates layers 20-39.
4. Changing an indexer changes *which* entries are read. Replay must use the
   candidate's own selections, never those recorded from the source model.

A default for V4.1 could preserve routers and indexers, and give shared-KV
writers more bits because their error reaches every consumer. That is a
hypothesis to measure, not a recommendation from this PR.

V4.1's `wo_a` is a grouped projection with 8 groups. A method must state that it
supports grouped weights and solve each group on its own inputs. Treating `wo_a`
as an ordinary linear layer would use the wrong input statistics.

## 5. Draft models

`Draft(...)` is a built-in scope for speculative decoders: MTP blocks, DSpark
heads and similar. It selects only weights the drafter owns.

| Checkpoint | Where the drafter is stored | What it reads from main |
| --- | --- | --- |
| V4.1 Flash | `mtp.*` in the main index | Hidden states entering layers 37, 38 and 39; shares main `embed` and `head` |
| Qwen4-35B-A3B | `mtp.*` in the main index | Main hidden state and embedding; no embedding or head of its own |
| Inkling 2 | `mtp.safetensors`, **not listed in the index**; keys such as `layers.0.*` | Four taps (Mini) or eight taps (Small); the file has no main embedding or output head |
| GLM-5.3 | Appended as [layer 45 of the main layer list](glm-integrated-mtp.md) | Main hidden state and embedding |

Required behaviour:

1. **Discovery covers every weight file.** The adapter declares files outside the
   index. If the configuration announces a draft model but its weights are
   absent, `inspect()` says so and `Draft` fails. Saving never drops a drafter
   silently.
2. **Canonical IDs include the component.** Inkling 2's draft `layers.0` and its
   main layer 0 are different owners. A drafter stored inside the main layer list
   is still selected by `Draft`, not `Language`.
3. **Shared tensors have one owner.** Embeddings and heads used by both models
   belong to the main model's endpoint group. `Draft` cannot select them.
   Quantizing the main head changes draft logits, and the preview says so.
4. **The adapter runs the drafter.** An ordinary forward does not execute it.
   V4.1 seeds draft windows from accepted main features, then evaluates a block
   of noise tokens. The adapter declares this route, which positions become draft
   starts, and how they are weighted. Users supply ordinary text data.
5. **Draft calibration depends on main.** By default the taps come from the
   installed main revision, so list `Draft` after `Language`. The reverse order
   is legal; it records that the drafter's context changed, as text-first vision
   ordering already does.
6. **Its quality is measured separately.** When the runtime verifies draft tokens
   against main, a worse drafter lowers acceptance and speed, not output quality.
   Report acceptance length after saving. Main-model perplexity says nothing
   about the drafter.

`MoE(...)` settings on the enclosing `Quantize` do not reach draft experts. Use
`Draft(...).MoE(...)`; V4.1 drafts have 128 experts with top-3 routing, against
384 and top-6 in main.

## 6. Looped layers

A **visit** is one execution of a layer in one forward. Inkling 2 Mini has 24
physical layers. Layers 0-5 run once, 6-17 run three times and 18-23 run once,
giving 48 visits.

### Layer indexes and visit indexes

Inkling 2 Mini's draft configuration lists `target_layer_ids: [5, 23, 41, 48]`,
which cannot be physical indexes for 24 layers. Read as zero-based visits, 5 is
the end of the first six layers, 23 falls in the second pass, 41 is the end of
the third pass, and 48 is the output after the last visit. Inkling 2 Small runs
its 48 layers once, and its list also ends in 48, which supports this reading.
It remains an inference: the configuration does not document the numbering.

Ordinary layer indexes are not uniform either. V4.1's `engram_layer_ids: [1, 14]`
match tensors stored under `layers.1` and `layers.14`. Qwen4's
`ple_layer_ids: [2]` matches tensors stored under `layers.1`, so it counts from
one.

Adapters must therefore declare the coordinates of every index they import and
convert it to `(layer, pass)`. An index outside the declared range fails. It is
never clamped or wrapped.

### Observation policy

```python
looped = Language(GPTQConfig()).Use(
    text_data,
    InvocationPolicy(passes="all", weights=None, refresh="core", sweeps=1),
)
```

| Field | Default | Meaning |
| --- | --- | --- |
| `passes` | `"all"` | Passes that contribute observations, or a tuple of zero-based pass indexes. |
| `weights` | `None` | Optional weight per selected pass. `None` counts every valid observation equally. |
| `refresh` | `"core"` | `"core"` observes all passes once, before the loop's first layer is fitted, then fits its layers from those observations. `"layer"` runs the loop again after each layer is installed. |
| `sweeps` | `1` | Number of times the whole loop may be fitted. Later sweeps start from the declared weight source, not from quantized weights. |

These settings change the result, so they are part of the recipe and its
provenance. A method that cannot combine passes this way rejects the policy.

`refresh` exists because a loop has no perfect order. In pass 2, layer 6 depends
on what layers 6-17 produced in pass 1, so its input is not final until the whole
loop is. `"core"` accepts slightly old inputs for one extra replay of the loop.
`"layer"` is closer to deployment but replays the loop once per layer, 12 times
for Inkling 2 Mini. After either, the loop runs once with its installed weights
before anything downstream is observed.

Other rules:

- **One representation per layer.** No setting creates different weights per pass.
- **Coverage is counted per pass.** Inkling 2's message gates do not run in the
  first pass. With `passes=(0,)` they have no observations, and the run fails or
  uses the method's declared fallback.
- **State includes the pass.** Each pass has its own KV cache entries, and pass 2
  reads messages from pass 1. State identity is
  `(resource, writer, layer, pass, revision, sample)`.
- **The pass count may vary.** A configuration can allow a data-dependent number
  of passes. The adapter declares a finite maximum, and coverage counts the passes
  that actually ran.

### Loops combined with shared KV and sparse attention

No inspected checkpoint combines a loop with V4.1-style shared state, but the
contract must not block it. If a KV source sits inside a loop, it writes a new
version in every pass:

```mermaid
flowchart LR
    P[Layers before the loop] --> S1
    subgraph Pass1[Pass 1]
        S1[KV and index source] --> C1[Consumers]
    end
    subgraph Pass2[Pass 2, same weights]
        S2[KV and index source] --> C2[Consumers]
    end
    C1 -->|messages| S2
    C2 --> A[Layers after the loop]
    S2 -->|state of the declared pass| A
    C2 --> D[Draft tap at a declared visit]
```

- Every read declares which pass it uses: the same pass, the previous pass, or
  the final pass. An undeclared read fails; "most recent" is not a default.
- Refitting the source makes every pass of its state stale, plus all consumers in
  and after the loop, and any draft tap downstream.
- Selections made by an indexer in pass 1 cannot be reused in pass 2 unless the
  architecture itself does so.

## 7. Worked examples

These are proposed API sketches. Bit widths are illustrative. The full
three-model V4.1 example is in the
[DeepSeek V4.1 Flash document](quantization-example-deepseek-v4.1-flash.md#three-model-variant).

### Qwen4: recurrent and indexed layers with fused experts

```python
T = DynamicModuleTargeting
int8 = GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8), size=128))
int4 = GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4), size=128))

job = Quantize(
    # Vision MLP width 4304 is not a multiple of 128, so use full-row scales.
    Vision(GPTQConfig(weights=ChannelWeights(format=IntFormat(bits=8)))).Use(images),
    Language(
        int4,
        rules=(
            Rules()
            .preserve(T.router() | T(role=("conditional_memory", "hyper_connection")))
            .preserve(T(produces="attention_index"))
            .override(T(produces="recurrent_state"), Recipe(int8))
        ),
    ).Use(texts),
    Draft(int8).Use(texts),
    model=model,
)
```

The quantized experts are saved per module, as section 2 explains. Quantized
recurrent state is separate from quantized weights: runtime state
settings such as [LeapQuant](leapquant.md) stay in the inference configuration.

### Inkling 2 Mini: a loop with a separate draft file

```python
job = Quantize(
    Language(
        int4,
        source=source.dequantized(),
        rules=(
            Rules()
            .preserve(T.router() | T(role="message_gate") | T(consumes="residual_bank"))
            .override(T(loop="core").attn(), Recipe(int8))
        ),
    ).Use(texts, InvocationPolicy(passes="all", refresh="core")),
    Draft(int8).Use(texts),
    model=model,
)
```

Giving the loop more bits is a testable guess: its errors are applied three times
per token.

### Different methods in one pass

```python
Language(
    int4,
    source=source.dequantized(),
    rules=Rules().override(
        T.experts(),
        Recipe(EXL3Config(MCGFormat(rate=3))),
    ),
).Use(texts)
```

The saved manifest records each owner's method and format. A loader or export
layout that accepts only one method per checkpoint rejects this during
compilation.

## 8. Extending to models that do not exist yet

| A new model adds | Work required | Coordinator change |
| --- | --- | --- |
| Another attention type or shared memory | Adapter declares the layer kind and `StateResource` | None |
| Another embedded model | Adapter registers a scope, its files, routes and shared tensors | None |
| Another way to repeat layers | Adapter declares visit axes and state reads | None if the axes fit the trace contract |
| A new quantizer or modifier | Method plugin with its lifecycle, data and artifact contracts | None |
| Behaviour no contract can express | A versioned contract extension, reviewed openly | Yes |

Unknown kinds, resources, roles and scopes fail with the names the adapter
supports. This is what makes extension safe: an older GPT-QModel cannot
misread a newer model by treating an unknown structure as an ordinary layer.

These contracts describe structure. They do not promise that a new model works
without an adapter, a kernel and measurements.

## 9. Where main stands today

Checked at main [`582099d1`][main]. These are gaps between today's code and this
proposal, not defects to fix in this PR.

| Area | Today |
| --- | --- |
| Recipes per run | One method, format and processor chain per [`QuantizationRunPlan`](../gptqmodel/models/quantization_run_plan.py). |
| Scope | A [`ModulePlan`](../gptqmodel/models/module_plan.py) covers decoder layers. Vision, endpoints and MTP are outside it. |
| Draft models | Most definitions with an MTP head copy it through unchanged as `out_of_model_tensors`. V4.1's port disables the drafter during calibration. |
| V4.1 | [`quantize_projections`](../gptqmodel/models/ports/deepseek_v41_flash/gptq.py) takes explicit paths under `layers.`, `vision.` or `aligner.`, uses one GPTQ or EXL3 configuration per run, and captures every input in one pass of the original model. |
| Loops | [`LoopedLayerCaptureMixin`](../gptqmodel/models/looped_capture.py) loads the complete model, stores every visit in host memory before fitting starts, and drops KV caches. That is fixed `passes="all"` with frozen inputs. |
| Rule precedence | Three meanings: `dynamic` freezes the [first match](quantization-lifecycle-contracts.md), the [protocol](quantization_protocol.md) applies rules top to bottom, and this design uses priorities. See the [migration rule](quantization-config-design.md#rule-precedence). |

## 10. Acceptance criteria

Proposed checks, not test results.

| ID | Check |
| --- | --- |
| CT1 | One pass with `rules=` and two passes with disjoint targets produce their documented observation revisions. The preview distinguishes them. |
| CT2 | Same-scope declarations with overlapping writes, or without distinct names, fail before execution. |
| CT3 | Selector operators follow set semantics, serialize to a typed tree and resolve identically from Python and files. |
| CT4 | On V4.1, `produces="compressed_kv"` resolves to the compressors of layers 2, 8, 14 and 20. `produces="attention_index"` covers those layers plus 24, 28, 32 and 36. |
| CT5 | Topology-absent, checkpoint-missing and unmapped operators give the three outcomes in section 3. |
| CT6 | Refitting V4.1 layer 20's compressor invalidates layers 20-39 and the draft taps, and nothing in layers 0-19. |
| CT7 | `Draft` resolves drafters stored under a prefix, in a file outside the index, and inside the main layer list. A missing file fails; saving preserves unselected drafters. |
| CT8 | Shared embeddings and heads have one owner. `Draft` cannot write them, and main changes report their effect on the drafter. |
| CT9 | Shared-traversal captures equal separately captured observations. Source-model captures are never substituted for installed-revision captures. |
| CT10 | Inkling 2 Mini reports 24 layers and 48 visits. Qwen4's one-based n-gram index and V4.1's zero-based Engram indexes both resolve to the layers that store the tensors. Imported visit indexes convert to `(layer, pass)`; out-of-range indexes fail. |
| CT11 | Pass selection, weights, refresh and sweeps change provenance and cache identity. Gates that never run in the selected passes trigger the coverage policy. |
| CT12 | A synthetic model with a KV and index source inside a loop, a residual bank, a draft tap at a visit and a vision input resolves reads per pass and invalidates exactly the dependent state. |
| CT13 | Quantizing any expert of a fused tensor saves that layer per module, preserves unselected payloads and never declares a mixed container. |
| CT14 | A plugin adapter adds a layer kind, a state resource, a scope and a `where=` axis without coordinator changes. Unknown names fail with the supported list. |

## Sources

Inspected on 2026-12-27: `config.json` and `model.safetensors.index.json` for
each checkpoint, plus the `mtp.safetensors` headers for Inkling 2. V4.1's
attention schedule and draft execution were read from
[`schedule.py`](../gptqmodel_torch/deepseek_v41/schedule.py) and
[`backbone.py`](../gptqmodel_torch/deepseek_v41/backbone.py), and Inkling 2's
loop from [`inkling2_layers.py`](../gptqmodel_torch/inkling2_layers.py).

[main]: https://github.com/ModelCloud/GPTQModel/tree/582099d1178b8b7b9da326daa39afdb9757a02dc
[ds]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170
[qwen4]: https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8
[ink-mini]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
[ink-small]: https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c
