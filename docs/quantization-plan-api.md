<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Public API proposal: simple operations, composable plans

**Status:** revision 0.16 design sketch, 2026-12-27. None of these new APIs is
implemented by this PR. Names and signatures remain open for discussion.
The [main proposal](component-quantization-design.md) defines numerical semantics;
the [parallel contract](quantization-parallel-execution.md) defines legal layouts;
the [data contract](quantization-data-contract.md) defines `QDataSet`, modality
schemas, lifecycle roles, preparation, streaming, and provenance. The
[configuration contract](quantization-config-design.md) defines typed method,
weight-format, scale-solver and encoded-artifact descriptors for this same API.

The preferred authoring surface is the
[component composer](quantization-composer-api.md):

```python
job = (
    Quantize(
        Language(GPTQConfig()).Use(textData),
        Vision(GPTQConfig()).Use(visionData),
        model=model,
    )
    .Default(parallel=DataParallel(devices=[0, 1]))
    .MoE(routing=MoERouting.bypass, parallel=DataParallel(devices=[2, 3]))
)
run = job.Run()
```

The positional components run serially in the listed order. Explicit
`Parallel(Language(...), Vision(...))` requests concurrent component lifecycles
when admitted; `DataParallel(...)` controls execution within those lifecycles.
The composer defines model binding, typed `.Use`, inherited defaults, MoE override
precedence, and context diagnostics. It never silently reorders the component list.

Direct model calls and the advanced `Plan`/`QuantizeComponent` graph descriptors
below expose the same underlying contracts. `Quantize` now names only the
composer; there is no overloaded legacy single-component constructor. These forms
all compile to the same resolved plan. Users should not
have to assemble capture hooks, optimizer callbacks, finalizers, or process groups
to quantize a supported model.

## 1. Common operations stay small

```python
model = GPTQModel.load("source-checkpoint")
images = ImageDataSet(image_text_samples)

# One target, one method. The operation compiles and executes a plan.
run = model.quantize(
    target="language",
    recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4), size=128)),
    data=images,
    devices=Local(gpus="all"),
)
run.save("language-quantized")

# A data-free method does not acquire calibration requirements from the wrapper.
run = model.quantize(
    target="vision.encoder", recipe=RTNConfig(weights=GroupWeights(format=IntFormat(bits=8)))
)
run.save("mixed-model")
```

An ordinary concrete configuration, such as `GPTQConfig`, is shorthand for
`Recipe(config)`. Its nested `weights` owns representation and scale fitting;
its concrete `solver` owns method procedure. It does not own target rules,
datasets or placement. Direct calls accept `export=ExportConfig(...)` to declare
output layout/container constraints before fitting, using the same compiler as
the composer. The [complete INT4 example](quantization-config-design.md#complete-gptq-pipeline-example)
shows natural ordering and optional MSE scale search. Direct
operations infer the input route from the dataset schema and architecture adapter;
GPTQ's single data role makes `data=images` calibration without another wrapper.
`CalibrationDataSet` is available for explicit role/coverage controls:

```python
multimodal_calibration = CalibrationDataSet(
    images, scenarios=("prefill", "decode"),
)
```

Direct operations return a run/result object, with installed revision, reports,
status, and saved artifact references. They do not return a partially configured model
builder. Every direct operation can be previewed through the plan form below.
`run.save()` saves that run's assembled revision, including untouched components;
it cannot silently save a later run's changes. `model.save()` explicitly saves
the current assembled revision. Both return a `ModelArtifact` only after its
payloads and manifest are durably committed. The handle pins the saved revision
and integrity identity, not a mutable path or the live model. Saving records
method/integrity checks and provisional status where applicable; task evaluation
is a separate optional operation on that saved artifact.

`quantize` handles selected dense weights. `requantize` requires an explicit
source policy when replacing a packed representation. `repack` is a supported
numerically lossless layout conversion. Adapter generation, norm tuning, and
activation calibration are separately named operations on existing representations.

```python
run = model.requantize(
    target="vision.encoder",
    recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4), size=64)),
    source=SourceSnapshot("source-checkpoint"),
    data=multimodal_calibration,
)
```

For an explicitly decoded low-bit fitting source,
`SourceSnapshot(checkpoint, revision=revision).dequantized()` returns a lazy
weight-source descriptor. It records the native codec and decoding profile and
permits bounded decoding during the consuming fitting stage. It does not recover
pre-quantization weights, eagerly expand the full model, create a persistent
expanded inference cache, or override the method's observation/teacher policy.

`target` defaults to `Target.AUTO` for direct operations and operation builders.
The direct calls above use explicit overrides to illustrate incremental selection;
the scoped builders below resolve their module paths from the model mapping.
The component names in these examples are adapter-provided selections. On an
encoder-free model, `vision.encoder` fails with a report of available owners and
routes. Selecting a vision **route** for calibration does not create vision-only
ownership of a shared multimodal backbone.

## 2. Advanced dependency graph declarations

```python
plan = (
    Plan()
    .data(multimodal_calibration)
    .add(
        QuantizeComponent.vision(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))),
            devices=Local(gpus=[0, 1]),
            name="vision",
        )
    )
    .add(
        QuantizeComponent.language(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4))),
            devices=Local(gpus=[0, 1, 2, 3]),
            name="language",
        )
    )
)

resolved = plan.compile(model)
print(resolved.explain())
run = model.run(resolved)
artifact = run.save("mixed-model")

# Optional, independent evaluation after saving has completed.
report = artifact.evaluate(suite=held_out_suite, data=held_out_data)
```

`Plan.add()` explicitly declares dependency-driven intent; its call order does not
demand execution order. This advanced graph form differs from the preferred
`Quantize(...)` sequence, whose argument order is serial. The
compiler resolves architecture dependencies, method stages, sources, and writes.
For progressive candidate-conditioned fitting, the language observations wait
for the required vision revision. Native/derived teacher capture can occur at
different legal points. A data-free pair may have no numerical dependency.

All builder methods return a new value. Building a variant never mutates an
earlier plan or a shared recipe. Compilation freezes selectors, data/source
identities, options, stage versions, and the selected execution layout. Running
a compiled plan against a changed composition requires validation/recompilation,
not hidden rebinding to whichever weights happen to be live.

Compilation can resolve read-only metadata, but it does not consume dataset
cursors, execute a model, profile devices, or fit weights. Required materialization,
content validation, capture, and profiling are explicit execution stages. Checks
that depend on unseen samples remain pending until those stages complete; a
plan preview cannot certify unknown coverage or held-out status.

Multiple modality sources also need no per-component bindings:

```python
plan = (
    Plan()
    .data(ImageDataSet(image_text_samples), TextDataSet(text_samples))
    .serial(
        QuantizeComponent.vision(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))), name="vision"
        ).devices(Local(gpus=[0, 1]))
    )
    .serial(
        QuantizeComponent.language(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4))), name="language"
        ).devices(Local(gpus=[0, 1, 2, 3]))
    )
)
```

The adapter sends images through the image path and text through the text path.
The shared language backbone observes both paths, including image features from
the installed vision revision. Selecting language weights does not make its data
text-only. A vision-only stage can stop at the required vision boundary when its
method and adapter permit it; data routing does not expand its write selection.

## 3. Explicit ordering and parallel branches

`.serial(...)` and `.parallel(...)` are plan-level execution combinators for
actionable lifecycles. Their arguments are typed operation descriptors such as
`QuantizeComponent`, `RequantizeComponent`, `GenerateAdapter`, `TuneNorms`, or other registered
actions, including a complete `Quantize(...)` composer. Each action compiles its
own lifecycle program. The combinators describe
ordering between actions; they do not impose a shared set of stages or run an
action when the plan is built. Bare recipes, datasets, and arbitrary callbacks
are not lifecycle actions.

```python
audio_calibration = CalibrationDataSet(AudioDataSet(audio_text_samples))
omni_calibration = CalibrationDataSet(
    MultiModalDataSet(aligned_image_audio_text_samples),
)

plan = (
    Plan()
    .data(multimodal_calibration, audio_calibration, omni_calibration)
    .parallel(
        QuantizeComponent.vision(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))), name="vision"
        ).devices(Local(gpus=[0, 1])),
        QuantizeComponent.audio(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))), name="audio"
        ).devices(Local(gpus=[2, 3])),
    )
    .serial(
        QuantizeComponent.language(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4))), name="language"
        ).devices(Local(gpus=[0, 1, 2, 3]))
    )
    .serial(
        TuneNorms(
            target="language",
            source=SourceSnapshot("source-checkpoint"),
            data=norm_training_data,
            devices=Local(gpus=[0, 1, 2, 3]),
            name="norms",
        )
    )
)
```

| Expression | Exact proposed meaning |
| --- | --- |
| `add(operation)` | Add a named operation without an insertion-order edge. Required architecture/method dependencies still apply. |
| `serial(*operations)` | Join the current terminal operations before the first supplied action, then chain the supplied actions in order. Completion means the action's stable installed result/artifacts, not merely worker submission. The first action in an empty plan has no predecessor. |
| `parallel(*operations)` | Fork from the current terminal operations into branches that may overlap; a subsequent `serial(...)` joins all branch terminals. The compiler rejects an inter-branch dependency or write conflict rather than pretending the branches are independent. |
| `operation.after("name")` | Add a targeted completion dependency without globally serializing unrelated operations. Names resolve within the assembled plan/fragment namespace. |
| `refine(policy)` | Add a declared bounded composition-refinement program with permitted writes, sources, selection data, and stopping criteria. It does not replace intrinsic method optimization. |

`serial(a, b)` and `serial(a).serial(b)` describe the same operation order.
For example, `serial(a).parallel(b, c).serial(d)` means `a -> {b, c} -> d`.
Both combinators require at least one lifecycle action and return a new plan.
An operation inside `serial(...)` can still use multiple GPUs for capture,
expert fitting, or a distributed optimizer: serial order between actions is
independent of physical parallelism within an action. `add` remains the advanced
form for declaring intent without insertion-order edges.

`parallel()` requires an admitted concurrent schedule, as does the composer's
`Parallel(...)`. Device count and memory bound actual overlap; a group that can
only execute wholly serially fails rather than silently losing its requested mode.
The preview shows feasible placement and individual serialized bottlenecks.
Explicit execution modes belong in each action's device description below.
Devices, mappings, and execution modes belong to each supplied action.
`Plan.parallel(a, b)` schedules lifecycle actions; data-parallel replicas and
tensor-parallel shards are separate modes inside their stages. A serial action
can use either or a supported combination. There are no plan-level device or
parallelism defaults that silently replace action configuration.
The example assumes an adapter with independent vision/audio owners and supported
image, audio, and aligned joint routes. It resolves each source automatically:
the vision branch observes image-bearing inputs, the audio branch observes
audio-bearing inputs, and language observes all applicable paths. The aligned
corpus covers joint events; independent image and audio corpora cannot invent
that alignment. An image-text corpus alone cannot satisfy audio coverage.
Shared-backbone owners require a different selection and must not be presented
as independent encoder branches.
Calling `.parallel(vision, language)` is invalid when the selected language
program requires the newly quantized vision output. The error points to the
dependency and suggests `serial` or `add`; it must not silently change the objective.

Explicit order can constrain a legal schedule, not override numerical dependencies.
A conflicting order reports a dependency cycle with stage IDs and source roles.
An intentional text-first experiment uses separately declared snapshots/observation
policies; spelling `serial(vision)` alone cannot erase its context-change effects.

Observation choice is an explicit part of the experiment. For example, independent
GPTQ fitting against one source's inputs can be requested as follows:

```python
native_inputs = Observations.from_source(SourceSnapshot("source-checkpoint"))
independent = (
    Plan()
    .data(multimodal_calibration)
    .parallel(
        QuantizeComponent.vision(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))),
            observations=native_inputs,
            devices=Local(gpus=[0, 1]),
            name="vision",
        ),
        QuantizeComponent.language(
            recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4))),
            observations=native_inputs,
            devices=Local(gpus=[2, 3]),
            name="language",
        ),
    )
)
```

Here both fitting streams use the named frozen source, so the language fit need
not wait for quantized vision. This is the independent baseline from the main
design, not the progressive default or joint optimization. A later evaluation
loads the saved composition and creates its own inference state.
`observations=` controls a method's supported caller-selectable observation
policy; it cannot overwrite intrinsic teacher,
clean/noisy-stream, or initializer requirements. Methods with multiple roles
expose typed named bindings and reject ambiguous or unsupported policies. Optional
refinement must separately declare its write scope, source, selection data,
pass/resource budget, and stopping criteria.

### Evaluation follows saving

Evaluation is outside the quantization lifecycle. There is no `Plan.evaluate()`;
neither Python builders nor serialized quantization plans accept an evaluation
operation or an `evaluate` data binding. Quantization finishes without an
evaluation suite or final holdout. Method-required optimization, stopping, and
candidate selection still consume their own `train`, `validate`, or `select`
data inside the method program.

`ModelArtifact.evaluate(...)` starts a separate evaluation and returns an
`EvaluationReport`. The suite and data are bound only when the caller requests
it after a successful save. The fluent spelling is:

```python
report = run.save("mixed-model").evaluate(
    suite=held_out_suite,
    data=held_out_data,
    devices=Local(gpus=[0, 1, 2, 3]),
)
```

This call loads the exact committed artifact and its inference assets, using
the persisted representation and fresh runtime state. It does not test an
unsaved optimizer/candidate overlay. A failed save cannot start evaluation;
a failed or cancelled evaluation leaves the artifact and quantization result
intact and may be retried independently. Evaluation has its own resources and
does not keep the quantization worker pool alive.
If a mutable destination path has been replaced, the evaluator must resolve the
pinned artifact or fail identity verification; it cannot follow the new files
or fall back to the live model.

The report records artifact identity, suite/version, data provenance, runtime,
coverage, metrics, and overlap/held-out status. It is stored separately and does
not rewrite the saved model manifest or change quantization success. Its scores
cannot trigger automatic refitting or select another candidate. Later work
informed by those scores is a new experiment with recorded selection evidence;
a new held-out claim requires fresh independent data. Further model changes and
saves create a new artifact identity that needs its own evaluation.

## 4. Stack recipes without flattening their lifecycles

```python
scalar = Recipe(GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4), size=128)))
with_adapter = scalar.use(EoRA(rank=32))
higher_precision = scalar.configure(weights=GroupWeights(format=IntFormat(bits=8), size=128))

staged_awq = Recipe(
    AWQConfig(weights=GroupWeights(format=IntFormat(bits=4, symmetric=False), size=128))
).use(StagedGSQ(epochs=2))

# Each binding is a QDataSet; the composed program declares its required roles.
staged_data = DataBindings(
    initialize=awq_initialization_data,
    train=reconstruction_data,
    validate=held_out_validation,
)
job = QuantizeComponent("language", staged_awq, data=staged_data, name="language")
```

`Recipe.use(*extensions)` is the single composition entry point. Each call includes
typed behavior in a new immutable recipe. Dispatch follows the registered type of
each supplied object, with no category argument for the caller. Building a recipe
does not execute its lifecycle stages.

| Typed object | Contribution to the recipe |
| --- | --- |
| `EoRA(rank=32)` | Adapter fitting stages and their residual/base/data requirements. |
| `StagedGSQ(epochs=2)` | Intrinsic training program, teacher freeze points, initializer, and training/validation roles. |
| `SmoothMAD()` | Supported preparation transforms, observations if required, and explicit write effects. |

Each type registers a versioned `RecipeExtension` descriptor with its category,
configuration schema, compatibility rules, effects, and lifecycle constraints.
The registry resolves one descriptor unambiguously; future extensions use the
same protocol without coordinator branches for class names. Unknown types,
ambiguous registrations, unsupported combinations, or conflicting singleton
options fail with the offending object identified. Repeatable extensions must
declare that capability and have distinct instance identities. A second
nonrepeatable modifier never silently replaces the first. Format descriptors
belong exclusively to `weights.format`, and `ExportConfig` belongs on the action;
passing either as a `.use()` extension is rejected.

`recipe.use(a, b)` and `recipe.use(a).use(b)` produce the same immutable
specification. The resolved program determines stage execution order. For
order-sensitive preparation transforms, extension order is an explicit constraint
at their supported insertion points; incompatible constraints fail compilation.
Staged AWQ GSQ still freezes its teacher between scaling and clipping, and EoRA
still consumes the uncorrected base and residual. Required training remains
visible when composition refinement is disabled.

`configure()` returns a recipe with validated changes to its base method's typed
config and revalidates every attached extension. A supplied `weights`, `solver` or
`activations` object replaces that object atomically; omission retains the base
value, while explicit `None` keeps its declared meaning. There is no recursive
merge of implicit nested defaults and no separate config-level override engine.
The base method is supplied
to `Recipe(method)`; another quantizer is not an extension that replaces it.
Dataset bindings retain plan/operation scopes. Advanced graph devices use
`action.devices(Local(...))` or the equivalent action/direct-call `devices=`
argument. They are not recipe extensions or plan-wide resource defaults.

Preparation remains a recipe extension. Representation and checkpoint layout have
distinct owners:

```python
gguf_recipe = Recipe(
    GGUFConfig(weights=BlockWeights(format=GGMLFormat(qtype="q4_k")))
).use(SmoothMAD())

gguf_job = QuantizeComponent.language(
    recipe=gguf_recipe,
    export=ExportConfig(container="safetensors"),
)
```

The method/codec validates this particular combination. A preparation extension
declares its write scope and cannot change unselected neighbors. The format
descriptor defines the numerical codec; any quantization fused with encoding
remains a declared stage of the selected method. Export settings select a
compatible physical layout/container without redefining the numerical format.
A global rotation or structural change can instead be a plan operation with its
full target scope.

A separately requested post-quantization adapter uses `GenerateAdapter(...)` on
the packed base and explicit source/data roles. It is not the same request as
requantizing the base with a modifier.

## 5. Automatic mapped targets and dynamic module selection

`target=Target.AUTO` is the default, so callers need not write model-specific
module paths. A versioned model mapping declares canonical ownership, semantic
groups, and a default quantization selection for each supported scope. Typed
declarations such as `Vision(GPTQConfig(...))` and `Language(GPTQConfig(...))` establish that
scope. The advanced graph constructors `QuantizeComponent.vision(...)`,
`QuantizeComponent.language(...)`, and `RequantizeComponent.language(...)` express
the same scope as ordinary operations, using the same `add`/`serial`/`parallel`
composition and lifecycle contracts.
These conveniences lower to an ordinary `scope="vision"`, `scope="language"`,
`scope="audio"`, or `scope="draft"` field. Additional scopes are registered mapping contracts,
not new coordinator branches; callers can use `scope=` directly for them.

These two values are equivalent:

```python
vision_job = QuantizeComponent.vision(
    recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8)))
)
explicit_default = QuantizeComponent.vision(
    target=Target.AUTO,
    recipe=GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8))),
)
```

The scope expresses intent; the model mapping supplies actual modules/paths.
`name="vision"` is only an operation label, and renaming it cannot change the
weights selected. Bits, dataset modality, existing packed state, call order,
and other operations' selections cannot silently determine a different scope.
In particular, AUTO does not mean "all weights left over after explicit jobs".
A partial language-expert selection cannot make another AUTO operation claim
the remaining language weights.

For an unscoped call, AUTO uses the mapping's explicitly declared model default.
That may be one group or a documented union, not an assumed text-only tree. If no
unambiguous default is declared, compilation reports available scopes rather
than guessing. Multiple visual towers require a declared default/union or an
explicit query. An encoder-free model cannot fabricate an independently owned
vision encoder because its data includes images.

Resolution is metadata-only, before device placement: bind the scope and mapping
version, expand AUTO or an explicit query to canonical owners, apply preservation
rules, then check complete method/representation/write capabilities. Unsupported
selected operators fail rather than being dropped to make AUTO succeed. Shared
aliases, coupled transforms, and conflicts between jobs retain the existing scope
rules. `explain()` records the requested default/query, mapping version, scope,
and resolved owner IDs. A changed mapping requires recompilation; execution and
resume use the frozen selection.

Use typed semantic selectors for the common cases and escaped exact paths/globs
when needed. Selectors resolve to canonical ownership and operator roles, not
just `nn.Linear` paths. Globs, regular expressions, and exact names must not share
an ambiguous string syntax.

```python
text_rules = (
    Rules()
    .preserve(DynamicModuleTargeting(role="router"))
    .override(
        DynamicModuleTargeting(role="attention_projection"),
        Recipe(GPTQConfig(weights=GroupWeights(format=IntFormat(bits=8)))),
    )
)

job = QuantizeComponent(
    target="language",
    recipe=Recipe(GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4), size=128))),
    rules=text_rules,
    name="language",
)
```

Rules are scoped to the operation's target. Precedence is plugin defaults, then
explicit base recipe configuration, including the parts of a
[recipe mix](quantization-recipe-mixes.md#lowering-to-rules), then explicitly
selected overrides. Overlapping
overrides that disagree require an explicit priority or disjoint selectors;
insertion order is not precedence. A higher explicit priority wins; conflicting
values at equal priority fail, while identical requests can coalesce.
Preservation is a hard write exclusion and
applies to coupled transforms too. A deliberately different write scope requires
an explicit new plan edit, not a silent exception inside a method.
A recipe-valued override replaces the selected recipe, including its modifiers.
To retain a recipe while changing selected fields, pass a value derived with
that recipe's `configure()`; do not guess which nested defaults should merge.

Zero matches, ambiguous ownership, missing routes, unsupported selected operators,
and conflicting shared-weight recipes fail with a concrete report. Optional
targets can be marked optional explicitly and appear as skipped in the preview.
An error such as “unsupported model” should instead identify the failed operator,
method stage, numerical format, or missing replay/parallel capability.

Selectors can also filter by layer kind, semantic projection, stored format, loop
membership, and the state a module reads or writes, and they combine with `|`,
`&` and `-`. The [selector contract](quantization-composition-targeting.md#3-selectors)
defines these filters and how layers that lack an operator are treated. The
composer accepts the same `Rules` value as `rules=` on `Language`, `Vision`,
`Draft` and registered scopes.

Grouped expert selection uses canonical logical IDs:

```python
last_10_experts = (
    DynamicModuleTargeting()
    .experts(type="routed")
    .last(10, per="moe_layer", order_by="expert_id")
)
```

`DynamicModuleTargeting` is the public immutable module-selection descriptor.
The query above inherits the enclosing language operation's scope. Optional
`component=` and `role=` filters further narrow mapped owners and operators;
an explicit weight-write query cannot escape its operation's scope. Placement
queries may address preserved dependency owners as described below. `experts(type="routed")`
selects the routed expert bank; `experts(type="shared")` selects mapped shared
experts instead. The operation scope separately excludes independently owned
draft experts. Unknown expert types fail with the mapping's supported choices.
`last` sorts each selected MoE layer by global logical expert ID and takes its
final ten experts before partitioning. It expands each group to its declared
quantizable projections. Fewer than ten experts in any selected layer, missing
IDs, or ambiguous ownership/order fail instead of silently shrinking the request.
When one tensor stores several experts, a layer with any newly quantized expert is
saved per module and never fused back, as the
[re-fusion contract](../contracts/model/refusion.md) requires.
"Dynamic" describes a reusable query resolved against model metadata at compile
time; it does not permit changing write targets during capture or fitting.
The [DeepSeek V4.1 Flash mock config](quantization-example-deepseek-v4.1-flash.md)
combines this selector with automatic data routing, native low-bit sources, and
an explicit vision-to-language dependency as a concrete acceptance target.

Data selection is separate from weight selection. `QDataSet` describes source,
schema/modalities, identity, streaming/replay capabilities, and per-run cursors.
`TextDataSet`, `ImageDataSet`, `AudioDataSet`, `VideoDataSet`,
`MultiModalDataSet`, and custom subclasses validate common sample structures.
`CalibrationDataSet(QDataSet)` is a delegating role-aware view, so calibration
can wrap any modality without multiple-inheritance combinations.

A plan-wide `.data(*datasets)` registers sources, infers unambiguous lifecycle
roles, and resolves input routes from their schemas. Chained positional calls
append sources in the same order as one variadic call. A positional
`CalibrationDataSet` supplies the calibration role explicitly; a plain
`ImageDataSet` or `TextDataSet` can fill the same sole role for GPTQ. Explicit
operation bindings take precedence, and a source is never guessed into multiple
unresolved roles. `.data(calibration=(images, texts))` names a role for a source
group when needed, without naming components or routes. An operation accepts a
plain `QDataSet` for one unambiguous role or `DataBindings` for several roles:

```python
gsq_data = DataBindings(
    initialize=initialization_data,
    train=reconstruction_data,
    validate=held_out_validation,
)
staged_gsq = Recipe(GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4)))).use(
    StagedGSQ(epochs=2)
)
job = QuantizeComponent("language", staged_gsq, data=gsq_data, name="language")
```

Observation/calibration, training, initialization, adapter, validation,
selection, and profiling data are distinct quantization requirements. The same
`QDataSet` abstraction supplies evaluation data to the separate saved-artifact
evaluator; that binding never enters `Plan.data(...)`.
Plugins can register namespaced roles without new top-level API parameters.
Explicit aliases record intentional reuse; roles requiring disjoint samples
reject overlap. A data-free method does not open a default dataset or initialize
a tokenizer/processor merely because a plan binding exists.

Requirements come from the complete composed program. A staged initializer may
use `initialize` in place of the base method's ordinary `calibration` role;
composition does not blindly union every standalone requirement. Unknown roles
and unused operation-specific bindings fail early. Plan defaults may be unused
by an operation, but `explain()` shows their actual consumers. A plain dataset is
never silently copied into every role of a multi-role recipe.

`Plan.calibrate(dataset)` may be convenience sugar for
`Plan.data(calibration=dataset)`, but the resolved and serialized form is a role
binding with one source or an ordered source group. Multiple sources default to
deterministic concatenation of their finite/bounded views, preserving sample
weights and the method's normalization; `.mix(...)` can request another declared
policy. There is no inferred pairing or equal-corpus weighting.
Global sample caps must preserve required route coverage; duplicate source
registrations cannot silently increase their weight.

Architecture adapters resolve schemas/tasks to input routes and compile raw
samples into the required model inputs. An optional `dataset.for_route("route_id")`
restricts an ambiguous or intentionally narrowed workflow; ordinary modality
datasets need no route string. Resolution retains every applicable path into
shared consumers, including models with no separate vision/audio encoder.
Unknown fields, missing aligned inputs, or multiple routes without an adapter
default produce specific diagnostics. Preparation identity includes the resolved
route/default, processor/tokenizer/template, modality transforms, and producer
revisions for learned features. These choices are frozen before execution, so
automatic routing cannot reuse stale candidate features or change during resume.

## 6. Defaults and overrides belong to the composed action

The common composer sets a typed mode with a simple device list:

```python
job = Quantize(
    Language(GPTQConfig(weights=GroupWeights(format=IntFormat(bits=4)))).Use(textData), model=model
).Default(parallel=TensorParallel(devices=[0, 1, 2, 3]))
```

Use `DataParallel` for data replicas. Omit the setting for supported automatic
execution. A `.MoE(...)` setting overrides the matching routed-expert work;
component-local `.Default(...)`/`.MoE(...)` supply finer choices. The
[composer contract](quantization-composer-api.md) defines exact field precedence,
atomic replacement of execution mode/device pools, serial argument order, and
strict admission of `Parallel(...)` groups. These are action-local defaults, not
settings on an outer `Plan` or global process.

Typed execution values accept `Local(...)` when budgets, custom maps, NUMA, or
scratch settings are needed. `Default(devices=Local(...))` selects automatic
execution with that context. Explicit modes are requirements; methods compile
their profiles without caller-supplied stage IDs or enforcement flags.

```python
devices = Local(gpus=[0, 1, 2, 3], host_memory="256GiB")
execution = HybridParallel(devices=devices, data=2, tensor=2)
```

The combined layout has two data replicas with two tensor shards each; axis
counts must match the device pool. Whole expert/task placement, data replication,
tensor sharding, and component concurrency remain different concepts.
`Local.place(...)` independently constrains storage, forward execution, and
fitting by global layer/expert/module identity. CPU allocation and worker affinity
are separate fields. See [device placement](quantization-device-placement.md).

The coordinator shares physical reservations across all scopes and actions;
describing the same GPU twice cannot multiply capacity. Hard owner maps, method
coupling, and alias constraints still apply after defaults resolve. Unsupported
combinations or an explicit concurrent group that can only execute wholly serially
fail without a hidden fallback. Advanced stage overrides remain available through
registered graph/resource contracts.

## 7. Reusable fragments and configuration files

```python
def perception_plan(vision_recipe, audio_recipe, vision_devices, audio_devices, *datasets):
    return Plan().data(*datasets).parallel(
        QuantizeComponent.vision(recipe=vision_recipe, devices=vision_devices, name="vision"),
        QuantizeComponent.audio(recipe=audio_recipe, devices=audio_devices, name="audio"),
    )

language_data = DataBindings(
    calibration=omni_calibration,
    adapter=omni_calibration.alias(reason="shared EoRA observation corpus"),
)
plan = (
    Plan()
    .include(
        perception_plan(higher_precision, higher_precision,
                        Local(gpus=[0, 1]), Local(gpus=[2, 3]),
                        multimodal_calibration, audio_calibration),
        namespace="senses",
    )
    .serial(QuantizeComponent.language(recipe=with_adapter, rules=text_rules,
                             data=language_data, devices=devices, name="language"))
)
```

Fragments are values with named inputs/outputs and local operation IDs. Including
one namespaces operation IDs (`senses/vision`), while component selectors continue
to refer to the declared model owners unless explicitly rebound. Conflicting
fragment defaults require a deliberate override at inclusion. Including a plan
does not execute it or mutate the model.

Python and serialized specifications represent the same versioned graph and
typed options. Serialization uses registry IDs, method/schema versions, dataset
descriptors, and named bindings; it does not pickle arbitrary Python callbacks or
embed unbounded calibration tensors. In-memory datasets must be bound explicitly
or materialized into an identified dataset artifact before portable execution.

```yaml
schema: gptqmodel.plan/v1
datasets:
  multimodal_calibration:
    binding: multimodal_calibration
    schema: image-text-conversation/v1
data:
  calibration: {dataset: multimodal_calibration}
operations:
  - id: vision
    type: quantize
    scope: vision
    target: auto
    recipe:
      schema_version: 1
      method: gptq
      method_version: 1
      weights: {type: group, format: {type: int, bits: 8}, axis: in_features, size: 128}
    devices: {type: local, gpus: [0, 1]}
  - id: language
    type: quantize
    scope: language
    target: auto
    after: [vision]
    recipe:
      schema_version: 1
      method: gptq
      method_version: 1
      weights: {type: group, format: {type: int, bits: 4}, axis: in_features, size: 128}
    devices: {type: local, gpus: [0, 1, 2, 3]}
```

This is an explicitly ordered two-operation plan. An unordered `add` plan omits
user ordering edges but still acquires mandatory numerical dependencies at
compilation. List order in the file is not an implicit correctness constraint.
Fluent `serial` and `parallel` serialize to explicit edges/groups, not opaque method
call history. Editing resource choices produces a new execution layout; editing
teacher/recipe/data choices changes the numerical plan identity as well.
This is a compiled/advanced graph specification. Composer authoring files preserve
ordered components, explicit parallel groups, defaults, and MoE settings before
lowering; the composer contract defines that separate form. Resolved execution
values include mode and device context, while placement rules retain typed
selectors, storage/execute/fit fields, priorities, and half-open ranges. Hybrid
requests record axes and groups. Unregistered callbacks are not a mapping format.
Authoring IDs resolve to physical devices
and canonical owners in the compiled layout.
Positional data shorthand serializes to inferred role bindings after resolution;
source groups use `datasets: [images, texts]` in place of a single `dataset`.
The compiled artifact additionally records resolved routes and adapter defaults.
Authoring files may omit those choices, just as Python callers do.
Scope is explicit typed intent; `target` may be omitted and defaults to `auto`.
Dynamic queries serialize their filters, set operators and grouped expert
selection as a typed tree, not Python callbacks. The compiled artifact records the mapping
version and concrete owner IDs in addition to the authoring specification.

Recipe composition serializes typed extensions, not Python method names. For
example, the EoRA recipe above has the following recipe value; its containing
operation must also bind the declared `calibration` and `adapter` roles:

```yaml
schema_version: 1
method: gptq
method_version: 1
weights:
  type: group
  format: {type: int, bits: 4, symmetric: true}
  axis: in_features
  size: 128
  scale_solver: {type: auto}
extensions:
  - type: gptqmodel/eora@1
    rank: 32
```

Built-in `method` tags use short names such as `gptq`, with `method_version`
pinning the method/defaults contract. The compiler derives the qualified registry
ID (for example, `gptqmodel/gptq@1`); it is not another writable selector.
`schema_version` versions the recipe shape independently of the enclosing plan
schema. The [configuration schema](quantization-config-design.md#canonical-schema)
also defines explicit null/auto/default handling and strict typed validation.

Extension list order is preserved for declared order-sensitive constraints. The
same registry and compatibility checks apply to Python and serialized plans;
deserialization cannot execute unregistered callables or skip validation.

## 8. Preview, errors, and extension contracts

`explain()` should answer: what changes, what executes, why this order, which
teacher/data each stage uses, what can overlap, what needs a collective, what
cannot fit, and what validation will be performed. Offer a compact summary and
an expandable graph/table, both derived from the same resolved plan.
Show inferred data routes, actual downstream consumers, and weighting alongside
explicit overrides; the user need not write that wiring to inspect it.

An illustrative preview might show:

```text
senses/vision   writes vision.encoder   GPUs 0-1   capture replicas + local solves
senses/audio    writes audio.encoder    GPUs 2-3   capture replicas + local solves
language       waits for both encoder revisions  supported 4-GPU method program

Preserved: selected routers, unselected components, declared aliases
Unmeasured: estimated duration until a cost profile is supplied
```

Actual placement depends on method capabilities and budgets; this is not a
performance prediction. The preview includes all coupled write effects and
reports if a chosen recipe requires an additional source or a wider scope.
It includes method/integrity checks, not a future evaluation job. Saving and
optional artifact evaluation are separate caller actions after the run.

Future methods register typed configuration, lifecycle compilation, artifact and
codec schemas, data requirements, parallel capabilities, and conformance cases.
They participate in the same recipe/plan API without adding method-name branches
to the coordinator or new top-level flags for every option. New behavior that
cannot be expressed requires a versioned contract extension, not a raw hook that
bypasses planning.

Proposed API checks include typed `.use()` dispatch, chained/variadic/file
equivalence, unknown/ambiguous/duplicate extension rejection, full recipe
revalidation after `configure()`, direct/plan semantic equivalence, immutable reuse,
fragment namespacing, serial chained/variadic equivalence, parallel fork/join,
action-type validation, Python/file round-trips with explicit bindings, stable
resolved IDs, override-conflict diagnostics, invalid parallel groups, cycle
explanations, unsupported required layouts, and correct reporting of zero-match
or shared multimodal selectors. Save/evaluate checks require a committed artifact,
fresh inference state, independent failure/retry, and unchanged quantization
status; plans reject evaluation nodes and data bindings. Dataset checks cover
single-role shorthand, multi-role bindings, automatic modality routing,
shared-backbone observations,
explicit ambiguity overrides, source-group ordering/weighting, aliases/disjointness,
custom schemas, and streaming cursor compatibility. These are design acceptance
criteria, not tests of an implemented API.
Target checks require omitted/explicit AUTO equivalence, labels that do not
affect scope, no residual-weight inference, scoped dynamic queries, frozen global
IDs before sharding, and concrete diagnostics for missing/ambiguous mappings.
Placement checks cover action-local policies, global physical reservations,
dense/per-layer/per-expert mappings, CPU/NUMA allocation before first touch,
buffer placement, and separate data/tensor/hybrid capabilities. A scoped fitting
map never changes a weight-write query. Common mode selection requires no stage
names, nested policy builders, duplicate counts, or enforcement flags. Composer
and compiled-file forms preserve order, parallel groups, overrides, data roles,
and the same versioned method profile. These gates are detailed in P10-P18.
