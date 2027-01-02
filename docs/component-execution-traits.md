# Component execution traits

## Previous generation flow

```mermaid
flowchart LR
    A[Request] --> B[Inspect encoder signatures]
    B --> C[Prefill]
    C --> D[Infer compilation from storage map and cache type]
    D --> E[Model checks decode eligibility again]
    E --> F[Copy cache field and search legacy names for beam reorder]
```

The two decisions could disagree about deferred stopping. A recurrent head
returning a different state field could retain stale memory between steps.

## Current generation flow

```mermaid
flowchart LR
    A[Request] --> B[Select declared encoder inputs]
    B --> C[Prefill]
    C --> D[Apply cache and hardware requirements]
    P[Placement and component compile traits] --> D
    D --> E[Decode and choose stopping policy]
    E --> F[Transport state and reorder beams]
    F --> E
```

- Declare `encoder_inputs` on a text or speech encoder and `image_inputs`
  or `video_inputs` on its media owner. Use `EncoderInputTraits("pixel_values",
  ("image_grid_thw",))` to bind a primary tensor and accompanying metadata.
  Shared arguments survive until all active encoders have run.
- Publish storage and execution targets together with `publish_targets`.
  Tensor parallel and quantization setup update independent fields through
  `update_placement`. Rebind placement when moving a model.
- `effective_compile_traits` intersects model capabilities with placement
  and policy. Automatic decode also requires a compatible device and cache.
  A cache can opt out through `auto_compile`.
- Declare `CacheTraits.transport` on the head. XLNet memory has batch axis 1
  and RWKV state has batch axis 0. Layers declare `RollbackTraits` for
  single-step deferred stopping. The request releases only recording it started.
- Bind `input_embedding_path` relative to the wrapper. Reading and replacing
  the table resolve the same slot. Unmigrated ports share a single resolver.
- Set `initialization_traits = InitializationTraits(std=0.0)` for explicit
  zero initialization. Omitted policies inherit checkpoint defaults.
- MiniCPM-O reads `disabled_thinking_prefix` from its prompt configuration.
  Changing the decoder class does not change the streaming prefix.

## Checkpoint variants and component policies

Previously the loader scanned a chain of model names, then several runtime
consumers inferred weight orientation, layer roles and mixer initialization
from class names. Early-exit drafting temporarily rewrote the model depth.

```mermaid
flowchart LR
    Metadata --> Family[Family default]
    Family --> Route[Optional registered variant]
    Route --> Model[Construct components]
    Model --> Projection[Read weight axes]
    Model --> Layer[Read dense and expert policies]
    Model --> Mixer[Materialize missing buffers]
    Request --> Draft[Bounded draft forward]
    Model --> Draft
    Draft --> Verify[Verify with scoped rollback]
```

- Register checkpoint variants in `DEFINITION_ROUTES`. Use `exact_head` for a
  single declared architecture and `any_head` for ordered membership.
  Use `by_head` or `by_decoder` to delegate validation to the model definition.
  Use `when` for structural configuration predicates. The family default
  remains in `MODEL_MAP`.
- A projection with weights shaped `[input, output]` declares
  `projection_layout = ProjectionLayout.INPUT_OUTPUT`. External Conv1D
  callers retain the layout adapter. MixLLM rejects this orientation.
- Cross-attention layers can declare `keep_dense_during_quantization` for
  Mllama. InternS1 and its text decoder share `routes_experts_at(index)`.
  A fully dense plan is valid when the model declares `moe_root_optional`.
- Each Falcon mixer lists its `lazy_mixer_buffers`. A recipe specifies the
  destination, device parameter and constructor. Existing live buffers survive
  subsequent restoration.

## Assisted generation

A decoder advertising `draft_depth` must accept `draft_layers` and execute
only that prefix. Pass `assistant_early_exit` to generation with a positive
integer smaller than the decoder depth. Unsupported decoders reject the
request. Verification uses the full decoder. Recording history belongs to
the request and is restored on success and failure. Adaptive draft budgets
also stay local to the request.

Omit the assistant tokenizer only for shared token IDs. For translated
token IDs, supply both `tokenizer` and `assistant_tokenizer`, even when
the vocabulary sizes match. Sampled translation masks unmatched assistant
tokens and padded rows while leaving both embedding tables untouched.
