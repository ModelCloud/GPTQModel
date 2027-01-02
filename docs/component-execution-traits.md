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
