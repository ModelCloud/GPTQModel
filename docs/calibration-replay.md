# Calibration layer replay

Quantization calibrates one decoder layer at a time. `StageInputsCapture` runs a
single calibration forward, stops at the first decoder layer, and caches that
layer's input; the looper then replays the cached input through each decoder layer
in isolation to build that layer's Hessian. The replay contract is therefore
narrow but strict: **each replayed layer must receive the kwargs the model's own
forward would have handed it at that depth.**

Introduced by the fix for issue #4004.

The base-type mask, the definition-override `super()` contract, and the AWQ
typed-rotary call are covered in [layer-type replay masks](layer-type-replay-masks.md).

## Phi-3-small mask capture

`Phi3SmallQModel` replays dense layers through their explicit causal mask and
sparse layers through the original 2D token mask. AWQ packs token rows with a
4D document-isolated keep grid: dense layers apply that grid directly, while
sparse layers retain the grid's per-document visibility and apply the
block-sparse pattern within each document. Sparse AWQ scores the fused QKV
projection, which is the input norm's sole reader, so sampling rows for scale
search preserves the projection's native inputs.

For ordinary prefill and decode, `Phi3SmallAttention._sparse_attention` groups
heads that share a block pattern and gathers the visible K/V positions for
each query block. AWQ packed replay uses `_sparse_grid_attention` to preserve
the per-document visibility specified by the grid.

```mermaid
flowchart LR
    A["StageInputsCapture records the token mask and positions"] --> C["Sparse layers retain the 2D token mask"]
    A --> D["Dense layers build the causal mask from the token mask"]
    C --> F["AWQ sparse QKV scores sampled rows at the projection"]
    D --> E["AWQ dense attention scores document-isolated rows"]
```

## Why the layer-0 capture was not enough

`transformers` 5 builds the attention mask *per layer type*, not once for the
whole stack:

```python
# transformers/models/gemma3/modeling_gemma3.py (5.22.2)
causal_mask_mapping = {
    "full_attention": create_causal_mask(**mask_kwargs),
    "sliding_attention": create_sliding_window_causal_mask(**sliding_mask_kwargs),
}
position_embeddings = {}
for layer_type in set(self.config.layer_types):
    position_embeddings[layer_type] = self.rotary_emb(hidden_states, position_ids, layer_type)

for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
    hidden_states = decoder_layer(
        hidden_states,
        attention_mask=causal_mask_mapping[self.config.layer_types[i]],
        position_embeddings=position_embeddings[self.config.layer_types[i]],
        ...
    )
```

The capture hook fires on layer 0 only, so it can only observe
`causal_mask_mapping[layer_types[0]]` and `position_embeddings[layer_types[0]]`.
Before this change those two objects were replayed to every layer.

```mermaid
flowchart LR
    subgraph OLD["BEFORE - one captured pair replayed to every layer"]
        direction TB
        C0["decoder layer 0 pre-hook<br/>layer_types[0] = sliding_attention"] --> K0["captured attention_mask<br/>sliding window"]
        C0 --> K1["captured position_embeddings<br/>local RoPE"]
        K0 --> R0["replay layer 0<br/>sliding_attention<br/>correct"]
        K1 --> R0
        K0 --> R1["replay layer 1<br/>full_attention<br/>WRONG: windowed mask"]
        K1 --> R1
        R1 --> H1["Hessian from activations the model never produces"]
    end
    style OLD fill:#fff1f0,stroke:#d4380d
    style R1 fill:#ffccc7,stroke:#cf1322
    style H1 fill:#ffccc7,stroke:#cf1322
```

The failure is silent: the layer still runs, the Hessian still looks plausible,
and the wrong outputs are propagated to every later layer. `Gemma3` compounds it
by also handing full-attention layers the local RoPE base.

## The replay flow after the fix

Capture rebuilds the missing layer types from the same inputs the model used, and
replay selects by the layer's own declared type.

```mermaid
flowchart TD
    A["StageInputsCapture.cache_inputs"] --> B["decoder layer 0 forward pre-hook"]
    B --> C["begin_input_capture_example<br/>records the 2-D padding mask"]
    B --> D["capture_first_layer_input_kwargs"]
    D --> D2["capture_layer_type_replay_kwargs<br/>stage_inputs_capture.py:306"]
    D2 --> E{"config.layer_types has 2+ distinct types?"}
    E -- no --> F["cache layer-0 kwargs only<br/>unchanged behaviour"]
    E -- yes --> G["_build_layer_type_replay_kwargs"]
    G --> H["per declared type:<br/>transformers mask-builder table<br/>causal, sliding, chunked, recurrent"]
    G --> I["per declared type:<br/>model rotary called with the layer type<br/>when its forward accepts one"]
    H --> J["layer_input_kwargs<br/>_gptqmodel_layer_type_replay_kwargs"]
    I --> J
    J --> K["raise STOP_FORWARD_EXCEPTION"]
    K --> L["ForwardExecutor.run_single<br/>or forward_batch_worker"]
    L --> M["prepare_layer_replay_kwargs"]
    M --> N{"layer type == captured base type?"}
    N -- yes --> O["apply rebuilt base-type mask<br/>keep captured layer-0 RoPE"]
    N -- no --> P["replay that type's mask and position_embeddings"]
    O --> Q["definition override runs after<br/>it must call super() first"]
    P --> Q
    Q --> R["decoder layer forward<br/>Hessian from native activations"]
    style E fill:#ffe7ba
    style N fill:#ffe7ba
    style F fill:#f6ffed,stroke:#389e0d
    style R fill:#f6ffed,stroke:#389e0d
```

The capture bookkeeping key is popped by
`BaseQModel.prepare_layer_replay_kwargs`, so it never reaches a decoder layer's
`forward`.

## Before / after

Before-lines are from `origin/main`; after-lines are this change.

| Mechanism | Before | After |
| --- | --- | --- |
| Captured mask | layer 0's mask only; `capture_first_layer_input_kwargs` returned the caller's kwargs unchanged (`gptqmodel/models/base.py:3284`) | one mask per declared layer type in `gptqmodel/models/base.py::capture_layer_type_replay_kwargs`, built by `_build_layer_type_attention_mask` (`:3409`) |
| Captured RoPE | layer 0's tuple only | one tuple per declared type when the rotary takes a layer type (`gptqmodel/models/base.py::_build_layer_type_position_embeddings`) |
| Replay selection | none; `prepare_layer_replay_kwargs` was a no-op (`gptqmodel/models/base.py:3334`) | layer's declared type or `self_attn.layer_idx` (`_apply_layer_type_replay_kwargs`, `gptqmodel/models/base.py:4274`, called from `prepare_layer_replay_kwargs` at `:3623`) |
| Raw 2-D padding mask | discarded (`gptqmodel/models/base.py:3272`) | retained for one example (`gptqmodel/models/base.py:3285`) |
| Capture stage | `gptqmodel/looper/stage_inputs_capture.py:296` | same call, plus the optional `capture_layer_type_replay_kwargs` hook at `gptqmodel/looper/stage_inputs_capture.py:306` |
| Replay stage | `gptqmodel/looper/forward_executor.py:394` | same call; selection happens inside the default `prepare_layer_replay_kwargs` |
| Base-type mask | not rebuilt; `support_batch_quantize=False` replayed `None` | rebuilt for `layer_types[0]` and applied when non-`None` (`gptqmodel/models/base.py:3689`) |
| Definition overrides | authoritative; five skipped `super()` | still authoritative, but they call `super()` first so the private key is consumed |

## Contracts

| Situation | Behaviour |
| --- | --- |
| `config.layer_types` missing, empty, or a single distinct value | no per-type capture; layer-0 replay, unchanged |
| `layer_types` length differs from `num_hidden_layers` | no per-type capture |
| no `attention_mask` in the calibration example, or its width differs from the captured hidden states | no per-type capture |
| rotary forward has no `layer_type`/`attention_type` parameter | masks are rebuilt, the captured `position_embeddings` is kept |
| `use_bidirectional_attention` is `"vision"` | causal masks; image blocks are not reconstructed |
| `use_bidirectional_attention` has another enabled value and the overlay helper is unavailable | no per-type capture |
| layer's declared type has no captured entry | layer-0 kwargs, unchanged |
| layer's declared type maps to no single builder (`hybrid`, unknown) | that type keeps the layer-0 kwargs |
| layer-0 mask is `None` (causal skip) but a later type needs a materialized mask | the later type's mask is injected |
| base-type rebuilt mask is a tensor | applied even when `support_batch_quantize=False` supplied `None` |
| base-type rebuilt mask is `None` (causal skip) | the incoming mask is kept, never cleared |

`prepare_layer_replay_keep_mask` needs no change: the processor keep-mask is
padding-equivalent for a causal and for a sliding-window causal mask, because
`normalize_seq_mask` collapses the query axis with `any`.

Memory cost is one extra mask per additional layer type per calibration batch
(two types is the common case: one sliding mask plus one causal mask).

## Source token IDs for embedding requantization

The input-embedding pseudo-layer reads normalized source IDs from
`InputCache.src_inputs`. `BaseQModel.input_capture_source_ids` keeps the
prepared CPU tensor when the base capture path only changes its placement or
batch rank. Custom capture preparation and accelerator-originated rows use
the staged tensor. Before this choice, the wrapper copied IDs back from the
accelerator even when it already held the exact normalized source on CPU.

```mermaid
flowchart TD
    C["StageInputsCapture prepares the decoder example"] --> S{"Base preparation and CPU source IDs?"}
    S -- "yes" --> H["Retain the CPU token tensor in InputCache.src_inputs"]
    S -- "no" --> D["Copy the staged source IDs to CPU if needed"]
```

## Sharing masks within full looped capture

A full looped calibration forward can pass one mask to several layers and
to repeated invocations of a layer. Each source batch now keeps one host
copy of an unchanged mask. Versioned tensors have separate entries after
mutation. For inference tensors, sharing requires a model whose capture
masks are read-only throughout the forward, as in Inkling2. The previous
path copied the same CUDA mask to the host from every invocation.

```mermaid
flowchart LR
    A["Layer invocation in one source batch"] --> B{"Same eligible mask identity and version?"}
    B -- "yes" --> C["Reuse the host mask"]
    B -- "no" --> D["Copy to host and record eligible snapshot"]
    D --> E["Clear memo before the next source batch"]
```

## Raw example inputs in definitions

The capture stage hands the same moved example to `begin_input_capture_example`
and `run_input_capture`. `BaseQModel.begin_input_capture_example` keeps it as
`self._layer_type_replay_source` until `end_input_capture_example` clears it,
so a definition that needs a raw input (the 2-D padding mask, the token ids)
reads that source from its `capture_first_layer_input_kwargs`. It does not
stash its own copy around `run_input_capture`.

```mermaid
flowchart TD
    A["StageInputsCapture.cache_inputs<br/>move_input_capture_example"] --> B["begin_input_capture_example<br/>_layer_type_replay_source = example"]
    B --> C["run_input_capture(example)"]
    C --> D["decoder layer 0 pre-hook"]
    D --> E["capture_first_layer_input_kwargs<br/>mimo_v2: raw attention_mask<br/>glm5_next: input_ids for MTP layer 45"]
    D --> F["capture_layer_type_replay_kwargs<br/>solar_open2, zdtaichu5: one mask per layer type"]
    E --> G["end_input_capture_example<br/>_layer_type_replay_source = None"]
    F --> G
    E -. "glm5_next: no source or non rank-2 input_ids" .-> X["RuntimeError / ValueError"]
    style X fill:#ffccc7,stroke:#cf1322
```

| Definition | Before (`origin/main` before this section) | Now |
| --- | --- | --- |
| solar_open2 | `run_input_capture` stash (`solar_open2.py:147`), padding-mask key at capture (`:162`), per-layer `create_causal_mask`/`create_recurrent_attention_mask` in `prepare_layer_replay_kwargs` (`:183`) | base per-layer-type replay; the masks are `torch.equal` to the removed code's |
| zdtaichu5 | same three pieces (`zdtaichu5.py:122`, `:137`, `:177`); its config's `text_config` already resolves to `llm_config` | base per-layer-type replay |
| mimo_v2 | `run_input_capture` stash (`mimo_v2.py:178`) | capture reads the source mask |
| glm5_next | `begin`/`end_input_capture_example` copy of `input_ids` (`glm5_next.py:444`, `:457`) | capture reads and validates the source `input_ids` |

## Measured effect

Tiny random `gemma3_text` and `gpt_oss`, 2 decoder layers,
`layer_types=["sliding_attention", "full_attention"]`, `sliding_window=2`, sequence
length 6. `cos[-1,1]` is the last row of the rotary cosine table; `mask` reports
whether the last row can see token 0.

Before the fix (`origin/main`):

```text
== gemma3_text / no padding ==
0     sliding_attention   sees_tok0=False     sees_tok0=False             0.8776    0.8776  mask=True  rope=True
1     full_attention      None                sees_tok0=False             0.9875    0.8776  mask=False rope=False
== gpt_oss / no padding ==
1     full_attention      sees_tok0=True      sees_tok0=False             1.3033    1.3033  mask=False rope=True
MISMATCHED_LAYERS = 4
```

After the fix:

```text
== gemma3_text / no padding ==
0     sliding_attention   sees_tok0=False     sees_tok0=False             0.8776    0.8776  mask=True rope=True
1     full_attention      None                None                        0.9875    0.9875  mask=True rope=True
== gpt_oss / no padding ==
1     full_attention      sees_tok0=True      sees_tok0=True              1.3033    1.3033  mask=True rope=True
MISMATCHED_LAYERS = 0
```

`tests/test_layer_type_replay.py` pins the same invariant for every layer: replay
kwargs equal the native forward's kwargs (`torch.equal` on the mask and on the
rotary tuple) and replaying the stack reproduces the native last hidden state.
It covers `gemma3_text`, `gpt_oss`, and a `llama4_text` configuration whose
layer 0 is `full_attention` and layer 1 is `chunked_attention`; the chunked case
also pins that a materialized mask is injected after a causal-skip layer 0.

## PanGu top-query replay and non-layer module residency

PanGu-α's `GPTPanguModel.forward` applies `transformer.ln_f` before the last
decoder block and passes that block `custom_query = transformer.wqe(position_ids)`.
`PanguAlphaQModel.prepare_layer_replay_kwargs` reproduces those two operations
for the replayed top-query block. Unlike a decoder layer, `ln_f` and `wqe` are
not part of the quantized module tree, so the quantizer never materializes them
for replay. Before the fix for issue #5135 the hook assumed both were resident
on the layer's device.

Introduced by the fix in [PR #5169](https://github.com/ModelCloud/GPTQModel/pull/5169).

### Before the fix

```mermaid
flowchart TD
    A["ForwardExecutor.run_single<br/>forward_executor.py:457"] --> B["PanguAlphaQModel.prepare_layer_replay_kwargs<br/>pangu_alpha.py:64"]
    B --> C{"last decoder layer?"}
    C -- no --> D["return cached kwargs"]
    C -- yes --> E["read transformer.ln_f and hidden_states"]
    E --> F{"ln_f device equals hidden device?"}
    F -- yes --> G["ln_f output"]
    F -- no --> H["move_to(ln_f, hidden.device)<br/>pangu_alpha.py:101"]
    H --> I{"meta tensors behind a recognized hook?"}
    I -- no --> J["NotImplementedError<br/>Cannot move a module that still contains meta tensors"]
    I -- yes --> G
    G --> K["wqe(position_ids.to(target_device))<br/>pangu_alpha.py:121"]
    K --> L{"wqe on target_device?"}
    L -- no --> M["RuntimeError<br/>index is on cuda:0, weight is on cpu"]
    L -- yes --> N["custom_query"]
    style J fill:#ffccc7,stroke:#cf1322
    style M fill:#ffccc7,stroke:#cf1322
```

The default `offload_to_disk=True` path offloads the base modules after input
capture. `ln_f`/`wqe` become meta placeholders behind a
`SequentialHook`, which `move_to` did not recognize as an offload hook, so the
last layer raised the `NotImplementedError`. With `offload_to_disk=False` the
modules stayed on CPU while `position_ids` moved to `cuda:0`, producing the
embedding device mismatch.

### After the fix

```mermaid
flowchart TD
    A["ForwardExecutor.run_single"] --> B["prepare_layer_replay_kwargs"]
    B --> C{"last decoder layer?"}
    C -- no --> D["return cached kwargs"]
    C -- yes --> E["_materialize_replay_module(ln_f, hidden.device)<br/>pangu_alpha.py:95"]
    E --> F{"meta tensors?"}
    F -- no --> H["move_to(ln_f, hidden.device)"]
    F -- yes --> G{"offload hook?<br/>SequentialHook-aware"}
    G -- yes --> I["undo_offload_to_disk(ln_f, device)"]
    G -- no --> J{"checkpoint_source available?"}
    J -- yes --> K["shell_module_materialize(ln_f, device)"]
    J -- no --> L["move_to raises the existing clear error"]
    I --> H
    K --> H
    H --> M["ln_f(hidden)"]
    M --> N["_materialize_replay_module(wqe, replay_device)<br/>pangu_alpha.py:128"]
    N --> O["wqe(position_ids.to(replay_device))"]
    O --> P["custom_query on replay_device"]
    style L fill:#ffccc7,stroke:#cf1322
    style P fill:#f6ffed,stroke:#389e0d
```

`_materialize_replay_module` (`pangu_alpha.py:132`) first checks for meta
tensors. It restores a disk-offloaded module with `undo_offload_to_disk` when
`has_cpu_offload_hooks` finds an offload hook (including one wrapped in
`SequentialHook`), or materializes a lazy shell with the definition's
`shell_module_materialize`. Only then does it call `move_to`, which is a no-op
for a resident module already on the target device.

### Before / after

Before-lines are from `origin/main`; after-lines are this change.

| Mechanism | Before | After |
| --- | --- | --- |
| Final norm | `move_to(norm, device=...)` on a meta offloaded module (`pangu_alpha.py:101`) raised `NotImplementedError` | `_materialize_replay_module` restores through the offload hook or the checkpoint source (`pangu_alpha.py:95`, `:132`) |
| Lazy shell | no materialization path; a meta shell has no hook to restore from | `shell_module_materialize` from `checkpoint_source` (`pangu_alpha.py:153`) |
| Query embedding | `wqe(position_ids.to(target_device))` indexed a CPU/meta weight (`pangu_alpha.py:121`) | `wqe` is materialized and placed on `replay_device` first (`pangu_alpha.py:128`) |
| Target resolution | norm used the hidden device, `wqe` used `target_device` implicitly | `replay_device = target_device` or the hidden/position device when it is `None` (`pangu_alpha.py:117`) |

### Failure contracts

| Situation | Behaviour |
| --- | --- |
| Default offload, `ln_f`/`wqe` meta behind a `SequentialHook` | restored from the offload bundle, hook detached |
| CheckpointSource shell, meta with no offload hook | materialized from the checkpoint via `shell_module_materialize` |
| Modules already resident on the target device | `move_to` is a no-op; replay values are unchanged |
| Meta module with neither an offload hook nor a checkpoint source | `move_to` raises the existing clear `NotImplementedError` |
| `target_device` is `None` | falls back to the hidden-state or position-id device |

The replay math is unchanged. On the resident CPU fixture the `ln_f` output and
`custom_query` equal the pre-fix values exactly (`torch.equal`). In the
end-to-end 2-layer tiny PanGu run the max absolute difference against a resident
HF reference is `0.0` on CPU and `7.15e-7` on CUDA for the `ln_f` output
(float32 device rounding); `custom_query` is exactly equal in both cases.

## Trailing dynamically excluded decoder layers

The production looper computes the final quantized layer from the live
owners in each decoder layer. A hybrid definition can declare projections
for several layer types. The union alone cannot distinguish a projection
excluded by the caller from a projection that was never present in that
layer. Endpoint requantization still plans any additional replay it needs.

```mermaid
flowchart TD
    P["ModuleLooper plans the decoder extent"] --> L["Inspect layers from last to first"]
    L --> M["Intersect declared projections with live module owners"]
    M --> D{"Any remaining projection passes dynamic exclusions?"}
    D -- "yes" --> E["plan_layer_count uses this last quantized layer"]
    D -- "no" --> L
```

## Extension points

`prepare_layer_replay_kwargs` remains the per-definition hook. Definitions whose
model builds masks outside the standard `transformers` mask-builder table
(`cohere_compass`, `inkling`, `lfm3`, `mimo_v2`, `muse_glimmer`) rebuild them
there and win over the generic selection.

## Not in scope

- Models that pass no `attention_mask` to their decoder layers
  (`support_batch_quantize = False`) still receive a per-type mask when a later
  declared type needs a materialized one; a `None` layer-0 mask no longer hides
  it.
- Rebuilding masks for models whose per-type mask depends on model-specific
  overlays other than `use_bidirectional_attention`. For its `"vision"` value,
  image tokens get causal masks without their image block.
- End-to-end GPTQ-vs-RTN quality sweeps for the affected families.

## Replay masks for single-sample calibration

`support_batch_quantize` controls dataset batching. The first decoder layer can
still receive an explicit causal mask for one unpadded row, particularly with
eager attention. Serial replay and the worker carry that mask forward before
applying the definition's layer-specific overrides.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Replay kwargs | Dropped the captured mask when batching was disabled. | Preserve the captured layer mask independent of dataset batching. |
| Definition overrides | Could rebuild masks for layer types. | Continue to select or rebuild the mask for the current layer. |

```mermaid
flowchart TD
  Capture["StageInputsCapture records attention_mask"]
  Serial["ForwardExecutor passes the captured mask"]
  Worker["forward_batch_worker passes the mask for supported signatures"]
  Rewrite["prepare_layer_replay_kwargs applies definition overrides"]
  Layer["Decoder layer replays the captured sample"]
  Capture --> Serial --> Rewrite --> Layer
  Capture --> Worker --> Rewrite
```

## Moving replay metadata for one layer type

Mixed-attention models capture a bank of masks and position metadata keyed by
layer type. Previously both replay executors moved the full bank to each
worker before the model selected one entry. Both executors now hand the
bank to the model on its capture device. The model selects the current
layer type, then transfers the tensors for that entry to the worker.

```mermaid
flowchart LR
    Old["Before: captured bank"] --> CopyAll["Transfer every entry"]
    CopyAll --> PickOld["Select current layer type"]
    New["After: captured bank"] --> Pick["Select current layer type"]
    Pick --> Copy["Transfer the selected entry"]
```

## Reusing captured token validity

A decoder may receive a full square attention mask even when calibration
statistics only need a row of valid token positions for each sample.
`StageInputsCapture` derives these compact rows once from each captured layer
mask. `CapturedAttentionMasks` stores them alongside the original attention
masks, without adding arguments to model forwards. Continuation stores only
the original masks, preserving the existing checkpoint layout and calibration
identity. A resumed cache can derive the compact mask from its original masks.

| Step | Previous behavior | Current behavior |
| --- | --- | --- |
| Capture | Store the original attention mask. | Store the original mask and its compact token validity. |
| Serial or worker replay | Normalize the square mask per forward. | Reuse token validity when the token grid matches and normalize otherwise. |
| Model replay overrides | Adjust the decoder mask and the statistic mask when required. | Apply the same definition hooks after retrieving the base mask. |

```mermaid
flowchart TD
    A["StageInputsCapture captures the decoder mask"] --> B["normalize_replay_keep_mask"]
    B --> C["CapturedAttentionMasks records full and compact masks"]
    C --> D{"replay_keep_mask finds the same token grid"}
    D -- "yes" --> E["Move the compact mask to the replay device"]
    D -- "no or missing compact mask" --> F["normalize_replay_keep_mask derives the vector"]
    E --> G["prepare_layer_replay_keep_mask and processor.calibration_keep_mask"]
    F --> G
```

## Resuming with a freshly captured keep mask

The capture at the start of a resumed run computes a compact token keep mask
from each eligible full attention mask. The continuation provides the raw mask
needed by the layer. Before this change, adopting the continuation cache also
discarded the fresh compact masks, and each subsequent replay asked the
normalizer to recover them from the raw masks.

```mermaid
flowchart TD
    A["Restore raw masks from continuation"] --> B{"Fresh mask matches shape, dtype, device and values?"}
    B -- "yes" --> C["Pair restored raw mask with fresh compact keep mask"]
    B -- "no" --> D["Keep the restored raw mask for normal replay fallback"]
    C --> E["Replay reads the compact keep mask"]
    D --> F["Replay normalizes the raw mask"]
```

Matching is per batch and follows any captured first-layer branch caches.
The continuation still stores the raw attention masks.

## KV-cache setting during a calibration run

The looper temporarily disables decoder KV caching while capturing and
replaying calibration batches. The run restores the original setting after
normal completion or exit recovery. Previously the normal return restored
it, and the optional checkpoint wrapper handled recovery for checkpointed
runs. An exception during ordinary capture left caching disabled.

```mermaid
flowchart LR
    A["Record the original KV-cache setting"] --> B["Run capture and replay with caching disabled"]
    B --> C["Finish or recover the run"]
    C --> D["Restore the original setting"]
```

## Base-module placement for input-embedding requantization

Capture keeps an embedding on its dispatch device, or on its resident
device during input-embedding requantization. That device also supplies
the fallback for base
modules in `StageInputsCapture.cache_inputs`, including rotary frequencies
used before the first decoder hook. Explicit dispatch placement takes
precedence. The activation cache can still be placed independently. Before
this change, capture preserved the accelerator embedding but sent unhooked
base modules to the CPU, causing the first RoPE operation to fail.

```mermaid
flowchart TD
    R["StageInputsCapture.cache_inputs"] --> D{"Input embedding placement fixed by dispatch or requantization?"}
    D -- "yes" --> E["Use the embedding execution device for base-module fallback"]
    D -- "no" --> C["Use ordinary capture placement"]
    E --> S["Explicit dispatch hooks keep their execution devices"]
    C --> S
    S --> F["Forward into the first-layer capture hook"]
```

## Final norm placement during endpoint replay

Output-embedding and language-head calibration apply the final norm to the
decoder's replay batches. The small-module release path can leave the norm's
payload on CPU while its resident dispatch hook still owns an accelerator
ordinal. Staging on the default ordinal in that case split the payload from
the input movement performed by the hook.

| Step | Previous behavior | Current behavior |
| --- | --- | --- |
| Norm staging | Reload the released payload on the default quantization device. | Use the resident hook's execution device when it owns placement. |
| Batch normalization | Call the norm with the cached tensor on its current device. | Stage each tensor on the norm's device and restore the normalized result to the batch's original device. |
| Release | Release the norm after the final batch. | Release the norm when the pass finishes or unwinds. |

```mermaid
flowchart LR
    Old["Released norm with resident hook"] --> Default["Stage payload on the default device"]
    Default --> Mixed["Hook still sends input to its original device"]
    New["Released norm with resident hook"] --> Owner["Stage on the resident execution device"]
    Owner --> Normalized["Normalize each row on the norm device"]
    Normalized --> Output["Return the result to the replay batch device"]
```
