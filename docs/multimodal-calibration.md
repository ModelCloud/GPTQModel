# Multimodal calibration replay

Multimodal calibration runs one forward pass, stops at the first decoder layer,
and replays the cached layer input through every decoder layer in isolation.
Some multimodal families apply work in the **outer model loop**, outside any
decoder layer. Layer-by-layer replay cannot see that work unless the definition
captures it, so the calibration Hessian is built from activations the real model
never produces.

This page documents the four outer-loop contracts fixed for issue #4015 and the
shared outer-forward capture that items 1 and 3 use. It extends
[calibration layer replay](calibration-replay.md), which covers the
per-layer-type mask and rotary selection.

## Outer decoder-stack kwargs

`replay_outer_kwargs` declares the kwargs of the decoder stack's forward (the
owner of the `extract_layers_node()` layer list) that replay needs. The base
capture caches each one, `None` included, under `outer_replay_key(name)`; the
leading underscore keeps the keys out of AWQ module forwards.

```mermaid
flowchart TD
    A["base pre_quantize_generate_hook_start"] --> B{"replay_outer_kwargs declared?"}
    B -- no --> Z["no outer hook"]
    B -- yes --> C["_outer_replay_module<br/>owner of the first resolvable layers path"]
    C -- "no layers path resolves" --> X["ValueError"]
    C --> D["forward pre-hook keeps the declared kwargs"]
    D --> E["capture_first_layer_input_kwargs<br/>caches _gptqmodel_outer_name"]
    E --> F["definition replay hooks consume the keys"]
    G["base pre_quantize_generate_hook_end"] --> H["_stop_outer_replay_capture"]
    style X fill:#ffccc7,stroke:#cf1322
```

LFM3 (with LFM3-VL and LFM3-Omni) keeps `attention_mask` and `position_ids`.
Cohere Compass keeps both plus the DeepStack pair and caches 3-D position ids
batch-first. Gemma-3 keeps `attention_mask` (section 3). `DeepStackReplayMixin`
keeps `visual_pos_masks` and `deepstack_visual_embeds` (section 1).
DiffusionGemma keeps its own capture: it caches the mask only when it is a dict.

## 1. DeepStack residual replay

`Qwen3VLTextModel.forward` and `Qwen3OmniMoeThinkerTextModel.forward` add
`deepstack_visual_embeds[i]` to the output of decoder layer `i` for the first
`len(deepstack_visual_embeds)` layers. The residual lives in the model loop, not
inside the decoder layer.

```mermaid
flowchart TD
    subgraph OLD["BEFORE - replay skips the outer-loop residual"]
        direction TB
        A0["capture decoder layer 0 input"] --> R0["replay layer 0"]
        R0 --> S0["store output"]
        S0 --> R1["replay layer 1<br/>input lacks deepstack[0]"]
        R1 --> R2["replay layer 2<br/>input lacks deepstack[0..1]"]
        R2 --> H["Hessian from activations HF never produces"]
    end
    subgraph NEW["AFTER - DeepStackReplayMixin"]
        direction TB
        B0["outer decoder-stack pre-hook<br/>replay_outer_kwargs: visual_pos_masks<br/>and deepstack_visual_embeds"] --> B1["capture_first_layer_input_kwargs<br/>stores private replay keys"]
        B1 --> B2["replay layer i"]
        B2 --> B3["update_layer_replay_kwargs_from_output"]
        B3 --> B4{"layer index inside deepstack range?"}
        B4 -- yes --> B5["language_model._deepstack_process<br/>primary_output.copy_(updated)"]
        B4 -- no --> B6["keep output"]
        B5 --> B7["next layer input matches HF"]
        B6 --> B7
    end
    style OLD fill:#fff1f0,stroke:#d4380d
    style H fill:#ffccc7,stroke:#cf1322
    style NEW fill:#f6ffed,stroke:#389e0d
    style B5 fill:#f6ffed,stroke:#389e0d
```

`DeepStackReplayMixin` is defined in
`gptqmodel/models/definitions/base_qwen3_vl.py`. `BaseQwen3VLGPTQ` and
`Qwen3OmniMoeGPTQ` inherit it; `Qwen3_VL_MoeQModel` inherits it through
`BaseQwen3VLGPTQ`. The mixin's private keys are popped by
`prepare_layer_replay_kwargs` before the decoder layer forward.

| Mechanism | Before | After |
| --- | --- | --- |
| DeepStack capture | none; `BaseQwen3VLGPTQ` had no replay hooks | declared `replay_outer_kwargs` on the mixin; the base outer-forward capture caches them |
| DeepStack application | none | `update_layer_replay_kwargs_from_output` calls the model's own `_deepstack_process` and copies into the stored output |
| Replay kwargs | private keys would leak into the layer forward | `prepare_layer_replay_kwargs` pops them |

## 2. Qwen2.5-Omni lazy checkpoint aliases

Transformers 5.22 registers the Qwen2.5-Omni checkpoint renames under the nested
`qwen2_5_omni_thinker` model type, not the top-level `qwen2_5_omni`.
`CheckpointSource.infer_hf_conversion_map_reversed` looked up only the top-level type
(`gptqmodel/utils/structure.py:1670`), so the runtime-to-checkpoint aliases were
empty and the lazy loader could not find the towers or `embed_tokens`.

```mermaid
flowchart LR
    subgraph OLD["BEFORE - top-level lookup only"]
        A["CheckpointSource.__init__"] --> B["infer_hf_conversion_map_reversed<br/>model_type = qwen2_5_omni"]
        B --> C["get_checkpoint_conversion_mapping<br/>returns None"]
        C --> D["no runtime-to-checkpoint aliases"]
        D --> E["thinker.model.visual not found<br/>stays on META"]
        D --> F["thinker.model.language_model.embed_tokens not found<br/>stays on META"]
        E --> G["Tensor.item cannot be called on meta tensors"]
        F --> G
    end
    subgraph NEW["AFTER - explicit HF_CONVERSION_MAP_REVERSED"]
        direction TB
        H["BaseQwen2_5_OmniGPTQ.HF_CONVERSION_MAP_REVERSED"] --> I["thinker.model.visual maps to thinker.visual"]
        H --> J["thinker.model.audio_tower maps to thinker.audio_tower"]
        H --> K["thinker.model.language_model maps to thinker.model"]
        I --> L["lazy loader materializes towers and embed_tokens"]
        J --> L
        K --> L
    end
    style OLD fill:#fff1f0,stroke:#d4380d
    style G fill:#ffccc7,stroke:#cf1322
    style NEW fill:#f6ffed,stroke:#389e0d
    style L fill:#f6ffed,stroke:#389e0d
```

The explicit map is at `gptqmodel/models/definitions/base_qwen2_5_omni.py:93`.
`tests/test_qwen2_5_omni_lm_head.py` no longer forces `offload_to_disk=False`;
it quantizes through the lazy path and reloads the saved checkpoint.

## 3. Gemma-3 image-block mask

`Gemma3Model.forward` builds a mask per layer type and, when `token_type_ids` is
present, lets image tokens attend bidirectionally inside each image block.
`Gemma3ForConditionalGenerationGPTQ.support_batch_quantize = False`
(`gptqmodel/models/definitions/gemma3.py:57` on `origin/main`) made
`forward_executor.py:375` replace the captured mask with `None`, so replay used
a plain causal mask.

```mermaid
flowchart TD
    subgraph OLD["BEFORE - captured mask replaced with None"]
        A["Gemma3Model.forward<br/>causal_mask_mapping"] --> B["decoder layer 0 pre-hook<br/>captures only layer-0 mask"]
        B --> C["forward_executor<br/>support_batch_quantize is False"]
        C --> D["additional_inputs.attention_mask = None"]
        D --> E["every replayed layer sees plain causal attention<br/>upper triangle of each image block masked"]
    end
    subgraph NEW["AFTER - capture the per-layer-type mask dict"]
        direction TB
        F["outer decoder-stack pre-hook<br/>replay_outer_kwargs: attention_mask"] --> G["capture_first_layer_input_kwargs<br/>stores the dict"]
        G --> H["prepare_layer_replay_kwargs"]
        H --> I["super selects per-type mask and rotary"]
        I --> J["override with the captured dict entry<br/>for the layer's declared type"]
        J --> K["replayed layer sees the HF image-block mask"]
    end
    style OLD fill:#fff1f0,stroke:#d4380d
    style E fill:#ffccc7,stroke:#cf1322
    style NEW fill:#f6ffed,stroke:#389e0d
    style K fill:#f6ffed,stroke:#389e0d
```

The capture is the declared `replay_outer_kwargs = ("attention_mask",)` on
`Gemma3ForConditionalGenerationGPTQ`; replay selection is its
`prepare_layer_replay_kwargs`. The captured dict is authoritative for the mask,
while the base definition still supplies the per-type `position_embeddings`.

## 4. Batch-size greater than one

`BaseQwen2VLGPTQ.run_input_capture` and `MLlamaQModel.run_input_capture` call
`layers[0]` directly. Their helpers returned a non-all-ones 2-D `[B, S]` long
padding mask unchanged, and replay then fed it to every layer.

```mermaid
flowchart TD
    subgraph OLD["BEFORE - raw 2-D mask reaches the decoder layer"]
        A["run_input_capture<br/>attention_mask shape B,S long"] --> B{"all ones?"}
        B -- yes --> C["return None<br/>causal skip"]
        B -- no --> D["return the 2-D long mask unchanged"]
        D --> E["layers[0](attention_mask=long 2-D)"]
        E --> F["RuntimeError: Expected attn_mask dtype to be bool or float"]
        E --> G["Mllama: expanded size mismatch"]
    end
    subgraph NEW["AFTER - materialize the 4-D causal mask"]
        direction TB
        H["run_input_capture"] --> I["_layer_zero_mask_builder<br/>full_attention or sliding_attention"]
        I --> J["create_causal_mask or<br/>create_sliding_window_causal_mask"]
        J --> K["4-D mask matches the HF text loop"]
        K --> L["layers[0] and replay use the same mask"]
    end
    style OLD fill:#fff1f0,stroke:#d4380d
    style F fill:#ffccc7,stroke:#cf1322
    style G fill:#ffccc7,stroke:#cf1322
    style NEW fill:#f6ffed,stroke:#389e0d
    style L fill:#f6ffed,stroke:#389e0d
```

`_layer_zero_mask_builder` and `_prepare_first_layer_attention_mask` are at
`gptqmodel/models/definitions/base_qwen2_vl.py:169` and `:183`; the Mllama copy
is at `gptqmodel/models/definitions/mllama.py:168`.

The processor-side half of item 4 is padding: LLaVA, LFM2-VL and SmolVLM called
`apply_chat_template` without `padding=True`, so a batch of unequal-length
conversations raised `ValueError: expected sequence of length ...`. The three
calls now pass `padding=True`
(`gptqmodel/models/definitions/llava.py:121`,
`lfm2_vl.py:125`, `smolvlm.py:95`).

## Intern-S2-Mobius

`InternS2MobiusQModel` inherits `BaseQwen3VLGPTQ`, including conversation
split, padding and the shared layer-replay hooks. The model has no DeepStack
residuals, so the outer media work happens before the decoder stack: the
processor resizes images and videos to the target 32-pixel factor, normalizes
with `(channel / 255 - 0.5) / 0.5`, expands image pads to the merged grid and
emits timestamped video spans; the model substitutes pooled visual rows and
computes three-axis positions from placeholder IDs or exact placeholder
embeddings. `mm_token_type_ids` marks only image pads as `1`; video pads and
text are `0`, and the model still derives video positions from its video
placeholders. Calibration therefore replays per-layer inputs after this
outer-loop substitution and position selection.

| Operation | Before the review fix | Current behavior |
| --- | --- | --- |
| Replay a decoder layer | First-layer capture carried its bank into other layers. | `prepare_layer_replay_kwargs` selects the bank for the replayed layer and materializes lazy banks on demand. |
| Replay a padded linear-attention layer | The generic mask builder changed the single-row forward. | Replay uses the same linear-attention mask builder as the model. |
| Generate new tokens | Only the final rotary axis advanced from the maximum visual coordinate. | All three rotary axes advance from that coordinate. The causal plane tracks text order. |
| Resume a cached request | The model instance held the most recent request's rotary offset. | The request cache owns its rotary offset and reorders it with the cached rows. |

```mermaid
flowchart LR
    A[First-layer capture] --> B[Layer inputs and attention masks]
    B --> C[prepare_layer_replay_kwargs]
    C --> D[bank_for_layer]
    D --> E[InternS2MobiusDecoderLayer]
    F[Multimodal prompt] --> G[get_rope_index]
    G --> H[Visual rotary positions]
    H --> I[Request cache stores rotary offset]
    I --> J[Cache continuation or beam reorder]
```

The processor sizes are image area 65536–16777216 and video area
4096–25165824, with patch 16, spatial merge 2 and temporal patch 2. Image and
video pixel outputs and the image/video fixture IDs and masks are covered by
`tests/test_interns2_mobius_local_port.py`. Real release tokenizer assets are
not present in the public handoff payload, so exact `tokens.json` IDs are not
replayed locally; synthetic assets cover NFC, explicit spans, detection order,
`MOLFORMULA` protection and asset validation.

## Contracts

| Situation | Behaviour |
| --- | --- |
| model passes no `deepstack_visual_embeds` | the cached keys hold `None` and replay is unchanged |
| layer index outside `len(deepstack_visual_embeds)` | no residual is applied |
| language model has no `_deepstack_process` | no residual is applied |
| Gemma-3 layer type missing from the captured dict | the base per-type mask is kept |
| Gemma-3 text-only batch with no `token_type_ids` | the dict still exists and is replayed |
| Qwen-VL / Mllama 2-D mask is all ones | `None` is kept, as before |
| Qwen-VL / Mllama 2-D mask has padding | a 4-D mask is built with the HF builder |
| Qwen2.5-Omni checkpoint uses the pre-5.22 layout | the explicit map still resolves the towers |
| RTN packed buffers have no version counter | `tensor_buffer` materializes a normal copy before writing (`gptqmodel/utils/tensor.py:12`) |

## Measured effect

Tiny random models built from the real configs; every decoder layer's `forward`
was patched to record its input and compared with a plain HF forward.

Qwen3-VL, 4 decoder layers, `deepstack_visual_indexes=(1, 2, 3)`, 4 image
tokens:

```text
BEFORE  layer 1: image 0.03454  text 0.00000
        layer 2: image 0.04565  text 0.00635
        layer 3: image 0.06234  text 0.01287
AFTER   layer 1..3: image 0.00000  text 0.00000
```

Gemma-3 VL, 4 decoder layers alternating sliding/full, one 4-token image block.
The full-attention mask differs from a plain causal mask in exactly 6 positions
(`4 * 3 / 2`); the issue measured `32640 = 256 * 255 / 2` for a 256-token block:

```text
BEFORE  layer 1: image 2.60712  text 2.20544
        layer 2: image 2.75136  text 2.60753
        layer 3: image 3.64687  text 3.21054
AFTER   layer 1..3: image 0.00000  text 0.00000
```

Qwen2-VL / Qwen2.5-VL / Mllama, batch 2 with a padded 2-D mask:

```text
BEFORE  Qwen2-VL: RuntimeError: Expected attn_mask dtype to be bool or float
        Mllama:   expanded size mismatch
AFTER   layer-0 hidden, attention mask and position embeddings equal HF exactly
```

## Tests

| Test | Invariant |
| --- | --- |
| `tests/test_multimodal_calibration_replay.py::test_qwen3_vl_replay_applies_deepstack_residual` | every replayed layer input equals the native forward at batch 1 and 2 |
| `...::test_gemma3_vl_replay_keeps_bidirectional_image_mask` | replayed masks equal the native per-type masks; an image token can attend to a later image token |
| `...::test_qwen_vl_batch_capture_builds_the_4d_mask` | Qwen2-VL and Qwen2.5-VL layer-0 capture matches HF with a padded batch |
| `...::test_mllama_batch_capture_builds_the_4d_mask` | Mllama layer-0 capture matches HF with a padded batch |
| `...::test_llava_prepare_dataset_pads_batched_conversations` and `test_vl_definitions_pad_batched_conversations` | LLaVA, LFM2-VL and SmolVLM pass `padding=True` |
| `tests/test_qwen2_5_omni_lm_head.py::test_omni_conversion_map_resolves_thinker_runtime_paths` | visual, audio and language-model runtime paths map to checkpoint keys |
| `tests/test_qwen2_5_omni_lm_head.py::test_omni_lm_head_quantize_save_reload` | quantize, save and reload with the default `offload_to_disk=True` |

## Not in scope

- Rebuilding per-layer masks for models whose image-block mask is built outside
  the Transformers mask-builder table.
- Quality sweeps of the affected families after quantization.
- Qwen3-Omni audio replay; the shared DeepStack hooks are wired but the audio
  path was not exercised in this change.

## Lifetime of staged source inputs

Before layered or full looped capture calls a device mover, it creates a
local mapping and copies any list containers that a model-specific mover can update. The
original prepared input keeps its source tensors on their original devices.
Previously, moving the entries in place kept every image or video batch on
the GPU until the processor released the entire calibration dataset.

```mermaid
flowchart LR
    A["Prepared CPU token or multimodal batch"] --> B["Copy the mapping and mutable list containers"]
    B --> C["Stage the current batch on its execution device"]
    C --> D["Capture first-layer inputs for replay"]
    C --> E["Release transient source tensors after capture"]
```
