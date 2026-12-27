# Step-3.7-Flash port

`step3p7` is the package-owned `Step3p7QModel` port of
`stepfun-ai/Step-3.7-Flash`. It contains the text decoder, vision tower,
modality projector, deterministic image preprocessing and prompt-expansion
processor. Checkpoint provenance and pinned revisions are recorded in
`gptqmodel/models/ports/step3p7/NOTICE`.

## Loading and checkpoint boundaries

The definition uses `Step3p7LocalModelLoader` and package-owned config/model
classes. The released text checkpoint, fixture spellings and vision
projector names map through the `step3p7` conversion table. Released text
backbone layers `0..44` become decoder layers; next-token prediction layers
`45..47` are retained as out-of-model checkpoint tensors and are neither
constructed nor quantized. Vision and projector tensors stay full precision;
quantization targets text attention/MLP projections and routed/shared expert
linears.

New saves use canonical runtime tensor names. Dense loads reject conflicting
checkpoint keys that resolve to the same runtime tensor, including a split
projection supplied alongside its packed source.

The nested `step3p5` config tag preserves the checkpoint schema. The Step-3.7
port owns its configuration and text decoder primitives and does not import or
subclass implementation classes from the separate Step-3.5 port.

The port accepts text token IDs or embeddings, full and sliding attention,
the released 288-expert MoE layout, image slots with local crops followed by a
global view, and explicit generation caches. Vision input may be supplied as
`pixel_values` plus `pixel_values_local`/`num_local_patches`; the boundary
alias `patch_pixel_values` is also accepted. Image-token count and feature
count must agree.

### Multimodal generation

When generation expands a batch, each prompt's image groups must follow
the order of the expanded prompts. A group contains the local crops for
one image followed by its global view.

```mermaid
flowchart TD
    A["GenerationMixin.generate"] --> B["Step3p7ForConditionalGeneration._expand_inputs_for_generation"]
    B --> C["Match each prompt's image slots to complete image groups"]
    C -->|matched| D["Repeat prompt groups, crop counts and model inputs"]
    C -->|invalid counts or boundary| F["ValueError"]
    D --> E["Step3p7Model._image_features"]
    B -->|single expansion or text only| G["Standard input expansion"]
    classDef failure fill:#ffd9d9,stroke:#a53030,color:#651010;
    class F failure;
```

| Input | Before | After |
| --- | --- | --- |
| Batched forward | A batch-wide count allowed one image to span two prompts. | `_prompt_image_groups` checks each prompt boundary before scattering features. |
| Multiple images with beam search | The generic expansion repeated individual image rows. | `_expand_inputs_for_generation` repeats each prompt's complete image and crop groups in beam order. |
| Explicit cache implementation | The model created a dynamic cache whenever no cache object was supplied. | The shared generation method selects the requested cache implementation. |

## Image preprocessing and prompts

`GPTQModel.load` attaches the package processor for Step-3.7-Flash.
The processor uses the model and tokenizer defaults when the checkpoint
ships without processor sidecars. `apply_chat_template(..., tokenize=True,
return_dict=True)` returns both expanded token IDs and image inputs.

`Step3p7ImageProcessor` implements the published resize plan: short-side
padding for extreme aspect ratios, long-side capping, global square
normalization, snapped local windows and row-major crops. Resampling is a
package-owned deterministic 26-bit separable bilinear filter followed by
CLIP RGB normalization.

`Step3p7Processor` expands each `<im_patch>` placeholder into local
`<patch_start>...<patch_end>` groups with `<patch_newline>` between rows when
the patch grid has multiple rows, followed by a global
`<im_start>...<im_end>` group. Special token IDs and multi-image ordering are
preserved. Tokenizer and chat-template selection uses the package facilities;
`stepfun-ai/step-3.7-*` model IDs select the `TokenizersBackend`, and
checkpoint `auto_map` metadata is not executed.

## Quantization policy

GPTQ and plain AWQ quantize language projections and expert linears. Routers,
router bias, norms, attention head gates, the vision tower and the projector
remain outside the quantized set. AWQ declares no fold groups and keeps the
plain quantization path until shared-input replay and folding are qualified.
The port is not admitted to the fusion executor.

## Validation scope

The checked-in tiny fixture exercises config normalization and roundtrip,
released and fixture checkpoint mapping, dense text logits, prefix/decode
cache transitions, greedy generation, global/local image projection,
left-padding and explicit positions, image preprocessing, prompt expansion,
tokenizer selection, module plans and tiny GPTQ/AWQ save/reload smoke tests.
These are synthetic CPU checks. They do not establish trained-checkpoint
quality, full-size GPU execution, FlashAttention/FlexAttention behavior,
concurrent serving or fusion eligibility.
