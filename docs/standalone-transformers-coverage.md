<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Transformers dependencies and standalone model coverage

## Install the standalone runtime

Build the pure-Python wheel from a repository checkout. The build uses the shared `gptqmodel_torch` sources and the GPT-QModel release version.

```sh
python -m pip install 'setuptools>=84.2.1,<85'
python scripts/build_standalone_wheel.py --out-dir dist
python -m venv .venv-standalone
.venv-standalone/bin/python -m pip install dist/gptqmodel_torch-*.whl
.venv-standalone/bin/python -I -c 'from gptqmodel_torch import supported_model_types; print(supported_model_types())'
```

The standalone and integrated distributions can share an environment. The integrated wheel installs its copy of the shared runtime under a private `gptqmodel/_vendor` path and exposes it through a `.pth` file, so the two distributions never record the same module files. When both are installed, the standalone `gptqmodel_torch` package takes precedence. The standalone distribution includes the shared tokenizer and defusing implementations. It installs PyTorch, DataShoal, and the dependencies that support serialized tokenizers, chat templates, and native tokenizer compilation. Install a PyTorch build appropriate for the target hardware before installing the wheel if needed.

From the GPT-QModel development environment, check a built wheel against the current model registry.

```sh
python scripts/audit_standalone_models.py --require-all --wheel dist/gptqmodel_torch-*.whl
```

The audit resolves each registry key from the wheel in two fresh processes, in forward and reverse order. Both processes block imports of GPT-QModel, Transformers, tiktoken and SentencePiece. The report also counts activation-calibrated GPTQ plans. Checkpoint conversion and inference parity are covered by the model-specific tests and release checks below.

The standalone installation includes Tokenizers for reading DeepSeek V4.1 Engram vocabulary tables. The V4.1 runtime uses BF16 activations and accepts the original block-32 mixed FP8 and FP4 checkpoint or its standalone INT4 GPTQ v2 conversion. Conversion keeps the Engram tables, media tower, and draft head in their source layouts.

For a local packed checkpoint from a supported architecture, pass token IDs directly to the loaded model.

```python
import torch
from gptqmodel_torch import load_checkpoint

model = load_checkpoint(src="/path/to/packed", device="cpu")
with torch.inference_mode():
    logits = model(input_ids=torch.tensor([[1, 2, 3]])).logits
```

Portable Torch helpers shared by standalone GPTQ, BitNet and MXFP4/MXFP8
routes write bounded row or output tiles into one returned result instead of
materializing full-tensor code, cast, factor and product planes.  GPTQ packing
uses row-tiled INT32 shifts, and `GPTQLinear.forward` decodes one output tile at
a time before staging bounded output groups.  BitNet computes its latent scale
from bounded FP32 tiles accumulated in FP64 and runs online activation
quantization on one owned FP32 plane per call.  See
[portable Torch helper scratch](kernel-scratch-lifecycle.md#portable-torch-helper-scratch)
and [portable helper ternary scale and E2M1 rounding scratch](kernel-scratch-lifecycle.md#portable-helper-ternary-scale-and-e2m1-rounding-scratch).

## Standalone decoder outputs

Request a cache with `use_cache=True` and pass `cache=output.cache` on
the next call. For standalone `DecoderOutput` and `BackboneOutput`,
`output.cache`, `output["cache"]` and `output[1]` refer to the same
object when a cache is present. When it is absent, `output.cache` is
`None` and the mapping and tuple omit the cache.

## Standalone AWQ projection loading

Standalone AWQ projections determine a range-safe decode dtype from their scales
when the file loader installs them or when PyTorch materializes a scale buffer
through `load_state_dict`. A copy load uses the destination buffer's dtype.
An assignment load uses the assigned tensor's dtype. The projection carries one
runtime dtype value and keeps the packed checkpoint tensors as its saved state.

```mermaid
flowchart TD
    A["load_state_dict"] --> B["_AWQLinear._load_from_state_dict"]
    B --> C{"Scale buffer materialized without errors?"}
    C -- Yes --> D["awq_decode_dtype checks the loaded scale range once"]
    D --> E["_AWQLinear.forward passes the prepared dtype to awq_linear"]
    C -- "Load error" --> F["PyTorch reports the load error"]
    C -- "Meta buffer" --> G["Defer until scale materialization"]
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class F failure
```

## Recurrent radix cache memory

Continuous dispatch retains up to 1 GiB of recurrent and compression state in the radix prefix index by default. The existing page-count limit also applies. Standalone causal, recurrent, Mamba, DeepSeek V4, and DeepSeek V4.1 decoders can change this limit with `model.continuous_dispatch(max_prefix_state_bytes=...)`. Set it to zero to reuse only prefixes with no saved state. This limit applies to snapshots held for future prefix reuse. Active requests keep their own state and KV pages for the duration of decoding.

| Prefix index operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Publish a completed prefix page | Enforce the page-count limit | Enforce both page count and retained state bytes |
| Extend an indexed prefix | Retain every ancestor | Check whether the complete lineage fits before evicting unrelated leaves |
| Evict a leaf | Release index-owned references | Also subtract the leaf's retained state bytes |

```mermaid
flowchart LR
    A[Completed prefix page] --> B[Measure saved state storage]
    B --> C{Does the full lineage fit?}
    C -->|Yes| D[Evict least recently used unrelated leaves as needed]
    D --> E[Publish snapshot]
    C -->|No| F[Keep page private to the active request]
```

## DiffusionGemma

The standalone `diffusion_gemma` route converts the tied BF16 DiffusionGemma checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2. Use group size 64 with the published 26B-A4B checkpoint. Its 704-wide expert projections do not align to group size 128. Conversion keeps the tied token embedding, routers and vision tower in floating point. The released index contains 1,047 physical tensors and expands to 11,728 packable projections after splitting the expert banks. [Pinned DiffusionGemma release](https://huggingface.co/google/diffusiongemma-26B-A4B-it/tree/cd40195554d3cfcb56f34b9adfb66efc790ed5b6)

Pass token IDs to `model.generate(input_ids, max_new_tokens=256)`. It returns the prompt and completed canvases, rounding the requested budget up to a whole canvas as the publisher's sampler does. Supply prepared `pixel_values`, `image_position_ids` and `mm_token_type_ids` for image prompts. The converter copies the tokenizer and generation assets. Read the released `tokenizer.json` with `gptqmodel_torch.load_tokenizer`.

Continuous dispatch uses `model.continuous_dispatch()`. Submit token IDs and a budget, plus per-request `processor_inputs` for an image prompt. The scheduler advances one encoder or denoiser pass per live cohort on each step and caps emitted tokens at the requested budget. The encoder stores committed KV in pages. Full-attention layers retain the sequence and sliding layers retain a bounded tail. Complete text prompt pages can be reused through the dispatcher's bounded radix index, including across requests with different generation budgets. With FP16 or BF16 on CUDA, cached prefill is reused only for the same ordered group of complete text prompts. A new group runs one bulk encoder pass so each prompt sees the same projection shape it would see without caching. Image-conditioned encoder pages stay private to the request. Each canvas reads the committed pages and builds temporary keys until finalization.

```mermaid
flowchart LR
    A[Text prompt or prepared image prompt] --> B[Encode committed tokens]
    B --> C[Encoder KV]
    C --> D[Refine draft canvas]
    D -->|More denoising passes| D
    D -->|Final canvas| E[Emit accepted tokens]
    E -->|More tokens requested| B
```

For sequential GPTQ, pass unpadded token-ID rows as `calibration_data` to `quantize_checkpoint` with `checkpoint_format="gptq_v2"`. Calibration replays the causal encoder with its mixed attention windows and observed expert routes. The decoder shares those packed projections, and its self-conditioning MLP stays in floating point. Prepared-image calibration, activation-based AWQ scaling, and raw-image preprocessing remain open. The expanded release shapes and a reduced checkpoint with the original projection widths were verified separately.

## Nemotron 3 Nano Omni prepared images and video

The standalone `nemotronh_nano_omni_reasoning_v3` route converts NVIDIA's BF16 checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2. Use group size 64 for the released expert widths. Conversion packs 6,004 Nemotron-H projections and retains the C-RADIO tower, media projector and auxiliary audio tensors in their original floating-point format. [Pinned BF16 release](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/tree/e5e9932441de940c9a62185c870ea5bcd4cd24e2)

For an image prompt, supply normalized `pixel_values` as `[patches, 3 * patch_size ** 2]` and integer `image_grid_hw` as one height-width patch grid per image. For a video prompt, supply normalized `pixel_values_videos` as `[frames, 3, height, width]` with a single prompt row. The released model repeats the last frame for an incomplete two-frame tubelet. Both prompt types use image token ID 18 for each projected patch group before pruning. The 2-by-2 spatial merge yields one token per four patches. Use separate requests for images and videos.

Before this route, `decoder_class()` rejected the released model type. Prepared media ran through the integrated `NemotronH_Omni_Reasoning_V3._merge_media()` path.

```mermaid
flowchart LR
    A["Prepared tensors and prompt IDs"] --> B["_prepare_media()"]
    B -->|Invalid grid or placeholder count| X["Raise ValueError"]
    B -->|Image patches| C["_RadioEncoder.encode_image()"]
    B -->|Video frames| D["_RadioEncoder.encode_video()"]
    C --> E["_RadioProjector"]
    D --> E
    E -->|Video pruning enabled| F["compute_retention_mask()"]
    F --> G["Compact embeddings and masks"]
    E -->|Images or unpruned video| H["StandaloneNemotronH prefill"]
    G --> H
    H --> I["Emit text tokens"]
    classDef rejected stroke:#b42318,color:#b42318
    class X rejected
```

Pass the prepared tensors directly to the model with `input_ids` or submit them as `processor_inputs` to `model.continuous_dispatch()`. Video pruning removes the corresponding placeholders before prefill. Each prepared-media request retains private cache pages and recurrent state, including when two videos have identical prompt IDs. Text-only prompts can reuse prefixes through the bounded radix index. NVIDIA CUDA BF16 can reuse identical complete text prompts to preserve projection shapes.

### Prepared mel audio

Supply `input_features` as `[clips, frames, 128]` floating-point log-mel frames. Set `input_features_mask` to a binary right-padding mask of shape `[clips, frames]` for clips with different lengths. The published audio placeholder is token ID 27. Use one placeholder for each projected audio feature. The processor budgets one terminal frame before the eightfold subsampling and caps the count at the encoded clip length. An unmasked equal-length batch uses every encoded audio frame.

The BF16 checkpoint's Parakeet tower and audio projector stay in floating point through AWQ GEMM and GPTQ v2 conversion. Audio may share a prompt with prepared images or a prepared video. Use the same fields in `processor_inputs` for continuous dispatch. Audio requests have private prefill state. Archives with only the previously supported vision weights continue to load.

```mermaid
flowchart LR
    A[Prepared frames and clip mask] --> B["_Subsampling"]
    B --> C["ParakeetEncoder Conformer layers"]
    C --> D["_MediaProjector"]
    D --> E{"Audio placeholder counts match"}
    E -->|Yes| F["Prefill with private media state"]
    E -->|No| X["Raise ValueError"]
    classDef rejected stroke:#b42318,color:#b42318
    class X rejected
```

Raw PCM processing, raw image and video preprocessing, ModelOpt FP8 and NVFP4 sources, and activation-calibrated quantization remain open for this route.

## Nemotron-Labs Diffusion text

The standalone `nemotron_labs_diffusion` route converts Base and Instruct text checkpoints at 3B, 8B and 14B to weight-only INT4 AWQ GEMM or GPTQ v2. Conversion keeps the checkpoint's `encoder` and `diffusion_head` weight names and copies the published tokenizer assets. The 3B-Base and 8B-Base checkpoints use a shortened 4096-position rotary configuration. The same runtime accepts the extended-context releases. [Publisher model family](https://huggingface.co/collections/nvidia/nemotron-labs-diffusion) · [Pinned 3B-Base release](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B-Base/tree/4bd78816ba988ca8b71b8f432b00b682572b236c)

For sequential GPTQ v2, supply unpadded token-ID rows through `calibration_data`. Calibration replays layers in the checkpoint's causal or bidirectional attention mode and accepts the model's mask token in diffusion calibration rows.

Use `model.ar_generate(input_ids, max_new_tokens=32)` for causal generation or `model.generate(input_ids, max_new_tokens=32, block_length=8)` for block refinement. Both return the prompt and generated IDs together with the number of model evaluations reported by the sampler. The block sampler supports causal or bidirectional prompt context, confidence-based unmasking and optional thinking budgets. For continuous diffusion use `model.continuous_dispatch()` and submit token IDs with a per-request budget.

```mermaid
flowchart LR
    A[Prompt] --> B[Prefill committed KV]
    B --> C[Refine masked block]
    C -->|Draft remains| C
    C --> D[Commit accepted block]
    D --> E[Emit tokens]
    D --> B
```

Each draft reads the request's paged prefix cache and supplies temporary KV for its current block. Only finalized tokens extend the cache. Continuous dispatch reuses prompt KV when the ordered batch of complete prompts and the attention mode match. The generation budget can change between runs. Partial prompt or batch matches run a full prefill, since bidirectional context depends on every prompt token and different prefill shapes can alter reduced-precision results. Each request receives its own writable tail page. Set `max_prefix_pages=0` to disable cross-request reuse.

The optional self-speculation adapter remains outside this route.

### Nemotron-Labs Diffusion VLM

The standalone `nemotron_labs_diffusion_vlm` route converts the released 8B decoder to weight-only INT4 AWQ GEMM or GPTQ v2 and keeps the Pixtral vision tower and projector in floating point. Pass normalized `pixel_values`, integer `image_sizes` in height-width order, and token IDs with the expanded image placeholders (ID 19). The number of placeholder tokens per image is the product of its height and width in merged 28-pixel patches. The runtime consumes prepared tensors. The publisher documents image resizing, pixel normalization and prompt construction. [Pinned VLM release](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-VLM-8B/tree/adca93d16471c1e07d594ae444d23e1876f6b365)

Use `NemotronLabsDiffusionVLMProcessor.load(src=path)` from `gptqmodel_torch.nemotron_labs_diffusion_processor` to prepare images with the in-tree tokenizer. Pass Pillow images or RGB uint8 CHW tensors in the rendered prompt's `<|image_start|>` order. Use `processor.process_messages(messages, images=images, add_generation_prompt=True)` to render the local chat template in the same call. The processor returns CPU tensors and preserves each image's own height and width when batching different sizes.

Use `model.generate(ids, max_new_tokens=32, steps=32, block_length=8, shift_logits=False, pixel_values=pixels, image_sizes=sizes)` for direct diffusion generation. Continuous dispatch accepts `pixel_values` and `image_sizes` as tensors in each request's `processor_inputs`. The vision tower runs once during prefill. Drafts and finalized blocks read that request's own paged KV. Text-only requests on the same checkpoint can reuse exact text prefills.

Sequential GPTQ v2 also accepts prepared image samples in `calibration_data`. Each such sample contains `input_ids`, `pixel_values` and `image_sizes`. Calibration runs the floating-point Pixtral tower once per prepared sample and uses the resulting prompt embeddings to fit the decoder projections.

## Dream v0

The `dream` route recognizes the published `Dream` checkpoint type and `DreamModel` architecture. Convert the Instruct or Base 7B BF16 checkpoint to INT4 AWQ GEMM or GPTQ v2. Sequential GPTQ also takes unpadded token-ID rows, which can include the model's mask token to calibrate denoising activations. Both release indexes contain 339 tensors and 196 packable projections. Their canonical name and shape SHA-256 is `0dc452da980466275cacb3cbd86f64cc6bf2dd61fda70fa8a42ab50f678b7928`. [Instruct checkpoint](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/tree/05334cb9faaf763692dcf9d8737c642be2b2a6ae) · [Base checkpoint](https://huggingface.co/Dream-org/Dream-v0-Base-7B/tree/6572adb5535263e4d1a337b56942ba48b6dee2a9)

Pass a rank-two token-ID tensor to `model.diffusion_generate(input_ids, max_new_tokens=32, steps=16, alg="entropy")`. The result includes the original prompt followed by the completed canvas. The converter copies the checkpoint's generation settings and tokenizer assets. Prepare token IDs with a tokenizer that understands the publisher's `vocab.json` and `merges.txt` assets.

The standard `GPTQModel.load` tokenizer uses TokeNicer's native BPE for the original Dream-v0 assets when the installed TokeNicer build can represent their vocabulary and merges. The Dream tokenizer owns pre-tokenization, added tokens, padding, and attention masks. Older builds and tokenizers whose legacy tables have been exposed for mutation use the Python BPE path.

```mermaid
flowchart LR
    A[Prompt token IDs] --> B[Append mask tokens]
    B --> C[Bidirectional packed model]
    C --> D[Shift logits and refine masked positions]
    D -->|Remaining steps| C
    D -->|Final step| E[Emit completed tokens]
```

`model.continuous_dispatch(generation_kwargs={"steps": 16, "alg": "entropy"})` accepts concurrent requests and groups compatible prompt lengths, budgets, and EOS settings. Each dispatch step advances one denoising pass per active cohort. A request emits tokens after its final pass. Mutable canvas tokens can change the context of every prompt position, so Dream recomputes keys and values at each pass and does not retain paged KV or share radix prefixes.

## LLaDA2 MoE

The `llada2_moe` route supports 2.0, 2.0 Mini Preview, 2.0 Flash Preview, 2.0 CAP, 2.1 and 2.2. Set `llada_version` in your local checkpoint's `config.json` when converting a 2.0 or 2.1 release. Their checkpoint geometry is shared, and the version selects the denoising and editing policy. The block routing and edit tokens identify 2.2. [LLaDA2.0 Mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini/tree/dad945cac317da394b390f82c7b40691d8a881ed) · [LLaDA2.2 Flash](https://huggingface.co/inclusionAI/LLaDA2.2-flash/tree/9b78da3f9149f1e239fb6d15f20a326fde574b9f)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| BF16 checkpoint conversion | Integrated quantizer | Weight-only AWQ GEMM and GPTQ v2, plus sequential GPTQ |
| Packed block diffusion | Request-local KV and continuous dispatch | Shared versioned sampler, native paged KV, and bounded radix reuse |

The sequential GPTQ quantizer accepts token ID rows, including masked calibration positions. For 2.2, provide complete routing blocks so the router measures the released token grouping. Activation-based AWQ scaling remains available through the integrated quantizer.

Call `model.generate(input_ids, gen_length=32, block_length=32, steps=8)` for one row. For concurrent requests, call `model.continuous_dispatch(generation_kwargs={"block_length": 32, "steps": 8})` and submit prompt token IDs. The scheduler advances one refinement per live request at each step. It emits tokens after the versioned sampler completes the request. A generator supplied to `generation_kwargs` gives each request a private copy of that random state.

```mermaid
flowchart LR
    A[Prompt token IDs] --> B[Versioned refinement]
    B --> C{Complete page matches prefix}
    C -->|Match| D[Read history pages with current block keys]
    C -->|Miss| G[Compute and index complete pages]
    G --> D
    D --> E[Update masks and edits]
    E -->|More refinement| D
    E -->|Next block| C
    E -->|Completed request| F[Emit tokens]
```

The packed decoder projects grouped queries, keys and values from the original fused tensor. For 2.2, every routing block selects a candidate set of experts before each token selects its own routes. The dispatcher rounds `page_size` up to a whole number of diffusion blocks. Its radix index keys each complete page by the preceding page, the diffusion block length and the exact committed token IDs. Prompt and completed generation pages can be reused across requests with different budgets. A partial page stays private until it fills, and attention reads temporary keys for the current mutable block. Use `max_prefix_pages=0` to disable cross-request reuse.

## Moshi temporal decoder

The `moshi` route runs the temporal text head on token IDs or caller-provided fused embeddings. The Moshika composite contains 259 temporal tensors, including 192 packable projections. The temporal name and shape SHA-256 is `254fa9f63a6e4a576b96f5dbe5abef02f8963fa88150445cd8b49b5c2f9a6745`. [Pinned Moshika release](https://huggingface.co/kmhf/hf-moshika/tree/76da40229d1efa01b9597b01790b77534b6b4c7e)

Use `quantize_moshi_temporal_checkpoint` from `gptqmodel_torch.checkpoint` to select the temporal weights from a local composite release. Use `quantize_checkpoint` for an already extracted temporal checkpoint. Weight-only conversion supports AWQ GEMM and GPTQ. Sequential GPTQ accepts unpadded token ID rows and prepared rows with matching `input_ids` and `inputs_embeds`. The embeddings supply the activations for a prepared row.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Composite checkpoint extraction and packing | Integrated extractor and quantizer | Explicit temporal extraction and packing through the standalone converter |
| Text and fused-prompt generation | Integrated Moshi decoder | Standalone decoder with paged sliding-window KV and continuous dispatch |

```mermaid
flowchart LR
    A[Moshi composite checkpoint] --> B[Select temporal decoder tensors]
    B --> C[Quantize and save temporal tensors]
    C --> D[Load packed temporal decoder]
    E[Text IDs or fused embeddings] --> D
    D --> F[Paged sliding-window KV]
    F --> G[Dispatch text tokens]
```

Pass row-aligned fused embeddings as `processor_inputs={"inputs_embeds": embeddings}` when submitting a request. The dispatcher owns a private copy of that prompt. Text-only requests can share radix pages, and fused prompts establish request-private KV. Mimi waveform encoding and decoding, the processor, and the separate autoregressive depth decoder for audio codebooks remain outside this temporal route.

## Ricursive Ripple

The `ricursive` route converts the BF16 Ripple-65B Preview and Base Preview checkpoint layouts to INT4 AWQ GEMM or GPTQ v2. Sequential GPTQ accepts unpadded token IDs and records the blended value projection input independently of query and key. Both BF16 releases contain 1,203 tensors, including 640 packable projections. Their canonical tensor name and shape SHA-256 is `42ea993abc96d415e59d0e3a7c50798541f952a7e9aaa34b45a980fbc9ba715e`. [Pinned Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview/tree/d58dbcf43344e27494a40cec6727e180450f4a6b) · [Pinned Base Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Base-Preview/tree/6187d1108a25fcc31681ec942ec3c581721b9fe1)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| BF16 checkpoint conversion | Integrated quantizer | Weight-only AWQ GEMM and GPTQ v2, plus calibrated GPTQ |
| Packed causal decoding | Integrated Ripple loader | CPU and CUDA append, continuous dispatch, and radix reuse |

```mermaid
flowchart LR
    A[Scaled token embeddings] --> B[Decoder residual stream]
    A --> C[ripple_value_input]
    B --> C
    C --> D[Value projection]
    B --> E[Query, key, and gate projections]
    D --> F[Full or sliding KV pages]
    E --> F
    F --> G[ContinuousDispatch]
```

Global layers omit rotary position transforms. Local layers rotate Q and K in FP32 with checkpoint-precision sine and cosine tables, then use the configured sliding window. The value projection blends each token's original scaled embedding with the layer input after normalization. Run checkpoint conversion against the BF16 release directory. The publisher's NVFP4 release uses a different packed format.

## Tokenize text from local checkpoint assets

Use `gptqmodel_torch.load_tokenizer` with local checkpoint assets. The wheel includes loaders for serialized tokenizer graphs, binary SentencePiece models, and tiktoken-format rank files. TokeNicer compiles its native engine on supported CPython installations with a C compiler and Python headers. For local chat templates, use `gptqmodel_torch.tokenization.load_chat_template`. The wheel's `moses` and `roformer` extras supply the legacy text processing required by the corresponding checkpoints.

```python
from pathlib import Path

from gptqmodel_torch import load_tokenizer

packed = Path("/path/to/packed")
tokenizer = load_tokenizer(src=packed / "tokenizer.json")
input_ids = tokenizer.encode("Hello", add_special_tokens=True)
```

| Asset | `format` | Loader options |
| --- | --- | --- |
| `tokenizer.json` | `serialized` (default) | The graph supplies normalization, vocabulary, post-processing and decoding. |
| Binary SentencePiece model | `sentencepiece` | Pass `add_bos` or `add_eos` to select special-token insertion. |
| BPE rank file | `tiktoken` | Supply the checkpoint's `pattern` and `special_tokens`. Pass `expected_hash` to verify the vocabulary. |
| Qwen BPE `vocab.json` | `qwen_bpe` | Pass local `merges` and `config` paths. |

The explicit serialized loader prefers TokeNicer for Qwen2, Qwen3, and Qwen4 graphs that match the released byte-level split, normalization, and plain added-token settings. The installed TokeNicer version must initialize both native BPE encoding and ByteLevel decoding. Eligible BART/RoBERTa and SmolLM2 graphs additionally require native ByteLevel pre-tokenization. Other explicit graphs use Hugging Face Tokenizers. Both providers return token IDs from `encode` and text from `decode`.

#### Tokenicer integration

GPT-QModel resolves checkpoint assets under its checkpoint access policy and gives
Tokenicer the tokenizer assets and load options. Tokenicer owns tokenizer selection,
initialization, normalization, conversion, encoding, decoding, and chat templates.
GPT-QModel processors consume the resulting provider to assemble model inputs.

```mermaid
flowchart LR
    A["GPTQModel.load or gptqmodel_torch.load_tokenizer"] --> B["GPT-QModel checkpoint access"]
    B --> C["Tokenicer checkpoint provider or local asset loader"]
    C --> D["Encode, decode, and chat templates"]
    C --> E["Model processor"]
```

| Operation | Before migration | With Tokenicer |
| --- | --- | --- |
| Checkpoint provider initialization | GPT-QModel tokenizer runtime | Tokenicer compatibility layer |
| Standalone tokenizer assets | GPT-QModel selected and loaded the graph | GPT-QModel adapts the public arguments and calls Tokenicer |
| Vocabulary, templates, and text conversion | GPT-QModel provider implementations | Tokenicer provider implementations |


Standalone conversion now copies `spiece.model`, `sentencepiece.bpe.model`, `source.spm`, `target.spm` and `target_vocab.json` into the packed directory alongside the previously supported tokenizer assets. Pass the local file and its format explicitly. For raw engines, apply the checkpoint's vocabulary mapping and prompt formatting when the model requires them.

```mermaid
flowchart LR
    A[quantize_checkpoint] --> B[Packed checkpoint assets]
    B --> C[load_tokenizer with asset format]
    C --> D[In-tree asset loader]
    D --> E[Token IDs for calibration or decoding]
```

## Prepare images for LLaVA checkpoints using CLIP

`ClipImagePreprocessor.load(src=directory)` reads CLIP settings from the local processor sidecar and returns the batched NCHW `pixel_values` accepted by standalone LLaVA. It accepts uint8 RGB PyTorch tensors in CHW or NCHW order. Install Pillow if you want to pass a Pillow image. Pass expanded token IDs alongside the pixels, or use the prompt processor below.

```python
from gptqmodel_torch.clip_image import ClipImagePreprocessor

preprocess = ClipImagePreprocessor.load(src="/path/to/packed")
pixel_values = preprocess(rgb_image)
logits = model(input_ids=input_ids, pixel_values=pixel_values).logits
```

To assemble one rendered chat prompt, install the optional `tokenizers` package. Supply the role markers and generation prefix used by your checkpoint and one raw image per placeholder, in prompt order. The returned dict can also be supplied as `processor_inputs` to continuous dispatch.

```python
from gptqmodel_torch.llava_prompt import LlavaPromptProcessor

prepare = LlavaPromptProcessor.load(src="/path/to/packed")
inputs = prepare("USER: <image>\nDescribe the image. ASSISTANT:", images=rgb_image)
logits = model(**inputs).logits
```

This path supports generic `TokenizersBackend` and `PreTrainedTokenizerFast` checkpoints, plus the byte-fallback BPE `LlamaTokenizer` serialized with LLaVA 1.5 (`legacy=false`, BOS enabled and EOS disabled). The local `tokenizer.json` must encode the complete normalization, added tokens, and optional BOS/EOS postprocessor. Use `add_special_tokens=False` when the rendered string already includes them. The LLaVA processor settings must specify the CLIP patch size, one extra CLS token and the model’s feature selection strategy. Tokenizer subclasses with Python-specific behavior and message-to-chat-template rendering require their original processor.

## GOT-OCR2

The `got_ocr2` route converts the official dense safetensors to weight-only INT4 AWQ GEMM or GPTQ v2 and serves the packed Qwen2 decoder on CPU and CUDA. The image tower, feature projector, norms, and tied word embeddings retain their floating-point weights. The converter accepts the original checkpoint prefixes and writes the canonical module names.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion | Unsupported | AWQ GEMM or GPTQ v2 |
| Packed image-to-text decoding | Unsupported | Prepared image patches, cached continuation, and continuous dispatch |
| Text-only decoding | Unsupported | Shared Qwen2 paged cache and radix prefix reuse |

```mermaid
flowchart LR
    A[Normalized image patches] --> B[Patch tower and projector]
    C[Prompt with image placeholders] --> D[Image-token decoder]
    B --> D
    D --> E[Packed Qwen2 decoder]
    E --> F[Request-private media KV pages]
    G[Text-only prompt] --> H[Qwen2 text radix cache]
```

Pass normalized `pixel_values` in `[images, 3, 1024, 1024]` order and expand each image to 256 occurrences of token ID `151859`. The two strided convolutions reduce the 64 × 64 patch grid to 16 × 16, which determines the placeholder count. The release config still records `image_seq_length=576`. For multiple images or pages, supply each row's patches in placeholder order. Submit the same tensors as `processor_inputs` for continuous dispatch. The input API starts with prepared pixels and token IDs. Standalone activation-calibrated GPTQ is a separate route.

GOT-OCR2 uses the same attention path for unpadded direct and paged decoding. A fully visible padding mask reduces to the implicit mask for causal prefill and single-token continuation. Padding and cached multi-token causality still control which keys the model can see.

The complete release has 471 physical BF16 tensors, including 168 quantizable projections. The normalized inventory including the tied head has 472 named tensors and shape SHA-256 `98319eb524fa8c5a76c4aa25dceee7a260d53b13038ab610b69a765cb8f19c1b`. Global vision attention bounds the number of score elements in each query tile. [Pinned release](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf/tree/d3017ef2c2c1395888c8d635c5e0508bcb0ac78d) · [Transformers behavioral reference](https://huggingface.co/docs/transformers/model_doc/got_ocr2)

## DeepSeek-OCR2

The `deepseek_ocr2` route converts the published dense checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2 with `group_size=64`. It accepts the original indexed checkpoint tagged `deepseek_vl_v2` and `DeepseekOCR2ForCausalLM` and the native `deepseek_ocr2` configuration. The two releases contain identical weights. Conversion packs the language decoder's attention, dense FFN, routed experts, and shared experts. It preserves the vision weights, projector, router, token embeddings, and output head. The runtime holds the router weights and computes routing in FP32.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion | Unsupported | AWQ GEMM and GPTQ v2 |
| OCR decoding | Unsupported | Prepared global images and optional local tiles with continuous dispatch |
| Text decoding | Unsupported | Causal inference with paged KV and text radix prefix reuse |

```mermaid
flowchart LR
    A[Global images and local tiles] --> B[Shared SAM tower]
    B --> C[Vision decoder with learned queries]
    C --> D[Local and global features and separator]
    D --> E[Packed MoE language decoder]
    F[Prompt with expanded image tokens] --> E
    E --> G[Request-private media KV pages]
    H[Text-only prompt] --> I[Text radix cache]
```

Pass normalized `pixel_values` in `[images, 3, 1024, 1024]` order and optional `pixel_values_local` in `[tiles, 3, 768, 768]` order. Pass `num_local_patches` with one tile count per image, including zeros. Reserve `144 × tile_count + 257` occurrences of image token `128815` per image. Groups are ordered by prompt row and then by image, with local features followed by the global view and a separator. Submit the same prepared inputs as `processor_inputs` to continuous dispatch. This route begins with normalized pixels and expanded token IDs.

Both releases normalize to 2,707 tensors including 2,196 packable projections. The canonical name and shape SHA-256 is `64870dc8a08a5d5fd0b6c13d1e31e9bbf723419b98fdcc9d16fb149997e92a66`. [Pinned official release](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/tree/aaa02f3811945a91062062994c5c4a3f4c0af2b0) · [Pinned native configuration](https://huggingface.co/deepseek-community/DeepSeek-OCR-2/tree/838dc37567aa97106fcd590e2be6a8f279881813) · [Transformers behavioral reference](https://github.com/huggingface/transformers/tree/v5.26.0/src/transformers/models/deepseek_ocr2)

## HunyuanOCR

The `hunyuan_vl` route converts the HunyuanOCR 1.5 and 1.0 base weights to weight-only INT4 AWQ GEMM or GPTQ v2 with `group_size=128`. The converter accepts both the nested 1.5 configuration and the flat 1.0 configuration. It packs 168 language projections and retains the vision tower, patch merger, norms, and tied token weights.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion | Unsupported | AWQ GEMM and GPTQ v2 |
| OCR decoding | Unsupported | Prepared image patches, cached continuation, and continuous dispatch |
| Text decoding | Unsupported | Causal inference with paged KV and radix prefix reuse |

```mermaid
flowchart LR
    A[Prepared patches and image grids] --> B[Vision encoder and row merger]
    B --> C[Image placeholder embeddings]
    D[Expanded prompt tokens] --> E[Four-axis rotary positions]
    C --> F[Packed Hunyuan decoder]
    E --> F
    F --> G[Request-private media KV pages]
```

Pass `pixel_values` as a flat matrix with 768 values per patch and `image_grid_thw` with one `[1, height, width]` patch grid per image. Each spatial dimension divides into whole 2 × 2 merge blocks. Reserve `(height / 2) × (width / 2 + 1) + 2` occurrences of image token `120120` for each image. The extra column marks image row endings and the two outer tokens hold the learned image boundaries. The decoder supplies text position, width, height, and image ordinal to the four-axis rotary embedding. Submit the same prepared inputs as `processor_inputs` for continuous dispatch.

The 1.5 release stores both copies of the tied token weights. The 1.0 release stores the embedding only. Both layouts normalize to 714 tensors with canonical name and shape SHA-256 `4b946dab7843593855847d33bbfdfe8f36022e5696a46b95ed8f96bb3c75468b`. [Pinned HunyuanOCR 1.5](https://huggingface.co/tencent/HunyuanOCR/tree/47644ecc4fc854efa4f505155158831f36773ee4) · [Pinned HunyuanOCR 1.0](https://huggingface.co/tencent/HunyuanOCR/tree/47644ecc4fc854efa4f505155158831f36773ee4/v1.0) · [Transformers behavioral reference](https://github.com/huggingface/transformers/tree/v5.26.0/src/transformers/models/hunyuan_vl)

## Unlimited-OCR

The `unlimited_ocr` and `unlimited-ocr` routes convert the dense release to weight-only INT4 AWQ GEMM or GPTQ v2 with `group_size=64`. Conversion packs 2,196 text projections and retains the SAM and CLIP towers, multimodal projector, router, embeddings and output head. The runtime computes the router in FP32. Activation-calibrated quantization and raw image preparation remain outside this standalone route. [Pinned Baidu release](https://huggingface.co/baidu/Unlimited-OCR/tree/17613a82366d5139300f00cf8984aef90dbfe57f)

| Operation | Previous standalone behavior | Current standalone behavior |
| --- | --- | --- |
| Dense checkpoint conversion | Unsupported | AWQ GEMM and GPTQ v2 |
| OCR decoding | Unsupported | Prepared global views and optional local mosaics |
| Continuous decoding | Unsupported | Private media pages and shared text prompt pages |

Pass normalized `pixel_values` with shape `[images, 3, 1024, 1024]` and optional `pixel_values_local` with shape `[tiles, 3, 640, 640]`. The encoder uses the release's antialiased bicubic resize for SAM and CLIP position grids. Supply `num_local_patches` and `patches_grid` in image order. Each grid is `[columns, rows]` and each image consumes `273 + 10 × rows × (10 × columns + 1)` occurrences of token `128815`. Use 273 for an image with zero local views. Continuous dispatch accepts the same prepared inputs as `processor_inputs`.

The decoder attends to the entire prompt and the most recent 128 generated positions. Text radix reuse is limited to complete prompt pages because generated KV depends on where the prompt ends. Media pages are request-private. Generated pages remain resident for the lifetime of the request, and the reference window mask controls which positions each query can see.

## Prepare Qwen-VL images in the standalone runtime

`QwenVLImageProcessor` reads checkpoint image settings and uses the in-tree tokenizer to expand image markers in one rendered prompt. It accepts Pillow images or uint8 RGB tensors in CHW format. Use one `<|image_pad|>` marker and preserve the checkpoint's vision delimiters for each image, in prompt order.

```python
from gptqmodel_torch.qwen_image import QwenVLImageProcessor

prepare = QwenVLImageProcessor.load(src=checkpoint_directory)
inputs = prepare(rendered_prompt, images=images)
result = model(**{name: value.to(model.device) for name, value in inputs.items()})
```

For continuous dispatch, pass the token IDs to `submit` and pass the patches, grid, and modality IDs in `processor_inputs`. The same prepared rows work with GPTQ calibration on families that expose a standalone media calibration plan. The processor supports Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and SenseNova Loop, including the original Qwen2-VL releases with separate BPE and special-token assets. [Qwen2-VL processor](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/blob/1860c46f12b7449d0f5b426a7474ab715342bc65/preprocessor_config.json) · [Qwen3.5 processor](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/preprocessor_config.json) · [SenseNova Loop processor](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/ca05fa026b14e19a897afaa0c38d07809e84aabb/processor_config.json)

## Decode from InternVL image tiles and video frames

The `internvl` route accepts prepared image tiles and video frames in one `pixel_values` tensor with shape `[tiles, 3, height, width]`. For the published InternVL3.5-HF 1B, 2B, and 4B checkpoints, each 448 × 448 tile corresponds to 256 occurrences of image token ID `151671` in the prompt. Flatten image tiles and video frames into the order of their placeholder groups. Continuous dispatch encodes the pixels once and retains the conditioned KV pages for that request.

```python
dispatcher = model.continuous_dispatch(page_size=32)
dispatcher.submit("media", prompt_ids, max_new_tokens=32, processor_inputs={"pixel_values": pixel_values})
for _ in range(32):
    for request_id, token, done in dispatcher.step():
        print(request_id, token, done)
```

AWQ GEMM and GPTQ v2 keep the vision tower and projector dense and pack the Qwen text projections. The released 1B and 2B checkpoints each contain 753 tensors and the 4B checkpoint contains 841. [InternVL3.5-1B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF/tree/9191dbccf312b537016f041b25d61c72e7c5c9f3) · [InternVL3.5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF/tree/3f301ffcf3dcbb47893afae6650ea3e78d96fb6d) · [InternVL3.5-4B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF/tree/6bd4487402110ef9889ba50eb7aefeb302526fed)

```mermaid
flowchart LR
    A[Prepared tiles and video frames] --> B[Vision tower and patch merger]
    B --> C[Projected image placeholder embeddings]
    C --> D[Packed Qwen decoder]
    D --> E[Request-local paged KV and continuous decoding]
```

## Intern-S1 Mini and Intern-S1

The `interns1` route uses the same tiled vision path shown above with a dense Qwen3 decoder for Mini and a Qwen3 MoE decoder for Intern-S1. Both checkpoints support weight-only AWQ GEMM and GPTQ v2 plus sequential GPTQ. Conversion packs the language projections and preserves the source floating-point tensors for the router, vision tower, projector, embeddings and output head. The published Mini and MoE safetensors contain 841 and 37,630 tensors, with 252 and 36,472 packed projections respectively. [Intern-S1 Mini](https://huggingface.co/internlm/Intern-S1-mini/tree/0f25c8f60f4190a18dd6620c94bdccedbebc208d) · [Intern-S1](https://huggingface.co/internlm/Intern-S1/tree/4ecad381e28293c4825793f113327cc016cdcbda)

Pass normalized image tiles and sampled video frames in one `pixel_values` tensor of shape `[tiles, 3, 448, 448]`, in prompt order. Each tile replaces 256 occurrences of token `152957` in the published model prompts. Pass the same fields to `processor_inputs` for continuous dispatch. The dispatcher encodes the prepared tiles once per request and stores their conditioned KV in private pages. Text-only requests can share radix prefixes.

Sequential GPTQ accepts unpadded token ID sequences and mappings containing `input_ids` and prepared `pixel_values`. A supplied `attention_mask` must contain all ones. The calibration path captures projected media before replaying the dense and routed layers. Raw media preprocessing remains separate.

Intern-S1-Pro uses the separate `interns1_pro` checkpoint format. [Intern-S1-Pro](https://huggingface.co/internlm/Intern-S1-Pro/tree/054ef1ef4bb7eaf0543502954e34dfb082f4fad9)

## Intern-S2 Preview 35B and 397B

The `intern_s2_preview` route runs text and prepared image and video generation through the shared Qwen3.5-MoE decoder and vision tower. Weight-only AWQ GEMM and GPTQ v2 support the BF16 and block-scaled FP8 releases. The 35B checkpoint uses fused expert banks and the 397B checkpoint stores separate projections. Their normalized causal inventories contain 31,666 and 93,411 tensors, with 30,970 and 92,535 packed projections respectively. [Intern-S2 Preview](https://huggingface.co/internlm/Intern-S2-Preview/tree/4f57cab513689b089019fce4ad24e26520df183c) · [Intern-S2 Preview 397B](https://huggingface.co/internlm/Intern-S2-Preview-397B/tree/f4ed28782e23ad9fb4e4895b9069dcd889f5e2a1)

The FP8 sources store E4M3 weights with FP32 scales for 128 × 128 blocks. Conversion reads matching expert weight and scale ranges from each fused 35B bank and uses the same bounded dequantizer for the split 397B projections. The 397B FP8 release's auxiliary tensors belong to its MTP head. [Intern-S2 Preview FP8](https://huggingface.co/internlm/Intern-S2-Preview-FP8/tree/c7a82dbb395728279411dc0aa2b11b75428f09b4) · [Intern-S2 Preview 397B FP8](https://huggingface.co/internlm/Intern-S2-Preview-397B-FP8/tree/b9b98067e5a0cea541b9e4a2739c0aa7a5ddb667)

Pass `input_ids`, optional `attention_mask`, and paired `pixel_values` and `image_grid_thw` or `pixel_values_videos` and `video_grid_thw`. The decoder identifies image and video slots from the token IDs. For video, keep the publisher's prompt layout. Each temporal patch has a text timestamp, a vision-start token, its spatially merged video tokens, and a vision-end token. The timestamp is the midpoint of the first and last sampled frame in the patch and uses one decimal place. For example, frame indices `[1, 7, 10]` at 5 FPS produce `<0.8 seconds>` and `<2.0 seconds>` with temporal patch size 2 and the last frame repeated. Each timestamped video patch starts its own temporal rotary coordinate.

Pass the same prepared media fields to `processor_inputs` for continuous dispatch. Media coordinates and recurrent state stay with the request. Text-only requests can share radix pages. Sequential GPTQ accepts unpadded token ID rows and mappings containing the same prepared input fields.

Conversion preserves `model.time_series.*`, `mtp.*`, and `time_series_forecaster.*` at their original names and dtypes. Time-series inputs, the 397B numeric forecasting head, and MTP speculative decoding remain outside the causal text and visual route.

## Raon1-Mini text

The `raon1_mini` route converts the published final and preview MXFP8 checkpoints, or dense Raon1-Mini weights, to AWQ GEMM or GPTQ v2. Use `group_size=32` for the released projection widths. Sequential GPTQ also accepts unpadded token ID calibration rows. Conversion packs the attention and expert projections while preserving the residual-stream selectors, router, steering vectors, and the embedding and output head. [Final MXFP8 release](https://huggingface.co/KRAFTON/Raon-1-mini/tree/cbb5887d8e04eb8f24b587f23e4947abb8f9bb9c) · [Preview MXFP8 release](https://huggingface.co/KRAFTON/Raon-1-mini-preview/tree/1397fd82fa2a526f3a7150c3728f72944c4e4269)

Pass token IDs to `load_checkpoint` inference or continuous dispatch. MLA layers store KV in the pager and RDA layers store their convolution window and recurrent state with each request. The final checkpoint uses its configured default reasoning effort. Supply `reasoning_effort` per direct sequence or when creating a dispatcher. Each dispatcher shares radix prefixes within its configured effort.

```mermaid
flowchart LR
    A[Token IDs] --> B[Raon residual streams]
    B --> C[MLA layers and paged KV]
    B --> D[RDA layers and recurrent state]
    C --> E[SiTU experts and output logits]
    D --> E
```

## Decode Mage-VL text, images and video

The `mage_vl` route accepts prepared media and uses the released Qwen3 decoder's one-dimensional text positions. `quantize_checkpoint` supports weight-only AWQ GEMM and GPTQ v2, plus activation-calibrated GPTQ v2 for text and prepared media. It packs 252 language projections and keeps the vision tower and patch merger in floating point. The two published model shards contain 696 tensors. The tensor name and shape SHA-256 is `a3479df8cd696075b9d1b24efeaf20cb569c0770f46425b4170c9debca7c9533`. [Pinned Mage-VL release](https://huggingface.co/microsoft/Mage-VL/tree/d88b153285f1633a61b2f693c59c8576693af185)

Pass the native processor's flat `pixel_values`, `image_grid_thw`, and per-patch `patch_positions` to the model or in `processor_inputs` for continuous dispatch. Native video uses the same image fields with frame patches in prompt order. The direct video form uses `pixel_values_videos`, `video_grid_thw`, `patch_positions`, and video placeholders. The vision tower attends independently within each temporal window. Media requests use private KV pages, and text-only requests can reuse radix prefixes.

GPTQ calibration accepts unpadded token IDs and mappings with those prepared media tensors. Conversion copies the processor and tokenizer assets and the optional `streammind_gate.safetensors` file. Raw media preparation, neural-codec processing, and StreamMind gate execution are outside this standalone route.

## Decode Muse Glimmer text, images and video

The `muse_glimmer` route packs 416 language projections in AWQ GEMM or GPTQ v2 and keeps the vision tower and adapter in floating point. The two published BF16 shards contain 1,436 tensors. The name and shape map has SHA-256 `f1e91a76b9a02f0865ae7722a4b4227e3899075b65192aa8739b8dda16d91363`. [Pinned Muse Glimmer release](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)

Pass flattened raster-order `pixel_values` and `image_grid_thw` for images, or `pixel_values_videos` and `video_grid_thw` for video. Use one `[frames, height, width]` patch grid per item and expand each item to `frames * height * width / 4` image or video placeholders. Continuous dispatch accepts the same prepared fields in `processor_inputs`. Media requests keep their KV private, and text requests can reuse radix pages for both sliding and full attention.

For activation-calibrated GPTQ, pass unpadded token IDs or mappings containing those prepared inputs as `calibration_data`. Raw media preprocessing and DFlash speculative decoding require a separate route.

## Decode original InternVL chat checkpoints

Use the `internvl_chat` route for the OpenGVLab `InternVLChatModel` checkpoint layout.
It uses the published fused vision QKV, `mlp1` projector, and the checkpoint's
Llama, Phi-3, InternLM2, Qwen2, Qwen3, or Qwen3 MoE text decoder. Weight-only INT4
AWQ GEMM and GPTQ v2 pack the language projections. The vision tower and
projector stay dense.

Supply `img_context_token_id` from the checkpoint tokenizer's `<IMG_CONTEXT>`
entry unless it is already set in the config. Each 448 × 448 tile in the
verified releases replaces 256 markers in the token IDs. Pass tiles in prompt
order as `pixel_values` or provide projected `visual_features`. Optional
`image_flags` select which tiles contribute features. The same arguments go in
`processor_inputs` for continuous dispatch.

```python
dispatcher = model.continuous_dispatch(page_size=32)
dispatcher.submit(
    "media", prompt_ids, max_new_tokens=32,
    processor_inputs={"pixel_values": pixel_values, "img_context_token_id": context_token_id},
)
```

```mermaid
flowchart LR
    I[Prepared tiles] --> V[Fused-QKV vision tower and projector]
    V --> F[Projected features]
    P[Precomputed visual features] --> F
    F --> M[Select tiles and fill context markers]
    M --> D[Packed text decoder and request-local paged KV]
```

## Decode Aria text and images

The `aria_text` route takes token IDs. The `aria` route also accepts normalized `pixel_values` shaped `[images, channels, height, width]` and an optional boolean `pixel_mask` shaped `[images, height, width]`. Supply the expanded image-token placeholders in prompt order. The released projector uses 128 tokens for a 490-pixel tile and 256 for a 980-pixel tile. Pass the same media tensors through `processor_inputs` to continuous dispatch.

| Entry point | Before | After |
| --- | --- | --- |
| INT4 conversion and paged decoding | Integrated loader | Standalone `aria_text` and `aria` routes |

```mermaid
flowchart LR
    A[Aria checkpoint] --> B[Normalize transposed or split expert tensors]
    B --> C[Pack the language projections]
    I[Prepared image tiles and pixel masks] --> V[Masked patch encoder and learned queries]
    V --> P[Fill image prompt slots]
    P --> D[Paged language decoder]
    C --> D
```

Weight-only INT4 AWQ GEMM and GPTQ v2 cover 5,572 language projections in each release. Embeddings, the language head, routers, vision tower, and image projector stay in floating point. The canonical shape inventory has 6,114 tensors for the current release and 6,112 for the Base and sequential-expert releases. The respective SHA-256 digests are `beb0bed709a5a64c666f021561bcf93763c30b5029f9fcb5d492873d6e2d74e9` and `4109184d5fa3e73c15861b175350904f315529e51660243e67e547be1b088ca0`. [Pinned Aria release](https://huggingface.co/rhymes-ai/Aria/tree/53a09c77895d7025efa6239ea71cf1a8991064e8) · [Pinned Base 8K release](https://huggingface.co/rhymes-ai/Aria-Base-8K/tree/04fa0334dd208bb8824cb67e00ab9e96d44b8c7e) · [Pinned Base 64K release](https://huggingface.co/rhymes-ai/Aria-Base-64K/tree/bef65944315b913f8899a575337d578df487866e) · [Pinned sequential-expert release](https://huggingface.co/rhymes-ai/Aria-sequential_mlp/tree/5d840d64b8eb48b504791e9980f11a476a0ad823)

## Gemma 4 media inputs

Standalone `gemma4` consumes flattened RGB patches with two-axis positions for images and video. Its audio inputs use batched mel spectrograms and time masks. Pass the expanded `input_ids`, `mm_token_type_ids`, and corresponding media tensors to the model or as `processor_inputs` to continuous dispatch.

`Gemma4ImageProcessor` prepares raw still images for regular Gemma 4 checkpoints and GEV-26B-Decide. It reads the local image processor and tokenizer assets before resizing Pillow images or uint8 RGB CHW tensors. It expands each `<|image|>` marker in a rendered prompt and encodes the expanded prompt with the in-tree tokenizer.

```python
from gptqmodel_torch.gemma4_image import Gemma4ImageProcessor

prepare = Gemma4ImageProcessor.load(src=checkpoint_dir)
inputs = prepare("Describe <|image|>.", images=image)
output = model(**inputs)
```

Pass `add_special_tokens=False` when the rendered chat template already inserts its special tokens. Video, audio, and Gemma 4 Unified continue to take prepared tensors from their respective preprocessing paths. [Published Gemma 4 processor assets](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)

```mermaid
flowchart LR
    A[Raw images] --> B[Gemma4ImageProcessor]
    B --> C[Padded RGB patches and positions]
    D[Rendered prompt with image markers] --> B
    B --> E[Expanded prompt]
    E --> F[Shared tokenizer]
    F --> G[Token IDs and media types]
    C --> H[Standalone conditional prefill]
    G --> H
```

Gemma 4 and Gemma 4 Unified replace image, video, and audio placeholder IDs with the text configuration's padding ID before embedding. Text-only continuous dispatch uses the same substitution for prompt tokens and generated tokens while preserving the IDs returned to the caller. Prepared media enters the existing conditional prefill path.

```mermaid
flowchart LR
    A[Queued token IDs] --> B{Prepared media}
    B -->|No| C[Map placeholders to the text padding ID]
    C --> D[Paged text decoder]
    B -->|Yes| E[Conditional prefill with media]
    E --> D
    D --> F[Emit original sampled IDs]
```

## Gemma 4 26B-A4B MoE

The `gemma4` route converts the published Gemma 4 26B-A4B checkpoint to INT4 AWQ GEMM or GPTQ. Use group size 64 with the full release. The dense and expert feed-forward widths are 2,112 and 704, respectively. Sequential GPTQ accepts unpadded token-ID rows. The converter preserves the floating-point router gains, branch norms, token embeddings, and vision tower. It packs the expert gate, up, and down projections from bounded views of the fused release tensors. Router softmax and renormalization use FP32 for both Gemma 4 and DiffusionGemma. Gemma 4 checkpoints with decision-sidecar metadata use the `jev` option-scoring route described below.

The packed model accepts text and prepared image and video inputs in direct inference and continuous dispatch. Local attention retains a sliding window and gives each visual block bidirectional attention. Global attention uses the released shared key/value projection. Text requests can reuse completed prompt pages in the radix cache. Prepared media uses request-local pages.

| Operation | Integrated path | Standalone path |
| --- | --- | --- |
| Resolve experts | Gemma 4 loads fused parameter banks | The checkpoint index exposes contiguous expert projection ranges to the packer |
| Run the feed-forward block | The integrated Gemma 4 router selects and weights experts alongside the dense branch | Causal and DiffusionGemma decoders share `Gemma4FeedForwardLayer` |
| Decode prepared inputs | The integrated runtime accepts the built-in processor's outputs | The native Gemma 4 vision tower and paged decoder consume prepared media tensors |

```mermaid
flowchart LR
    A[Released dense and fused expert tensors] --> B[normalize_gemma4_expert_index]
    B --> C[quantize_checkpoint]
    C --> D[load_checkpoint]
    E[Prepared image or video] --> F[Gemma 4 vision tower]
    F --> D
    G[Text tokens] --> D
    D --> H[Local and global attention]
    H --> I[Gemma4FeedForwardLayer]
    I --> J[Paged token generation]
```

The pinned release has 1,013 BF16 tensors across two shards. After expanding the expert banks and excluding the duplicate tied language head, the runtime expects 12,473 tensor names, including 11,725 packable projections. The name, dtype, and shape SHA-256 for the original tensors is `e792adae52d83479b0126c8c8f297d2f79b3a5e218b902ace3a082c39a49eec3`. [Pinned Gemma 4 26B-A4B-it release](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)

## Gemma 3n text, image, and audio

The `gemma3n_text` decoder uses the base standalone wheel. Install the wheel with the `gemma3n` extra for the `gemma3n` conditional model's timm MobileNetV5 tower. Pass expanded token IDs with `pixel_values` for images or `input_features` and `input_features_mask` for audio. Continuous dispatch accepts the same prepared tensors per request and retains the decoder's shared KV pages during generation.

## Condition a BART-family decoder on prepared encoder states

The standalone causal decoder heads for BART, mBART, Pegasus, Blenderbot, Blenderbot Small, PLBART, Marian, MVP, TrOCR and BigBird-Pegasus accept a decoder prefix as `input_ids`. To condition generation on a source, pass `encoder_hidden_states` with shape `[batch, source_length, d_model]` and an optional `encoder_attention_mask` with shape `[batch, source_length]`. A mask value of zero excludes that source position. Continuous dispatch takes one source per request through `processor_inputs` with the same field names and reuses its cross-attention projections during decoding. These registered checkpoint heads contain the decoder only. Use the matching encoder to prepare source states. TrOCR accepts image-encoder states whose width is `cross_attention_hidden_size` when that field is set. Its fixed sinusoidal positions derive from token IDs and the cached decoder length. BigBird-Pegasus runs the dense causal decoder on prepared source states.

For Marian checkpoints with separate vocabularies, both the target embedding and the output projection must have `decoder_vocab_size` rows. Blenderbot Small follows the registered decoder’s `scale_embedding` setting before embedding normalization. Its default is `false`.

## Decode with ProphetNet prediction streams

`ProphetNetForCausalLM` accepts decoder token IDs and optional prepared `encoder_hidden_states` and `encoder_attention_mask`. The forward output exposes next-token `logits` with shape `[batch, length, vocabulary]` and, for `ngram > 1`, `logits_ngram` with shape `[batch, ngram - 1, length, vocabulary]`. Request `output_attentions` or `output_hidden_states` to inspect the content and prediction streams separately. Continuous dispatch evaluates the full prefix, caches the content stream and uses the first prediction stream for greedy continuation. Pass prepared sources through `processor_inputs` for conditioned requests.

## Decode Beam 1.0 text

The standalone `beam` route accepts causal Beam 1.0 checkpoints. It converts the released BF16 safetensors or the per-output-channel E4M3FN safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. FP8 conversion reads each weight tile with its BF16 scales. The output contains INT4 weights and uses the standalone INT4 runtime. The tokenizer and chat template sit outside the token-ID decoder. Iris checkpoints declare a separate token-classification head.

| Entry point | Before | After |
| --- | --- | --- |
| Beam causal conversion and inference | Integrated model loader | Standalone INT4 conversion and continuous decoding |
| Grouped expert selection, position scaling and residual arithmetic | Integrated Beam port | Shared tensor operations used by the integrated and standalone ports |

```mermaid
flowchart LR
    B[BF16 checkpoint] --> P[Pack attention and feed-forward projections]
    F[Per-channel FP8 checkpoint] --> T[Reconstruct bounded BF16 tiles]
    T --> P
    P --> D[Beam causal decoder]
    D --> S[Sliding attention with rotary positions]
    D --> G[Global attention with query scaling]
    S --> C[Sliding KV pages]
    G --> R[Global KV pages and radix reuse]
```

The release has 37,901 packable projections across three dense and 49 routed layers. The converter keeps the embeddings, output head, attention gate biases, norms, and router weights and correction biases in floating point. Router parameters stay in FP32. Expert selection uses the router correction bias and applies the original uncorrected sigmoid weights with FP32 accumulation. The sparse output is rounded to the activation dtype before applying the routed scaling factor. Continuous dispatch uses layer-specific KV retention for the 512-token sliding layers alongside the global layers.

Verified the 188 physical safetensors headers in each release. The BF16 release contains 38,366 tensors and the FP8 release contains 76,267 tensors. SHA-256 digests of their sorted name, shape and dtype inventories are `9e255d0b255b16826ad3be5407a218bb4bdd91960d05818f1b1566825542b458` and `395bbe6828e01a88d71595d1dec7fea8becf025c7a6e11dbfbd4f550b7bf8e7e`. [Pinned BF16 release](https://huggingface.co/reflection/Beam-1.0-501B-A23B/tree/c44fcf32af1019a6d7761d9bf3488dfec85d0b82) · [Pinned FP8 release](https://huggingface.co/reflection/Beam-1.0-501B-A23B-FP8/tree/a94a81409022ec1bc1e3f5c85adc3eee61ba7867)

## Decode CPM-Ant with its learned prompt

The standalone `cpmant` route converts local floating-point safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. The released OpenBMB 10B configuration has 48 layers and 336 attention and feed-forward projections. The weights include 437 physical tensors. The published index omits `lm_head.weight`, which the final archive stores. Verify the pinned release shards and use a tensor-only import into safetensors with a new index covering the physical tensors before conversion. The shape inventory SHA-256 is `da7a66449e4b4331c1d9c17e3876c325d6d445e92d72739ed627b99bc9e1958f`. [Pinned CPM-Ant 10B release](https://huggingface.co/openbmb/cpm-ant-10b/tree/3b53c0f95f625de6ae676f9edf2cc65930f8b4b8)

Both the output head and the embedding table stay in floating point. The input table contains vocabulary rows followed by learned prompt rows. When the source explicitly declares tied embeddings and omits the separate output tensor, logits use the vocabulary slice of that table. When the physical head is present, conversion preserves it. Supply token IDs to direct inference or continuous dispatch. For a direct cached continuation, pass the complete text sequence including the new tokens so the model can recover padding and segment assignments.

| Entry point | Before | After |
| --- | --- | --- |
| CPM-Ant packing and cached decoding | Integrated loader | Standalone weight-only converter and paged decoder |
| Learned prompt and segment-relative attention | Integrated model | Tensor operations shared by the integrated and standalone models |

```mermaid
flowchart LR
    T[Complete text prompt] --> E[Prepend learned prompt and add segment embeddings]
    E --> P[Prefill with bidirectional segment-relative attention]
    P --> C[Store learned and text prompt KV in request pages]
    C --> D[Append generated text using the original segment positions]
```

The complete prompt contributes to every valid prefill position. Continuous dispatch therefore keeps the prefill pages private to each request. Two prompts that share an initial run of tokens can produce different keys and values for those tokens.

## Decode LongLLaMA with Focused Transformer memory

The `longllama` route accepts weight-only INT4 AWQ GEMM and GPTQ v2 checkpoints. Convert the released Base 3B safetensors with `quantize_checkpoint(src=source, dst=output, group_size=64)`. The released feed-forward width is 8,640, so it uses a group size that divides that width. The 182 language projections are packed. The embeddings, head, layer norms, and 26 FP32 rotary tables retain their floating-point layouts.

| Entry point | Before | After |
| --- | --- | --- |
| LongLLaMA checkpoint conversion and continuous decoding | Integrated loader | Standalone conversion and request-local FoT memory |

```mermaid
flowchart LR
    P[Complete prompt] --> M[Earlier chunks become FoT memory pages]
    P --> L[Trailing context stays in local KV]
    L --> R[Apply local relative rotary positions]
    L --> E[Move the old window to memory on overflow]
    E --> M
    M --> A[Attend jointly to memory and local keys]
    R --> A
```

Each memory-enabled layer retains completed chunks in `mem_dtype`. During a cached append the local window stores unrotated keys and values. An overflow moves the full old window to memory in the enabled layers and starts a new local window. Continuous dispatch batches requests that have the same local and memory page lengths. It evaluates the complete prompt before decoding because the trailing-context setting makes the window partition depend on prompt length. The dispatcher projects only the last prefill logits. For direct calls, use `logits_to_keep=1` when only those logits are needed.

The three releases share a 263-tensor name and shape inventory with SHA-256 `b53f67a90f78cd85bd4af52fd6339fb276cdbd5c162b6f3fa0a0ae22d6e9f610`. The Instruct and Base v1.1 releases publish PyTorch archives. Supply a local safetensors conversion with the same keys and shapes for those releases. [Base 3B](https://huggingface.co/syzymon/long_llama_3b/tree/1b9bdd9b8308ae0e9a11c666cbd3e4e87517b5a6) · [Instruct 3B](https://huggingface.co/syzymon/long_llama_3b_instruct/tree/8805cbd788e0c76fcd388569596e401d9590f6f5) · [Base 3B v1.1](https://huggingface.co/syzymon/long_llama_3b_v1_1/tree/b5d73c2a73a5f5e85c964cf1c969d04f81c75c04)

## Decode Microsoft GIT with images or video

The standalone `git` route converts causal GIT safetensors to 4-bit AWQ GEMM or GPTQ v2. It packs the six attention and feed-forward projections per decoder layer with groupwise weight-only rounding. The CLIP tower, visual projection, learned frame positions, embeddings, norms and output head stay in floating point.

Supply token IDs and preprocessed `pixel_values` in `[batch, channels, height, width]` format for images or `[batch, frames, channels, height, width]` format for video. For continuous decoding, pass the pixels in `processor_inputs`. For direct cached decoding, pass pixels during prefill and use the returned cache for subsequent text tokens. A 2-D `attention_mask` covers the text sequence.

| Entry point | Before | After |
| --- | --- | --- |
| GIT conversion and caption or answer decoding | Integrated GIT loader | Standalone conversion, append cache and continuous dispatch |
| Text-only requests | Integrated decoder | Shared radix KV pages |
| Image and video requests | Integrated decoder | Request-private paged KV with separate text positions |

```mermaid
flowchart LR
    M[Pixels or video frames] --> V[CLIP vision and learned frame positions]
    V --> P[Bidirectional visual prefix]
    T[Prompt token IDs] --> S[Causal text suffix]
    P --> K[Private paged KV with physical prefix length]
    S --> K
    K --> D[Decode using logical text positions]
```

The packed base checkpoint keeps 197 visual positions per image. The two six-frame releases cache 1,182 visual positions, with a text position table of length 1,024. Separating those offsets preserves the same text positions during prefill and continuation. Image and video requests with identical token IDs still have independent KV pages.

The published image checkpoint has 307 tensors. Both video checkpoints have 313, including six learned temporal tensors published under the historical `git.img_temperal_embedding.*` keys. The sorted name, shape and dtype inventory SHA-256 is `c934a9211861a74df28fa505afb589b8a96b080a8b762d72cbd9c5bdea880e38` for the image and `26576d88d3366e086412aa633a9ca8c8d21ff953e2786f9cc0afe4b758a5e312` for each video release. [GIT Base](https://huggingface.co/microsoft/git-base/tree/1f7fe8444292beb4a259e3a5b6eba440cd5999d4) · [GIT Base VATEX](https://huggingface.co/microsoft/git-base-vatex/tree/623363cef8744c57438ce8d62b30bef1fbbec111) · [GIT Base MSRVTT QA](https://huggingface.co/microsoft/git-base-msrvtt-qa/tree/63507860e967eb797703eb473d51166db176c63d)

The installed standalone wheel converted all three safetensors releases in both formats. On CPU and NVIDIA GB10, its FP32 prefill and cached logits matched eager logits from independently reconstructed packed weights within `2.62e-5` and `1.63e-5`, respectively. Greedy tokens matched in interleaved requests with the same text and distinct media. The GIT Base COCO archive matches the base image checkpoint's tensor inventory and requires a local safetensors import before conversion. [GIT Base COCO](https://huggingface.co/microsoft/git-base-coco/tree/a13141da42abd4a8cbf283601a8104265f537cee)

## Decode Granite Docling V2 from page tiles

The `granite_docling` route converts the released 500M and 2B BF16 safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. It packs the Granite text projections and keeps the vision tower, connector, optional density router, and tied vocabulary weights in floating point. Conversion retains the published multi-token prediction tensors. The standalone decoder uses single-token generation.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Checkpoint conversion | Unsupported | AWQ GEMM and GPTQ v2 |
| Conditional generation | Unsupported | Prepared page tiles and expanded prompt IDs on CPU and CUDA |
| Continuous dispatch | Unsupported | Request-private media prefill and paged text continuation |

```mermaid
flowchart LR
    A[Prepared page tiles] --> B[_SiglipEncoder]
    B --> C[_DoclingConnector]
    C --> D{Projected tiles match each prompt row}
    D -->|Yes| E[_DoclingText with DeepStack]
    D -->|No| F[Reject the prefill]
    E --> G[_ModalPrefill and private KV pages]
```

Supply `pixel_values` with shape `[batch, tiles, 3, 512, 512]` and a `pixel_attention_mask` for padded tile slots. Expand each tile to 64 image placeholder IDs for the 500M coarse route or 256 for the 500M fine route and the 2B release. For fine prefill, pass an all-true `tile_fine_mask` with one entry per batch row. The 500M model exposes `predict_fine_route` to select the route before expanding placeholders. Pass the prepared tensors as `processor_inputs` to continuous dispatch. Raw page preparation and calibrated GPTQ remain on the integrated path.

The full physical archives contain 543 tensors for 500M and 721 for 2B, including 39 multi-token prediction tensors per release. The 500M checkpoint stores the tied vocabulary once. The 2B checkpoint stores both names with identical values. [Pinned 500M release](https://huggingface.co/ibm-granite/granite-docling-v2-500m/tree/5c755096c2bda47ca448794fb842f758dd959a58) · [Pinned 2B release](https://huggingface.co/ibm-granite/granite-docling-v2-2b/tree/1188de9c73d1944d15bbd03ea8691fffe9d1ac09)

## Phi-4 multimodal

The `phi4mm` route packs the 128 base text projections in Microsoft's released checkpoint as INT4 AWQ GEMM or GPTQ v2. The tied embeddings, SigLIP image tower, Conformer audio tower, projector, and the released speech and vision LoRA matrices stay in floating point. The `phi4_multimodal` route also accepts the native dense layout with its corresponding image and audio tensor names. [Pinned Microsoft release](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/tree/93f923e1a7727d1c4f446756212d9d3e8fcc5d81)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Weight-only conversion and reload | Unsupported | AWQ GEMM and GPTQ v2 |
| Generation from prepared images or speech | Integrated Phi-4 loader | Cached continuation and continuous dispatch |
| Text generation | Integrated Phi-4 loader | Packed Phi-3 decoder with partial LongRoPE |

```mermaid
flowchart LR
    A[Prepared image tiles and patch masks] --> B[SigLIP and spatial tile merge]
    C[Prepared mel frames and lengths] --> D[Conformer and audio projection]
    B --> E[Replace media token embeddings]
    D --> E
    E --> F[Packed decoder plus request-local LoRA]
    G[Text token IDs] --> F
    F --> H[Paged KV and continuous dispatch]
```

The runtime accepts `image_pixel_values`, `image_sizes`, and `image_attention_mask` for prepared image tiles. For speech use `audio_input_features`, `audio_embed_sizes`, and an optional `audio_attention_mask`. The released processor's `input_image_embeds` and `input_audio_embeds` spellings also work. Pass expanded prompt IDs with one placeholder per feature. Each conditioned request retains its own inputs and KV pages, including its speech or vision adapter selection. Text-only requests use the base weights. The released LongRoPE configuration prefills complete prompts so the rotary regime reflects prompt length. Raw media preprocessing and activation-calibrated quantization remain integrated operations.

The published `phi4mm` layout covers 2,047 tensors with a canonical name and shape SHA-256 digest of `bfb6eef2cf1ba2091699da5ccb02b76a612a3126a4647325eda8f08be4135f75`. The integrated legacy audio path also applies the checkpoint's mean and inverse standard deviation once, matching the standalone path and the published reference.

The legacy `phi4mm` tokenizer loader and processor can use TokeNicer C for eligible long ByteLevel decode rows. Both use the released serialized tokenizer for text, image, and audio inputs. A processor given a tokenizer keeps that instance.

## Decode a Whisper segment

Load a packed `WhisperForConditionalGeneration` checkpoint and pass one fixed-length log-Mel segment per request. The processor for that checkpoint determines the number of mel bins and frames. Supply the decoder prefix IDs, including the desired language, task and timestamp-control tokens. Continuous dispatch performs greedy decoding and accepts caller-provided EOS IDs.

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.whisper_audio import WhisperWaveformProcessor

model = load_checkpoint(src="/path/to/packed", device="cuda")
processor = WhisperWaveformProcessor.load(src="/path/to/packed")
source = processor(mono_pcm, sampling_rate=16000)
engine = model.continuous_dispatch()
engine.submit(0, decoder_prefix_ids, processor_inputs=source, max_new_tokens=32, eos_token_ids=[eos_id])
generated = []
finished = False
while not finished:
    for _, token, finished in engine.step():
        generated.append(token)
```

Input features have shape `[1, num_mel_bins, 2 * max_source_positions]`. The encoder runs once per submitted segment. Each request retains its own encoder-attention keys and values while the decoder reuses its self-attention pages. The waveform processor accepts unit-amplitude floating point or signed int16 PCM at the configured sampling rate. It right-pads or truncates each recording to one segment and returns float32 features and a frame attention mask on the input device. A two-dimensional tensor represents a batch of mono recordings. A list can contain recordings of different lengths. Callers handle resampling, long-form segmentation, token suppression and timestamp postprocessing.

For a decoder-only `WhisperForCausalLM` checkpoint, supply `input_ids` directly. To condition on already encoded audio, pass `encoder_outputs=(hidden_states,)` to each forward call or `processor_inputs={"encoder_outputs": (hidden_states,)}` once at dispatch submission. Each source has shape `[1, source_length, d_model]`. Omit the source for text-only generation. A dispatcher can interleave both kinds of request.

## Prepare Qwen2-Audio from PCM

`Qwen2AudioProcessor` reads the packed checkpoint's Whisper settings and Qwen tokenizer assets. Pass one mono tensor per `<|AUDIO|>` marker in a rendered prompt. The published model uses 16 kHz PCM, a 30-second segment and 128 mel bins. The same Whisper frontend accepts unit-amplitude floating point or signed int16 samples and right-pads or truncates each recording to one segment. One prompt can contain several recordings in marker order. [Published Qwen2-Audio processor settings](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/blob/0a095220c30b7b31434169c3086508ef3ea5bf0a/preprocessor_config.json)

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.qwen2_audio import Qwen2AudioProcessor

checkpoint = "/path/to/packed-qwen2-audio"
prepare = Qwen2AudioProcessor.load(src=checkpoint)
row = prepare(rendered_prompt, audio=pcm, sampling_rate=16000)
model = load_checkpoint(src=checkpoint, device="cpu")
dispatch = model.continuous_dispatch()
dispatch.submit("audio", row["input_ids"][0].tolist(), processor_inputs=row, max_new_tokens=32)
```

Dispatch keeps each request's acoustic inputs private. The first forward replaces the audio slots with acoustic features, and subsequent tokens use the resident paged cache. Callers supply the rendered chat format and resample to the checkpoint's rate.

## Prepare MiniCPM-o PCM audio

`MiniCPMOWaveformProcessor` reads the acoustic metadata from a local MiniCPM-o 2.6 or 4.5 checkpoint. Pass floating-point mono PCM at unit amplitude or signed int16 PCM. Both published models use 16 kHz audio. A single tensor or flat list forms one prompt. For a batch, pass a list of recording lists and use an empty list for each prompt without audio. When adjacent recordings are fragments of the same input, give them the same `audio_parts` ID within that prompt.

```python
from gptqmodel_torch.minicpmo_audio import MiniCPMOWaveformProcessor

processor = MiniCPMOWaveformProcessor.load(src="/path/to/packed-minicpmo")
audio = processor([first_recording, second_recording], sampling_rate=16000)
media_inputs = {**audio, "audio_bounds": audio_bounds}
```

The processor returns padded `audio_features` and one `audio_feature_lens` tensor per prompt. Pass these with the prompt's half-open `audio_bounds` to the standalone MiniCPM-o model or as `processor_inputs` at dispatch submission. Each segment contributes `((frames + 1) // 2) // audio_pool_step` text embeddings. Use pool step 2 for published 2.6 and 5 for published 4.5.

| Step | Integrated PCM preparation | Standalone PCM preparation |
| --- | --- | --- |
| Acoustic features | Whisper feature extractor | Shared standalone Whisper waveform frontend |
| Variable-length prompts | Split, trim, and pad in the MiniCPM-o processor | Split and trim each recording, then preserve frame lengths by prompt |

```mermaid
flowchart LR
    A[Grouped mono PCM] --> B[Join consecutive parts and split into segments]
    B --> C[Shared Whisper log-Mel frontend]
    C --> D[Trim by frame mask and pad feature rows]
    D --> E[Prepared audio with original prompt grouping]
```

[MiniCPM-o 2.6](https://huggingface.co/openbmb/MiniCPM-o-2_6/tree/cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab) · [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499)

## Decode text from prepared Voxtral audio

Convert a local Voxtral Mini 3B or Small 24B checkpoint with `quantize_checkpoint` and load it with `load_checkpoint`. AWQ GEMM and GPTQ v2 pack the Llama text projections and keep the audio tower and projector dense. The 13 pinned shard headers contain 762 Mini tensors and 852 Small tensors. [Voxtral Mini 3B](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507/tree/3060fe34b35ba5d44202ce9ff3c097642914f8f3) · [Voxtral Small 24B](https://huggingface.co/mistralai/Voxtral-Small-24B-2507/tree/da5b42409f279fdd92febee0511a6c32828569c1)

For the published checkpoints, `input_features` has shape `[segments, 128, 3000]`. Supply prompt token IDs with 375 audio placeholders per segment in recording order. The audio placeholder ID is 24. Pass the log-Mel features directly to the model for one prefill or at dispatch submission for continuous decoding. The dispatcher encodes the audio once and keeps its KV cache local to the request, including when other recordings have the same prompt IDs.

```python
dispatcher = model.continuous_dispatch(page_size=32)
dispatcher.submit(
    "recording",
    prompt_ids,
    max_new_tokens=32,
    processor_inputs={"input_features": input_features},
)
for _ in range(32):
    for request_id, token, done in dispatcher.step():
        print(request_id, token, done)
```

```mermaid
flowchart LR
    A[Prepared log-Mel segments] --> B[LogMelEncoder]
    B --> C[Voxtral audio projector]
    C --> D[Audio placeholder embeddings]
    D --> E[Packed Llama decoder]
    E --> F[Request-local paged KV and continuous decode]
```

## Decode text from prepared GLM-ASR audio

Standalone `glmasr` accepts `input_features` shaped
`[audio_segments, mel_bins, mel_frames]` and an `input_features_mask` over the
same segments and frames. Prepare features at 128 mel bins for GLM-ASR-Nano.
After the stride-two convolution, every four encoder frames form one projected
row. The feature mask selects `ceil(valid_mel_frames / 2) // 4` rows per segment.
Place that many `59260` markers in the prompt for each segment in prompt order.

```python
dispatcher = model.continuous_dispatch(page_size=16)
dispatcher.submit(
    "transcribe", prompt_ids, max_new_tokens=64,
    processor_inputs={"input_features": input_features, "input_features_mask": input_features_mask},
)
```

```mermaid
flowchart LR
    A[Prepared log-Mel segments] --> B[Convolution and rotary audio encoder]
    B --> C[Group four frames and project]
    M[Valid frame mask] --> D[Select projected rows]
    C --> D
    D --> E[Fill audio markers in the packed Llama prompt]
    E --> F[Request-local paged KV and continuous decoding]
```

Weight-only AWQ GEMM and GPTQ v2 pack the text projections. The audio tower,
projector, and tied token embeddings remain in floating point. The standalone
checkpoint inventory matches all 745 tensors in the released BF16 file.
[Pinned GLM-ASR-Nano-2512](https://huggingface.co/zai-org/GLM-ASR-Nano-2512/tree/61ba4e0b3309b6656edea3e93e419f7bd5c61957)

## Decode prepared MOSS transcription and diarization audio

`MossTranscribeDiarizeWaveformProcessor` prepares mono 16 kHz PCM with the
published 30-second Whisper chunks and 80 mel bins. It returns log-Mel
`input_features`, a per-chunk `input_features_mask`, and a per-waveform
`padding_mask` at sample resolution. With the release's merge size of four,
each chunk contributes `ceil(valid_mel_frames / 8)` projected rows. Supply
that many `151671` audio markers per segment in prompt order, along with any
timestamp markers from the prompt.

```python
from gptqmodel_torch.moss_transcribe_diarize import MossTranscribeDiarizeWaveformProcessor

prepare = MossTranscribeDiarizeWaveformProcessor.load(src=checkpoint)
media = prepare(waveform, sampling_rate=16000)
dispatcher = model.continuous_dispatch(page_size=16)
dispatcher.submit("recording", prompt_ids, max_new_tokens=128, processor_inputs=media)
```

```mermaid
flowchart LR
    W[Waveform] --> L[Whisper features and both padding masks]
    L --> A[Encode audio and group four frames]
    A --> M[Select valid groups and fill prompt markers]
    M --> G[Packed Qwen3 with request-local paged KV]
```

Weight-only AWQ GEMM and GPTQ v2 pack the Qwen3 text projections. The Whisper
tower, projector, and tied token embedding stay dense. The standalone
checkpoint mapping covers all 683 released BF16 tensors. [Pinned MOSS release](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910)

## Decode speech with OmniASR LLM

The `omniasr` route supports the generative OmniASR LLM checkpoint.
`OmniAsrWaveformProcessor` normalizes each mono 16 kHz waveform before
right-padding it. It returns `input_values` shaped `[audio, 1, samples]` and
a sample-level `padding_mask`. Use `audio_token_counts` to compute the
number of `10289` prompt markers for each clip. The waveform encoder converts
the sample mask into a subsampled attention mask and selects that many
projected rows.

```python
from gptqmodel_torch.omniasr import OmniAsrWaveformProcessor

prepare = OmniAsrWaveformProcessor.load(src=checkpoint)
media = prepare(waveform, sampling_rate=16000)
audio_slots = prepare.audio_token_counts(media["padding_mask"])
dispatcher = model.continuous_dispatch(page_size=16)
dispatcher.submit("transcribe", prompt_ids, max_new_tokens=128, processor_inputs=media)
```

```mermaid
flowchart LR
    W[Mono waveform] --> P[Normalize and pad]
    P --> C[Convolution and masked audio encoder]
    C --> M[Project valid frames into prompt slots]
    M --> T[Packed Llama and request-local paged KV]
```

AWQ GEMM and GPTQ v2 pack the text projections. The audio tower, projector,
token embedding, and language head stay dense. The full 300M LLM safetensors
inventory contains 533 FP32 tensors. [Pinned OmniASR LLM checkpoint](https://huggingface.co/hf-audio/omniasr-llm-300m-v2/tree/5f8ae505a4872fdea051017b8d15ba35adefe353)

## Generate ZDTaichu-5.0 text from prepared tiles

`quantize_checkpoint` converts the `zdtaichu5_0` language projections to INT4 AWQ GEMM or GPTQ v2 while preserving the published checkpoint names. Sequential GPTQ accepts token IDs and prepared media. The C-RADIO vision tower and two-stage projector retain their checkpoint precision. [Pinned ZDTaichu-5.0-9B release](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B/tree/bc125a9819a421755f4dcebe498eb81c139b65a3)

Supply normalized square image tiles as `pixel_values` and normalized video-frame tiles as `pixel_values_videos`. Both use `[tiles, 3, force_image_size, force_image_size]`. Include `mm_token_type_ids` with value 1 for image tokens, 2 for video tokens, and 0 for text. `image_grid_thw` describes the image tile rows and columns. `video_grid_thw` records the number of frame tiles. Image thumbnails and separators between video frames preserve the publisher's three-axis positions.

```mermaid
flowchart LR
    A[Prepared tiles and grids] --> B[C-RADIO and media projector]
    B --> C[Qwen3.5 prompt with three-axis positions]
    C --> D[Packed decoder]
    D --> E[Private paged KV and recurrent state for media]
    D --> F[Radix prefix reuse for text]
```

Raw media preparation uses the existing integrated processor.

## Decode Qwen2.5-Omni Thinker text from prepared media

The `qwen2_5_omni` route converts the official 3B and 7B checkpoints to AWQ GEMM or GPTQ v2 and generates text on CPU or CUDA. Supply token IDs with the released media wrappers and expanded placeholders. Image and video inputs are flattened patches with their corresponding `image_grid_thw` or `video_grid_thw`. Video timing uses `video_second_per_grid`, with one second per temporal patch by default. Audio inputs are padded log-Mel tensors with either a frame mask or true frame lengths. A combined video and audio segment uses nested vision and audio markers and the processor’s interleaved placeholders.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Weight-only conversion | Unsupported | `quantize_checkpoint` packs the Thinker decoder projections |
| Media-conditioned decoding | Integrated Thinker | `load_checkpoint` runs the audio and vision towers with the packed Thinker |
| Continuous generation | Unsupported | `ContinuousDispatch` keeps media KV and rotary offsets private and shares text-only radix pages |

```mermaid
flowchart LR
    A[Log-Mel frames] --> B[Chunked audio encoder]
    C[Prepared patches and grids] --> D[Windowed Qwen vision encoder]
    B --> E[StandaloneQwen25Omni replaces media slots]
    D --> E
    F[Wrapped prompt token IDs] --> E
    E --> G[Packed Qwen2 decoder with three-axis positions]
    G --> H[Request-private paged KV and rotary offset]
```

Pass the same media fields as `processor_inputs` to `continuous_dispatch().submit`. The dispatcher takes a snapshot of the media payload. Quantization retains the speech-generation tensors in safetensors. Talker inference, waveform synthesis, raw media preprocessing, and activation-calibrated GPTQ remain on the integrated route.

The three 3B shard headers contain 1,442 Thinker tensors and 252 packable decoder projections. The five 7B shard headers contain 1,346 Thinker tensors and 196 packable decoder projections. Their canonical Thinker name-and-shape SHA-256 digests are `d38ebea7aed9374ab5649fbb516d15b1ee9824c8c6d89eb38407f2aa99151601` and `4986021785b686ad90705907f52889a31fa8a5db5a17d7025ab5afe7b957080d`. [Pinned 3B checkpoint](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/tree/f75b40e3da2003cdd6e1829b1f420ca70797c34e) · [Pinned 7B checkpoint](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00)

## Decode Qwen3-Omni Thinker text from prepared media

The `qwen3_omni_moe` route converts Qwen3-Omni Thinker decoder projections to AWQ GEMM or GPTQ and generates text on CPU and CUDA. It takes token IDs, flattened image and video patches with grids, and padded log-Mel audio with a frame mask or frame lengths. Use release-compatible wrapper tokens and set `video_second_per_grid` to preserve fractional temporal positions. For a video with synchronized audio, pass `use_audio_in_video=True` and supply the interleaved placeholders inside the nested vision and audio markers.

Use the same inputs as `processor_inputs` in continuous dispatch. The dispatcher keeps media embeddings, rotary offsets, and KV private to the request. Text-only requests can share radix prefix pages. The integrated entry point provides raw media preprocessing and waveform generation. Instruct conversion preserves the dense Talker and Code2Wav tensors for that entry point. The publisher describes Captioner as a single-audio, single-turn captioning checkpoint. [Pinned Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695) · [Pinned Thinking](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking/tree/2f443cfc4c54b14a815c0e2bb9a9d6cbcd9a748b) · [Pinned Captioner](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner/tree/a2bd106cbf527db5676e79662674da22b0545ec0)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Packed Thinker decoding | Integrated Thinker | Dense media towers and packed Qwen3 MoE with paged KV |
| Sequential GPTQ | Integrated Thinker | Text or unpadded prepared media rows with three-axis positions and DeepStack replay |

```mermaid
flowchart LR
    A[Prepared patches and audio] --> B["StandaloneQwen3OmniMoe._prepare_media"]
    C[Wrapped prompt token IDs] --> B
    B --> D[Embeddings, rotary coordinates and DeepStack rows]
    D --> E[Packed Thinker prefill and continuous dispatch]
    D --> F["calibrated_decoder_tensors"]
    F --> G[Projection replay with intermediate DeepStack injection]
```

The three release inventories each have 19,743 Thinker tensors and 18,624 packable projection matrices. Their canonical name-and-shape SHA-256 digest is `d7864d3ae82a296313c40e5c9942e35a77a13ffcee990aaf73c49fc41b55c1b1`. The Thinker’s vision and audio weights stay in their source precision during conversion. Sequential GPTQ releases the media towers after preparing embeddings and retains only the inputs needed by language-layer replay.

## Generate Qwen-Drive VLM answers from prepared media

`quantize_checkpoint` accepts the published root `qwen_drive` checkpoint with its nested `vlm_config` and `vlm.*` tensor names. The existing Qwen3.5 vision-language decoder serves text, images, and video through paged continuous dispatch. Complete text prompt pages can be reused through the radix index, and media-conditioned requests retain private KV and recurrent state. Weight-only AWQ GEMM and GPTQ v2 are supported, along with sequential GPTQ using text IDs or prepared media. The published tied input and output embedding remains shared after reload. [Pinned Qwen-Drive release](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B/tree/28484089a7cc8c335cf5089fb0745cf7c49b6eaa)

```mermaid
flowchart LR
    A[Qwen-Drive root config and vlm weights] --> B[Shared Qwen3.5 standalone VLM]
    C[Prepared tokens and media tensors] --> B
    B --> D[Packed generation with paged cache]
```

The planner and perception modules ship separately from the VLM root checkpoint. Raw media preparation is provided by the integrated tooling.

## Inspect checkpoint configs and packed tensors

The standalone wheel can resolve a local config for every model type registered in GPT-QModel. Pass one or more checkpoint directories to inspect them in bulk. Each directory produces one JSON record. A failed inspection sets a nonzero exit status after the remaining directories have been inspected.

```sh
python -m gptqmodel_torch.checkpoint_inspection --config-only /path/to/model-a /path/to/model-b
python -m gptqmodel_torch.checkpoint_inspection /path/to/model-a /path/to/model-b
```

Config inspection preserves nested architecture metadata and uses the same trusted family selection as standalone loading and conversion. An explicit model type takes precedence over legacy architecture hints. The original alternating-attention Ministral checkpoint is identified by its declared Mistral layer schedule. The legacy MiniCPM architecture name is accepted when the model type is absent. Checkpoint-supplied Python paths are treated as data.

Full inspection reads safetensors headers and checks shard membership, packed projection companions, dtype, group count, and dimensions for INT4 AWQ GEMM or GPTQ. It reports the stored tensor bytes and number of logical weights in packed projections. These checks apply even before a family has a standalone forward implementation. They verify the physical checkpoint layout. Numerical support requires executing the particular model and quantizer. For ordinary floating-point checkpoints the report describes the stored tensors.

Packed reload streams model-wide tensor references in batches within the reader's configured count budget. The same limit still applies to validating each safetensors archive. This lets a sharded checkpoint such as Laguna XS 2.1 load its 90,977 packed tensors across 67 archives.

After changing model definitions, regenerate the trusted registry in a development environment with `python scripts/generate_checkpoint_registry.py`. Its `--check` option verifies the committed export. The runtime wheel consumes only declarative metadata. The integrated and standalone RWKV and xLSTM decoders also reuse the same tensor blocks, including their stabilized recurrent updates. Their constructors select ordinary or packed projections according to the checkpoint format, while xLSTM keeps the exponential memory gates dense.

## Audit model coverage

Run the inventory from the repository root in the GPT-QModel development environment. It reads the live `MODEL_MAP`, including aliases and registrations added after its initial dictionary declaration.

```sh
python scripts/audit_standalone_models.py --json /tmp/gptqmodel-standalone.json
```

The summary gives the registry total, declared standalone entries, importable standalone classes, calibrated GPTQ plans, model tasks and overlapping dependency groups. The JSON indexes evidence by exact, case-sensitive registry key. The following command shows the integrated and standalone paths for Mixtral.

```sh
python -c 'import json; r=json.load(open("/tmp/gptqmodel-standalone.json"))["mixtral"]; print(r["model_source"], r["standalone_decoder"], r["architecture_features_in_model_source"])'
```

For an exact registry-key gate, add `--require-all`. The command writes the entire report, prints every missing or unimportable registration, and exits with status 1 if any remain. This gate measures **selection and import coverage**. It runs before checkpoint loading or model construction.

The report gives the published repository and revision when a pinned checkpoint uses a different model type. Marin-32B Base declares `qwen3`. The standalone loader and calibrated GPTQ accept both the published `qwen3` type and the integrated registry's `marin` alias with the same Qwen3 layout. [Pinned Marin-32B Base config](https://huggingface.co/marin-community/marin-32b-base/blob/f19b346615212ff9a6d92c10861a9cdb100cbf97/config.json)

## JEV, GEV and D3 option scoring

The `jev` route converts JEV-9B, GEV-26B-Decide and D3 to INT4 AWQ GEMM or GPTQ. Sequential GPTQ accepts unpadded token IDs and takes prepared image and video inputs for D3. The JEV-9B and GEV converters fold the published adapters into selected decoder weights before packing. The decision heads stay in FP32, along with JEV-9B's decay and gated normalization parameters. The scorer exposes the decision head and omits the vocabulary projection.

Call the loaded model with `input_ids`, `marks`, `num_options`, and `question_type_ids`. Each mark is the one-based position of the token whose hidden state the head reads. Question types 0, 1, and 2 correspond to `noul`, `choice`, and `score`. Provide equally shaped mark, count, and type tensors. The output returns flat `logits` and `probabilities` in row and question order. Split either tensor by the flattened option counts. The model applies each question's temperature once when computing its probabilities.

D3 accepts `pixel_values` with `image_grid_thw`, `pixel_values_videos` with `video_grid_thw`, and matching `mm_token_type_ids`. It evaluates global attention over the complete unmasked input while its recurrent layers remain causal. Prompts and pixels must already be prepared. This scorer evaluates each batch in one forward pass. Generation and its continuous dispatcher apply to autoregressive decoders. GEV uses the native Gemma 4 MoE backbone with the same option API. Use group size 64 with its published tensor widths. For image or video scoring, pass the Gemma 4 patch and position tensors described in [Gemma 4 media inputs](#gemma-4-media-inputs). The scorer covers the released System 1 option head. Adaptive thinking and integrated `JevConfig` exports use the integrated path.

| Operation | Integrated path | Standalone path |
| --- | --- | --- |
| Resolve published assets | `JevConfig` reads the legacy judge or readout sidecar | `read_config` validates and records the option ranges, temperatures, and attention mode |
| Convert checkpoint | `JevQModel` loads the backbone and separate decision head | `quantize_checkpoint` merges linear LoRA when declared, packs decoder projections, and retains the FP32 head |
| Score the complete input | `JevForDecision` gathers hidden states from the integrated backbone | `StandaloneJev` reuses the native Qwen3.5 or Gemma 4 backbone and returns option logits and calibrated probabilities |

```mermaid
flowchart LR
    A[Backbone and decision assets] --> B[read_config]
    B --> C{Valid head metadata}
    C -->|No| D[ValueError]
    C -->|Yes| E[quantize_checkpoint]
    E --> F[Fold declared LoRA and pack decoder projections]
    F --> G[load_checkpoint]
    G --> H[StandaloneJev]
    I[Prepared tokens, marks, options and media] --> H
    H --> J[Native decoder hidden states]
    J --> K[FP32 readout and per-question softmax]
```

JEV-9B publishes 427 backbone tensors across five indexed shards, two FP32 decision-head tensors, and 400 FP32 adapter factors for its 200 packed projections. Its name, dtype, and shape SHA-256 across those assets is `7f9c32468d67d0ec64892144ae13b0ecc3c952d428b68b669a3badc3edae9b4c`. D3 publishes 1,183 BF16 tensors across 11 indexed shards and one FP32 readout, with 400 packed projections. Its corresponding SHA-256 is `5c3a7c053c5188f1f41cd329ce0c7809e23ae2f6673881a4b853c9fda97519ce`. [Pinned JEV-9B release](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B/tree/7ac669b8fb476ba926491e3d1c39f9330d68dbed) · [Pinned D3 release](https://huggingface.co/vllm-sr/d3/tree/62f07e54c6c3a5ff5f695107377edc43e1a86ea8)

## Decision Transformer trajectory prediction

The `decision_transformer` route packs the GPT-2 trajectory encoder in AWQ GEMM or GPTQ v2. It keeps the timestep, return, state, and action embeddings and the three prediction heads in floating point. Older release archives store their causal mask as a buffer. Conversion validates that fixed mask before omitting it from the packed checkpoint. [Pinned Hopper release](https://huggingface.co/edbeeching/decision-transformer-gym-hopper-medium/tree/8224ec324200b150f10287b8c8c525224e62f319)

For a publisher PyTorch archive, use `torch.load(path, weights_only=True, map_location="cpu")` and save the returned tensor mapping to `model.safetensors` with DataShoal alongside the original `config.json`. Pass that folder to `quantize_checkpoint`.

Inference takes batched `states`, `actions`, `returns_to_go`, `timesteps`, and an optional binary `attention_mask`. Read `state_preds`, `action_preds`, and `return_preds` on the result. Sequential GPTQ accepts mappings with the same input fields as `calibration_data` and collects statistics on valid timesteps. This trajectory prediction API requires no tokenizer.

GEV publishes 1,013 BF16 backbone and vision tensors, 410 FP32 adapter factors covering 205 dense projections, and two FP32 decision-head tensors. Its decoder packs 11,725 projections after exposing the fused expert bank rows. The backbone shares the released Gemma 4 26B-A4B weight-header digest. The released GEV still-image assets work with the [native Gemma 4 image processor](#gemma-4-media-inputs). [Pinned GEV release](https://huggingface.co/autotrust/GEV-26B-Decide/tree/eea849038e792cd09aa731d59d586f0eaf2c18f6)

## OpenVLA-7B action prediction

The standalone `openvla` route converts the release's Llama-2 language projections to weight-only INT4 AWQ GEMM or GPTQ v2. The DINOv2 and SigLIP vision towers and the projector keep their floating-point weights. The model reads the penultimate patch tokens from each tower, concatenates the features, and inserts the 256 projected patches after the first language token.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| OpenVLA-7B | Checkpoint inspection | Weight-only conversion and packed reload |
| Action prediction | Integrated model | Greedy action tokens, continuous dispatch, and dataset-specific action decoding |

```mermaid
flowchart LR
    A[Prepared six-channel pixels] --> V[DINOv2 and SigLIP patch features]
    V --> P[Project and insert the 256 image tokens]
    T[Prompt token IDs] --> P
    P --> L[Packed Llama decoder with paged KV]
    L --> B[Action bin centers and dataset quantiles]
```

Supply the processor's six normalized image channels in `pixel_values` with shape `[batch, 6, 224, 224]`. Use `predict_action_tokens` for greedy action IDs or `predict_action` for a CPU float64 tensor. Both use the released empty-token convention and the selected `unnorm_key`. For continuous dispatch, call `prepare_action_prompt`, submit the resulting IDs and mask with the image and `max_new_tokens=model.get_action_dim(unnorm_key)`, and pass the collected IDs to `decode_action_tokens`. The model exposes `action_eos_token_ids` for callers that want the same early termination rule. Image prompts use private expanded KV pages. Text requests can reuse radix pages.

The published BF16 checkpoint stores 982 tensors and 7,541,237,184 parameters. The runtime owns 969 tensors and quantizes 224 language projections. Conversion preserves the 13 unused SigLIP pooling tensors and the released tokenizer and processor assets. The canonical runtime name and shape SHA-256 is `a9461f82dd815bb09219ffa26610fefa2aa0c459c35a6b5b10f768d9cd2443be`. Raw image resizing, other Prismatic or OpenVLA variants, and activation-calibrated conversion have separate execution requirements. [Pinned OpenVLA-7B release](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f)

## LocateAnything spatial grounding

The `locateanything` route converts the published LocateAnything-3B decoder to weight-only INT4 AWQ GEMM or GPTQ v2. The MoonViT tower, projection connector, tied token embedding and head, and floating-point norms stay dense. The integrated and standalone implementations share the MoonViT operations, visibility rules, and localization sampler. [Pinned LocateAnything-3B release](https://huggingface.co/nvidia/LocateAnything-3B/tree/c32291ca5e996f5a7a485845b4f57a233936bba0)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion and packed reload | Checkpoint inspection | AWQ GEMM and GPTQ v2 |
| Autoregressive text and visual grounding | Integrated model | Direct token generation and continuous paged dispatch |
| Fast and hybrid grounding | Integrated model | Direct box, point, and reference proposals with the published hybrid fallback |

```mermaid
flowchart TD
    A[Prepared pixels and grid rows] --> B[MoonViT and the 2 × 2 patch connector]
    B --> C[Replace image placeholder embeddings]
    T[Prepared prompt IDs] --> C
    C --> D[Packed Qwen decoder]
    D --> P{Generation mode}
    P -->|Slow| R[Autoregressive token]
    P -->|Fast or hybrid| S[Score the six-position proposal]
    S --> V[Append emitted IDs and discard proposal KV]
    V -->|Ambiguous box in hybrid| R
    R -->|Box boundary in hybrid| S
```

Supply `pixel_values` as normalized `[patches, 3, patch_size, patch_size]` tensors and `image_grid_hws` as one even `[height, width]` patch-grid row per image. The prepared token row has one image placeholder per projected feature. The model also accepts precomputed `visual_features`. `generate_tokens` takes one unpadded prompt and returns the new token IDs for `slow`, `fast`, or `hybrid` generation. Proposal rounds commit only the real prefix K/V and can emit a complete block at the token budget boundary. `continuous_dispatch` interleaves ordinary autoregressive requests, with request-private image pages and radix reuse for text. Raw media preprocessing, chat rendering, and decoding the generated IDs into image coordinates remain caller operations.

Both released BF16 shards match the 770 runtime tensor names and shapes and contain 3,830,665,968 parameters. Conversion packs 252 language projections and preserves the release's separate `vocab.json` and `merges.txt`, token and processor metadata, and chat template. The canonical tensor name and shape SHA-256 is `67fc345c4957c37e6208f139cb5ac39cd039cb3e95bf00589d6d1f781b4d81cc`.

## PaddleOCR-VL integrated port

The `paddleocr_vl` route is implemented as an integrated, package-owned port;
this change does not publish a separate `gptqmodel_torch` standalone decoder.
The integrated definition quantizes the text decoder with plain AWQ or GPTQ,
while the vision tower, projector and head stay dense. `PaddleOCRVLProcessor`
and `PaddleOCRVLImageProcessor` render the released prompt template and produce
single-frame patch tensors for `pixel_values` and `image_grid_thw`. The released
`PaddlePaddle/PaddleOCR-VL-1.5` revision
`c58f4eb0888f3eef2be7a5e9b093476b27f4af51` is cited in the port `NOTICE`; video,
audio, trained-weight quality, accelerator kernels and fusion are outside this
route.

## Byte Latent Transformer byte generation

The `blt` route converts the public BLT-1B Hugging Face-layout checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2. It packs the global patch transformer's 175 projections. The entropy patcher, local byte encoder and decoder, n-gram hash table, and byte embedding and output head retain their stored floating-point checkpoint representation. [Pinned BLT-1B conversion](https://huggingface.co/itazap/blt-1b-hf/tree/91aa6b8e168046ad91e517d2191e1e974f50cc01) · [BLT paper](https://aclanthology.org/2025.acl-long.453/)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense checkpoint conversion and packed reload | Registry metadata | AWQ GEMM and GPTQ v2 |
| Entropy-patched byte generation | Integrated model | Standalone direct scoring and continuous byte dispatch |
| BLT replay dispatch | Grouped equal-length requests | Independent prefix replay for each request |

```mermaid
flowchart LR
    B[Byte prefix] --> P[Entropy patcher]
    B --> H[Hashed n-grams and local byte encoder]
    P --> M[Pool encoder bytes into patches]
    H --> M
    M --> G[Packed global transformer]
    G --> D[Decode bytes with shifted patch membership]
    D --> N[Append the next byte and recompute patch boundaries]
    N --> B
```

Use the retained `tokenizer.json` with `load_tokenizer` for prepared byte IDs, or pass a byte-ID row directly to `generate_tokens`. Batched `forward` evaluates entropy in `patching_batch_size` chunks and preserves whole-batch patch padding. The shifted decoder membership can depend on that padded width. Fully masked byte and patch attention rows use uniform weights on CPU and CUDA. Continuous dispatch replays the complete prefix independently for each request so admitting another request cannot change emitted bytes. BLT publishes no KV pages or radix entries. The full-prefix execution preserves its last patch and shifted byte-to-patch associations when a byte changes the boundary.

The published checkpoint contains 510 tensors and 4,633,391,872 stored parameters. Its FP32 `model.encoder_hash_tok_embedding.weight` is 3,000,012 by 1,024 and accounts for 12,288,049,152 bytes. The matching released shape is eligible for a per-tensor loader budget. The canonical tensor name and shape SHA-256 is `dcf11022a57166fc51e7f364d2e6a077c1a96c84c47172e8516b3f79d122c507`. Activation-calibrated standalone conversion and the publisher's separately distributed native-format BLT checkpoints remain outside this route.

## What the audit measures

| Evidence per registry key | Interpretation |
| --- | --- |
| Definition, model and config loaders, selected source, optional processor and tokenizer | The integrated checkpoint entry points. Task-aware native registries are resolved before scanning. An entry can select multiple model implementations from checkpoint metadata, as with Kimi Linear. |
| Task and source features | The inference surface exposed by the registered head and features referenced by the selected module. Different configurations in one module can activate different features. A feature implemented in a parent class or delegated submodel can be absent from this column. |
| Direct Transformers symbols and groups | Syntactic imports in the selected model source and config or config-loader source, including imports under conditions and inside functions. |
| Transitive Transformers symbols and groups | Imports reachable by following explicit Python import statements into other local port modules. These include optional training, processor and generation imports. Dynamic imports and non-port third-party dependencies are outside this scan. Group totals count registry keys and can overlap. |
| Declared standalone entry, importable standalone class, import error | A separate Python process queries the standalone registry and resolves each model type while refusing imports of `transformers` and `gptqmodel`. A missing module and a missing registry key remain distinguishable. |
| Standalone calibrated GPTQ | The selected standalone class has a layerwise calibration plan associated with its model type. Conversion validates the plan against the checkpoint's full packed projection set before publishing. |
| Published checkpoint route | An explicitly pinned release declares a different model type. The target model type's own row reports its standalone class and calibration plan. |

A selected class can still reject a given configuration, quantizer, feature or tensor layout. **End-to-end support** requires a numerical checkpoint test through `gptqmodel_torch.load_checkpoint` in the clean process. Exercise a real single-file or indexed fixture, compare dense or packed logits with the integrated port, then compare cached continuations and the public generation or task output. A tokenizer or media processor, where required, has its own input contract. The framework-free boundary for pretokenized or preprocessed inputs can be tested separately from text or media preprocessing.

## Decode original Inkling with prepared pixels and audio codes

The `inkling_text` and `inkling_mm_model` routes run the original Inkling family from local packed safetensors. Convert dense text projections, including routed experts, to 4-bit AWQ GEMM or GPTQ v2. Pass unpadded token-ID rows to calibrate GPTQ v2. The router, relative-logit tables, short convolutions, shared expert banks, and media encoders stay dense. The loader accepts both the publisher's alternating gate/up rows and GPT-QModel's canonical names. It accepts padded and unpadded language heads and trims visible logits according to `unpadded_vocab_size`. Publisher MTP tensors are preserved in the output checkpoint for their separate consumer. [Inkling](https://huggingface.co/thinkingmachines/Inkling/tree/828496eeae4c243ff1a22f7f28ff83694f2f7bc9) · [Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small/tree/8cc5877b44d343f88b92086aa1fb72897950f06a)

Supply `pixel_values` as floating point `[tiles, time, height, width, channels]` with complete published patches. Supply `audio_input_ids` as integer `[batch, frames, mel_bins]` and optionally an `audio_input_ids_mask` of shape `[batch, frames]`. The prompt reserves one image placeholder per folded patch and one audio placeholder per active frame. Continuous dispatch evaluates the full prepared prefix before appending generated tokens and keeps its media state private. Text requests can share radix pages with both KV and their four convolution histories per layer. The original runtime and the standalone wheel share the router, relative-logit projection, short convolution, and image folding.

| Operation | Before | With standalone Inkling |
| --- | --- | --- |
| Source conversion | Integrated framework loading | Bounded reads split expert banks and alternating gate/up rows |
| Prompt | Integrated model execution | Torch directly embeds text, pixels, and audio codes |
| Continuation | Integrated cache | Request-owned sliding and full KV plus short convolution history |

```mermaid
flowchart LR
    A[Dense safetensors] --> B[Canonical tensor views]
    B --> C[Packed text and dense media tensors]
    D[Token IDs and prepared media] --> E[Prompt embeddings]
    C --> F[Hybrid attention and experts]
    E --> F
    F --> G[Paged KV and convolution history]
    G --> F
    F --> H[Text tokens]
```

Released layout verification uses header inventory fingerprints over names, dtypes, and shapes. Inkling has 1,552 physical tensors (`58fb8ac4e7b6d96d7796c030ea733cc3841e4de7f2b47c18b2e0ecfd49727259`). Inkling-Small has 1,048 (`ae2d4b250a1191697cc62f5d5a8fd6fe2f7095ce4b9c00ae9edffce12edd3fd3`). These routes cover the original family. Inkling 2 Mini and Small use distinct expert formats and block-residual execution.

## Decode MiniCPM-V 4.6 from prepared images and video

The `minicpmv4_6` route converts the released safetensors layout to weight-only AWQ GEMM or GPTQ v2. GPTQ v2 also accepts calibration rows with prepared image and video patches. It packs the Qwen3.5 language projections and keeps the SigLIP vision tower, spatial mergers, tied embeddings, and recurrent state parameters in floating point. [Pinned MiniCPM-V 4.6 release](https://huggingface.co/openbmb/MiniCPM-V-4.6/tree/97328f3c2d70c4645b6a35594807eb6932068635)

Pass normalized image tiles or video frames packed into a patch row, with a two-column tensor of patch-grid sizes for each modality. `prepare_tiles` packs a list of normalized CHW tensors. The prompt supplies the corresponding image and video placeholder tokens. The `4x` mode skips the vision window merger, and the `16x` mode applies both merger stages.

Continuous dispatch uses the shared paged Qwen3.5 attention and recurrent caches. Text requests can reuse radix prefixes. Each prepared-media request has private pages. Prepare image and video tensors before passing them to the standalone route.

The physical checkpoint inventory matched all 779 released tensor names and shapes, with 150 packable text projections. The numerical comparison used exact released widths and weights, two language layers, three vision layers, and a reduced vocabulary. Independently unpacked CPU references matched both merger modes bit for bit at the visual feature boundary and within `4.3e-5` at the logits.

## Decode MiniCPM-o 2.6 and 4.5 from prepared media

The standalone `minicpmo` route converts the dense releases to AWQ GEMM or GPTQ and runs checkpoint-backed Qwen text generation on CPU and CUDA. GPTQ calibration accepts prepared media. The published MiniCPM-o 2.6 GPTQ and int4 layouts use legacy GPTQ v1 with group sizes 128 and -1, respectively. [Pinned MiniCPM-o 2.6](https://huggingface.co/openbmb/MiniCPM-o-2_6/tree/cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab) · [Pinned MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499) · [Pinned 2.6 GPTQ](https://huggingface.co/openbmb/MiniCPM-o-2_6-GPTQ/tree/ba795d708ba49abccab280c398adb9b81384608c) · [Pinned 2.6 int4](https://huggingface.co/openbmb/MiniCPM-o-2_6-int4/tree/0dac4ba024fef378b225a964d15a5a62d3394c47)

Pass normalized image tiles or sampled video frames to `prepare_tiles`. It returns `pixel_values` and `tgt_sizes`. Supply `image_bound` with one list of half-open prompt spans per row. For audio, pass padded log-Mel `audio_features` with shape `[recordings, mel_bins, frames]`, original frame counts grouped by prompt in `audio_feature_lens`, and the token spans in `audio_bounds`. Use these inputs for direct decoding, GPTQ calibration, or `continuous_dispatch`. Text requests can reuse radix prefixes, while media requests use private prompt pages. The integrated route handles raw image and video preparation, speech output, and live duplex streaming. Conversion preserves the speech tensors at their source precision. [Prepare raw PCM audio](#prepare-minicpm-o-pcm-audio).

| Operation | Previous standalone path | MiniCPM-o standalone path |
| --- | --- | --- |
| Image and sampled video to text | Integrated MiniCPM-o | Shared MiniCPM-V vision tower and resampler with a packed Qwen decoder |
| Audio to text | Integrated MiniCPM-o | Whisper encoder layers with variable lengths, chunk attention, and version-specific pooling |
| Calibration and continuous dispatch | Integrated MiniCPM-o | Shared media embedding path for projection replay and paged generation |

```mermaid
flowchart LR
    P[Prepared image tiles and video frames] --> V[SigLIP and resampler]
    A[Prepared log-Mel audio and frame lengths] --> W[Whisper encoder and audio pooling]
    V --> S[Replace embeddings at prompt spans]
    W --> S
    S --> G[Packed Qwen generation and paged KV]
    S --> Q[Layerwise GPTQ calibration]
```

The dense releases have 1,160 and 1,220 text and media tensors, with 196 and 252 packable language projections. Their name-and-shape SHA-256 fingerprints are `b08a3f7eed2b165ef26223aa3bfaaf5e9c2249f20de2ff21e1ac8c8a9d4e7588` and `6f98c076478ad098efda6e51c6f2ae19e00f6cacb7648c47909bd5c0921f71a4`. The two published packed checkpoints each have 1,748 text and media tensors at the expected shapes.

## Decode legacy MiniCPM-V from prepared media

The standalone `minicpmv` route accepts the original MiniCPM-V and versions 2, 2.5, 2.6, 4.0, and 4.5. It preserves the released `llm`, `vpm`, and `resampler` tensor names. Weight-only AWQ GEMM and GPTQ conversion pack the seven language projections in each layer. Activation-calibrated GPTQ also accepts prepared media rows, so the image or video embeddings participate in language projection calibration. [Pinned MiniCPM-V release](https://huggingface.co/openbmb/MiniCPM-V/tree/7cf70e2964c456f423666e2c183bcd4c87f4fd4b) · [Pinned MiniCPM-V 2 release](https://huggingface.co/openbmb/MiniCPM-V-2/tree/b9a02dbfcc87e471b13f8d1c6963747db31427db) · [Pinned MiniCPM-V 4 release](https://huggingface.co/openbmb/MiniCPM-V-4/tree/c0d840f2874630f618bb5e6b23c697de4d76f055)

Pass normalized, resized CHW tiles to `prepare_tiles` for a single prompt. It returns nested `pixel_values` ready for direct forward, conversion, or `continuous_dispatch`. Versions 2.5 through 4.5 also return `tgt_sizes` for the flattened patch strips. Supply `image_bound` as one sequence of half-open token intervals per prompt. Each interval marks the positions to replace with resampled image features. MiniCPM-V 4.5 also accepts `temporal_ids`, with one list of frame IDs per temporal group. Text and prepared media can decode concurrently. Text requests reuse radix prefixes when their RoPE factors are fixed. Each media request owns its prompt pages.

Original MiniCPM-V and MiniCPM-V 2 use a fused-QKV SigLIP tower with resized learned positions and the scaled MiniCPM decoder. Their `prepare_tiles` passes CHW crops through with no separate `tgt_sizes`. Use complete 14-pixel patches and square crops for the original release. MiniCPM-V 2 also accepts rectangular crops. For their release configs without a `version` field, `slice_mode` selects MiniCPM-V 2 when the original MiniCPM scaling and vision encoder fields identify this model.

Both original releases preserve all 694 source tensor names and shapes before conversion. Installed-wheel GB10 tests of the full original AWQ and MiniCPM-V 2 GPTQ v2 checkpoints matched visual embeddings and interleaved tokens exactly. The largest checked prefill or cached logit errors were `1.23e-4` and `1.91e-4`, respectively.

```mermaid
flowchart TD
    A["Prepared prompt with crops or patch strips and image bounds"] --> B["StandaloneMiniCPMV.media_embeddings"]
    B --> C["SigLIP patch encoder and shared Resampler"]
    C --> D["Replace the bounded token embeddings"]
    D --> E["MiniCPM, Llama or Qwen language decoder"]
    D --> F["Layerwise GPTQ calibration"]
    E --> G["Shared paged KV and continuous dispatch"]
```

Raw media preprocessing remains in the integrated processor. MiniCPM-V 4.6 has its own checkpoint and media layout.

## Agnes 3.0 Flash Preview

The `agnes` route converts the published BF16 safetensors to INT4 AWQ GEMM or GPTQ v2. The weight index includes the publisher’s `model-parallel-ffn.safetensors` shard. Conversion packs both SwiGLU branches in each layer and keeps the vision tower, recurrent controls, language head, and MTP weights floating point. Sequential GPTQ accepts unpadded text tokens and unpadded prepared image or video requests.

Pass prepared pixels, `image_grid_thw` or `video_grid_thw`, and `mm_token_type_ids` through `processor_inputs` for continuous dispatch. Global attention uses paged KV. Each active request owns its delta-rule and causal-convolution state. Text prompts can reuse radix prefixes. Visual prompts use request-private state and the visual rotary coordinates continue across cached text or new visual chunks. The integrated path handles raw media preparation. The standalone decoder generates tokens without the optional MTP head.

| Operation | Integrated path | Standalone path |
| --- | --- | --- |
| Checkpoint loading | `AgnesQModel` loads the indexed checkpoint | `quantize_checkpoint` reads the same shard index and retains the auxiliary MTP tensors |
| Prefill | `AgnesForConditionalGeneration` embeds patches and creates an `AgnesDynamicCache` | `StandaloneAgnes` reuses the Qwen3.5 vision tower, spatial rotary positions, and request cache |
| Delta and global layers | `AgnesDecoderLayer` passes state through Transformers caches | The shared hybrid layer maintains the recurrent state and global KV through the native dispatcher |

```mermaid
flowchart LR
    A[Published safetensors and index] --> B[quantize_checkpoint]
    B --> C[Packed Agnes decoder]
    D[Prepared image or video] --> E[Qwen3VisionTower]
    E --> F[StandaloneAgnes]
    G[Text tokens] --> F
    F --> C
    C --> H[GatedDeltaNet and recurrent state]
    C --> I[Global attention and paged KV]
    C --> J[Main and parallel SwiGLU]
```

The release contains 1,521 BF16 tensors across 20 indexed files. The runtime owns 1,506 tensors, including 666 packable projections and all 216 parallel FFN weights. The other 15 entries belong to MTP. The checkpoint name, dtype, and shape SHA-256 is `e0317574de4a4fa57b6e3ef6f98b62bf3729b5e4dbce696b4c08183f7d26f0a6`. [Pinned Agnes-AI release](https://huggingface.co/Agnes-AI/Agnes-3.0-Flash/tree/891ce4f9ffb89b22888aa7fcc2bb2f3618867684)

## Molmo3

The `molmo3` route converts Ai2’s Molmo3-4B and Molmo3-8B safetensors to INT4 AWQ GEMM or GPTQ v2. The converter separates the released fused Q/K/V and up/gate rows and joins the two embedding tables in vocabulary order. The vision tower, media projector, language head, and grounding tensors remain floating point. GPTQ calibration accepts unpadded token IDs.

Packed inference accepts token IDs and prepared image or video crops on CPU and CUDA. Submit `pixel_values`, `image_token_pooling`, `image_grids`, `image_position_ids`, `image_num_crops`, and `mm_token_type_ids` as `processor_inputs` for continuous dispatch. The media types preserve bidirectional attention within each visual span. Visual requests have private prefill pages. Text-only requests can reuse radix prefixes. Raw media preparation and structured grounding with point or mask feedback still require the integrated path.

| Operation | Integrated path | Standalone path |
| --- | --- | --- |
| Released safetensors | `Molmo3ForConditionalGeneration` uses the local checkpoint conversion rules | `normalize_molmo3_index` maps canonical names, exposes fused projection rows, and joins the two embeddings |
| Prepared visual prefill | `Molmo3Model` builds a Transformers cache and attention mask | `StandaloneMolmo3` embeds crops and passes the visual block mask into the shared Qwen3 decoder |
| Continuous token decoding | Integrated conditional adapter owns per-request inputs | `_ModalPrefill` owns prepared inputs and `ContinuousDispatch` owns paged KV |

```mermaid
flowchart LR
    A[Released safetensors] --> B[normalize_molmo3_index]
    B --> C[quantize_checkpoint]
    C --> D[load_checkpoint]
    D --> E[StandaloneQwen3]
    F[Prepared image or video] --> G[StandaloneMolmo3]
    G --> H{Valid crop and patch indices}
    H -->|Yes| I[Visual embeddings and block mask]
    H -->|No| J[ValueError]
    I --> E
    K[Text tokens] --> E
    E --> L[Paged KV in ContinuousDispatch]
```

Both releases have 733 original tensors and normalize to 840 canonical owners, including 252 decoder projections and 26 grounding tensors. The canonical name-and-shape SHA-256 is `85a1c95ae567b4c151240a1b6f66f780c5133470d1f2c9a62fc674cddf26298e` for 4B and `2aa5ce7b1707671d179d37eec9c9f5e70cfdabd15a2f850d941dbf63341b62a5` for 8B. [Pinned Molmo3-4B release](https://huggingface.co/allenai/Molmo3-4B/tree/652d8f8166420a34bab1cde0a841290eb1c43f4d) · [Pinned Molmo3-8B release](https://huggingface.co/allenai/Molmo3-8B/tree/b00d957bc9516a4483c7ee83d63718c25a53c108)

## Calibration coverage

The standalone converter supports weight-only round-to-nearest for its registered decoder families. The audit lists the models that also support sequential, activation-calibrated GPTQ on CPU. The caller supplies representative unpadded token IDs. The converter initializes the model's embedding and position modules, collects projection input covariance, applies Hessian-based error feedback, and replays packed groups before calibrating later projections. It materializes one decoder layer at a time and keeps calibration hidden states in host memory. A separate tokenizer can produce these token IDs. The quantized checkpoint uses the same standalone loader and paged decoder as an RTN checkpoint.

Falcon and legacy RefinedWeb, Apertus and Apertus 1.5 text, the classic GPT families, and EXAONE 3 and 4 use this replay path with their own projection layouts. The MiniCPM plan covers dense MLP checkpoints. MiniCPM expert checkpoints use weight-only conversion.

## Apertus 1.5 multimodal

The `apertus1p5` route reads dense and per-channel E4M3FN checkpoints and packs the Apertus attention and MLP projections. Sequential GPTQ accepts unpadded text token IDs and prepared image or audio calibration rows. The image and audio tokenizers stay in FP32 to preserve code assignment. The language head retains its checkpoint width, including the text-only head in the 8B release derivative. Audio synthesis tensors in the source remain in the converted checkpoint for round trips. The runtime loads the input encoders and language model. [Public 8B checkpoint](https://huggingface.co/artificialy-sa/Apertus-v1.5-8B-FP8-DYNAMIC/tree/8485c340d0df8415fc72bf038d9272e2790fb90a)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Multimodal checkpoint conversion | Text export only | INT4 AWQ GEMM or GPTQ v2 from dense or channel-scaled FP8 tensors |
| Calibration | Text-only checkpoint | Text and prepared media with sequential GPTQ |
| Text generation | Text-only checkpoint | Text and prepared media on CPU or CUDA with paged KV and continuous dispatch |

```mermaid
flowchart LR
    I[Prepared RGB pixels and image sizes] --> V[Image codebook]
    A[Prepared mono PCM and valid sample mask] --> W[WavTokenizer codebook]
    V --> T[Replace expanded placeholders with vocabulary IDs]
    W --> T
    T --> D[Packed Apertus text decoder]
    P[Text token IDs] --> D
    D --> K[Paged KV and continuous dispatch]
```

Pass RGB images normalized to `[-1, 1]` as `pixel_values` with `image_sizes`, or 24 kHz mono audio as `input_features` with its right-padded `feature_attention_mask`. The text prompt must include one image placeholder per code cell and one audio placeholder per started sample hop. Continuous dispatch snapshots prepared inputs and keeps the resulting KV pages private to the media request. Text-only requests can reuse radix pages. Raw file preprocessing and chat template expansion are caller operations.

### MiniCPM3

The standalone `minicpm3` route reads the official MiniCPM3-4B-GPTQ-Int4 safetensors checkpoint. It also converts local floating-point safetensors to AWQ GEMM or GPTQ, with optional activation calibration for GPTQ. The original MiniCPM3-4B floating-point release uses a PyTorch archive and requires conversion to safetensors first.

MiniCPM3 uses the shared compressed MLA cache and MiniCPM's scaled residual blocks. The calibration plan packs the first query and latent projections before calibrating their expansion projections. The official LongRoPE configuration has identical short and long factors, so dispatch can reuse radix pages across prompt lengths.

### MiniMax-Text-01

The `minimax` route converts local floating-point safetensors to INT4 AWQ GEMM or GPTQ and supports sequential activation calibration for GPTQ. The release has 70 Lightning Attention layers and 10 softmax attention layers. Continuous dispatch stores the Lightning state per request, pages the softmax KV cache, and reuses completed radix prefixes. The converter reads tensor placement from the validated shard headers when the input uses the pinned release's index. The release lists all 8,243 tensors but associates 7,967 with the wrong shard. [Pinned MiniMax-Text-01 release](https://huggingface.co/MiniMaxAI/MiniMax-Text-01-hf/tree/f7ce01366e8585a8948f19aedc8e20628c6965e5)

The installed wheel packed a crop with the released 6,144-wide activations and 9,216-wide experts in both INT4 formats without Transformers. The crop contains one layer of each attention type, three experts, and 128 vocabulary rows from the published weights. FP32 CPU and NVIDIA GB10 checks included cached logits across a 256-token Lightning block boundary and matched independently unpacked greedy output for interleaved requests. The full model's 413 shard headers match the converter's tensor inventory.

### MiniCPM5 MoE

The `minicpm5_moe` route uses the grouped expert decoder, paged KV cache, and the fused query and gate projection stored per head. It converts floating-point safetensors to AWQ GEMM or GPTQ, with activation calibration available for GPTQ. The official repository named MiniCPM5-15B-A2.5B-GPTQ declares an AWQ GEMM format. The standalone loader reads that archive directly.

Reduced-precision MiniCPM5 attention uses the bounded math path shared with Laguna. CUDA projections and normalization use fixed-size row tiles so prefill and cached updates use the same arithmetic.

### A.X-K2

The `axk2` route uses indexed latent attention and the existing grouped experts. The converter preserves the released fused query and output gate layout, including its FP8 scale grid. The query expansion consumes normalized and raw query latents in that order. Attention applies the per-head sigmoid gate before the output projection. The gated layer norms stay floating point. The two FP8 indexer projections expand to BF16 and stay outside the INT4 packing plan, while index-head weights and expert router weights use FP32 arithmetic. [Pinned A.X-K2 release](https://huggingface.co/skt/A.X-K2/tree/52db6630c21d47cee9abdf126d121d4d3abefb33)

The converter accepts floating-point safetensors and the released dynamic block-FP8 checkpoint. It writes weight-only AWQ GEMM, weight-only GPTQ, or activation-calibrated GPTQ. Calibration shares the input Gram between the first query and KV projections. The fused query and gate expansion and the KV expansion each use their own input Gram. Standalone continuous dispatch stores latent KV, rotary keys, and index keys in the existing paged MLA cache.

```mermaid
flowchart LR
    A[Released A.X-K2 safetensors] --> B[Resolve fused projection and gated norm names]
    B --> C[Expand FP8 block values to BF16]
    C --> D[Pack MLA and expert projections]
    C --> E[Retain floating indexer and norms]
    D --> F[Packed A.X-K2 decoder]
    E --> F
    F --> G[Paged latent KV and sparse decoding]
```

### LongCat Flash

The `longcat_flash` route converts Chat, Thinking, and Thinking-2601 BF16 and block-FP8 safetensors to INT4 AWQ GEMM or GPTQ. Each checkpoint block contains two MLA and dense MLP pairs. Continuous dispatch keeps an independent latent KV and rotary key slot for each MLA call. Thinking-2601 uses DeepSeek YaRN. The FP32 router chooses among 512 learned experts and 256 weighted identity routes. The identity routes have no weights to pack. GPTQ calibration replays both attention and dense branches and uses each learned expert's selected tokens for its routed projections.

```mermaid
flowchart LR
    A[Input] --> B[First MLA and cache slot]
    B --> C[First dense MLP]
    B --> D[Learned experts and weighted identity routes]
    C --> E[Second MLA and cache slot]
    E --> F[Second dense MLP]
    F --> G[Add shortcut and return]
    D --> G
```

The three official FP8 indexes omit their inverse scale entries. Conversion reads each omitted scale from its indexed FP8 weight's shard and validates that relationship before expanding the weight. The six released checkpoint inventories normalize to 43,739 causal tensors and 43,456 packable projections. Causal conversion excludes the auxiliary multi-token prediction head. [Chat BF16](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat/tree/f0b8e8d7380330f450ca1fde4ec56823a514584c) · [Chat FP8](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat-FP8/tree/a373e08a1c4897ab12cbac2a540e497502d55118) · [Thinking BF16](https://huggingface.co/meituan-longcat/LongCat-Flash-Thinking/tree/7c9aad1e2daceaeab3a5a03deedb8e11e7a7819f) · [Thinking FP8](https://huggingface.co/meituan-longcat/LongCat-Flash-Thinking-FP8/tree/a16dd8dc6b6ff44dcfe6b72445d00a5649bb469e) · [Thinking-2601 BF16](https://huggingface.co/meituan-longcat/LongCat-Flash-Thinking-2601/tree/dc72d0840cc7b4f1488bf32a14eedc5c3c8a2164) · [Thinking-2601 FP8](https://huggingface.co/meituan-longcat/LongCat-Flash-Thinking-2601-FP8/tree/eca4bd5022ccccad26791cd8eecfc788e7becdcb)

GPTQ v2 conversion of a released-width Thinking-2601 FP8 slice reproduced the independently expanded BF16 build byte for byte. Prefill, cached logits, and continuous decoding were verified on CPU and GB10 with one paired block, eight learned and 16 identity routes, and a 128-token vocabulary. Reduced-size fixtures cover activation-calibrated GPTQ and weight-only AWQ.

### Routed calibration

Mixtral, OLMoE, PhiMoE, Qwen2-MoE, Qwen3-MoE, Mellum, Cohere2-MoE, and the Granite MoE, Granite MoE Shared, and Granite MoE SWA routes support standalone routed GPTQ. The same calibration phases cover GLM-4 MoE, Sarvam-30B, Solar Open, and dots.llm1. DeepSeek V2 and V3 and Sarvam-105B combine the routed phases with latent attention calibration. Pass `calibration_data` to `quantize_checkpoint` with `checkpoint_format="gptq_v2"` or `"gptq"`. The floating-point router selects experts during calibration. Each expert's gate and up projections share the Gram matrix of its selected token rows. Its down projection uses the activations produced after packing that expert's gate and up projections. The converter independently fits each observed expert and uses weight-only round-to-nearest for expert projections that receive no calibration rows.

| Operation | Before | After |
| --- | --- | --- |
| Mixtral conversion with calibration rows | Rejected | Sequential GPTQ collection and packing on CPU |
| Mixtral expert without routed rows | Weight-only conversion for the entire checkpoint | RTN for the unobserved expert, calibrated packing for observed projections |
| OLMoE, PhiMoE, Qwen3-MoE, and Mellum with calibration rows | Rejected | The same routed phases, plus dense phases where a layer uses a dense MLP |
| Granite MoE, Qwen2-MoE, and Cohere2-MoE with calibration rows | Rejected | Routed phases plus calibration for shared branches where the checkpoint declares them |
| GLM-4 MoE, Sarvam-30B, Solar Open, and dots.llm1 with calibration rows | Rejected | Routed and shared phases with the existing grouped sigmoid router |
| DeepSeek V2, DeepSeek V3, and Sarvam-105B with calibration rows | Rejected | Low-rank attention phases followed by dense or routed feed-forward phases |

Qwen3-MoE and Mellum choose dense or routed phases from the layer's instantiated MLP. Mellum selects the rotary table and attention mask for each layer's window during both calibration replay and inference.

The MLA plan is shared with Kimi K2, MiniCPM3, and Youtu. Its query input and the first key/value projection use the same hidden rows. When the query has a low-rank expansion, it gets a separate Gram matrix from the key/value expansion because each receives the output of a different normalization. Use group size 64 for the released DeepSeek V2-Lite dense down projection, which has 10,944 input channels.

DeepSeek V3 and Kimi K2 accept floating-point safetensors and the released dynamic block-FP8 layout. The converter multiplies E4M3 weights by their inverse scales in FP32 and rounds to BF16. Weight-only conversion reads bounded row tiles. Calibration expands the projections for the active decoder layer before replay. Kimi K2 regenerates its nonpersistent MLA rotary frequencies from the model configuration. The loader discards the validated per-layer frequency buffers stored in the release checkpoint.

GLM-5, GLM-5.1, and GLM-5.2 reuse these conversion and calibration paths for their BF16 and dynamic block-FP8 checkpoints. The indexer's key and query projections share the Gram matrices of the first MLA projections and normalized query expansion, respectively. The index-head gate and expert router run in FP32. Standalone continuous dispatch stores index keys with the rotary keys and latent KV of full indexer layers. GLM-5.2's shared layers reuse the most recent full layer's token selections and cache their own rotary keys and latent KV. Calibration carries each sample's selections from the final packed replay of its most recent full layer.

A shared branch collects its Gram matrices from every row that reaches the branch. Separate gate and up projections share their input Gram, and the fused Granite shared input projection emits both activations from one fit. Replay uses the packed shared input projection or projections before collecting the shared output projection's Gram.

```mermaid
flowchart LR
    A[Calibrate QKV or MLA input and expansion projections] --> B[Calibrate attention output]
    B --> C[Capture routed gate and up projections]
    C --> D[Replay with packed gate and up projections]
    D --> E[Capture routed down projections]
    E --> I{Shared branch present}
    I -->|Yes| J[Calibrate shared input projections]
    J --> K[Replay and calibrate shared output]
    K --> F[Replay fully packed layer]
    I -->|No| F
    F --> G[Next decoder layer]
    C --> H[RTN for unobserved projections]
    E --> H
```

Each replay batch of projection groups collects at most 128 MiB of FP32 Gram matrices, except when a single projection requires a larger matrix. A larger matrix runs alone. Factorization uses temporary storage for one projection group at a time. The converter reruns the current layer when the next set of expert projections needs a separate collection pass.

```mermaid
flowchart LR
    A[Source embeddings and positions] --> B[Calibration activations]
    B --> C[Source layer]
    C --> D[Capture the next projection group]
    D --> E[Pack the group and replay the layer]
    E -->|Unprocessed projections| D
    E -->|Layer complete| F[Activations for the next layer]
```

## Klear Base and Instruct text generation

The standalone Klear decoder supports both pinned 46B-A2.5B checkpoints.
`quantize_checkpoint` converts their BF16 safetensors to 4-bit AWQ GEMM or
GPTQ. AWQ uses weight-only round-to-nearest without activation scaling.
Pass token ID sequences as `calibration_data` to run sequential GPTQ. Reload
with `load_checkpoint` and use paged KV and radix prefix reuse through
`continuous_dispatch` on CPU or CUDA.

| Operation | Before | After |
| --- | --- | --- |
| Convert a Klear checkpoint with the standalone wheel | Decoder rejected | AWQ GEMM or GPTQ packing through the existing checkpoint converter |
| Calibrate Klear from token IDs | No standalone replay plan | Existing routed and shared GPTQ phases replay Klear's expert mix |
| Decode or share prefix pages between requests | Transformers-backed Klear route required | Standalone Qwen3-MoE attention and the shared dispatcher |

```mermaid
flowchart LR
    A["resolve_config canonicalizes Klear"] --> B["_Qwen3MoeLayer selects dense or expert MLP"]
    B --> C["_KlearExperts computes FP32 router logits"]
    C --> D["biased_sigmoid_route ranks corrected sigmoid scores"]
    D --> E["SparseExpertMLP combines selected experts"]
    B --> F["Shared expert MLP"]
    E --> G["Two-output coefficient softmax mixes branches"]
    F --> G
    G --> H["Packed replay or paged decoding"]
```

The correction is FP32 and affects expert selection. The selected weights
come from the original sigmoid scores. The router and coefficient weights
stay floating-point, and the coefficient softmax assigns one weight to
each of the routed and shared outputs. The released
`routed_scaling_factor` field does not modify this calculation.

Both pinned releases have 25,059 tensors across 19 shards with a shared
name and shape SHA-256 of
`7bcc1f7651081092f38538a9059a783e833730139417560e5ddc957e5dc75b51`.
Released-weight inference was tested using one layer from each checkpoint
with the original hidden width, attention geometry, shared expert and
top-eight routing. The test crops retain 12 routed experts and 128 vocabulary
rows. [Base checkpoint](https://huggingface.co/Kwai-Klear/Klear-46B-A2.5B-Base/tree/ffbbb37654c817052a9c0903747b6fdba1678dc9).
[Instruct checkpoint](https://huggingface.co/Kwai-Klear/Klear-46B-A2.5B-Instruct/tree/ebb784451bc3981a46ea3c6a865c4eb2a6cf63d6).

## Kimi K2.5 text and vision generation

The `kimi_k25` route runs Kimi K2.5 from prepared image or video patches with the standalone Kimi K2 latent-attention decoder. MoonViT uses learned spatial positions, fixed frame positions, and attention within each image or clip. Temporal pooling keeps one language placeholder per merged spatial block. The vision tower and projector stay floating point.

Convert the publisher checkpoint with `quantize_checkpoint(src=source, dst=destination, group_size=32, checkpoint_format="gptq_v2")`. It transposes the stored INT4 expert words and scales into GPTQ v2 and writes the corresponding zero points and group indices. All expert values and the original floating tensors are preserved. Floating K2.5 checkpoints also support weight-only AWQ GEMM or GPTQ conversion and media-conditioned GPTQ calibration.

| Operation | Before | Current |
| --- | --- | --- |
| Convert Kimi K2.5 publisher INT4 | Integrated model and compressed-tensors reader | Standalone GPTQ v2 conversion with exact expert grid values |
| Decode prepared images and clips | Integrated vision-language model | Native MoonViT prefill and request-local paged latent KV |

```mermaid
flowchart LR
    A[Publisher expert triples] --> B["publisher_expert_index"]
    B --> C["pack_projection"]
    C --> D["StandaloneKimiK25"]
    E[Prepared pixels and visual grids] --> F["_MoonViT"]
    F --> G["media_embeddings"]
    G --> H["StandaloneKimiK2"]
    D --> H
    H --> I[Paged latent KV and text logits]
    B --> J[Reject incompatible INT4 layout]
    F --> K[Reject invalid patch geometry]
```

Image and video patches have shape `[patches, channels, height, width]`. Supply `pixel_values` and `image_grid_thw` for images, and `pixel_values_videos` and `video_grid_thw` for videos. The publisher format also accepts mixed patches and grids as `pixel_values` and `grid_thws` using the same media placeholder for images and clips. For continuous dispatch, pass the prepared tensors in `processor_inputs`. Text-only requests retain radix prefix reuse.

The release contains 208,550 raw tensors across 64 shards, including 69,120 packed expert projections and 335 floating vision and projector tensors. Expert storage averages 4.500 bits per weight in the publisher format and 4.637 in GPTQ v2, including scales and layout metadata. The installed-wheel check uses one routed text layer, two released experts, one vision block, and the complete projector at their original widths. Raw media preprocessing and Kimi K3 checkpoint formats are outside this route. [Pinned Kimi K2.5 release](https://huggingface.co/moonshotai/Kimi-K2.5/tree/94b44e57fb4797fde1c1872bed70aef3c93a07f6)

## SenseNova Loop text and vision generation

The `sensenova_loop` route uses the native Qwen3.5 vision tower and hybrid decoder for prepared images and videos. The final release and Preview use 32 physical decoder layers. Layers 4 through 27 run twice, giving 56 visits with 14 KV slots for full attention and 42 recurrent slots for gated-delta attention. mHC routes the residual streams in FP32. Text-only dispatch reuses radix pages and their recurrent snapshots. Prepared media requests retain their own cache and rotary positions.

| Operation | Before | Current |
| --- | --- | --- |
| Convert BF16 final or Preview | Integrated SenseNova Loop port | Standalone weight-only AWQ GEMM or GPTQ conversion, with prepared-media GPTQ calibration across both visits |
| Load the publisher's AWQ checkpoint | Publisher-specific runtime | Standalone AWQ GEMM projections and output head, plus row-major INT4 lookup for requested input rows |
| Dispatch text and prepared images or video | Integrated hybrid cache | Native paged KV and recurrent state per execution visit |

```mermaid
flowchart LR
    A[Checkpoint] --> B["fixed_visit_plan"]
    B --> C["StandaloneSenseNovaLoop"]
    B --> D[Reject an invalid loop or mHC interval]
    E[Prepared pixels, grids, and token types] --> F[Qwen3.5 visual prefill]
    F --> C
    C --> G["_LoopText.run_visits"]
    G --> H[Request KV and recurrent slots by visit]
    B --> I["_LayerwiseCalibration.repeated"]
    I --> J[Fit each physical layer once from all its visits]
    J --> K[Replay the packed loop before calibrating the suffix]
```

Supply `pixel_values`, `image_grid_thw`, `pixel_values_videos`, `video_grid_thw`, and `mm_token_type_ids` as appropriate. Use `QwenVLImageProcessor` for RGB stills and `QwenVLVideoProcessor` for decoded frames. Pass the prepared tensors as `processor_inputs` for continuous dispatch. The converter passes through the embedded `mtp.*` entries and dormant adaptive loop-gate data. Generation uses the configured fixed count and unquantized KV. [Final release](https://huggingface.co/sensenova/SenseNova-Loop-9B/tree/ca05fa026b14e19a897afaa0c38d07809e84aabb) · [Preview](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview/tree/89d7970926e215f8da61726700cd026ccffbb6cb) · [AWQ release](https://huggingface.co/sensenova/SenseNova-Loop-9B-AWQ/tree/0ccc4290c3b6bd724183598d860ce8c795a9d412) · [LightLLM embedding reference](https://github.com/ModelTC/LightLLM/blob/a5216fb1e1ca1a50fc97595d9a1eccdb9bdf1896/lightllm/models/sensenova_loop/triton_kernel/awq.py)

## Kimi-VL A3B Instruct (integrated only)

`kimi_vl` is an integrated package-owned multimodal port; it is not a
standalone `gptqmodel_torch` checkpoint conversion or paged-dispatch route.
The integrated model uses the shared MoonViT spatial primitives, a direct-Q
MLA decoder and a sigmoid-routed MoE block. The vision tower and projector
remain floating point, while decoder attention and expert projections are
quantizable. See `gptqmodel/models/ports/kimi_vl/NOTICE` for provenance and
license attribution.

## MiniMax M2 text generation

The standalone `minimax_m2` route performs weight-only RTN conversion from local BF16 or released block-scaled FP8 safetensors. Pass `checkpoint_format="gemm"` for AWQ or `checkpoint_format="gptq_v2"` for GPTQ v2. The converter reads the FP8 codes and their FP32 inverse scales in bounded row tiles. It multiplies each tile in FP32, rounds to BF16, and packs the result into INT4. Use `load_checkpoint` for the resulting CPU or CUDA checkpoint and pass token IDs to the model or its continuous dispatcher.

```mermaid
flowchart LR
    A[FP8 weight and FP32 scale blocks] --> B[Bounded BF16 row tiles]
    B --> C[INT4 packed checkpoint]
    C --> D[MiniMax M2 decoder]
    D --> E[Paged KV and continuous dispatch]
```

The decoder applies RMS normalization to the projected Q and K channels before splitting them into heads. It rotates the configured prefix of each head and uses full causal attention. The sigmoid router uses the FP32 correction bias to choose experts and normalizes their original scores to combine their outputs. It uses the releases' main autoregressive decoder. The block-scaled FP8 source is a conversion input. Standalone inference uses the packed checkpoint.

The released M2, M2.1, M2.5 and M2.7 shard headers have the same 96,103 tensor names and shapes. The released-weight numerical checks use two layers and two of the original experts from M2 and M2.7, retaining the original attention and expert projection widths. [M2](https://huggingface.co/MiniMaxAI/MiniMax-M2/tree/2a6104622dd83ee7e424e7d218736021a56745bd), [M2.1](https://huggingface.co/MiniMaxAI/MiniMax-M2.1/tree/369ab97103ad5fa93f79081d1733529520d408fa), [M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/tree/36f171c15db66576b4b40a4011eb77fe9ac770c2), [M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7/tree/0a6536713b0b03f3be97494e5cf8d22f668a3164)

## MiniMax M3 text and vision generation

Use the standalone converter to extract and pack the language weights from a local MiniMax M3 BF16 release. It writes a `minimax_m3_vl_text` checkpoint and copies the local tokenizer and generation sidecars. `checkpoint_format="gptq_v2"` selects GPTQ v2 weight-only RTN. The default uses the AWQ GEMM layout.

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_minimax_m3_text_checkpoint

path = quantize_minimax_m3_text_checkpoint(src="/path/to/MiniMax-M3", dst="/path/to/m3-text-awq")
model = load_checkpoint(src=path, device="cuda")
engine = model.continuous_dispatch()
```

| Entry point | Before | Current |
| --- | --- | --- |
| Released BF16 language weights | Integrated multimodal checkpoint | Standalone INT4 text extraction |
| Packed text generation | Integrated runtime | CPU and CUDA decoding with paged KV and radix prefix reuse |

```mermaid
flowchart LR
    A[BF16 release language weights] --> B[INT4 text checkpoint]
    B --> C[Full or indexed text attention]
    C --> D[Page-backed index-key and main KV streams]
    D --> E[Causal attention over selected blocks]
    E --> F[Text logits and continuous dispatch]
```

Indexed layers score each causal key block by its strongest index-key match and reserve the configured local blocks before selecting the remaining blocks. Query tiles bound the score and gather intermediates. Main attention gathers only the selected keys and values. Request pages hold the index keys alongside main KV through prefix sharing. Routed layers keep the gate and its selection bias in FP32 and combine an independently packed shared SwiGLU-OAI expert with the weighted routed experts.

For `minimax_m3_vl`, use `quantize_checkpoint` to retain the vision tower and both projectors. The converter packs the language projections with AWQ GEMM or GPTQ. Calibrated GPTQ accepts unpadded token IDs and prepared media through `calibration_data`. The vision tower and projectors stay floating point, including the original FP32 temporal patch convolution.

| Entry point | Before | Current |
| --- | --- | --- |
| Convert the BF16 composite checkpoint | Integrated vision-language quantization | Standalone conversion of language projections with the floating vision tensors retained |
| Generate from prepared images and video | Integrated vision-language decoder | Standalone visual prefill and one-device paged continuous dispatch |

```mermaid
flowchart LR
    A[Prepared patches and grid rows] --> B[FP32 temporal patch convolution]
    B --> C[Segmented 3D rotary attention]
    C --> D[Patch projection and spatial merge]
    D --> E[Media embeddings replace prompt slots]
    E --> F[MiniMax M3 text decoder]
    F --> G[Request-local paged KV and index keys]
```

Pass image patches as `pixel_values` with `image_grid_thw`, or video patches as `pixel_values_videos` with `video_grid_thw`. Each grid row describes one image or one video segment in temporal, height, and width patch coordinates. Patch rows are ordered by spatial merge block within each frame. The prompt needs one matching placeholder per merged patch. For continuous dispatch, pass those tensors in `processor_inputs` when submitting the prompt. Media is encoded during prefill, and each media request owns its cached pages. Text-only prompts retain radix prefix reuse.

The BF16 release has 23,416 tensors, including 523 vision and projector tensors and 22,422 packable language projections. The release crop retains the first vision layer, both projectors, and the first indexed text layer with two released experts at their original attention, hidden and expert widths. Raw media preprocessing and the source weight decoders for the MXFP8 and M3.1 Flash releases are separate runtime work. [MiniMax M3 BF16](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe), [MiniMax M3 MXFP8](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8/tree/d2be410f483297907301ec94fdf0ca5385f9b169), [MiniMax M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041)

## Kolibri 1 and 1.1 text generation

The `kolibri1` and `kolibri1_1` routes convert published BF16 or block-scaled FP8 safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. The converter preserves the router correction biases and the released FP32 language head. It reads one FP8 scale per 128 × 128 weight block and accepts the split expert projections used in the releases. It also accepts equivalent fused floating-point expert banks.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Weight-only conversion | Unsupported | Block-FP8 and BF16 input to AWQ GEMM or GPTQ v2 |
| Packed token inference | Integrated Kolibri ports | CPU and CUDA prefill, cached decode, and interleaved requests |
| Shared KV in Kolibri 1.1 | Integrated Kolibri 1.1 port | Producer-owned paged KV with per-query candidate selection |
| Activation-calibrated GPTQ | Integrated Kolibri ports | Standalone layerwise replay for dense and routed projections |

```mermaid
flowchart LR
    A[Published tensor index] --> B[Normalize names and expand FP8 by block]
    B --> C[Pack attention and MLP projections]
    C --> D[Standalone Kolibri prefill and decoding]
    D --> E[ContinuousDispatch owns request pages]
    E --> F[KV producer writes bounded or full history]
    F --> G[Kolibri 1.1 indexers choose a query-specific pool]
    G --> H[Consumers score keys and attend to selected KV]
```

Local layers use rotary positions and the configured sliding window. The global layers of the released Kolibri 1 checkpoint use full attention without rotary positions. Kolibri 1.1 replaces global attention with sparse attention without rotary positions. Only the designated producer writes shared K and V. Pool selection, individual key scoring and NVFP4 attention operand rounding run in bounded query tiles. Pool state belongs to the current forward. Prefix reuse carries the published KV pages and preserves the source layer for each consumer.

Pass unpadded token ID batches as `calibration_data` to convert into GPTQ or GPTQ v2. The standard routed GPTQ plan measures selected expert rows and keeps weight-only packing for experts that receive no rows. A shared KV consumer calibrates its query and output projections against the producer's packed K and V. Selector layers build their pools independently on each replay. Only the final packed pass updates the sample's shared KV and candidate pool, and the last consumer releases its producer's temporary KV.

```mermaid
flowchart LR
    A[Unpadded calibration samples] --> B[Per-sample timeline and layer state]
    B --> C[Replay projection groups and fit GPTQ]
    C --> D[Final packed replay]
    D --> E[Commit producer KV and selected pool]
    E --> F[Next decoder layer]
    E --> G[Release producer KV after last consumer]
```

The canonical names and shapes agree across both Kolibri 1 releases with 58,353 tensors and 57,950 packed projections. Kolibri 1.1 has 56,027 canonical tensors and 55,634 packed projections. The physical inventories include 116,303 original FP8 Kolibri 1 tensors and 111,473 Kolibri 1.1 tensors counting their scales. Pack and decode verification used the original width with two Kolibri 1 layers or five Kolibri 1.1 layers, eight routed experts per sparse layer, and a reduced vocabulary. [Kolibri 1 FP8](https://huggingface.co/Aleph-Alpha/Kolibri-1/tree/89dc958db810bb8d6371403b129b246d88095ddb) · [Kolibri 1 BF16](https://huggingface.co/Aleph-Alpha/Kolibri-1-BF16/tree/a8c0b681612e3f2e60ead229d33dd529731b9053) · [Kolibri 1.1](https://huggingface.co/Aleph-Alpha/Kolibri-1.1/tree/bedf8f6910453e42025b63ce207366ecd13b8609)

## MOSS Moon-003 text generation

Standalone `moss` uses the CodeGen projections and parallel residual block. It keeps rotated keys and attention scores in FP32. Values and attention probabilities use the model's activation dtype. Both cache streams are stored in the shared paged runtime for continuous dispatch.

The text converter writes INT4 AWQ GEMM or GPTQ v2 using weight-only RTN. The official Moon-003 base, SFT and SFT-plugin releases store FP16 tensors in four legacy PyTorch archives. The three releases share 311 tensor names and shapes, including 136 packable projections and 34 causal masks. The converter preserves the masks in the packed export for integrated readers. Standalone attention computes its active mask from the request. [Base](https://huggingface.co/OpenMOSS-Team/moss-moon-003-base/tree/ea9e13408a4fef2f6b996b46a34e3eaaf100e732), [SFT](https://huggingface.co/OpenMOSS-Team/moss-moon-003-sft/tree/3c06a7a241cef41caa9c339b149e9931d6b3deaa), [SFT-plugin](https://huggingface.co/OpenMOSS-Team/moss-moon-003-sft-plugin/tree/e04cc85bb5cd9803c52266d8fd4599c749519c61)

Import the shards from a trusted, pinned local release into a new directory using PyTorch's tensor-only loader. The packed converter and runtime read safetensors.

```python
import json
from pathlib import Path
from shutil import copyfile

import torch
from datashoal import SafeTensors
from gptqmodel_torch.checkpoint import quantize_checkpoint

source = Path("/path/to/moss-moon-003-sft")
dense = Path("/path/to/moss-safetensors")
dense.mkdir()
legacy = json.loads((source / "pytorch_model.bin.index.json").read_text())["weight_map"]
weight_map = {}
for shard in sorted(set(legacy.values())):
    weights = torch.load(source / shard, mmap=True, map_location="cpu", weights_only=True)
    if set(weights) != {key for key, owner in legacy.items() if owner == shard}:
        raise ValueError(f"Archive tensors differ from the index for {shard}")
    filename = Path(shard).with_suffix(".safetensors").name
    SafeTensors.save(dense / filename, {key: weight.contiguous() for key, weight in weights.items()})
    weight_map.update(dict.fromkeys(weights, filename))

for filename in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"):
    if (source / filename).is_file():
        copyfile(source / filename, dense / filename)
(dense / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
quantize_checkpoint(src=dense, dst="/path/to/moss-awq")
```

```mermaid
flowchart LR
    A[Trusted Moon-003 tensor archives] --> B[Safetensors shards]
    B --> C[INT4 packed projections]
    C --> D[FP32 keys and activation-dtype value pages]
    D --> E[Cached decoding and continuous dispatch]
```

## JetMoE text generation

The standalone `jetmoe` route packs local JetMoE BF16 safetensors with `quantize_checkpoint`. Use `checkpoint_format="gemm"` for AWQ GEMM or `checkpoint_format="gptq_v2"` for GPTQ v2 weight-only RTN. The converter splits each three-dimensional expert tensor into bounded per-expert matrix ranges. `load_checkpoint` loads the packed model on CPU or CUDA with tied token embeddings and output weights. Call `model.continuous_dispatch()` for mixed-length requests with paged KV and radix prefix reuse.

Pass `calibration_data` with unpadded token ID sequences to use sequential GPTQ. The shared KV projection uses all calibration tokens. Each expert projection sees only the rows routed to it. The attention output and MLP down projections replay the corresponding packed inputs. Experts that receive no calibration rows use RTN.

```mermaid
flowchart LR
    A[BF16 expert banks] --> B[Packed per-expert projections]
    B --> C[Routed attention and shared KV pages]
    C --> D[Routed feed-forward and text logits]
    D --> E[Continuous dispatch]
```

JetMoE selects attention and feed-forward experts independently. The attention router selects query and output projections per token. Each query slot attends to the same rotated keys and values. The cache stores the original 16 KV heads per layer. The feed-forward router selects gated expert projections. Both routers resolve equal scores by expert ID, then normalize the selected logits before summing the expert outputs and applying the output bias.

The base and Chat releases share 266 source tensor names and shapes across 24 layers, yielding 792 packable projection matrices. Both loaders accept the Chat release's legacy config fields for the layer count and head geometry. The released-weight numerical checks use layer zero, three original experts and 96 token rows from each release, retaining the original projection widths. [JetMoE-8B](https://huggingface.co/jetmoe/jetmoe-8b/tree/d8fd02ccf7911aa8148a63c7984ffd2e465b0352) · [JetMoE-8B-Chat](https://huggingface.co/jetmoe/jetmoe-8b-chat/tree/962cfc471ee571ef550f683af8b32b3cac5d0024)

## Ergo text generation

`load_checkpoint` accepts the released Ergo MXFP4 layout on CPU or CUDA. `quantize_checkpoint` converts local MXFP4 or BF16 safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. The independent packed format covers attention, dense feed-forward, shared expert, and routed expert projections. The router, expert normalization, residual gates, embeddings, and language head retain floating-point tensors.

| Entry point | Before | Current standalone route |
| --- | --- | --- |
| Released MXFP4 | Integrated runtime | Direct MXFP4 inference and bounded INT4 conversion |
| Packed text generation | Integrated runtime | CPU and CUDA token-ID decoding with continuous dispatch and paged KV |

```mermaid
flowchart LR
    A[MXFP4 expert banks and BF16 projections] --> B[Bounded expert views]
    B --> C[Native MXFP4 or INT4 projections]
    C --> D[Sliding or full attention with KV pages]
    D --> E[Normalized experts and FP32 residual gates]
    E --> F[Text logits and continuous dispatch]
```

Ergo applies interleaved rotary positions to sliding attention. Global layers use their configured attention scale without rotating the keys. The decoder uses squared ReLU and normalizes each routed expert and the shared expert before combining them. Sigmoid router scores select experts with a correction bias and weight their outputs using the uncorrected scores. The published FP32 embeddings, normalization weights, and residual state are preserved alongside BF16 attention and feed-forward activations.

The pinned MXFP4 checkpoint has 1,275 tensors across 65 shards. Numerical verification uses two original-width sparse layers, three of the original experts, and 96 vocabulary rows. The test uses a shorter sliding window to exercise both attention masks with a bounded prompt. [Ergo MXFP4](https://huggingface.co/Amazon-FMR/Ergo/tree/746d7568105afa62f08e88f7632cef007897e1be)

## Spark X2.5 and X2.6 text generation

The `spark2_5` route uses the released fused QKV names and tied embeddings. AWQ GEMM and GPTQ v2 pack the fused QKV, attention output, and three MLP projections. The optional head gates stay dense. Sequential GPTQ accepts unpadded calibration token IDs and preserves the activation-order group mapping.

| Operation | Previous standalone behavior | Current standalone behavior |
| --- | --- | --- |
| Dense checkpoint conversion | Unsupported | AWQ GEMM and GPTQ v2 with optional GPTQ calibration |
| Cached and continuous decoding | Unsupported | Full and sliding attention share the package dispatcher with per-layer rotary widths |

The decoder keeps the residual stream in FP32 and applies rotary positions from physical cache slots. Sliding layers release pages outside their window while full attention layers keep the entire sequence. Dense checkpoint inputs can use `gptqmodel_torch.load_tokenizer` with the release's serialized tokenizer. [Spark X2.5 1.7B](https://huggingface.co/XHToken/Spark-X2.5-1.7B/tree/7552f08b85980cb9fe68c29213554293cb79bc07) · [Spark X2.5 4B](https://huggingface.co/XHToken/Spark-X2.5-4B/tree/607bb1f124c3fa3377fdb01a636ef1b76acf7e00) · [Spark X2.6 1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B/tree/68502687140ab16c523253f667bc9c74265da7e0) · [Spark X2.6 4B](https://huggingface.co/XHToken/Spark-X2.6-4B/tree/17e5f5b18c36bf32f2a91032070746dc94a7aaf0)

## Ouro recurrent text generation

The `ouro` route converts the 1.4B and 2.6B releases to weight-only INT4 AWQ GEMM or GPTQ v2. It packs decoder projections and keeps embeddings, normalization weights, the early-exit gate, and the output head dense.

| Operation | Previous standalone behavior | Current standalone behavior |
| --- | --- | --- |
| Dense checkpoint conversion | Unsupported | AWQ GEMM and GPTQ v2 |
| Text decoding | Unsupported | Cached generation with recurrent and tokenwise exit selection |
| Continuous dispatch | Unsupported | Paged KV and radix prompt reuse across all recurrent steps |

Each physical layer shares its weights across recurrent steps and owns distinct KV slots for each step. The dispatcher retains those slots even when a token's logits use an earlier step. Direct decoding also accepts `exit_at_step`, `exit_threshold`, and the configured weighted exit policy. [Ouro 1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [Ouro 2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd)

## Reusing port implementations

Keep the installed Transformers implementation as the development oracle for the integrated surface. Move shared inference code into ordinary modules under `gptqmodel_torch`. Existing integrated ports can import those modules and keep their Transformers-facing config, pretrained-model, processor and output wrappers. The standalone loader imports the shared modules directly. This direction avoids importing `gptqmodel` during standalone startup and avoids installing a substitute package named `transformers`.

The native ports and standalone GPT decoders share a package-owned PyTorch activation registry. The CTRL route uses the classic GPT checkpoint backbone, sinusoidal positions, and the original control tokens. The DBRX ports share rotary and router operations, and Qwen2-VL and Qwen2.5-VL share multimodal rotary channel selection. The standalone Qwen vision paths accept processor-produced image patches or video frames and grids. Each paged request retains its own rotary offset for subsequent text tokens.

For DBRX, supply the original `dbrx` checkpoint. GPT-QModel keeps QKV fused and uses the built-in defuser to expose each expert’s gate, up and down projections. Standalone `quantize_checkpoint` uses equivalent checkpoint views. Use unpadded token IDs with `checkpoint_format="gptq_v2"` and `calibration_data`. Both paths save the packed checkpoint as `dbrx`.

PanGu-α uses the classic GPT backbone and learned position embeddings. Its final block applies `ln_f` before attention and uses a separate `wqe` query for each request position. Calibrated GPTQ replays that same block and measures query and key/value inputs separately. Conversion preserves the released causal-mask buffers for the integrated loader. The standalone dispatcher builds its active causal masks from request state. The published 2.6B release provides a legacy PyTorch file. The standalone loader and converter require safetensors.

The `xlm` route loads `XLMWithLMHeadModel` safetensors with `causal=true`. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the six attention and MLP projections in each layer. Language and position embeddings, normalization, and the tied or adaptive output head retain floating-point weights. Supply tokenwise `langs` to `forward`. A new dispatch request can use the configured `lang_id` or pass `processor_inputs={"lang_id": language_id}` with optional prompt `langs`. If only prompt `langs` are supplied, the final prompt language also conditions generation.

| Causal XLM entry point | Before | After |
| --- | --- | --- |
| Greedy generation | Integrated model reevaluates the prefix and one mask position | Standalone dispatch commits real tokens to paged KV while scoring a temporary mask position |
| Prefix sharing | Full-prefix replay | Default-language requests reuse radix pages. Explicit language contexts own their pages. |

```mermaid
flowchart LR
    A[Next real tokens and language IDs] --> B[Append the XLM mask position]
    B --> C[Score the mask with the packed decoder]
    C --> D[Commit only real-token keys and values]
    C --> E[Emit the highest scoring token]
```

The pinned English–German and English–French releases each contain 103 source tensors and 36 packable projections. Both published configs declare `causal=false`, so causal verification uses an explicitly configured local copy. The English–French weights are published in a legacy PyTorch archive. Verification reads that revision with `weights_only=True` and converts it to safetensors before packing. [Pinned English–German release](https://huggingface.co/FacebookAI/xlm-clm-ende-1024/tree/a749c3083a9ccd2b4e0daa19f34758b2f6b31d52) · [Pinned English–French release](https://huggingface.co/FacebookAI/xlm-clm-enfr-1024/tree/715cf0b3b4486b757a707886e62ae8e906867a18)

The `xlnet` route loads `XLNetLMHeadModel` safetensors with `attn_type="uni"`. Weight-only INT4 AWQ GEMM and GPTQ v2 pack each layer's two feed-forward projections. The rank-three relative attention projections, position and segment biases, embedding, and output head retain floating-point weights. Direct forwards accept XLNet's permutation mask, target mapping, and segment IDs, and can return a hidden-state memory tuple in `mems`.

| Causal XLNet generation | Before | After |
| --- | --- | --- |
| Unbounded memory | Integrated positional attention reprojects every retained hidden-state segment | Standalone dispatch shares content KV pages through the radix cache and scores the separate query stream |
| Bounded, reused, or same-length segments | Integrated last-two-token replay | Both runtimes use the shared replay helper with request-local hidden-state memory |

```mermaid
flowchart LR
    A["ContinuousDispatch.step"] --> B{Segmented memory configured}
    B -->|Yes| C["xlnet_recurrent_step"]
    C --> D[Retain the request's next memory segment]
    B -->|No| E["StandaloneXLNet._paged_step"]
    E --> F[Store content keys and values]
    E --> G[Score query stream against content]
    C --> H[Emit next token]
    G --> H
```

The pinned Base and Large releases have 208 and 412 tensor names and shapes, with digests `e9112ee98036202933f749eaed606583c9ecdeecfc2142905a812ca07f423693` and `0fea0881c7fd0f61055da9fbb4fdbd8223517dd8397b04fafa29a7fe40b9cf6d`. They ship legacy PyTorch weights and declare bidirectional attention. Release verification validates both archive digests, reads them with `weights_only=True`, and writes safetensors with explicit causal `uni` metadata. [Pinned XLNet Base release](https://huggingface.co/xlnet/xlnet-base-cased/tree/ceaa69c7bc5e512b5007106a7ccbb7daf24b2c79) · [Pinned XLNet Large release](https://huggingface.co/xlnet/xlnet-large-cased/tree/37658b4f179eaf971d127d16bfbd9ca676a93034)

The integrated and standalone Llama decoders share gated MLP, weighted RMS normalization, and attention head operations. The integrated eager attention adapter preserves the attention weights it returns to callers. The standalone attention path uses PyTorch SDPA. Both Qwen hybrid paths use the same gated-delta update and convolution state operations. Standalone DeepSeek V2, DeepSeek V3, and Kimi-K2 store compressed latent KV and a rotary key in the paged cache.

ERNIE 4.5 text decoders use interleaved rotary positions and the shared paged KV cache. The MoE route preserves the FP32 routing weights and score correction, supports dense and routed layer schedules, and retains the checkpoint's draft tensors during conversion. Ordinary generation loads the main decoder layers.

| Model type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `ernie4_5` | Unsupported | Packed text decoding, weight-only conversion, and calibrated GPTQ |
| `ernie4_5_moe` | Unsupported | Packed text decoding and weight-only conversion with routed and shared experts |

```mermaid
flowchart LR
    A[Standalone checkpoint loader] --> B[ERNIE interleaved rotary attention]
    B --> C[Paged KV]
    C --> D[Dense MLP or FP32 expert router]
    D --> E[Text logits]
```

The published 0.3B dense checkpoint matches 164 decoder tensors with 126 packable projections. The nine shards in the 21B-A3B MoE release match 5,492 decoder tensors, 5,380 packable projections and 12 draft tensors. [Dense release](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT/tree/b565cf6caebdb7a1eadf00100857b1ed5e044f12), [MoE release](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT/tree/87db95487941cb39592ee0abca3b9155a6d19c5c)

The installed standalone wheel converted the released 0.3B checkpoint to INT4 AWQ. Its BF16 prefill and cached chunk logits matched the integrated eager route bitwise on CPU and NVIDIA GB10. The CUDA AWQ projection keeps split reductions and any stored bias in FP32 before rounding to the activation dtype.

## ERNIE 4.5 VL MoE

Both `ernie4_5_moe_vl` and `ernie4_5_vl_moe` support standalone weight-only AWQ GEMM and GPTQ v2 conversion. The decoder accepts token IDs, prepared image or video patches and their grids, and separate position and expert-routing masks. The routing mask covers media delimiters as well as placeholders. Video resampling groups consecutive frames and repeats the last frame in a short group. Media still uses the trained vision tower and resampler in floating point.

| Operation | Previous standalone route | Current standalone route |
| --- | --- | --- |
| Published safetensors conversion | Unsupported | Flat and canonical layout normalization, then INT4 packing for text projections |
| Prepared media and text | Unsupported | Modality-specific experts, three-axis rotary positions, and paged generation |

```mermaid
flowchart LR
    A[Prepared pixels and grids] --> B[Per-frame vision attention]
    B --> C[Spatial and temporal resampler]
    C --> D[Combined text and media embeddings]
    E[Position and routing masks] --> F[Three-axis attention and modality experts]
    D --> F
    F --> G[Request-local media position offset in paged decoding]
```

All 11,105 tensors in the published 28B-A3B checkpoint match the canonical standalone layout after splitting the two-bank router corrections. The resulting layout has 11,132 stored tensors with 10,564 packable projections. The 12 shard headers were checked against the publisher index. [Pinned Baidu release](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-PT/tree/e3815e65c607ea211bfe21b46ab0cd264b76731c)

## Hunyuan v1 text

Hunyuan v1 text rotates query and key channels before applying their respective per-head RMS norms. The released checkpoints use a fixed NTK alpha that defines one rotary base for all requests and positions. The A13B model keeps the router weights in FP32 and uses the configured top-k per layer.

| Model type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `hunyuan_v1_dense` | Unsupported | AWQ GEMM and GPTQ loading, weight-only conversion, and calibrated GPTQ |
| `hunyuan_v1_moe` | Unsupported | AWQ GEMM and GPTQ loading and weight-only conversion for routed and shared experts |

```mermaid
flowchart LR
    A[Checkpoint config] --> B[Resolve rotary base]
    B --> C[Rotate and normalize Q and K]
    C --> D[Paged KV and grouped attention]
    D --> E[Dense MLP or routed and shared experts]
```

The published 7B checkpoint matches 354 tensors and 224 packable projections. The A13B checkpoint matches 6,530 tensors and 6,368 packable projections. [7B release](https://huggingface.co/tencent/Hunyuan-7B-Instruct/tree/6fd6ecb05e76589bc43b79f49e3619445c6b4593), [A13B release](https://huggingface.co/tencent/Hunyuan-A13B-Instruct/tree/290ddb9a56ed23c2c83a1c8081533e58925df952)

## Hy3 text

The standalone `hy_v3` route converts the Tencent Hy3, Hy3-preview and Hy3-FP8 causal decoder to weight-only INT4 AWQ GEMM or GPTQ v2. GPTQ v2 also accepts calibration token IDs. FP8 conversion reads bounded weight slices, expands E4M3FN values with their BF16 scalar weight scale, and packs the resulting BF16 weights. The packed runtime uses BF16 KV for BF16 models. Source activation and KV cache scales apply to the original FP8 runtime.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| BF16 and scalar FP8 causal checkpoint conversion | Unsupported | AWQ GEMM and GPTQ v2, with optional GPTQ calibration |
| Packed inference | Unsupported | CPU and CUDA grouped-query attention with FP32 router and released FP32 language head |
| Continuous dispatch | Unsupported | Package-owned KV pages and radix prefix reuse |

```mermaid
flowchart LR
    A[Hy3 safetensors] --> B[StandaloneHYV3 normalizes causal tensor names]
    B --> C{Scalar FP8 source}
    C -->|Yes| D[Expand bounded BF16 weight slices]
    C -->|No| E[Pack causal projections]
    D --> E
    E --> F[Grouped query attention and routed SwiGLU]
    F --> G[ContinuousDispatch owns KV pages]
```

Hy3 and Hy3-preview each contain 47,138 physical tensors. Hy3-FP8 contains 140,432, including weight and activation scale entries. The causal inventories match after alias normalization, scale resolution, and exclusion of the draft-token predictor. They contain 46,545 tensors and 46,064 packable projections, with a canonical name-and-shape SHA-256 of `20c22c8cafd379d9e8a57bd651e4a5b12f83984223760bd5172bdbe0c0907498`. The supported inference path is autoregressive text generation. [Pinned Hy3](https://huggingface.co/tencent/Hy3/tree/a960ebc3da325ba167f069f76c41eb62c9280d22) · [Pinned Hy3-preview](https://huggingface.co/tencent/Hy3-preview/tree/549c2b3a0fd5b9a6c6059a9935bf0d59ab69d75a) · [Pinned Hy3-FP8](https://huggingface.co/tencent/Hy3-FP8/tree/ecc1d8e194e093f33177f2f0ef7ce8f397b2d68b)

## Hy4-preview text

The standalone `hy_v4` route packs the Hy4-preview causal backbone as weight-only AWQ GEMM or GPTQ v2. Each layer reads from and writes to independent hyperconnection streams. Attention applies the learned per-head sink and elementwise gate. The dense first layer and shared experts use plain SwiGLU. Routed experts clamp their gate and up projections before the product.

| Model type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `hy_v4` | Checkpoint inspection | Weight-only conversion, packed CPU and CUDA reload, and continuous text dispatch |

```mermaid
flowchart LR
    A[Hy4-preview safetensors] --> B[StandaloneHYV4 normalizes names and stacked experts]
    B --> C[_HyV4Layer reads and updates independent streams]
    C --> D[_HyV4Indexer selects visible cached tokens]
    D --> E[_IndexSelection passes positions to shared-indexer layers]
    E --> F[_HyV4Attention expands selected latent rows]
    F --> G[ContinuousDispatch reuses committed prefix pages]
    B --> H[Reject incompatible decoder configuration]
    B --> I[Omit auxiliary draft predictor tensors]
```

The paged KV cache stores latent content, rotary keys and each full indexer's keys. Shared-indexer layers reuse selections from the preceding full indexer for the current forward. The scheduler can share committed prompt pages across requests. When the index limit binds, attention expands selected latent rows only.

The release has 2,006 physical tensors across 131 shards. After excluding the draft predictor and splitting the stacked expert tensors, the causal graph matches 60,961 tensors and 59,880 packable projections. Its canonical name and shape SHA-256 is `411cde844dca69ffed438350acf299927195257d3290a828861fb1836f48ad34`. Use `gptqmodel_torch.load_tokenizer` to read the released `tokenizer.json`. The speculative predictor and `hy_v4_vl` image and video routes have separate execution requirements. [Pinned Hy4-preview release](https://huggingface.co/tencent/Hy4-preview/tree/705d81ee51566a186d645b74c974d642ef2828fe)

## Hy4 image and video generation

The `hy_v4_vl` route accepts the dense Hy4 safetensors layout and packs the language projections as weight-only INT4 AWQ GEMM or GPTQ v2. The vision tower and projector keep their floating-point weights. The port uses Hy4's existing hyperconnections, sparse MLA and paged cache, and Hunyuan's patch encoder and vision blocks. Its projector appends a learned newline after each merged row. The vision and text decoder support packed reload on CPU and CUDA.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Hy4 multimodal checkpoint | Inspection | Dense conversion and packed reload |
| Prepared image and video | Integrated model | Standalone autoregressive generation and continuous dispatch |

```mermaid
flowchart LR
    A[Prepared image and video patches] --> B[Encode each frame and append row newlines]
    T[Text IDs and media placeholders] --> C[Splice embeddings and build three-axis positions]
    B --> C
    C --> D[Packed Hy4 sparse MLA decoder]
    D --> E[Paged KV and continuous dispatch]
```

Supply flattened row-major RGB patches in `pixel_values` or `pixel_values_videos` with `image_grid_thw` or `video_grid_thw`. Each frame uses `(height // merge) × (width // merge + 1)` media placeholders. Supply frames and patches in prompt order. The forward pass derives `mm_token_type_ids` from the placeholder IDs and validates the field when supplied. The dispatcher snapshots prepared inputs and keeps media rotary offsets in request-local cache state. Text-only requests can reuse radix pages. Raw media preprocessing and chat template expansion are caller operations.

The published 245 shard headers contain 2,710 tensors. After mapping released names and splitting stacked experts, the generation model has 61,610 named tensors including 649 vision tensors and 59,880 packable language projections. The normalized name and shape SHA-256 is `dbbbf692618d04aafe7b6b2b0fcda2d79818cc81a5257b38ecc909ee5fd699cc`. Conversion preserves all 82 DFly tensors as auxiliary checkpoint contents. The standalone route executes ordinary autoregressive generation. [Pinned Hy4 release](https://huggingface.co/tencent/Hy4/tree/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d)

The standalone `lfm2` causal decoder uses the hybrid paged cache. Attention layers store KV pages. Short-convolution layers retain each request's last `conv_L_cache` projected inputs and share the causal depthwise operation with Mamba. The AWQ and GPTQ v2 checkpoint routes keep depthwise convolution weights dense. Dense LFM2 text supports activation-calibrated GPTQ using the same per-layer replay plan as LFM3 text.

The `lfm3` route adds LFM3-1.7B text and Base to the same hybrid cache. It uses the rotary table selected by each layer, including partial rotation for full attention and the local rotary base for sliding attention. INT4 AWQ GEMM and GPTQ v2 conversion retain the per-head sigmoid gates, depthwise convolution, sandwich norms, and tied embedding in floating point. Calibration replays each convolution or attention block with its original mask and rotary table.

| Checkpoint type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `lfm3` | Unsupported | INT4 conversion, packed reload, and continuous text generation |

```mermaid
flowchart LR
    A[Packed LFM3 text checkpoint] --> B[Hybrid decoder]
    B --> C[Full attention KV pages]
    B --> D[Sliding attention KV pages]
    B --> E[Request-local convolution history]
```

Both published checkpoint inventories match 286 tensors and 142 quantizable projections. The canonical name and shape inventory has SHA-256 `4bccf5691a8ad1b533f1d437b1d1bcc06676c0ef0f9a2add75284d088f332336`. [Pinned LFM3-1.7B release](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f382538cba9c99c6706a608e91c567c7b530b751) · [Pinned Base release](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/tree/52affabf8b04f9e77dda82287582feff984472a0)

Granite SWASH uses the Granite multipliers and shared grouped-query attention with one learned sink per head. Each layer selects its own window and rotary base. A base of zero skips rotation. The standalone dispatcher retains full history for full-attention layers and gathers only the visible history for each sliding layer.

| Checkpoint model type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `granite_swa` | Unsupported | AWQ GEMM and GPTQ checkpoint loading, weight-only conversion, and calibrated GPTQ |
| `granitemoe_swa` | Unsupported | AWQ GEMM and GPTQ checkpoint loading, weight-only conversion, and calibrated GPTQ for routed and optional shared experts |

```mermaid
flowchart LR
    A[Standalone checkpoint loader] --> B[Granite SWA layer schedule]
    B --> C[Layer rotary base or NoPE]
    B --> D[Full or sliding paged KV]
    C --> E[Grouped attention with learned sinks]
    D --> E
    E --> F[Dense MLP or routed and shared experts]
```

The published BF16 headers match 242 canonical source tensors for the 2B dense checkpoint and 4,314 for the 3B MoE checkpoint after expert-bank normalization. The published sizes have 168 and 4,200 packable projections respectively. [Granite SWASH 2B checkpoint](https://huggingface.co/ibm-granite/granite-swash-2b/tree/af1e3227100b61088eead48389ab5409b5d0e39c), [Granite SWASH 3B-A600M checkpoint](https://huggingface.co/ibm-granite/granite-swash-3b-a600m/tree/568a94fcfeff42a8cab9ee2ffea89fde12071282)

NanoChat uses the shared paged attention path with reversed rotary sine, unweighted RMS normalization, and capped output logits. Its calibrated GPTQ plan packs both feed-forward projections and all four attention projections. The standalone decoder accepts prepared token IDs.

Zamba keeps one copy of its shared attention block, with separate KV and recurrent state for every layer that calls it. TeleChat retains per-head fused key and value weights and uses the same length-dependent rotary tables as the integrated model. A.X-K1 and GLM-4.7-Flash use the shared compressed MLA cache with their own expert routing and checkpoint layouts. BitNet keeps online activation quantization and accepts the floating-point latent-weight conversion route. Its `ternary_weights` helper accumulates the projection scale from bounded FP32 tiles in FP64 before filling bounded output tiles, and `bitnet_input` keeps one owned FP32 activation plane in place, preserving the activation dtype and straight-through gradient; see [portable Torch helper scratch](kernel-scratch-lifecycle.md#portable-torch-helper-scratch) and [portable helper ternary scale and E2M1 rounding scratch](kernel-scratch-lifecycle.md#portable-helper-ternary-scale-and-e2m1-rounding-scratch). BigBird causal checkpoints use the BERT runtime with `original_full` attention.

Zamba2 shares the Zamba memory attention and the Mamba2 convolution and scan. The 1.2B Base and Instruct v2 releases use one shared transformer with rotary attention and attention and MLP adapters. The 2.7B release alternates two shared transformers and uses MLP adapters. The loader recognizes global adapter indices in release checkpoints and per-owner indices in local exports. Each logical layer keeps its own Mamba2 convolution and recurrent state. Each hybrid layer also has its own KV pages, even when it shares transformer weights with another layer.

| Route | Before | After |
| --- | --- | --- |
| `zamba2` 1.2B and 2.7B | Integrated Transformers loader | Standalone weight-only INT4 AWQ GEMM or GPTQ v2 conversion, packed reload, and continuous causal decoding |

```mermaid
flowchart LR
    C[Zamba2 checkpoint] --> Q[quantize_checkpoint]
    Q --> L[load_checkpoint]
    L --> M[Shared transformer and per-use adapters]
    L --> S[Mamba2 layers]
    M --> K[Logical layer KV pages]
    S --> R[Logical layer convolution and recurrent state]
    K --> D[Continuous dispatch with radix prefix reuse]
    R --> D
```

Conversion packs the Mamba2 input and output projections and the hybrid bridge. The shared transformer projections and their adapters stay dense. The pinned 1.2B checkpoints each contain 406 tensors, and the 2.7B checkpoint contains 531. [Zamba2-1.2B](https://huggingface.co/Zyphra/Zamba2-1.2B/tree/6b05bf29d1bb4ca71a36d12f7da4d3120dcde7fe) · [Zamba2-1.2B-Instruct-v2](https://huggingface.co/Zyphra/Zamba2-1.2B-Instruct-v2/tree/960222dd212c071e2b7e3734573ee5297b1c075d) · [Zamba2-2.7B](https://huggingface.co/Zyphra/Zamba2-2.7B/tree/31afeeac4c66b4851a54290ba57c995a68c87861)

Mellum reuses Qwen3MoE projections and expert loading for both dense and sparse layers. The declared full and sliding layers use separate rotary tables, including YaRN on full layers in the released Mellum2 Instruct config. Packed conversion supports weight-only INT4 AWQ and GPTQ, and dispatch retains the configured cache window for each layer. The existing Qwen3 route serves released Marin-32B checkpoints that declare `qwen3`.

MobileLLM reuses the Llama projections, optionally projecting logits through its input embedding. Each pass through a shared layer uses an independent KV slot. Calibrated GPTQ observes both passes and writes one set of packed projections per shared layer. The standalone decoder uses one rotary table per step and calculates dynamic NTK frequencies from each request's positions.

The released Nanbeige4.2 decoder uses two visits to the same physical layer stack. The standalone route uses separate paged KV slots per visit and applies the shared final norm at the end of each loop. It accepts weight-only AWQ and GPTQ with prepared token IDs. N-gram embeddings, hyper-connections, split-loop layouts and depth attention require integrated inference.

Dense Doge retains learned residual gains and derives attention biases from the current and cached values. The cache retains the full history because `keep_window_size` ranks keys by their learned scores. Equal scores retain the earlier keys, including in a padded batch. Standalone conversion supports AWQ and calibrated GPTQ for the Doge-20M layout with per-KV-head masks and Q/K normalization. The product-key MoE and older Doge layouts are outside this route.

The `dots1` route combines grouped-query attention with per-head Q/K normalization and DeepSeek's sigmoid routing. It converts dense and expert projections to INT4 AWQ GEMM or GPTQ v2 and runs continuous decoding with paged KV. Use group size 64 for the released 10,944-channel dense feed-forward projections and 1,408-channel expert projections, including during calibrated GPTQ.

| Checkpoint | Previous standalone route | Current standalone route |
| --- | --- | --- |
| dots.llm1 | Unsupported | `StandaloneDots1` with full or sliding paged attention |

```mermaid
flowchart LR
    A[Dense or split expert checkpoint] --> B[Pack projections]
    B --> C[StandaloneDots1]
    C --> D[Shared grouped-query paged attention]
    C --> E[Shared sigmoid expert routing]
```

All 67 shard headers in each pinned base and instruction release match 24,231 tensors and 23,858 packable projections. The shared tensor name and shape inventory has SHA-256 `2f2b826227a253543d7a12793130798ed3c00bcca847dad69e1937b84cc58294`. The verified base repository is `dots-studio/dots.llm1.base`. The separate `rednote-hilab` base index references missing shards. [Pinned base checkpoint](https://huggingface.co/dots-studio/dots.llm1.base/tree/e73576bb6d3b810e616a949aa8f785d6940cbe51) · [Pinned instruction checkpoint](https://huggingface.co/rednote-hilab/dots.llm1.inst/tree/d18d3ecfbb3c030d4be5fd911521d2d714bf7718)

North Micro Vision uses the Cohere Compass text decoder and shared DeepStack feature injection. Pass processor-prepared `pixel_values` and `image_grid_thw` with the expanded prompt IDs. Continuous dispatch keeps the image state request-local through prefill.

MPT preserves fused QKV, ALiBi, and the checkpoint's optional projection clipping. InternLM 1 keeps unrotated keys in the paged cache so every visible key can be rotated using the request's current NTK base. Its original checkpoint owns the per-layer rotary frequency buffers. InternLM2 and InternLM2.5 keep queries grouped with their corresponding key and value heads. All three use request-local rotary positions and calibrated GPTQ plans that follow their respective split or fused projections. LFM2 and InternLM2 share the packed feed-forward implementation for the `w1`, `w3`, and `w2` checkpoint projections.

MiMo 7B uses the packed Qwen2 decoder and its paged KV cache for continuous generation. The standalone converter supports weight-only AWQ and calibrated GPTQ. It preserves the dense multi-token prediction tensors in the checkpoint for speculative-decoding consumers. Ordinary generation loads the causal decoder weights.

| Entry point | Before | After |
| --- | --- | --- |
| `quantize_checkpoint` and `load_checkpoint` for `mimo_v2_flash` | Integrated text decoder | Standalone conversion and packed text decoding with paged KV and radix reuse |
| `quantize_checkpoint` and `load_checkpoint` for text-only `mimo_v2` | Integrated text decoder | Standalone conversion of the released fused FP8 checkpoints and packed text decoding |
| `quantize_checkpoint` and `load_checkpoint` for MiMo-V2.5 and V2.5-Base | Integrated media encoders | Standalone conversion and packed generation from prepared image, video, and audio inputs |

```mermaid
flowchart LR
    A[MiMo-V2-Flash block-scaled FP8 and BF16] --> B[Read FP8 scales by projection and key head]
    B --> C[Pack AWQ GEMM or GPTQ]
    C --> D[Full and sliding attention with separate rotary tables]
    D --> E[Shared paged KV and radix cache]
```

MiMo-V2-Flash and MiMo-V2-Flash-Base use four full-attention KV heads and eight sliding-attention KV heads. Queries and keys have 192 channels per head, and values have 128. Sliding attention uses a learned sink and retains 128 previous tokens. FP32 router weights and correction biases remain in floating point. GPTQ supports optional token-ID calibration through the shared routed projection plan.

The converter consumes both the ordinary 128-by-128 FP8 scale grids and the head-aligned grids on full-attention keys. It packs the BF16 attention output projections alongside the FP8 projections. Standalone text decoding excludes the separate multi-token prediction tensors. Both release inventories contain 72,826 tensors and share canonical shape SHA-256 `239b56abd1c3a5819a8d141fb2276b24bd70cfb93b74bf48380e9e258bbe186b`. The end-to-end release checks use source-width full and sliding layers with a reduced expert bank and vocabulary. [MiMo-V2-Flash release](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/tree/7bcd25152243a37043045e8196144c8b65e11494) · [MiMo-V2-Flash-Base release](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash-Base/tree/bfda3fd1434ad2dd1f78bf287d2b88aaf3d40582) · [Published full-attention scale grid](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/discussions/44)

MiMo-V2.5-Pro and Pro-Base each store 128 query heads and eight KV heads in a fused projection. The original FP8 tensors store eight rank-local Q/K/V groups with a separate scale grid for each rank. The converter reads bounded row ranges and packs a single projection in canonical Q/K/V order. Both 34-shard releases match 79,972 standalone tensor shapes and 79,631 calibration targets after consuming FP8 scales and omitting the auxiliary MTP weights. Pro uses the same learned attention sinks, mixed-window cache, and routed GPTQ calibration as Flash. [Pinned Pro release](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/tree/c3b82a1356f9b15a1b903d7840f5277ce5944e70) · [Pinned Pro-Base release](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro-Base/tree/58a95bf3be098abcbe87a5646565d6f4eaa072a4)

MiMo-V2.5 and V2.5-Base share the fused text decoder and preserve their vision, speech embeddings, and audio encoder tensors as dense weights. AWQ GEMM uses weight-only conversion. GPTQ can use the existing text-token calibration plan. Each 17-shard release matches 36,886 standalone tensor shapes and 36,195 text projection targets after consuming FP8 scales and omitting MTP. [Pinned V2.5 release](https://huggingface.co/XiaomiMiMo/MiMo-V2.5/tree/e810e497e21470fcaa726f403ecbf2c369cddb13) · [Pinned V2.5-Base release](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Base/tree/c4499cfd732c3514bec1063e7e789eb7cf3dac0e)

Supply expanded prompt IDs with `pixel_values` and `image_grid_thw`, `video_pixel_values` and `video_grid_thw`, or `audio_codes`. Precomputed `image_embeds`, `video_embeds`, and `audio_embeds` are also accepted. Media placeholders come from the model and nested processor config. The vision tower evaluates separate temporal planes with full, row-window, or column-window blocks. Audio codes are grouped into four frames per placeholder. The raw-waveform codec is a separate input route.

```mermaid
flowchart LR
    A[Packed MiMo V2.5 checkpoint] --> B[Dense media encoders and packed text decoder]
    C[Expanded prompt and prepared media] --> D[ModalPrefill snapshots request tensors]
    D --> E[Replace modality placeholders]
    B --> E
    E --> F[Private mixed-window KV pages]
    G[Token-only request] --> H[Shared paged KV and radix cache]
```

The `gpt_oss` route accepts the original 20B and 120B MXFP4 safetensors. The published expert banks use packed E2M1 values, E8M0 block-32 scales, and separate biases. Loading retains those buffers and decodes only the current expert's output tile. The portable decoder fills one bounded row tile at a time; see [portable Torch helper scratch](kernel-scratch-lifecycle.md#portable-torch-helper-scratch). Attention preserves the learned sink inside the softmax and alternates the checkpoint's full and sliding windows. Continuous dispatch uses the shared paged KV and radix cache.

| Entry point | Before | After |
| --- | --- | --- |
| `load_checkpoint` on the original GPT-OSS release | Integrated loader | Direct MXFP4 inference and paged decoding |
| `quantize_checkpoint` on GPT-OSS | Integrated model conversion | Standalone weight-only AWQ GEMM or GPTQ v2 from the release or a dense checkpoint |

```mermaid
flowchart LR
    R[GPT-OSS safetensors] --> V[Validate expert banks and projection shapes]
    V --> N[Load native MXFP4 buffers]
    V --> B[Decode bounded weight tiles and preserve biases]
    B --> P[Pack INT4 projections]
    P --> G[Load standalone decoder]
    N --> G
    G --> K[Alternating full and sliding paged KV]
```

Pass `group_size=64` or `group_size=32` for these releases. The expert and attention input widths include 2,880 channels. Weight-only conversion preserves the original interleaved gate and up channels as separate packed projections, and keeps the router, sinks, norms, and projection biases in floating point. The original expert values and scales use 4.25 bits per weight before bias storage. Standalone INT4 uses 4.3125 bits per packed weight with 64-element groups, BF16 scales and INT4 zero points. GPTQ v2 additionally stores `g_idx` with one INT32 entry per input channel. [Pinned GPT-OSS 20B checkpoint](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Pinned GPT-OSS 120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) · [OpenAI Torch reference](https://github.com/openai/gpt-oss/tree/277020131d524f06bed5f66b694a92ed7f6e5224/gpt_oss/torch)

RoBERTa-PreLayerNorm keeps its pre-attention, pre-MLP, and final norms in the checkpoint's original locations. The ELECTRA causal generator keeps its factored embeddings and uses GELU in the prediction head even when the decoder blocks select another activation. Both reuse the standalone BERT decoder and cache.

The `xmod` route loads `XmodForCausalLM` safetensors checkpoints with `is_decoder=true`. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the decoder's self-attention and feed-forward projections. Language adapters, norms, and optional encoder cross-attention projections remain floating point. Each row uses its `lang_ids` index into the checkpoint's `languages` array. Omit `lang_ids` in a new forward to use `default_language`, or in a cached continuation to keep the existing selection. Pass a single language ID in `processor_inputs={"lang_ids": [language_id]}` for continuous dispatch. Explicit language choices and optional encoder states remain request-local. Each request retains its paged KV through generation.

| Causal X-MOD entry point | Before | After |
| --- | --- | --- |
| Packed loading and generation | Integrated X-MOD decoder | Shared standalone BERT decoder with floating language adapters |

```mermaid
flowchart LR
    A[Token IDs and language choice] --> B[Shared packed BERT projections]
    B --> C[Selected floating language adapter]
    C --> D[Request-local paged KV and decoding]
```

The pinned X-MOD Base release contains a legacy PyTorch masked-LM checkpoint. Its 4,090 floating tensor names and shapes match the standalone causal layout after canonicalizing the tied decoder head, with SHA-256 `bed6c2529d296297768d258f43f97ab02de69563fb4696d3c4eea319f2a91b05`. The standalone input requires a causal safetensors checkpoint. [Pinned X-MOD Base release](https://huggingface.co/facebook/xmod-base/tree/1ff23836a9ee8b9656553630c33506a9a8a59c4f)

Fuyu uses the standalone Persimmon text decoder with a linear projection of flattened image patches. Pass the prepared patch tensor as `pixel_values` or `image_patches` alongside token IDs containing one placeholder per patch. Continuous dispatch projects each request's patches at prefill. The `Emu3` and `emu3_text_model` routes accept discrete token IDs and generate text or image token IDs. The image codec and composite Emu3 checkpoints have a separate runtime contract.

The `llava_qwen2` route supports FastVLM and CLIP-based visual towers with a Qwen2 decoder. Install the `fastvlm` extra for the FastViTHD tower. It supplies timm for the image backbone. Pass the processor's image tensors and image sizes with the token IDs. The prefill adapter expands image placeholders and supplies only the resulting request-local text states and position metadata to paged decoding.

Nemotron-H text uses separate recurrent, attention, dense MLP, and expert blocks in the order specified by the checkpoint. Requests retain Mamba2 state and KV pages only for the layers that use them. The 8B dense-text and sparse Nano checkpoint schemas were checked. The standalone route serves the causal language model without auxiliary MTP blocks.

On NVIDIA CUDA with BF16 activations, Nemotron-H evaluates each text request at its original prefill and decode shapes. Earlier dispatch used token-at-a-time prefill, which could change a near-tied greedy choice because packed GEMM and depthwise convolution select kernels by input shape. Continuous dispatch interleaves requests, while each forward in this mode handles a single request. The bounded cache shares completed text prompts with identical token IDs, including the next-token logits, recurrent state and committed KV pages. A request receives its own writable tail. Partial text prefixes and prepared-media requests each run their own prefill in this mode.

```mermaid
flowchart LR
    A["ContinuousDispatch.submit()"] --> B{"Complete text prompt cached"}
    B -->|Yes| C["_ExactPrefillIndex.restore()"]
    B -->|Miss or media| D["Prefill one complete prompt"]
    D -->|Cacheable text| E["_ExactPrefillIndex.publish()"]
    D -->|Private media| F["Keep request-local state"]
    C --> G["Decode one token for this request"]
    E --> G
    F --> G
```

Nemotron-H Puzzle uses the same request-local Mamba2 state and paged attention. Each MoE block sets its own expert width and routing count. Standalone AWQ and GPTQ v2 conversion accepts the published BF16 layout and preserves the separate MTP weights. The standalone scheduler runs ordinary decoding over the main decoder. [Pinned Nemotron-H Puzzle release](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16/tree/8fe5546888e9bd03fdbf52d808adebdfca901b52)

| Route | Before | After |
| --- | --- | --- |
| `nemotron_h_puzzle` | Integrated Transformers loader | Standalone weight-only conversion, packed reload, and paged continuous decoding |

```mermaid
flowchart LR
    A[Puzzle BF16 checkpoint] --> B[Per-block dimensions]
    A --> M[Preserved MTP tensors]
    B --> C[AWQ or GPTQ v2 packed decoder]
    M --> C
    C --> D[Main decoder reload]
    D --> E[Request-local Mamba2 state and attention pages]
```

CWM uses Llama decoder blocks with full or sliding attention according to each layer's schedule. Sarvam-105B reuses DeepSeek's compressed latent cache and normalizes released expert tensor names during load. JAIS 2 uses affine LayerNorm and squared ReLU with the shared dense projection layer. Megatron-BERT and RemBERT use the same causal checkpoint and request-cache path as the other BERT variants, with their own checkpoint names and embedding widths.

Flint and Flint 1.1 use shared sink-aware attention, with RoPE on sliding layers and no positional encoding on full-attention layers. Routed layers use FP32 sigmoid scores and add an ungated shared expert. The standalone route uses the existing AWQ/GPTQ v2 converter and the shared routed calibration plan. [Flint release](https://huggingface.co/RecursiveSI/flint/tree/2a247be0c0aec895ccb0ac7ca92229ec6df37288) · [Flint 1.1 release](https://huggingface.co/RecursiveSI/flint-v1.1/tree/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469)

| Route | Before | After |
| --- | --- | --- |
| `flint` | Integrated Transformers loader | Standalone conversion, calibrated GPTQ, packed reload, and paged continuous decoding |

```mermaid
flowchart LR
    A[Flint checkpoint] --> B[Native packed conversion and calibration]
    B --> C[Mixed-window decoder]
    C --> D[FP32 attention scores and learned sinks]
    C --> E[Shared and routed experts]
    D --> F[Request-local KV pages]
```

Dory packs the released attention and feedforward halves into one set of projections per decoder block. Its two recurrent passes use independent KV slots with `per_loop`. With `last_loop`, earlier passes read committed history with transient current-token KV, then the final pass writes the shared slot. The standalone route supports weight-only AWQ GEMM and GPTQ v2 conversion and continuous generation. [Pinned Dory BF16 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)

| Route | Before | After |
| --- | --- | --- |
| `dory` | Integrated Transformers loader | Standalone quantization, packed reload, and loop-aware paged decoding |

```mermaid
flowchart LR
    A[Released attention and feedforward halves] --> B[Packed decoder blocks]
    B --> C[Input blocks]
    C --> D[Repeated recurrent blocks]
    D --> E[Output blocks]
    D --> K[Per-loop slots or final-pass KV]
```

The Bailing GQA route keeps published `attention.query_key_value` and `attention.dense` tensor names through packing and reload. Lite and Plus use full-head rotary, softmax routing, and a column-normalized language-model head. Mini 2.0, Flash 2.0, and 1T use partial rotary, separate per-head query and key norms, and group-limited sigmoid routing. The shared eager attention implementation preserves the rounding of scores and probabilities in the activation dtype. Routed terms accumulate in FP32 before the shared expert branch is added.

| Route | Before | After |
| --- | --- | --- |
| `bailing_moe` GQA | Integrated Transformers loader | Standalone weight-only INT4 conversion, packed reload, and paged continuous text decoding |

```mermaid
flowchart LR
    C[Bailing GQA checkpoint] --> Q[quantize_checkpoint]
    Q --> L[load_checkpoint]
    L --> A[Fused QKV and paged KV]
    L --> M[Shared and routed experts]
    M --> R[FP32 accumulation]
```

The pinned checkpoint inventories contain 5,603 tensors per Lite release and 17,603 tensors for Plus. [Ling-lite](https://huggingface.co/inclusionAI/Ling-lite/tree/d80333a0f637caa11a37629af46e0c0cf387de45) · [Ring-lite](https://huggingface.co/inclusionAI/Ring-lite/tree/237e860a5d7eec45a6bd9dcc8301a77708c62bd3) · [Ling-plus](https://huggingface.co/inclusionAI/Ling-plus/tree/a31ce668a94c64d9bff94c456f42a1c7acd39e43)

The other GQA releases contain 14,813 tensors per Mini 2.0 release, 24,161 tensors per Flash 2.0 release, and 59,243 tensors per 1T release. [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0/tree/a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab) · [Ring-mini-2.0](https://huggingface.co/inclusionAI/Ring-mini-2.0/tree/e807a1d16dc358dd7fcc46f0ad243a743adc2439) · [Ling-flash-2.0](https://huggingface.co/inclusionAI/Ling-flash-2.0/tree/96f9b7a73e531b0ca05f8839ea9f271948ad8ea4) · [Ring-flash-2.0](https://huggingface.co/inclusionAI/Ring-flash-2.0/tree/a73b44bcef0a7cb682a6dbd392a985a44b76913c) · [Ling-1T](https://huggingface.co/inclusionAI/Ling-1T/tree/9fd8c406bbd60bdad34dcd8be6af6f1896d7e8da) · [Ring-1T](https://huggingface.co/inclusionAI/Ring-1T/tree/97ba07d0e076408786be22a9332875599f03833c)

Ling 2.6 Flash stores Lightning attention state in FP32 and pages the compressed key/value latents and rotary keys of its MLA layers. Continuous dispatch restores both forms of state on a radix prefix hit. Its 27 shard headers contain 24,229 main-decoder tensors and 786 auxiliary next-token-prediction tensors. The converter preserves the auxiliary tensors as stored, and ordinary causal decoding runs the main layers. [Ling-2.6-flash](https://huggingface.co/inclusionAI/Ling-2.6-flash/tree/89f8441a870241ea8c36959b629393045d565e0e)

| Route | Before | After |
| --- | --- | --- |
| `bailing_hybrid` Ling 2.6 | Integrated Transformers loader | Standalone weight-only INT4 conversion, packed reload, and continuous causal decoding |

```mermaid
flowchart LR
    C[Ling 2.6 checkpoint] --> Q[quantize_checkpoint]
    Q --> L[load_checkpoint]
    L --> R[Lightning recurrent state]
    L --> P[Compressed MLA pages]
    R --> D[Continuous dispatch]
    P --> D
```

Ling 3.0 and 3.1 Flash pair KDA layers with gated MLA. Each KDA layer stores its short-convolution history and FP32 recurrent state. The MLA layers use compressed KV pages. Radix reuse restores the convolution, recurrence, and MLA state together. Ling 3.1 applies the per-layer SwiGLU limits after the activation in routed and shared experts. Ling 3.0 uses unclipped SwiGLU. The published checkpoint geometry selects the profile. Set `bailing_v3_profile` to `"3.0"` or `"3.1"` in `config.json` for a custom geometry.

The pinned Ling 3.0 BF16 release has 62,230 main-decoder tensors and 1,553 auxiliary tensors across 24 shards. The pinned Ling 3.1 block-FP8 release has 105,838 main-decoder tensors, 105,087 main-decoder scales, and 3,100 auxiliary tensors across 54 shards. Conversion dequantizes the FP8 projections in bounded BF16 tiles before packing INT4 and preserves the auxiliary tensors as stored. [Ling-3.0-flash](https://huggingface.co/inclusionAI/Ling-3.0-flash/tree/fcc60a52b34c69c6271d0ac8a8cb0815020b6a43) · [Ling-3.1-flash](https://huggingface.co/inclusionAI/Ling-3.1-flash/tree/c252f7838ab7192c982ec503f3a32b32bad0bd1f)

| Route | Before | After |
| --- | --- | --- |
| `bailing_hybrid` Ling 3.0 and 3.1 | Integrated Transformers loader | Standalone INT4 AWQ GEMM or GPTQ v2 conversion, packed reload, and continuous causal decoding |

```mermaid
flowchart LR
    C[Ling 3.x checkpoint] --> Q[quantize_checkpoint]
    Q --> L[load_checkpoint]
    L --> R[KDA convolution and recurrent state]
    L --> P[Compressed MLA pages]
    R --> D[Continuous dispatch]
    P --> D
```

The LFM2-MoE route retains released `w1`, `w3`, and `w2` expert names. It reads fused source weights through checked shard ranges and keeps convolution state through the dense LFM2 cache. Granite 4.0 H-Tiny uses shared Mamba2 and attention layers with routed and shared experts in the released schedule. Baichuan 1 and 2 select rotary or ALiBi by checkpoint layout. Instella uses the shared OLMo2 query and key projection path with full-width RMS normalization before splitting into heads.

FlexOlmo combines OLMo 2 full attention and post-branch normalization with OLMoE expert routing. The standalone converter accepts released split expert tensors and fused OLMoE expert banks, and emits independently packed expert projections for AWQ GEMM or GPTQ. Continuous dispatch uses the shared paged KV cache from prefill onward.

Olmo Hybrid alternates gated-delta layers and OLMo 2 full-attention layers. The released base, Think SFT, and Instruct SFT and DPO checkpoints use full attention without rotary positions. The loader joins each released query, key, and value depthwise kernel in checkpoint order and accepts the fused kernel used by existing packed checkpoints.

Use group size 128 for the released dimensions. AWQ GEMM and GPTQ v2 keep the small recurrent decay and update gates in floating point. With calibration rows, GPTQ shares the recurrent input covariance across Q, K, V, and the output gate, then replays those packed projections to calibrate the recurrent output projection. Continuous decoding carries convolution and recurrent state for the linear layers and paged KV for the full-attention layers.

```mermaid
flowchart LR
    source[Released or packed checkpoint] --> normalize[Normalize convolution ownership]
    normalize --> layers{Layer type}
    layers --> delta[Gated delta and recurrent state]
    layers --> attention[Full attention and paged KV]
    delta --> decode[Interleaved decoding]
    attention --> decode
```

The `afmoe` route covers Arcee Trinity Nano Preview, Mini, and Large Preview checkpoint layouts. It applies rotary positions on sliding-window attention layers, keeps global attention unrotated, and gates each output channel before the attention output projection. Router correction biases stay in FP32 and influence expert selection. The selected expert weights use the original scores, and the router gate stays in the activation dtype.

| Route | Before | After |
| --- | --- | --- |
| `afmoe` | Integrated Transformers loader | Standalone INT4 AWQ GEMM or GPTQ v2 conversion, packed reload, and continuous text decoding |

```mermaid
flowchart LR
    C[AFMoE checkpoint] --> Q[quantize_checkpoint]
    Q --> L[load_checkpoint]
    L --> M[Full and sliding attention]
    L --> E[Dense or shared and routed experts]
    M --> P[Request-local KV pages and radix prefix reuse]
```

Weight-only conversion packs the channel gate with the other attention projections and reads fused expert banks through bounded safetensors ranges. The released Nano Preview, Mini, and Large Preview headers match 21,631, 12,031, and 42,423 tensors respectively. [Nano Preview](https://huggingface.co/arcee-ai/Trinity-Nano-Preview/tree/e2ef4a3bebfb265283736454a24c8fb07cd30e75) · [Mini](https://huggingface.co/arcee-ai/Trinity-Mini/tree/e7fa016763d03089ab547c9ee19044980073669b) · [Large Preview](https://huggingface.co/arcee-ai/Trinity-Large-Preview/tree/fe24811cce621d64a499aa22f6718c99d2fbee2d)

GRIN-MoE shares PhiMoE's inference-time SparseMixer and retains the published `block_sparse_moe.experts` names. A checkpoint with `sliding_window` attends to that many preceding tokens plus the query, matching the released eager implementation. The standalone cache bounds its retained pages to the active attention span.

XVERSE supports dense, 256K dense, and top-k MoE text checkpoints. The loader keeps published per-layer rotary frequencies and expert-router weights in FP32. It derives frequencies from the config when the checkpoint omits them. The 256K route calculates new rotary tables from each request's physical KV length and keeps previously cached keys at their original rotations. Dense checkpoints support calibrated GPTQ. MoE supports default and linear rotary scaling with weight-only conversion. For the 1,728-channel expert checkpoints, use a quantization group size of 64 or 32.

The `mistral3` route supports Mistral Small 3.1 with a dense language decoder and Pixtral images. Pass prepared `pixel_values` and `image_sizes` with token IDs. Continuous dispatch supports distinct images and multiple rectangular images per request. The route covers checkpoints that select one vision layer.

LFM2-VL projects SigLIP2 image features into the existing LFM2 text decoder. Pass the checkpoint processor's pixel tensors, spatial shapes, and pixel masks with the prompt IDs. The CPU and CUDA tests cover independent requests and two images in one request.

The `laguna` route accepts the released split expert tensors or an equivalent fused dense expert bank. It normalizes the shared expert and router correction names before packing. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the attention, dense, shared, and routed projections. The per-head output gates, router weights, correction biases, and normalization parameters remain in floating point.

| Entry point | Before | After |
| --- | --- | --- |
| `load_checkpoint` for Laguna XS.2, XS 2.1, and S 2.1 | Integrated loader | Standalone mixed-window decoding with paged KV and radix reuse |

```mermaid
flowchart LR
    C[Laguna config and checkpoint] --> I[Normalize expert and router tensor owners]
    I --> P[Pack INT4 projections]
    P --> D[Load standalone decoder]
    D --> F[Full attention with partial YaRN]
    D --> S[Sliding attention]
    F --> K[Shared paged KV and radix cache]
    S --> K
```

The decoder takes the query-head count and rotary parameters from each layer's configuration. In sparse layers, the router correction bias affects expert selection. The selected sigmoid scores provide the mixing weights. The release rounds those weights to the activation dtype and applies the routed scaling factor after expert accumulation, before adding the shared expert result.

Reduced-precision attention uses the Torch math operator with bounded query and head groups. It accumulates in FP32 on CPU and FP64 on CUDA before rounding to the activation dtype. Laguna's reduced-precision CUDA projections use fixed groups of eight GEMM rows so the contraction does not change when a request is split or batched. In the full XS run, prefix-dependent rounding in attention and projections changed later expert selections. These paths preserve the cache and checkpoint dtypes and use no global backend setting.

The release inventories contain 30,513 tensors for XS.2 and XS 2.1 and 36,769 for S 2.1. The XS releases share the canonical name and shape SHA-256 digest `f1a85c0a774f42eba0b6915bfc0622a11f29067eb59eedec4807a47e6898486d`. The S 2.1 digest is `23f2a993b85aa13193160f4747f0d0e388cdc6b8a425608d0c1c13f7b2fbb5f3`. [Pinned Laguna XS.2 release](https://huggingface.co/poolside/Laguna-XS.2/tree/a397bde04501591d0ac3d74a5d9d0a4ec298ffb8) · [Pinned Laguna XS 2.1 release](https://huggingface.co/poolside/Laguna-XS-2.1/tree/c5f36269bbdbd3f27fddc9a9f9dbae0cf2cf57db) · [Pinned Laguna S 2.1 release](https://huggingface.co/poolside/Laguna-S-2.1/tree/0f573140834b11cfac0c2af97a101a7a69a13e22)

| Entry point | Before | After |
| --- | --- | --- |
| `quantize_checkpoint` and `load_checkpoint` for `k2_horizon` | Integrated runtime | Standalone AWQ GEMM and GPTQ conversion and decoding, with optional GPTQ calibration |

```mermaid
flowchart LR
    C[Local K2-Horizon BF16 safetensors] --> P[Pack attention and MLP projections]
    P --> D[Standalone decoder]
    D --> V[Dense or routed attention values]
    V --> K[Shared paged KV and radix cache]
```

The decoder supports dense, sparse, and MoVA checkpoints. Grouped normalization and rotary channels follow the configuration. MoVA routes each token's value projections before attention. Its correction bias selects experts, while the original scores weight their outputs. Calibrated GPTQ observes routed value projections separately and uses weight-only rounding for experts that receive no calibration tokens. Router tensors, embeddings, normalization weights, and the language model head keep their floating-point layout.

Released K2-Horizon channel sizes support quantization group size 128. The full 0.9B checkpoint exercises YaRN near absolute position 131,071. BF16 slices retain the published projection widths of MoVA-36B-A4B and 375B-A23B. The release headers for all six variants match the standalone tensor names and dimensions. [0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B/tree/6b4f28e81b8a77c8b44465a93a452eea198d4ceb) · [3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/364e884e27fad049a325b9246902a28d25f2da11) · [7B](https://huggingface.co/IFM/K2-Horizon-7B/tree/4e551ff236eed827690a6804b6d360135347a835) · [32B](https://huggingface.co/IFM/K2-Horizon-32B/tree/ddf8fe2bf05b403790061f7d458cb31f22d9761f) · [MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/tree/3fb5edfa484350459fb6b7461f80b5701b7dd6b4) · [375B-A23B](https://huggingface.co/IFM/K2-Horizon-375B-A23B/tree/7a17b47a74b9371e71ed64b4080192e01caa6174)

LFM3-VL uses the packed LFM3 text decoder and the same paged attention and convolution history. Pass expanded prompt IDs with flattened `pixel_values` and `image_grid_thw` for images, `pixel_values_videos` and `video_grid_thw` for video, or both. Continuous dispatch accepts those tensors through `processor_inputs`. The media tower runs during each request's prefill, and decoding continues from its own KV pages and convolution state.

Weight-only INT4 conversion packs the 142 language projections, leaving the vision tower and projector in floating point. The 424-tensor release inventory has SHA-256 `88032d932236bec6dae859d25cb938b3391ef35aa0528ca6ec16682e2628e88b`. [Pinned LFM3-VL-2B release](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/2c4698d322e04fd09df81e41d9a21dbe88b438ea)

LFM3-Omni uses the same vision tower and a shared LFM3 text decoder with its own rotary layout. Weight-only INT4 AWQ GEMM and GPTQ v2 quantize the 142 language projections. The encoder, speech depth decoder, codebooks, and media projectors retain floating-point weights. The converter preserves the published checkpoint names and copies the bundled `audio_tokenizer` weights and config when present. The 665-tensor main inventory has SHA-256 `f228494247acc3ca3454009d999608b11ed782caad83bf08a5c8b3fe20059e1d`. [Pinned LFM3-Omni-2B release](https://huggingface.co/LiquidAI/LFM3-Omni-2B/tree/8a1db8d1217a2d50931d2b2e65038c9b362e2a83)

Pass expanded prompt IDs with prepared image and video tensors as in LFM3-VL. `Lfm3OmniWaveformProcessor.load(src=path)` accepts mono 16 kHz PCM and returns `input_features` and `feature_attention_mask` for audio placeholders. Each group of up to eight valid spectrogram frames consumes one audio placeholder. To replay generated speech as part of a prompt, pass `audio_out_codes` with one row per output-speech placeholder and one column per codebook.

```mermaid
flowchart LR
    A[PCM frames and vision patches] --> B[Request-local media prefill]
    B --> C[LFM3 paged decoder]
    C --> D[Text token IDs]
    C --> E[Speech codebooks]
    E --> C
    E --> F[LiquidCodec PCM]
```

Continuous dispatch accepts `generation_mode="text"`, `"audio"`, `"interleaved"`, or `"auto"`. Text events carry integer token IDs. Speech events carry an `OmniAudioFrame` with codebook IDs in checkpoint order and an `is_eos` flag. Each request retains its own speech state and KV pages. Text-only prompts can reuse radix prefixes. Conditioned requests keep their prefill state private to the request. Speech defaults to greedy scoring with deterministic codebook reveal order. Set `audio_seed` for request-local randomized reveal order or use `audio_temperature` to sample codes.

Load speech synthesis with `LiquidCodec.load(src=path, device=device)`. Pass integer codebooks as `[batch, codebooks, frames]` to `decode`, excluding terminal speech frames. Use a separate `codec.new_stream()` for each live output and set `finalize=True` on its final chunk. The codec emits float32 PCM at its configured 24 kHz rate. Use `dtype=torch.float32` for inference that needs closer cross-runtime agreement near scalar quantizer thresholds.

DeciLM and Nemotron-NAS use the key and value head count, projection groups, and residual blocks declared for each layer. The standalone cache handles windowed layers and distinguishes retained sink tokens from the sliding window. Dynamic NTK prefill processes the full prompt for each request so it uses the intended rotary base from the first token. Jamba retains Mamba-v1 state for recurrent layers and KV pages for attention layers.

| Model | Previous entry point | Standalone checkpoint and inference |
| --- | --- | --- |
| RecurrentGemma | Integrated Transformers-backed decoder | AWQ GEMM, GPTQ conversion and calibrated GPTQ, packed reload, local attention and RG-LRU dispatch |

RecurrentGemma uses its checkpoint's repeating Griffin block schedule. Attention layers keep the visible sliding KV pages. Recurrent layers keep their convolution tail and FP32 RG-LRU vector with the request. Conversion packs the temporal and gated MLP linear projections and retains the short-convolution and block-diagonal gate tensors at their checkpoint precision. Calibration replays each block with its native local attention or recurrent operator.

```mermaid
flowchart LR
    A[Griffin block schedule] --> B[Local attention]
    A --> C[Short convolution and RG-LRU]
    D[Segment position zero] --> B
    D --> C
    B --> E[Sliding KV pages]
    C --> F[Convolution tail and FP32 recurrent state]
```

Pass `position_ids` starting at zero for each segment to run independent sequences in one forward. The attention mask and short convolution exclude earlier segments, and RG-LRU starts its state at the new segment. Append-cache calls retain the segment position and valid-key history for each row. Continuous dispatch treats each submitted token sequence as its own segment and can reuse completed radix prefixes.

The public 9B and 9B-IT mirrors each contain 705 tensors and 240 quantizable projections. Both inventories match the standalone model's tensor shapes and have shape SHA-256 `ec2f9f6c520abbb4920a123f004d2a81f3d6c550ea8f1c5ba3d6f0b61e69b7fd`. Installed-wheel coverage uses a recurrent block and an attention block from the 9B-IT release at the original hidden width, with a reduced vocabulary. [9B mirror](https://huggingface.co/alpindale/recurrentgemma-9b/tree/686e3965749c687fd33196dde3f64c490a63dcbf) · [9B-IT mirror](https://huggingface.co/alpindale/recurrentgemma-9b-it/tree/8c3f3a14885ff701a1dc3179e58b7afb13b5cf10)

Solar Open 2 and Kimi Linear 48B use the same Torch implementation of Kimi Delta Attention. Each recurrent layer tracks a depthwise-convolution tail and one FP32 memory matrix per head. The KDA gate decays each key channel before the delta update. Solar Open 2 supports grouped or ungrouped KDA, factored or full gate projections, and optional gated GQA with partial RoPE. Kimi Linear uses NoPE MLA and keeps the latent vector and unrotated position key in each KV page. Its loader recognizes the released split convolution, routed expert names, and forget-gate parameters, as well as the native port's fused convolution and expert banks.

| Model | Previous entry point | Standalone checkpoint and inference |
| --- | --- | --- |
| Solar Open 2 | Integrated Transformers-backed model | Weight-only AWQ GEMM or GPTQ v2 conversion, packed reload, append and paged GQA/KDA decoding |
| Kimi Linear 48B | Integrated Transformers-backed model | Weight-only AWQ GEMM or GPTQ v2 conversion, packed reload, append and paged MLA/KDA decoding |

```mermaid
flowchart LR
    A[Packed projection] --> B{Layer schedule}
    B -->|KDA| C[Causal short convolution]
    C --> D[Key-channel delta update]
    D --> E[Request-local matrix and convolution tail]
    B -->|GQA or MLA| F[Attention with paged KV]
    D --> G[Expert or dense MLP]
    F --> G
```

Packed verification covers reduced models and bounded subsets of released weights. The Solar Open 2 released shape inventory contains 47,019 tensors with SHA-256 `7d52b485b3108c3cecba8dff1b1ace109441c81c0165680a6b08533234d15467`. Kimi Linear Base and Instruct each have 20,493 tensors and share shape SHA-256 `135e270a6a14cc431b828823a8b0abe2d3155305c2b7121fc1546fd17b915c66`. A radix snapshot at Solar Open 2's released width includes 144 MiB of FP32 KDA matrices across its 36 recurrent layers. The dispatcher caps the number of retained snapshots with `max_prefix_pages`. [Solar Open 2](https://huggingface.co/upstage/Solar-Open2-250B/tree/9190fbe63a2ad8e17fc766ccceb36de7c66f004b) · [Kimi Linear Base](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base/tree/dbe5e2512131accfd15c022abc096910e16e95ab) · [Kimi Linear Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/919416f364ebe0eaf6733decbe0ad9f89b77001a)

### Decode Kimi K3 text, images, and video

`load_checkpoint` accepts Kimi K3's released compressed-tensors MXFP4 checkpoint for text decoding. It keeps the routed experts in packed E2M1 with one E8M0 scale per 32 values. The Torch reference path decodes bounded weight tiles during each projection and writes one output tile at a time; see [portable Torch helper scratch](kernel-scratch-lifecycle.md#portable-torch-helper-scratch). The remaining language weights use the selected activation dtype, with FP32 KDA state and the checkpoint's padded decay vectors trimmed after validating the zero tail.

K3 combines KDA, gated NoPE MLA, SiTU latent experts, and block attention residuals. Each forward builds the residual bank across decoder layers. The generation cache retains the KDA memory and convolution history and paged latent MLA keys and values. Continuous dispatch supports interleaved text and radix reuse. At released dimensions, the 69 recurrent layers hold 414 MiB of FP32 memory matrices per request, before convolution history and attention pages. `max_prefix_pages` limits retained pages, and `max_prefix_state_bytes` limits retained recurrent snapshots.

`quantize_checkpoint` can convert the released source to weight-only AWQ GEMM or GPTQ. It decodes the source experts by bounded row tiles and preserves tokenizer, processor and vision checkpoint data on export. For activation-calibrated GPTQ, supply token sequences or prepared media samples as `calibration_data`. Replay processes each sample's attention residual blocks in layer order and collects statistics only for unpadded positions. It reads published expert weights on demand and quantizes the latent input, routed experts and latent output in dependency order. The vendor's MXFP8 activation path has separate numerical requirements. The 96 released shard headers contain 497,220 tensors and 247,296 MXFP4 projections. [Pinned Kimi K3 release](https://huggingface.co/moonshotai/Kimi-K3/tree/f831ab66814297da540d832a5235f8e904f29d06)

The released MoonViT-V2 tower and projector accept prepared `pixel_values` shaped as `[patches, channels, height, width]` and `grid_thws` with one time, height and width triple per image or video. Each media placeholder expands to the projected spatial features after temporal pooling. Direct cached decoding accepts either the original or expanded attention mask, followed by the new tokens. Pass the same prepared values as `processor_inputs` to continuous dispatch. Media requests keep private pages, and text requests still use the shared radix cache.

The registered TrOCR, MVP, and BigBird-Pegasus causal heads can condition on prepared encoder hidden states. RoCBert accepts prompt-aligned shape and pronunciation IDs along with tokens, preserving those features for each request. GLM-4 MoE and Sarvam-30B use the released expert layouts, and Sarvam's fused source query, key, and value rows are read as bounded safetensors ranges. Youtu uses DeepSeek-style latent KV and a separate calibration group for each low-rank projection input.

Solar Open 100B shares the grouped-query expert layers used by GLM-4 MoE. The decoder uses the released full-head YaRN tables and keeps router weights and expert score corrections in FP32 during inference. The standalone converter accepts released split experts or fused expert banks and writes weight-only INT4 AWQ GEMM, weight-only GPTQ, or calibrated GPTQ checkpoints. Continuous dispatch reuses paged KV across prompts with a shared radix prefix.

The pinned Solar Open inventory matches all 18,963 tensor keys and shapes, including 18,768 quantizable projections. The canonical name and shape inventory has SHA-256 `5cbd554af1501288ef5ed783c5cb508c92bf8f644de6d4659720cbf74289d3f7`. [Pinned Upstage checkpoint](https://huggingface.co/upstage/Solar-Open-100B/tree/1f591439b14055004d1a5d1a975608953a022fea)

| Standalone entry point | Configuration selected by this expansion | Retained request state |
| --- | --- | --- |
| `load_checkpoint` for MPT, InternLM2, and Emu3 text | Fused QKV, grouped QKV, and Llama-style attention respectively | Paged KV |
| `load_checkpoint` for RoBERTa-PreLayerNorm and ELECTRA | Registered causal head and checkpoint-owned normalization and embedding paths | Paged KV and optional cross-attention projections |
| `load_checkpoint` for mBART and Pegasus | Registered causal decoder and prepared source states | Paged KV and request-local source projections |
| `load_checkpoint` for Fuyu | Persimmon plus prepared image patches | Paged KV after media prefill |
| `load_checkpoint` for LFM2 | Full-attention and short-convolution schedule | Paged KV and bounded convolution history |

Paged dispatch retains the current convolution, recurrent, and compressor tail tensors on each live request. A reusable radix page captures those tensors at the end of its token span. The KV page can stay live after its radix entry is evicted, and eviction releases the snapshot's references.

| State operation | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Advance a request | Sequence state stayed on each past page | The request replaces its current state |
| Publish a radix prefix | The index reused page-owned sequence state | The index retains a snapshot of the current state |
| Evict a radix prefix | A live KV page still owned its sequence state | The page releases its snapshot while the request retains its current state |

```mermaid
flowchart LR
    A["_BatchCache writes sequence state"] --> B[Current request state]
    B -->|Radix publication| C[Page snapshot]
    C -->|Prefix admission| D[New request state]
    C -->|Eviction| E[Release snapshot references]
```

The production AWQ processor shares channel statistics, scale grid selection, and reconstruction-error reductions through `gptqmodel_torch.awq_search`. Model capture, replay, and folding still use the integrated processor. Registry coverage for standalone conversion continues to distinguish RTN and calibrated GPTQ.

| Integration step | Framework dependencies to replace or isolate | Evidence required |
| --- | --- | --- |
| Config and checkpoint loading | Extract the inference fields currently read from `PreTrainedConfig`, including nested text, vision and audio configs. Reuse local safetensors index loading and packed tensor validation. Connect checkpoint keys, tied weights and architecture aliases to explicit constructors. | Round-trip dense and supported packed checkpoints, including sharded files. Check missing keys, tied embeddings and unsupported formats. |
| Dense decoder layers | Share the existing port's projection ordering, normalization, positional encoding, attention mask and residual equations. Replace framework model outputs with lightweight named results. Make mask construction and cache access explicit arguments. | Compare full-prompt and cached logits, per-layer K/V and masked batches. Include GQA, sliding windows and rotary scaling where supported. |
| Expert and recurrent models | Keep expert routing, tensor packing, grouped projections, convolution history and recurrent state in their original representation. Reuse the owned cache interfaces for ordinary K/V, compressed K/V, convolution and recurrent tensors. | Compare route IDs or expert contributions and per-request state over page boundaries. Cover late admission and cancellation. |
| Conditional and multimodal models | Move encoder/decoder and cross-attention handoff, image patch placement, audio features and position metadata into explicit inputs. Keep processor entry points separate from embedding logic. | Compare two different source inputs with the same text prompt, encoder projection reuse, and continuation after media has been consumed. |
| Nonstandard tasks and generation | Preserve the native output contract for headless representations, diffusion refinement, trajectories, scores, action predictions, waveforms and parallel audio codebooks. Some checkpoints expose only a decoder tower of a larger architecture. | Compare the appropriate native output and stopping rule for each task, including codes, scores or waveform samples where applicable. |

Use the evidence for a specific family before deciding which pieces can be shared. Establish checkpoint and numerical equivalence with weight-loading and execution tests for the particular architecture.

The released `qwen4_moe_text` route uses the same decoder as `qwen4_exp_text`. The integrated and standalone decoders share the Qwen4 hyperconnection, indexed-attention mask, compressed-state updates, gated delta rule, n-gram embeddings, and rotary operations. The standalone decoder uses the existing packed shared and routed experts. Both runtimes call the same FP32 softmax and top-k selection for Qwen4, including its ordering of tied router scores. The integrated decoder keeps its original expert weight layout.

The standalone Qwen4 loader reads large per-layer embedding tables in validated row ranges. Each read uses at most 16 MiB or the configured materialization budget, whichever is smaller, subject to fitting a complete row. It fills the table directly on the requested device and casts each row range to the destination tensor's dtype.

The `test_released_moe_checkpoint_cached_and_interleaved` regression in `tests/test_standalone_qwen4.py` uses reduced dimensions from the pinned 35B text config and a tied router. It checks production-calibrated AWQ and converted GPTQ v2 checkpoint logits on CPU and CUDA, including cached chunks and interleaved greedy generation in a process that blocks Transformers and GPT-QModel imports.

The `qwen2_vl_text` and `qwen2_5_vl_text` checkpoint types are headless feature extractors. Their embeddings, decoder layers, and output norm live at the checkpoint root. `load_checkpoint(...)(input_ids=ids).last_hidden_state` returns one vector per token. Pass the result's `cache` to the next call to continue that sequence. Token generation uses the corresponding conditional-generation checkpoint with its trained LM head.

Both headless routes reuse the Qwen2-VL text configuration, packed Qwen2 attention and MLP, multimodal rotary operations, and decoder KV cache. The regression in `tests/test_standalone_qwen_vl_text.py` compares features from packed production models on CPU and CUDA, including three spatial axes, a fourth packed-document axis, and interleaved independent caches.

The dense `qwen3_vl` conditional generator uses the packed Qwen3 text decoder and the Qwen2-VL request-local rotary offsets, modal prefill adapter, and paged KV cache. Its vision tower shares patch projection, feed-forward layers, and spatial mergers with the native Qwen3-VL port. The standalone Qwen2-VL and Qwen3-VL towers also share patch ordering, axial rotary tables, and per-frame attention. Native and standalone Qwen3-VL combine DeepStack features in placeholder order and use the same interleaved text rotary operation as the standalone Qwen hybrid decoders.

The Qwen3-VL cases in `tests/test_standalone_qwen2_vl.py` use processor-produced image, timestamped video, and combined media inputs from a sharded checkpoint. They compare both DeepStack levels, final media features, positions, cache offsets, packed logits, and interleaved generation on CPU and CUDA, including distinct images with identical prompt IDs.

The `qwen3_vl_moe` conditional generator shares the dense Qwen3-VL vision tower, DeepStack injection, multimodal rotary positions, and paged request handling. Its language model uses the Qwen3-MoE layer selection, packed expert projections, and native top-k tie ordering. The loader splits fused expert banks under `model.language_model.layers` using the same checked safetensors byte ranges as the text-only MoE routes. Dense-only MLP layers retain their floating-point production layout.

The MoE cases in `tests/test_standalone_qwen2_vl.py` cover a tied router, a dense-only layer, and sharded fused source experts. They compare processor-produced images, timestamped video, mixed media, independent cached continuations and interleaved generation across CPU and CUDA for both converted and production-calibrated packed checkpoints.

The `qwen3_next`, `qwen3_5_text`, and `qwen3_5_moe_text` routes support sequential GPTQ calibration from token IDs. The plan replays gated delta and full-attention layers and calibrates the routed and shared experts in sparse layers. Recurrent coefficients and router weights stay dense during conversion.

The full `qwen3_5` and `qwen3_5_moe` generators reuse the Qwen3-VL patch tower and spatial merger, without DeepStack layers. The same request-local media positions feed the hybrid text decoder’s gated delta and full-attention layers. MoE checkpoints use the shared fused expert index reader under `model.language_model.layers`. Conversion preserves indexed `mtp.*` draft tensors for both families. Ordinary decoding reads only the main model. The Qwen3.5 tests in `tests/test_standalone_qwen2_vl.py` compare image, video and mixed-media features, cached logits, and interleaved generation.

The `qwen2_vl`, `qwen2_5_vl`, `qwen3_5`, and `qwen3_5_moe` conditional generators support sequential GPTQ. Pass unpadded token IDs or prepared processor rows as `calibration_data` to `quantize_checkpoint`. Prepared rows contain `input_ids`, matching `mm_token_type_ids`, and `pixel_values` with `image_grid_thw`, `pixel_values_videos` with `video_grid_thw`, or both pairs. Include `second_per_grid_ts` for Qwen2.5-VL video timing when supplied by the processor. An optional `attention_mask` must match the IDs and contain all ones. The vision tower materializes on the first media row and returns to meta before language-layer replay. The saved checkpoint preserves the vision weights in their source dtype.

| Calibration input | Previous standalone conversion | Current standalone conversion |
| --- | --- | --- |
| Conditional checkpoint, token IDs | Weight-only packing | Sequential GPTQ with sequential positions |
| Conditional checkpoint, prepared image or video | Weight-only packing | Sequential GPTQ with the model's three-axis rotary positions |

```mermaid
flowchart LR
    A[Prepared patches and grids] --> B["StandaloneQwen2VL.calibration_media"]
    B --> C[Visual embeddings and three-axis positions]
    D[Token IDs] --> E[Text embeddings and sequential positions]
    C --> F[Release vision weights]
    E --> G["calibrated_decoder_tensors"]
    F --> G
    G --> H[GPTQ projection replay with row-specific positions]
```

The `exaone4_5` standalone route loads the composite safetensors layout for ordinary image, video, or text generation. It uses the packed EXAONE 4 text decoder and the windowed vision tower also used by Qwen2.5-VL. EXAONE configures grouped key/value heads in the tower and uses sequential text positions for all prompt tokens, including visual placeholders. Supply flattened patches and grid tensors from a compatible processor. Weight-only conversion packs the language projections and preserves the floating-point vision tower and `mtp.*` payloads.

| Checkpoint | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `exaone4_5` | Unsupported | `StandaloneExaone45` image, video, and text generation |

```mermaid
flowchart LR
    A[Prepared patches and grids] --> B[Windowed vision attention]
    B --> C[Merge features into placeholder positions]
    D[Prompt token IDs] --> C
    C --> E[StandaloneExaone4]
    E --> F[Request-local paged decode]
```

The 33B release's safetensors headers match 1,049 main tensor names and shapes, with 15 auxiliary tensors under `mtp.*`. The canonical main name and shape inventory has SHA-256 `24748407c52b13572552abbe77a88e07ffef90804223109335bfbb74bb25a23e`. [Pinned EXAONE 4.5 checkpoint](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/tree/04a56cce97bc69861bd8120bad4ebf9f03c1856d)

The `exaone_moe` route supports K-EXAONE 236B and K-EXAONE 2.0 750B with local rotary attention, global attention, and FP32 expert routing. Weight-only conversion supports INT4 AWQ GEMM and GPTQ v2 and preserves the dense `mtp.*` payload. The 750B revision sets each layer's attention window and applies clipped SwiGLU to routed and shared experts in its final 16 layers. [K-EXAONE 2.0 technical report](https://arxiv.org/html/2608.04505v1#S2)

| Checkpoint | Previous route | Standalone route |
| --- | --- | --- |
| K-EXAONE 236B | Integrated loader | `StandaloneExaoneMoe` with paged continuous decoding |
| K-EXAONE 2.0 750B | Unsupported by the standalone loader | The same decoder with layer-specific windows and SwiGLU limits |

```mermaid
flowchart LR
    A[Checkpoint shards] --> B[Normalize expert names and router bias]
    B --> C[Pack dense and expert projections]
    C --> D[StandaloneExaoneMoe]
    D --> E[Full or sliding paged KV by layer]
```

The 96 published shard headers match 18,673 main tensors and 15 auxiliary tensors, with 18,384 packable projections. The canonical main name and shape inventory has SHA-256 `b2053e713d510d2cfee45ea98bf941f89b7489ebf07b8f0ace23da6c264580a8`. [Pinned K-EXAONE 236B checkpoint](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B/tree/61e6d578eb102b578e5704e2916ac841df9eca0a)

For the 750B release, all 17 shard headers match 59,381 main tensors and 15 auxiliary tensors, with 58,914 packable projections. The canonical main name and shape inventory has SHA-256 `3da21009ed6422d10532c25d9e5cdfcc54ca8fe008399fdca92805bf5d733da7`. [Pinned K-EXAONE 2.0 checkpoint](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B/tree/fec0c8dd25fdd20ffd09869d5af5277966d5523d)

GLM-OCR and dense GLM-4V share the packed GLM-4 text layers, three-axis positions, patch attention, and a convolutional spatial merger. GLM-OCR normalizes per-head queries and keys. Dense GLM-4V interpolates learned patch positions and restarts the spatial coordinates at each timestamped video frame. Supply flattened patches, grid tensors and `mm_token_type_ids` from a compatible processor. GLM-4V uses those modality IDs to select image and video slots even when both use the same placeholder token. Prefill keeps the position offset with each request for interleaved generation after text, image, video, or mixed media.

| Checkpoint | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `glm_ocr` | Unsupported | `StandaloneGlmOcr` image, video, and text generation |
| `glm4v` | Unsupported | `StandaloneGlm4V` for GLM-4.1V-9B Base and Thinking and GLM-4.6V-Flash |
| `glm4v_moe` | Unsupported | `StandaloneGlm4VMoe` for GLM-4.5V and GLM-4.6V |
| `glm4v_moe_text` | Unsupported | `StandaloneGlm4VMoeText` for headless language features and cached continuation |

```mermaid
flowchart LR
    A[Prepared patches and grids] --> B["_GlmVision projects and merges patches"]
    B --> C["StandaloneGlm4V selects slots using modality IDs"]
    D[Prompt and modality IDs] --> C
    C --> E["_GlmVisionText applies three-axis rotary positions"]
    E --> F["ContinuousDispatch resumes request-local KV and rotary offsets"]
    C --> G[Reject inconsistent slots or grids]
```

The GLM-OCR checkpoint normalizes to 526 main tensors with 112 packable text projections. The standalone converter reads the two feed-forward operands from their fused source tensor and keeps the 16 draft-layer tensors for serialization. Ordinary generation uses the main layers. The canonical main name and shape inventory has SHA-256 `cc8b6e12e9a4dd960d487dd08d45f8fea3c78fe23cc0abe62b3f7d84bdc95f87`. [Pinned GLM-OCR checkpoint](https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628)

The three dense GLM-4V releases have the same 704 source tensor names and shapes across 12 safetensors shard headers. The standalone converter splits each fused language gate/up weight into separately packable operands, yielding 744 canonical tensors and 280 packable language projections. The canonical name and shape inventory has SHA-256 `b3f774e833bf65d45b7423f98ca4582c3134dc773c461e471628a410d2722609`. Vision weights stay dense. The standalone path supports weight-only AWQ GEMM and GPTQ v2 conversion. [GLM-4.1V-9B Base](https://huggingface.co/zai-org/GLM-4.1V-9B-Base/tree/5e8d1942554a9277eabcf9e83211bbf9c86136ee) · [GLM-4.1V-9B Thinking](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking/tree/3c1471e51dc811b589d4d12b1c1c7c1c941267c2) · [GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash/tree/411bb4d77144a3f03accbf4b780f5acb8b7cde4e) · [Transformers v5.26.0 behavioral oracle](https://github.com/huggingface/transformers/tree/v5.26.0/src/transformers/models/glm4v)

GLM-4V MoE uses the same vision and request-local media prefill with GLM grouped attention, split-half partial rotary positions, and sigmoid routing with a shared expert. Both released composites have 18,106 canonical tensors and 17,602 packable language projections. The canonical name and shape inventory has SHA-256 `6ba32f308ea29706106762d3740999855d3cb0c5c851a9689966f8eb31626f7e`. The converter accepts the released split expert projections and the equivalent fused dense banks. It supports weight-only AWQ GEMM and GPTQ v2 with group size 64 on the released geometry. Router weights and correction biases are held in FP32 at inference. The standalone text tower returns hidden states and accepts its own KV cache. [GLM-4.5V](https://huggingface.co/zai-org/GLM-4.5V/tree/ed47433b37111465ec527affaaddceff371bca04) · [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V/tree/4e2d47eb0b41c5280d8294b17cef9e94fdcfff46) · [Transformers v5.26.0 behavioral oracle](https://github.com/huggingface/transformers/tree/v5.26.0/src/transformers/models/glm4v_moe)

```mermaid
flowchart LR
    A[Split or fused expert weights] --> B[normalize_expert_index]
    B --> C[Pack language projections]
    C --> D[StandaloneGlm4VMoe]
    E["_GlmVision projects prepared media"] --> D
    D --> F["ContinuousDispatch resumes request-local KV and rotary offsets"]
    C --> G[StandaloneGlm4VMoeText]
    G --> H[Cached language features]
    B --> I[Reject conflicting expert tensors]
```

The standalone `chatglm` route runs the safetensors releases of ChatGLM3-6B and text GLM-4-9B-Chat. It preserves `transformer.encoder.layers`, the fused QKV and SwiGLU tensors, and `transformer.output_layer`, so packed projections keep their checkpoint names. The decoder rotates adjacent channel pairs over half of each query and key head. GLM-4-9B-Chat sets the rotary base with `rope_ratio`. The converter preserves the optional rotary frequency tensor for serialized compatibility and computes positions from config during inference.

| Checkpoint | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `chatglm` with ChatGLM3-6B or text GLM-4-9B-Chat safetensors | Checkpoint metadata inspection | Weight-only AWQ GEMM and GPTQ v2, cached text inference and continuous dispatch |

```mermaid
flowchart LR
    A[ChatGLM safetensors] --> B[StandaloneChatGLM validates the layout]
    B --> C[Pack fused attention and SwiGLU tensors]
    C --> D[_ChatGLMAttention applies partial pairwise rotary]
    D --> E[ContinuousDispatch owns grouped KV pages]
    B --> F[Reject ChatGLM1 and incompatible layouts]
```

The seven ChatGLM3-6B shard headers contain 200 tensors, including 112 packable projections and the optional rotary buffer. Their canonical name and shape SHA-256 is `0b81d47b5f7b80f3ac32f626c8303a332256cc1f47ef9d0e47e67efdf3037c02`. The ten GLM-4-9B-Chat headers contain 284 tensors, including 160 packable projections, with SHA-256 `17339871026cb8916ed08759bed3981fee273366aad4d22c88645d58947d8e95`. ChatGLM2-6B's official index names match ChatGLM3's layout. Its released payload is legacy PyTorch binary. Original ChatGLM1 uses a different tensor layout and two-axis positions. [ChatGLM3-6B](https://huggingface.co/zai-org/chatglm3-6b/tree/e9e0406d062cdb887444fe5bd546833920abd4ac) · [GLM-4-9B-Chat](https://huggingface.co/zai-org/glm-4-9b-chat/tree/bd8234fe5e0c09c48637a92abb0c797cb5fa0e73) · [ChatGLM2-6B](https://huggingface.co/zai-org/chatglm2-6b/tree/d2e2d91789248536a747d9ce60642a336444186c) · [ChatGLM-6B](https://huggingface.co/zai-org/chatglm-6b/tree/bf0f5cfb575eebebf9b655c5861177acfee03f16)

Read ChatGLM3's `tokenizer.model` with `load_tokenizer(src=path, format="sentencepiece")`. For text GLM-4, use `format="tiktoken"` with the checkpoint's regex pattern and an explicit special-token map. Apply the checkpoint's prompt formatting and prefix before calling the decoder.

The Qwen4 dense, released MoE and Qwen4-Exp conditional generators use the same Qwen3.5 vision tower, image and video positions, and request-local media prefill. Both routed variants retain the original placeholder IDs for n-gram embeddings and reconstruct sharded PLE tables under `model.language_model.layers`. Conversion preserves the released `tokenizer-compat` assets when present. All three variants use the Qwen4 decoder's compressed attention and recurrent state across decoding steps.

The standard GPT-QModel loaders for Qwen2 and Qwen3 can use TokeNicer for compact ByteLevel decode through the vendored Qwen2 tokenizer. Qwen4 can use the same path with its released `tokenizer-compat` provider. TokeNicer builds a table for each `skip_special_tokens` setting on the first eligible row of at least 128 IDs. Shorter rows can reuse a warm table. The Rust provider supplies encoding metadata, saves the tokenizer, and handles decoding after the live Rust backend or tokenizer state is exposed or added tokens change. When Qwen2 selects an authoritative serialized tokenizer in place of the vendored tokenizer, the selected provider handles decoding.

The released Qwen2-VL, dense Qwen3-VL, and Qwen2-Audio providers can use the same native decoder when the loader selects the vendored Qwen2 tokenizer. Their processors retain the selected tokenizer and its image, video, or audio metadata. Caller-supplied pipelines and TokeNicer releases without compact decode use the existing provider.

Qwen2.5-VL, Qwen3-VL MoE, Qwen2.5-Omni, and Qwen3-Omni MoE use the same decoder under the same provider condition. Qwen2.5-VL retains the serialized graph when that graph is authoritative for the checkpoint.

The InternVL Chat factory can use the same decoder after qualifying the released Qwen2 or Qwen3 text architecture. The standard InternVL and Ovis2.5/Ovis2.6 loaders also use it when they retain the vendored Qwen2 tokenizer. Ovis keeps the checkpoint's authoritative serialized graph when selected, and the media processor retains the selected tokenizer.

Qwen1.5-MoE, Qwen3-MoE, Qwen3-Next, and LLaVA-OneVision-1.5 can use the same decoder when the loader retains the vendored Qwen2 tokenizer. LLaVA-OneVision-1.5 continues using its package processor to prepare image and video inputs.

| Checkpoint model type | Previous standalone route | Current standalone route |
| --- | --- | --- |
| `qwen4`, `qwen4_dense`, `qwen4dense` | Unsupported | Dense vision and text |
| `qwen4_exp` | Unsupported | Experimental MoE vision and text |
| `qwen4_moe`, `qwen4moe` | Vision via `qwen4_moe` | Released MoE vision and text |

```mermaid
flowchart TD
    A[decoder_class] --> B[qwen4_decoder_class]
    B --> C{Text-only checkpoint metadata}
    C -->|Yes| D[StandaloneQwen4]
    C -->|No| E[Qwen4 conditional generator]
    E --> F[Qwen3VisionTower]
    F --> D
    D --> G[Request-local compressed KV and recurrent state]
```

A causal architecture, `language_model_only: true`, or the exact legacy Qwen4-Exp 35B text geometry selects the standalone text layout and requires decoder tensors directly under `model`. The conditional generator checks the outer and nested architecture types and expects decoder tensors under `model.language_model`. The packed loader verifies the selected tensor keys and shapes in both cases. Qwen4 cases in `tests/test_standalone_qwen2_vl.py` compare mixed-media logits, independent cached continuations and interleaved generation for reduced INT4 checkpoints.

The original Qwen3.8-Flash-Next config and 131 safetensors headers resolve to 75,132 standalone source tensors after expert and PLE normalization. Their canonical name and shape inventory has SHA-256 `2dab288125205578b53f0ce86d35e4d990e50da9de651cc35264878ccb1ffb62`. [Pinned Qwen3.8-Flash-Next checkpoint](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/21a7c3ca68484a9987d62fd51b78130d9b9a11f8)

## Hymba Base and Instruct

The `hymba` route converts NVIDIA’s dense 1.5B Base and Instruct checkpoints to weight-only INT4 AWQ GEMM or GPTQ v2. Use `group_size=32` or `64` for the released 1,600-channel input. The fused attention and SSM projections and the expert MLP projections are packed. The convolution, SSM coefficient and time-step projections, norms, learned memory embeddings, and tied vocabulary weights stay in floating point. Calibrated GPTQ is still available through the integrated Hymba model.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense release conversion | Unsupported | AWQ GEMM or GPTQ v2 |
| Packed inference | Unsupported | CPU and CUDA prefill and append with global, sliding and shared KV |
| Continuous dispatch | Unsupported | Logical text pages, request-local convolution and recurrent state, and radix prefix reuse for released fixed NTK configs |

```mermaid
flowchart TD
    A[Text tokens and learned memory vectors] --> B[Fused attention and SSM projection]
    B --> C[Producer K and V]
    C --> D[Global or sliding text pages]
    C --> E[Learned memory in prefix pages]
    D --> F[Producer and consumer attention]
    E --> F
    B --> G[Short convolution and selective scan]
    G --> H[Request-local recurrent state]
    F --> I[Normalize and average both branches]
    G --> I
    I --> J[Expert MLP and logits for text tokens]
```

Text pages follow tokenizer positions. The model inserts learned memory in its physical timeline, so attention can keep memory keys visible after earlier text leaves the local window. Only a KV producer writes its group’s keys and values. A producer retains full text history when one of its consumers uses global attention. The radix index replays the same fixed memory and recurrent state for prompts sharing a text prefix.

Both released safetensors headers contain 611 BF16 tensors and share canonical name-and-shape SHA-256 `5feca650c966d932355c705dd2139a9f616b6fc199bcf41cd593dd78ae5635ca`. The packed path was verified on reduced models and a 60-tensor Instruct subset with three released-width layers, all 128 memory vectors and a reduced vocabulary. [Pinned Base checkpoint](https://huggingface.co/nvidia/Hymba-1.5B-Base/tree/c085c63815412892a7af9d0b53fad3421b2abdf8) · [Pinned Instruct checkpoint](https://huggingface.co/nvidia/Hymba-1.5B-Instruct/tree/bc2d2b43bc73d62ad8bfc9e6a3dcc26ab0795e77)

## Xing4.0

The `xing4_0` route packs the dense and routed decoder projections from the released Xing4.0-29B-A4B safetensors. All 12 shard headers contain 8,307 physical records. The 8,095 causal tensors include 7,616 packed projections and have canonical name and shape SHA-256 `452269d727e54fc2a310f435c2ee693c2b4b9280d3eee6ddeb3aa1407f5fd258`. The writer retains 212 auxiliary draft-block records at their original names and dtypes. The causal model executes the first 40 layers. [Pinned Xing4.0-29B-A4B release](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B/tree/acbdebfe496d117e6fde3ce152d2450fb0d5fa53)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Quantization | Unsupported | AWQ GEMM and GPTQ v2 weight-only conversion, plus calibrated GPTQ v2 |
| Packed decoding | Unsupported | CPU and CUDA with multistream residual mixing and compressed MLA |
| Continuous dispatch | Unsupported | Paged latent and rotary keys with radix prefix reuse |

```mermaid
flowchart LR
    A[Token embeddings] --> B[Expand residual streams]
    B --> C[Hyperconnection before attention]
    C --> D[Shared latent attention with YaRN]
    D --> K[Paged latent and rotary keys]
    D --> E[Hyperconnection before MLP]
    E --> F[Dense or routed packed MLP]
    F --> G[Mean over final streams and logits]
```

Each attention and MLP branch reads a learned collapse of the residual streams. Its scaled update is added to a balanced mix of the old streams. The released FP32 expert correction remains FP32 on reload. When calibration is enabled, the layerwise worker replays the same collapse and routing before measuring projection input rows. Standalone AWQ GEMM conversion uses the existing weight-only packing policy.

## Reformer

The `reformer` route converts the causal Crime and Punishment and Enwik8 checkpoints from safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. The original publishers distribute legacy archives. For standalone conversion, first export the trusted weights as safetensors. All attention and feed-forward projections are packed. Position and token embeddings, layer norms, and the language head stay dense. [Crime and Punishment](https://huggingface.co/google/reformer-crime-and-punishment/tree/8fcd50a33ea773f3bacf3fecdf193c9ca2c060ac) · [Enwik8](https://huggingface.co/google/reformer-enwik8/tree/852b2f5e8109e6b6714d978857c19fd87dc8be60)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Weight-only conversion and reload | Unsupported | AWQ GEMM and GPTQ v2 |
| Activation-calibrated GPTQ | Integrated model | Sequential GPTQ with unpadded token-ID samples |
| Causal generation with local and LSH attention | Integrated model | CPU and CUDA with one-token cached continuation and continuous dispatch |

```mermaid
flowchart LR
    A[Token IDs] --> B[Position embeddings and two residual streams]
    B --> C[ReformerLayer]
    C --> D[Local chunks or stable LSH buckets]
    D --> E[Packed projections and LM head]
    D --> F[Request-private pages and hash state]
    F --> D
```

Continuous dispatch evaluates each prompt with its full chunk layout. Page storage retains normalized attention inputs. LSH bucket IDs, bucket factors, and the seed remain request-local. Sorting can move prior tokens between chunks when the prompt length changes, so requests retain private pages even when their token IDs share a prefix. Callers pass token IDs and opt into caching for one-token continuation.

GPTQ calibration replays the two residual streams, the local or LSH attention layout, and each feed-forward layer in checkpoint order. Only attention operands are padded to chunk boundaries, so projection statistics count live tokens. Calibration fixes the hash seed across replay passes. It uses zero when the checkpoint leaves the seed unset.

## Inkling 2 Mini and Small

The `inkling2_loop` and `inkling2` routes convert the published ModelOpt expert payloads to weight-only INT4 AWQ GEMM or GPTQ v2. The converter reads alternating gate and up rows with their scales and converts NVFP4 and MXFP8 experts one projection at a time. The converter also accepts dense exports with the published tensor names. The `inkling2_loop_text` and `inkling2_text` routes accept dense text-only safetensors. Language attention and expert projections use the packed runtime. The image tower, output head, and routing weights remain floating point.

Mini visits its 12 core blocks three times and maintains 48 logical layers of KV and convolution state for its 24 stored layers. Small makes one pass over its 48 stored layers. Both support cached text and image-conditioned decoding. Supply expanded token IDs alongside prepared channels-last pixel blocks and `image_grid_thw`. Continuous dispatch retains paged KV and convolution state per request and supports radix prefix reuse for text prompts.

For GPTQ calibration, supply unpadded token IDs. The multimodal routes also accept calibration samples with prepared `pixel_values` and `image_grid_thw`. Small advances calibration states through the packed layers in order. Mini observes all visits to the core from a packed prefix, fits each physical projection from the pooled activation rows, then runs the packed core again before calibrating the suffix. The shared core uses fixed inter-layer capture states while each projection group is fitted.

Published headers match all 10,284 canonical tensors for Mini and all 56,714 for Small, including the padded vocabulary matrices. Image preparation takes place before calling the standalone routes. [Pinned Inkling 2 Mini release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [Pinned Inkling 2 Small release](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

## HRM-Text

The `hrm_text` route converts the public HRM-Text-1B release to weight-only INT4 AWQ GEMM or GPTQ v2. The publisher stores 131 physical tensors across 16 blocks in each of two stacks. The converter splits the fused attention `[gate, q, k, v]` and MLP `[gate, up]` rows into 256 canonical projections and preserves the token embedding, language head, and low-stream seed as dense tensors. The canonical 259-tensor name and shape SHA-256 is `9a0ab83b064d0e6996a5678268fb2190695d3ff4e0d779684430c39a25bb9753`. [Pinned HRM-Text-1B release](https://huggingface.co/sapientinc/HRM-Text-1B/tree/22097cbcecdd1301afe30a19a3ee61b96a9863e5) · [Transformers 5.26 behavior reference](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/hrm_text/modeling_hrm_text.py)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Checkpoint conversion | Unsupported | Weight-only AWQ GEMM and GPTQ v2 |
| Packed generation | Integrated model | CPU and CUDA, including bidirectional prefix prefill and causal cached continuation |
| Continuous dispatch | Unsupported | Paged KV with causal radix reuse and request-private PrefixLM pages |

```mermaid
flowchart LR
    A[Token embeddings and stored low-stream seed] --> B[Low stack consumes both streams]
    B -->|Repeat low cycles| B
    B --> C[High stack consumes both streams]
    C -->|Repeat high cycles| B
    B <--> K[KV slot per block invocation]
    C <--> K
    C --> D[Language head after final high cycle]
```

The release runs three low cycles before each of two high cycles. The 32 blocks share their weights across calls and keep 128 independent KV slots. For PrefixLM, pass a `token_type_ids` matrix to prefill, with `1` for instruction tokens, or pass one row as `processor_inputs={"token_type_ids": [...]}` when submitting a dispatch request. The scheduler completes the bidirectional prefill before appending response tokens. Ordinary causal prompts can reuse radix pages across requests.

Activation-calibrated standalone GPTQ remains outside this route. Each shared block sees multiple recurrent inputs, which require observing each invocation before packing the block.

## ZAYA1

Standalone ZAYA1 converts the published BF16 and FP32 checkpoint layouts to weight-only INT4 AWQ GEMM or GPTQ v2. It handles the original alternating attention and expert block names and the reshaped Hugging Face names. The original per-block pretraining descriptors determine the runtime layer count and dimensions. Both checkpoint layouts write the same packed projection names.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Weight-only conversion and reload | Unsupported | AWQ GEMM and GPTQ v2 |
| Cached causal inference | Integrated ZAYA1 | CPU and CUDA with full or sliding KV pages, continuous dispatch, and radix reuse |

```mermaid
flowchart TD
    A[Token embeddings] --> B[Compressed convolutional attention]
    B --> C[Causal convolution history and delayed value]
    B --> D[Full or sliding KV pages]
    C --> E[Attention and residual scaling]
    D --> E
    E --> F[Router state from preceding depth]
    F --> G[One packed expert or skip]
    G --> H[Residual scaling and next layer]
```

Each request’s pages and snapshots retain its own convolution history and one delayed value per layer. The evolving router state passes between layers for the current token block. The tied embedding, residual scales, normalization, learned temperatures, convolution weights, and router stay in floating point.

Q/K normalization divides in FP32 before rounding the reciprocal to the activation dtype. CUDA low-precision inference uses the shared fixed-row projections and bounded attention math to keep the top-1 routing inputs consistent across prefill and append.

The 8B releases normalize to 3,123 tensor names and shapes with SHA-256 `ba2da18450de2ae6c2b9ea36580a8a445cf1d0132f28d0cccecb61223870d739`. The 74B previews normalize to 6,123 with SHA-256 `a8cb1f523d87153f1de08ae51cdd23aae8911a5a1da5bfd9a8cd83c8265944f0`. The two actual 8B release slices normalize to byte-identical tensors and produce identical bytes in each packed format. [ZAYA1-8B](https://huggingface.co/Zyphra/ZAYA1-8B/tree/67d34da515b30409ee8daa67c3605c4402d03f6f) · [ZAYA1-8B legacy](https://huggingface.co/Zyphra/ZAYA1-8B-legacy/tree/1bef1fb587fc4bcb78f318f49ff2ef2b2510f073) · [ZAYA1 Base](https://huggingface.co/Zyphra/ZAYA1-base/tree/191077981b164c1fd8cf2f6f91283756c2c1b3d0) · [ZAYA1 reasoning-base](https://huggingface.co/Zyphra/ZAYA1-reasoning-base/tree/7c6397678f86557e82a4637c35e4c35cc76e8d08) · [74B Preview](https://huggingface.co/Zyphra/ZAYA1-74B-preview/tree/bc8eb46689f826a195f25878093b6737568a6bc0) · [74B Preview legacy](https://huggingface.co/Zyphra/ZAYA1-74B-preview-legacy/tree/6d86eb961bffd8021d9007be1979903e925c63dd)

Numerical checks used two published layers per slice. The 8B slices retain all 16 experts. The 74B slice retains the published width, one sliding layer, one full layer, and four experts per layer. Both formats crossed the released 4,097-slot window on GB10.

## Param2MoE text generation

The `param2moe` route shares the GLM-4 MoE decoder and Sarvam's checkpoint normalization. The loader splits the original fused query, key, and value rows using the configured head counts. It maps the embedding, attention output and norms, and expert correction to their canonical names. Routed and shared MLP projections are packed, and the correction, router weights, and tied embedding remain floating point.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Checkpoint conversion | Integrated GLM-4 MoE port | INT4 AWQ GEMM or GPTQ v2 weight-only conversion, or sequential GPTQ from unpadded token IDs |
| Text generation | Integrated GLM-4 MoE port | Cached CPU and CUDA decoding, continuous dispatch, and radix prefix reuse |

```mermaid
flowchart LR
    A[Param2 checkpoint] --> B[Normalize names and split fused QKV rows]
    B --> C[Pack attention and MLP projections]
    C --> D[GLM-4 MoE decoder]
    D --> E[Paged KV and continuous dispatch]
```

The publisher specifies one dense layer, 20 sparse layers, 64 routed experts, and two shared experts. The public derived checkpoint inventories resolve to 4,113 tensor names and shapes with 3,987 packable projections. The official Safetensors index and shards require publisher access. [BharatGen release](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking/tree/a49618234cc317129db8c77778973d3b2bb0d6d1) · [Derived Safetensors index](https://huggingface.co/neuralnets/Param2-17B-A2.4B-Thinking-4bit/tree/8fbb7dd68ad90124cd09867ad82c338c963542b6) · [F16 GGUF derivative](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/tree/2245b8460a7956d2153815b7495880a804c1ae5a)

## Ovis 1.x and Ovis 2 prepared media

The standalone `ovis` route supports the original CLIP releases, the Ovis1.5 and Ovis1.6 SigLIP releases, and the publisher AIMv2 Ovis2 releases. The `ovis2` route supports the community AIMv2 layout and its positive media token IDs. Both routes accept local floating-point safetensors and pack the Llama, Qwen2, or Gemma2 language projections.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Checkpoint conversion | Integrated Ovis quantizer | Weight-only INT4 AWQ GEMM and GPTQ v2 with floating-point visual towers and vocabulary tables |
| Post-quantization generation | Integrated Ovis decoder | CPU and CUDA text, prepared image, and ordered frame crops through continuous dispatch |
| Variable-length prompts | Integrated media expansion and cache | Physical patch slots in paged KV with text-only radix reuse |

```mermaid
flowchart LR
    A[Token IDs and prepared crops] --> B{Ovis media token protocol}
    B -->|Publisher crop markers| C[StandaloneLegacyOvis.expand_crops]
    B -->|Community expanded slots| D[Use positive media token IDs]
    C --> E[Ovis visual vocabulary and embedding table]
    D --> E
    C --> X[Reject unmatched crops]
    D --> X
    E --> F[Packed Llama, Qwen2, or Gemma2]
    F --> G[ContinuousDispatch]
    G --> H[Page physical media positions within the request]
    G --> I[Reuse text prefixes through the radix index]
    classDef error fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X error
```

For publisher checkpoints, submit one `[crops, channels, height, width]` tensor per prompt row through `pixel_values`. Each `-200` marker represents a crop in Ovis1.0 and Ovis1.5. Ovis1.6 and publisher Ovis2 use `-300` per crop and the configured publisher boundary and partition protocol `-301` through `-305`. The Ovis1.5 S2 path accepts 15-channel prepared crops. For community Ovis2, use a single flattened crop tensor and expand each crop to the configured positive image token count. The publisher’s Ovis2 frame-ordered video prompts use the same crop interface. Pass the prepared tensors as `processor_inputs` to continuous dispatch. [Publisher video input and model geometries](https://huggingface.co/ATH-MaaS/Ovis2-1B/tree/642d0807bf09b89ed52ea97230ceab26c9a6ed2d) · [Community layout](https://huggingface.co/thisisiron/Ovis2-1B-hf/tree/9d91fce00dd32ac9bc5b53bc93c5d4ef804e0c8b)

The three original CLIP releases and Ovis1.5-Llama3-8B publish PyTorch archives. Convert those archives to a local tensor-only safetensors export before running `quantize_checkpoint`. The pinned Ovis1.5-Gemma2-9B archive stores different input and output weight tables despite its nested tie setting. The exact source shard map preserves both tensors and writes untied metadata. Raw-media preprocessing and activation-based AWQ scaling remain on the integrated path. [Ovis1.5-Gemma2-9B release](https://huggingface.co/ATH-MaaS/Ovis1.5-Gemma2-9B/tree/f46106687c865757e9f62b86729f03ee9b34e5fd)

## Ovis 2.5 and 2.6 prepared images and video

Convert the publisher's `ovis2_5`, `ovis2_6_moe`, and `ovis2_6_next` BF16 safetensors using `quantize_checkpoint`. Ovis2.5 also accepts the community configuration and its Transformers-style physical key layout. The converter packs the Qwen3, Qwen3 MoE, or Qwen3 Next language projections and retains the vision tower, soft visual vocabulary, embeddings, and routers in floating point.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Floating-point safetensors conversion | Integrated Ovis quantizer | Weight-only INT4 AWQ GEMM and GPTQ v2, plus layerwise GPTQ with token IDs and prepared media |
| Post-quantization generation | Integrated Ovis loader | Text, images, video, and mixed media on CPU and CUDA with continuous token dispatch |

| Pinned release | Physical tensors | Packable language projections | Name and shape SHA-256 |
| --- | ---: | ---: | --- |
| [Ovis2.5 2B](https://huggingface.co/ATH-MaaS/Ovis2.5-2B/tree/393c932b2a03e28eb9aaa503e3c4ab3ad384d958) and [community 2B](https://huggingface.co/ovis-community/Ovis2.5-2B/tree/da59606320c7e77f3c167c4ac6436f9f3d4f75c4) | 751 | 196 | `1989ed38a2aa11885516d29312f4a248883fa77a7f7ec3cedcbe9f4038b44ba3` |
| [Ovis2.5 9B](https://huggingface.co/ATH-MaaS/Ovis2.5-9B/tree/d73b2283ae2a930b7762f8d7b8b8a3f0f3b5c3bd) | 840 | 252 | `88280e5593c7d619b9cb4f46a04cc613f4fbb689d0ac868c395ec2bc6bf803c8` |
| [Ovis2.6 30B](https://huggingface.co/ATH-MaaS/Ovis2.6-30B-A3B/tree/44beb8e150b28c7ca537a1673582c64f57d342e3) | 19,308 | 18,624 | `f8b7f51cd00271be8eefbf22723a8ad4f1f23d629139b96bd7758d1ed1daddbf` |
| [Ovis2.6 80B](https://huggingface.co/ATH-MaaS/Ovis2.6-80B-A3B/tree/96dd72344e17f098ba7cbe108e6872d12ba7cbfb) | 74,832 | 73,992 | `f02b75a7e605566ba31f1e46c6cbc9d594bdf1e7d974c3a669cbca3209edd2c2` |

The 30B release index omits two final vision normalization tensors stored in its last shard. Conversion accepts those tensors for the exact published weight map after checking their shapes, dtype, and shard. Both 2.6 releases contain NaNs in those unused normalization tensors. The converter preserves their stored bytes. The visual vocabulary uses the unnormalized vision features.

```mermaid
flowchart LR
    A[Local safetensors and config] --> B[quantize_checkpoint]
    B --> C[Packed language weights and floating-point media tower]
    A --> Z[Reject inconsistent shard inventory]
    D[Token IDs and optional patches and grids] --> E[StandaloneOvisNaViT.media_embeddings]
    D --> F[Reject unmatched media slots]
    E --> G[NaViT vision tower and soft visual vocabulary]
    G --> H[Qwen language decoder]
    E -->|Text only| H
    C --> H
    H --> I[ContinuousDispatch paged decoding]
    I --> J[Reuse complete text prefix pages through the radix index]
    I --> K[Keep media request pages private]
    classDef error fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class Z,F error
```

Supply flattened patches in spatial-merge order and one `[frames, height, width]` grid per image or video. For the publisher schema, pass `pixel_values` and `grid_thws`. Each visual grid occupies `frames * height * width / hidden_stride**2` occurrences of `-300` in the prompt. Surround image slots with `-301` and `-302` and video slots with `-303` and `-304`. For the community schema, use its configured positive token IDs, `pixel_values` with `image_grid_thw`, and `pixel_values_videos` with `video_grid_thw`. Submit the same prepared tensors as `processor_inputs` to `model.continuous_dispatch()` or include them with `input_ids` in each unpadded calibration sample. Ovis1 and Ovis2, raw-media preprocessing, and activation-based AWQ scaling remain on the integrated path.

## LLaVA-OneVision-1.5

The `llava_onevision1_5` route reads the published RiceViT and Qwen3 tensor names and their canonical equivalents. Weight-only conversion packs the 252 text projections in each of the 4B and 8B Instruct releases. The vision encoder, merger, embeddings, and output head stay dense. [4B Instruct](https://huggingface.co/Deep-VLM/LLaVA-OneVision-1.5-4B-Instruct-hf/tree/a0e80894787a0f0eb801dd4dfd5ad2a15a09902b) · [8B Instruct](https://huggingface.co/Deep-VLM/LLaVA-OneVision-1.5-8B-Instruct-hf/tree/b506cb01dc6110ec5436f28f86eacb3d067e3d6d)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Released dense checkpoint conversion | Unsupported | INT4 AWQ GEMM or GPTQ v2 |
| Image, video, and text generation | Integrated OneVision decoder | Cached decoding and continuous dispatch on CPU or CUDA |
| Activation-calibrated GPTQ | Integrated quantizer | Standalone sequential GPTQ from prepared text, image, and video rows |

```mermaid
flowchart LR
    A[Prepared image and video patches] --> B[RiceViT with one class token per frame]
    B --> C[Merge spatial patches and replace media placeholders]
    C --> D[Packed Qwen3 decoder]
    E[Text-only prompts] --> D
    D --> F[Paged KV and continuous dispatch]
```

`OneVision15Processor.load(src=path)` reads the local processor sidecars and the local serialized tokenizer asset. It accepts one rendered prompt with a `<|image_pad|>` or `<|video_pad|>` marker per media item. Pass RGB images as uint8 CHW tensors or Pillow images. Pass each decoded video as a uint8 `[frames, 3, height, width]` tensor. It resizes and normalizes the media, expands each marker, and returns CPU tensors. Render the chat template and select video frames before calling the processor.

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.onevision15_processor import OneVision15Processor

processor = OneVision15Processor.load(src=packed_path)
row = processor(rendered_prompt, images=[image], videos=[frames])
model = load_checkpoint(src=packed_path, device="cuda")
dispatch = model.continuous_dispatch()
dispatch.submit("request", row["input_ids"][0].tolist(), processor_inputs=row, max_new_tokens=32)
```

Callers with prepared inputs can pass `pixel_values` and `image_grid_thw` for images or `pixel_values_videos` and `video_grid_thw` for video. The scheduler snapshots the prepared inputs and keeps media KV private to their request. Text-only requests can reuse radix prefix pages.

For sequential GPTQ, pass an iterable to `quantize_checkpoint(..., calibration_data=rows, checkpoint_format="gptq_v2")`. Each row can be a text token sequence or a mapping with `input_ids` and the prepared media fields. An optional `attention_mask` must match the IDs and contain all ones. The standalone converter captures the language input after RiceViT replaces the media placeholders. It releases vision weights before replaying the existing Qwen3 calibration plan. The packed checkpoint keeps the vision encoder and merger in their source precision.

```mermaid
flowchart LR
    A[Unpadded prepared processor rows] --> B[media_embeddings]
    C[Unpadded token IDs] --> D[Token embeddings]
    B --> E[Qwen3 input rows]
    D --> E
    E --> F[Release vision encoder from calibration memory]
    F --> G[Shared layerwise Qwen3 GPTQ]
```

## Dots3 Note Preview

The `dots3_note` route accepts the published BF16 and block-FP8 conditional checkpoints. The `dots3_note_text` route uses the same decoder with text-only checkpoint metadata and tensor names. Conversion supports INT4 AWQ GEMM and GPTQ v2. Sequential GPTQ accepts token-ID calibration rows for both routes. Conversion keeps the vision and audio towers dense and retains the index weight projections for FP32 runtime arithmetic. The original release stores the draft predictor after the causal decoder. Conversion selects the causal layers, and generation follows the main decoder.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Preview checkpoint conversion | Unsupported | BF16 or block-FP8 source and INT4 AWQ GEMM or GPTQ v2 output |
| Text continuation | Unsupported | CPU and CUDA with paged sparse MLA and sliding attention |
| Prepared image, video, and audio requests | Unsupported | Private media prefills and continuous text decoding |

```mermaid
flowchart LR
    A[Published checkpoint] --> B[Normalize decoder and tower tensor names]
    B --> C[Pack causal projections]
    C --> D[StandaloneDots3NoteText]
    E[Image or video patches] --> F[Vision tower]
    G[Log-mel chunks and sample counts] --> H[Audio tower]
    F --> I[Replace media placeholder embeddings]
    H --> I
    I --> D
    D --> J[ContinuousDispatch with compressed KV]
```

For conditional decoding, pass flattened image or video patches with their `[time, height, width]` grid rows, or log-mel chunks with their waveform sample counts. The expanded prompt must already contain one placeholder for each projected media feature. A caller can also pass projected tensors through `mm_encoder_outputs`. Continuous dispatch snapshots each prepared payload at submission and keeps the resulting KV pages private. Text prompts can reuse radix pages. Preparing media from raw files and applying the source chat template remain caller operations.

Both release inventories normalize to 37,987 tensors for prepared-media decoding and 35,362 for text, with 35,000 packable projections. The canonical name and shape SHA-256 digests are `4cde31074bde0d602ed6fef3e127fdd462521be8987d94812d1ae51a8b65267c` and `7fe0715171eec0c1d6da3fda3085a5c05b603dec0fb2879e76084ae008f351aa`, respectively. [BF16 Preview release](https://huggingface.co/dots-studio/dots3-note-prev/tree/1e1e7b0cd37a3a48a6c8d7fa55d5f9d14377006b) · [FP8 Preview release](https://huggingface.co/dots-studio/dots3-note-prev-fp8/tree/7c14222e22423d6df6848eb0d1c5c3a88a00311a)

## Lara Mini

The `lara_mini` route converts dense Lara Mini checkpoints to INT4 AWQ GEMM or GPTQ v2 and runs them on CPU or CUDA. It reads the published fused Gated DeltaNet input projection by output-row ranges and writes the canonical split projections used by the integrated loader. It also accepts model exports with split or fused expert weights. The router, time-step and beta projections, short convolution, recurrent coefficients, norms, and tied embedding stay in floating point.

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion and packed reload | Unsupported | AWQ GEMM or GPTQ v2 |
| GPTQ calibration | Integrated loader | Sequential replay of recurrent, sliding, global, routed and shared projection groups |
| Post-quant decoding | Integrated model | Cached continuation, paged KV, continuous dispatch, and radix prefix reuse |

```mermaid
flowchart TD
    A[Layer input] --> B{Token mixer}
    B -->|Gated DeltaNet| C[Short convolution and recurrent state]
    B -->|Sliding| D[Local RoPE and bounded KV pages]
    B -->|Global| E[Full KV pages without RoPE]
    C --> F[Attention residual]
    D --> F
    E --> F
    F --> G[FP32 router and packed routed experts]
    F --> H[Packed shared expert]
    G --> I[Feed-forward residual]
    H --> I
```

The module layout built from the published dimensions totals 7,281,684,672 parameters across 14 recurrent, 13 sliding-window, and 7 global layers. The two pinned Base revisions publish that BF16 parameter total and identical hashes for all three shards. Exact tensor names, shapes, and numerical verification of the released weights await approved access to the checkpoint. Numerical checks used generated tensors at reduced sizes and a three-layer checkpoint with the published hidden width, head dimensions, 128 experts, and 512-token sliding window. [Initial Base revision](https://huggingface.co/translated/Lara-4-Mini-Base/tree/c998c0e1251a734eeff364d532330790a4f93c65) · [Current pinned Base revision](https://huggingface.co/translated/Lara-4-Mini-Base/tree/48c46224189dca89b77e75a5a32c3beaa747d61d) · [Technical report](https://arxiv.org/abs/2611.16956)

## DeepSeek-VL2

The `deepseek_vl_v2` route converts the published Tiny, Small, and full releases to weight-only INT4 AWQ GEMM or GPTQ v2. Use group size 64 for all three layouts. Tiny uses grouped-query attention. Small and the full model use compressed MLA. The full model selects experts with sigmoid scores and a learned correction bias. The vision tower, downsampling projector, router, tile delimiters, token embeddings, and language head remain dense. [Tiny](https://huggingface.co/deepseek-ai/deepseek-vl2-tiny/tree/66c54660eae7e90c9ba259bfdf92d07d6e3ce8aa) · [Small](https://huggingface.co/deepseek-ai/deepseek-vl2-small/tree/6033e16432a1d771cf9fe4a6f894ff5e5e1459af) · [Full](https://huggingface.co/deepseek-ai/deepseek-vl2/tree/f363772d1c47f4239dd844015b4bd53beb87951b)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense conversion and packed reload | Unsupported | Weight-only AWQ GEMM and GPTQ v2 |
| GPTQ calibration | Text-only standalone rows | Sequential replay of text tokens and prepared image tiles |
| Prepared image and text generation | Integrated DeepSeek-VL2 | CPU and CUDA with paged KV and continuous dispatch |

```mermaid
flowchart LR
    A[Global and local image tiles] --> B[SigLIP patch encoder and downsampling projector]
    B --> C[Assemble each image grid with row and view delimiters]
    C --> D[Replace masked prompt embeddings]
    D --> E[Packed DeepSeek decoder]
    T[Text-only prompt] --> E
    E --> F[Paged KV and continuous dispatch]
```

Pass prepared `images` with shape `[batch, tiles, 3, height, width]`, `images_spatial_crop` with one `[width_tiles, height_tiles]` row per image, and a boolean `images_seq_mask` shaped like `input_ids`. Each image starts with its global tile, followed by its local tiles in row-major order. Dispatch keeps the completed image-conditioned KV pages private to the request. Text prompts can reuse radix prefix pages.

For sequential GPTQ, pass unpadded token-ID rows or mappings with `input_ids` and the prepared image fields as `calibration_data`. An optional `attention_mask` must contain all ones. The calibration pass loads the dense vision tower, projector, and tile delimiters on the first image row. It releases those weights before replaying the language layers. The caller prepares tiles from raw images.

The release headers match the standalone layouts exactly. Tiny owns 2,582 tensors including 2,196 packable projections, Small owns 5,639 including 5,181 projections, and the full model owns 6,973 including 6,474 projections.

## Brumby text generation

The `brumby` route uses the 40-layer Brumby-14B-Base checkpoint layout. Standalone conversion packs its 280 attention and MLP projections as INT4 AWQ GEMM or GPTQ. Sequential GPTQ accepts unpadded token-ID calibration batches. The retention gates, norms, embedding, and language head stay dense. The two vocabulary matrices each occupy about 2.90 GiB in the published FP32 release. [Brumby-14B-Base](https://huggingface.co/manifestai/Brumby-14B-Base/tree/8f162fefd95848f900b1ab743bb7d0a4c46d3adb)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Dense checkpoint conversion and packed loading | Unsupported | AWQ GEMM, GPTQ v1, and GPTQ v2 |
| Calibrated GPTQ | Integrated | Layerwise replay from token IDs |
| Text generation | Integrated | CPU and CUDA with cached append and continuous dispatch |

```mermaid
flowchart LR
    A[Token IDs] --> B[Packed projections and RoPE]
    B --> C{Checkpoint attention mode}
    C -->|Exponential or unchunked| D[Dispatcher KV pages]
    C -->|Chunked degree 2| E[Current KV and gate tail]
    E --> F[FP32 degree-2 summary at a chunk boundary]
    F --> G[Request-owned recurrent state]
    D --> H[Next token]
    G --> H
```

The standalone and integrated ports share the degree-2 accumulation and exponential attention operators. Chunked retention reuses radix prefixes before the first compression boundary. Later prefixes would retain a separate degree-2 summary across all layers, so the dispatcher keeps those summaries request-local. Exponential attention and unchunked retention use the shared paged cache and retain radix reuse over their full prompts.

## Generate MusicGen codebooks from prepared conditioning

The `musicgen_decoder` and `musicgen_melody_decoder` routes convert decoder safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. `quantize_musicgen_decoder_checkpoint` also reads the decoder subtree of a published MusicGen checkpoint directly. It retains the checkpoint's position table and dense codebook embeddings and output heads. [Pinned MusicGen Small release](https://huggingface.co/facebook/musicgen-small/tree/4c8334b02c6ec4e8664a91979669a501ec497792) · [Pinned MusicGen Melody release](https://huggingface.co/facebook/musicgen-melody/tree/68d653a95788ec0d2b0abccab22c0b3a200c2d90)

Pass `calibration_data` with `checkpoint_format="gptq_v2"` to measure activations and fit projections sequentially. Each sample accepts decoder-ready `input_ids` in `[num_codebooks, length]` or `[batch, num_codebooks, length]` order. A mapping can also contain unpadded `encoder_hidden_states` with shape `[batch, source_length, hidden_size]`. MusicGen needs prepared conditioning in at least one sample to observe its cross-attention projections. MusicGen Melody incorporates prepared conditioning into the self-attention sequence.

`load_checkpoint` accepts codebook IDs or embeddings for direct scoring. `continuous_dispatch` and `continuous_batcher` accept codebook IDs with shape `[num_codebooks, prompt_length]` and optional `encoder_hidden_states` and `encoder_attention_mask`. Greedy generation returns `[1, num_codebooks, frames]`. Classifier-free guidance uses prepared conditional and unconditional states in that order.

The scheduler uses paged KV for both decoders and reuses complete unconditioned prompt pages when their delayed codebook columns and padding match. Media and guidance requests keep their KV private. Encoder preparation and waveform decoding are separate from these decoder routes.

## GLM-5.3-Flash target generation

The `glm5_next` route converts the published block-scaled FP8 checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2. Use group size 128 for the published layout. Conversion packs the target decoder's attention expansion, output, and expert projections. It keeps the vision tower, KPool indexers, low-rank attention adapters, shared experts, routing and recurrent parameters in floating point. If the config declares the optional next-token prediction layer, the converter preserves its source tensors as auxiliary weights. The standalone decoder executes the 45 target layers. [Pinned GLM-5.3-Flash release](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c)

| Operation | Previous standalone support | Current standalone support |
| --- | --- | --- |
| Published checkpoint conversion and packed reload | Integrated GLM-5 Next | Weight-only AWQ GEMM and GPTQ v2 from block-scaled FP8 or floating point |
| Target generation | Integrated GLM-5 Next | Text and prepared image/video input with direct cache or continuous dispatch |
| Optional next-token prediction weights | Integrated MTP | Preserved as checkpoint auxiliary tensors |

```mermaid
flowchart LR
    A[Text token IDs] --> D[Prompt embeddings]
    B[Prepared image and video patches] --> C[Vision encoder and patch merger]
    C --> D
    D --> E[Target decoder]
    E --> F[KDA convolution and recurrent state]
    E --> G[NoPE MLA with pooled groups and an incomplete tail]
    G --> H[Paged latent keys and pooled summaries]
    F --> I[Next token]
    H --> I
```

Pass `input_ids` for text. For a media prompt, pass flattened `pixel_values` and `image_grid_thw`, `pixel_values_videos` and `video_grid_thw`, or both. Each grid row gives the corresponding patch counts in `[time, height, width]` order. The prompt must contain the matching image and video placeholders. If supplied, `mm_token_type_ids` uses 1 for images and 2 for video. The caller prepares patches from raw media. Continuous dispatch accepts the same prepared media in `processor_inputs`. It keeps media-conditioned state private and can reuse complete text prefix pages with their recurrent snapshots and pooled summaries.

The 62 pinned shard headers contain 76,108 physical entries. The target runs with 37,881 parameters by name and shape, including 36,466 packable projections. The archive also contains 1,760 optional MTP entries. Equal KPool scores resolve by group position so cached append and paged dispatch have the same selection rule.

## Prepare Qwen video frames without Transformers

`QwenVLVideoProcessor` reads the local processor assets for Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and SenseNova Loop. It takes decoded uint8 RGB tensors with shape `[frames, channels, height, width]`. Provide the original frame rate for timing and supply one clip per video marker in an already rendered prompt. The processor produces `input_ids`, `attention_mask`, `mm_token_type_ids`, `pixel_values_videos` and `video_grid_thw` for the existing decoder and continuous dispatcher.

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.qwen_video import QwenVLVideoProcessor

processor = QwenVLVideoProcessor.load(src=checkpoint)
prepared = processor(rendered_prompt, videos=frames, source_fps=30.0)
model = load_checkpoint(src=checkpoint, device="cpu")
dispatch = model.continuous_dispatch()
dispatch.submit("video", prepared["input_ids"][0].tolist(), max_new_tokens=32,
                processor_inputs=prepared)
```

| Operation | Before | Current |
| --- | --- | --- |
| Sample, resize and pack decoded clips | Transformers video processor | Native frame sampling, Torch resize, and temporal patch packing |
| Format Qwen2-VL and Qwen2.5-VL timing | Transformers multimodal processor | One video token span per clip, with `second_per_grid_ts` for Qwen2.5-VL |
| Format Qwen3-VL, Qwen3.5 and SenseNova timing | Transformers multimodal processor | Timestamped video groups encoded by the in-tree tokenizer |
| Submit prepared video | Native dispatch with caller-supplied patches | Native dispatch with the same prepared tensor contract |

```mermaid
flowchart LR
    A[Decoded RGB frames] --> B["QwenVLVideoProcessor"]
    C[Local processor config and rendered prompt] --> B
    B --> D[Family-specific frame sampling and resize]
    D --> E[Shared spatial and temporal patch packing]
    D --> F[Contiguous video span or timestamped groups]
    F --> G[Prompt token IDs]
    E --> H[Prepared media dispatch]
    G --> H
```

Qwen2-VL and Qwen2.5-VL default to the supplied frames. To sample frames for those models, pass `do_sample_frames=True` with `fps` or `num_frames`. Qwen2-VL uses temporal grid indices for position IDs. Qwen2.5-VL uses `second_per_grid_ts` from the effective sampled FPS. Qwen3-VL, Qwen3.5 and SenseNova sample at 2 FPS by default and timestamp each temporal patch group. To retain every supplied frame in a timestamped model, pass `do_sample_frames=False`. Video container decoding and variable-rate timestamps are outside this frame-tensor API. [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/tree/1860c46f12b7449d0f5b426a7474ab715342bc65) · [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) · [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) · [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [SenseNova Loop](https://huggingface.co/sensenova/SenseNova-Loop-9B/tree/ca05fa026b14e19a897afaa0c38d07809e84aabb)
