# Dots OCR (`dots_ocr`)

GPT-QModel includes a clean-room port of the `dots-studio/dots.ocr` multimodal
OCR model. It provides `DotsOCRConfig`, `DotsVisionConfig` (`dots_vit`),
`DotsOCRForCausalLM`, `DotsVLProcessor` and a local Qwen2-compatible tokenizer.
The definition is registered as `dots_ocr` through a package-owned
`LocalModelLoader`; a checkpoint's `auto_map` is never imported.

## Loading

Use the released checkpoint directory (config, weights, tokenizer and processor
files) or a saved quantized output:

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("/path/to/dots-ocr", device="cpu", dtype="bfloat16")
```

The released configuration is a 28-layer Qwen2-compatible decoder with 1536
hidden width, 12 query heads, 2 KV heads, 8960 intermediate width, vocabulary
151936 and a 42-layer 1536-wide vision tower. Released attention uses a
`flash_attention_2` preference on compatible hardware; use `attn_implementation="eager"`
for CPU or reference execution. The released checkpoint names
(`vision_tower.blocks`, `attn.qkv`, `mlp.fc1/fc3/fc2`,
`model.embed_tokens`, `q_proj`, ...) are translated at the checkpoint boundary
to canonical runtime modules and translated back when saving. Saved checkpoints
remain canonical safetensors and reload through the same strict mapping.

The model can also be loaded text-only for calibration or quantization. Model
and tokenizer files are not bundled; obtain them from the upstream release and
respect its license and NOTICE terms.

## Image prompting

The processor accepts PIL images, NumPy arrays or tensors. It resizes in RGB
to multiples of 28 (within 3136-11289600 pixels), applies CLIP normalization
and packs 14x14 patches in 2x2 merge order. Use the released chat template or
the package default with structured content:

```python
from gptqmodel.models.ports.dots_ocr import DotsVLProcessor

processor = DotsVLProcessor.from_pretrained("/path/to/dots-ocr")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "page.png"},
        {"type": "text", "text": "OCR"},
    ],
}]
prompt = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=False
)
inputs = processor(text=prompt, images=["page.png"], return_tensors="pt")
```

The rendered user turn starts with a space and places the image wrapper before
the requested text, yielding `" <|img|><|imgpad|><|endofimg|>OCR<|assistant|>"`
for one image and `OCR`. Each `<|imgpad|>` expands to the number of merged
image rows (`THW/4`). Image features replace placeholder embeddings in
batch-major order; surplus placeholder slots retain ordinary token embeddings,
and too few slots are rejected. A prompt with image features can be prefilled
once and decoded without pixels; uncached generation recomputes the complete
multimodal prefix at each step.

## Quantization scope

Quantization is text-only and covers the decoder projections only:
`self_attn.q`, `k`, `v`, `out` and `mlp.gate`, `up`, `down`. Token embeddings,
decoder and vision norms, the vision tower, patch embedding, merger and LM head
remain dense. AWQ scale folding/search is not qualified for this multimodal
boundary: the definition returns no fold declarations and uses plain
quantization only. GPTQ and plain AWQ therefore pack the same decoder
projection set without folding.

## Limitations

- Still images only (`T=1`); video inputs and the video token path are
  intentionally unsupported.
- Global causal decoder attention only: sliding-window attention and RoPE
  scaling are rejected.
- The vision tower runs explicit per-frame bidirectional attention for exact
  CPU parity; GPU FlashAttention/fusion and released-checkpoint quality are not
  claimed by the port tests.
- Only decoder projections are quantized; the vision tower, embeddings, norms
  and language-model head are excluded.
- AWQ folding is unsupported; plain AWQ and GPTQ use decoder projections only.
- Released generation metadata uses a maximum length of 32768 and EOS tokens
  151643 or 151673; the port does not ship tokenizer, template or weight assets.
