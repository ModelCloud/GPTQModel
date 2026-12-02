# Qwen4 / Qwen4-35B-A3B

Qwen4-35B-A3B is the checkpoint described by a withdrawn AMD/SGLang pull
request (`sgl-project/sgl-amd-mono#227`, commit `2a72a84`). The checkpoint is
not public, so this page documents the architecture support and the synthetic
checkpoint used to test it. There are no accuracy claims here.

## What the leaked spec says

The checkpoint is Qwen4-Exp (`qwen4_exp` / `qwen4_exp_text`) at 35B-A3B
geometry. The `text_config` values are:

| Field | Value |
|---|---|
| hidden size | 2,048 |
| layers | 40 |
| attention heads / KV heads / head dim | 16 / 2 / 256 |
| partial rotary factor | 0.25 |
| RMSNorm epsilon | 1e-6 |
| routed experts / top-k | 256 / 8 |
| expert and shared-expert width | 512 |
| layer pattern | 3 Gated DeltaNet, then 1 Qwen Sparse Attention, repeated 10x |
| QSA indexer | 4 heads x 128, 4-token blocks, 2,048-token budget |
| PLE | layer 2, width 2,048, conv kernel 4, n-gram 3, 8 heads per n-gram |
| context | 1,048,576 |
| vocabulary | 248,320 |
| EOS token id | 248,044 |
| BF16 weights | ~105 GB, TP 1 |

The constants live in
[`gptqmodel/models/definitions/qwen4.py`](../gptqmodel/models/definitions/qwen4.py)
as `QWEN4_35B_A3B_TEXT_CONFIG` and `QWEN4_35B_A3B_INDEXER_CONFIG`.

## Model types

The checkpoint keeps the Transformers Qwen4-Exp model types:

- `qwen4_exp` — composite / multimodal layout (`model.language_model.*`)
- `qwen4_exp_text` — standalone text layout (`model.layers.*`)

GPT-QModel also accepts these aliases, normalized to the vendored text config:
`qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`,
`qwen4_dense_text`, `qwen4moe`, `qwen4dense`.

Qwen4-35B-A3B nests its decoder under `text_config` while shipping no vision
tower. A `qwen4_exp` checkpoint whose declared architecture is
`Qwen4ExpForCausalLM` is therefore loaded through the causal-LM path instead
of instantiating a vision tower. The exact leaked 35B-A3B `text_config` is
also recognized, so a checkpoint that declares the composite
`Qwen4ExpForConditionalGeneration` class but has that shape still loads as
text. Other conditional-generation checkpoints keep the multimodal path.

## Quantizing

Once the checkpoint is available, the ordinary GPTQ entry point works:

```python
from gptqmodel import GPTQModel, QuantizeConfig

model = GPTQModel.load(
    "Qwen/Qwen4-35B-A3B-1118",
    quantize_config=QuantizeConfig(bits=4, group_size=128),
)
model.quantize()
model.save("Qwen4-35B-A3B-GPTQ-4bit")
```

The definition quantizes QSA projections (`q/k/v/o`), Gated DeltaNet
projections (`in_proj_qkv`, `in_proj_z`, `out_proj`), the shared expert and all
routed experts. PLE, hyper-connections, the router gate, the QSA indexer and
the MTP draft stay in the checkpoint dtype.

## Simulating the weights

The real BF16 checkpoint is ~105 GB and not downloadable. `tools/qwen4_synth.py`
writes a random-weight checkpoint with the same topology:

```bash
# tiny fixture: 3 GDN + 1 QSA, PLE at layer 2, 8 experts top-2
python tools/qwen4_synth.py --output /tmp/qwen4-tiny

# print the exact 40-layer / 256-expert config without allocating weights
python tools/qwen4_synth.py --preset leaked --dry-run
```

`tests/test_qwen4_support.py` builds the same tiny fixture and runs a full
4-bit GPTQ quantize / save / reload / generate round trip on CPU.

## Limits

- The public Transformers port implements the sparse-MoE decoder only. Dense
  Qwen4 sizes (4B / 27B) are not registered until that port gains a dense FFN
  branch.
- The leaked PR refuses quantized checkpoints; this support starts from the
  BF16 checkpoint and produces a GPT-QModel checkpoint.
- No benchmark or accuracy result is implied by the leaked kernel numbers.
