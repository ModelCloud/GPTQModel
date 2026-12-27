---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-lazy-load-smoke-testing
description: End-to-end smoke test for GPT-QModel's lazy checkpoint load (CheckpointSource) and first-layer materialization through StageInputsCapture.cache_inputs. Use when verifying lazy-load behavior, first-layer input capture, shell_module_materialize module_path propagation, or CPU-only GPTQ quantization from a tiny fixture.
---

# GPT-QModel lazy-load smoke testing

## At a glance

For changes to `gptqmodel/looper/{module_looper,stage_inputs_capture}.py`,
`gptqmodel/models/base.py` or `gptqmodel/weight_loader/{source,translate,plan,session}.py`, run the snippets
below in order from the repository root (no committed smoke script). The tiny
CPU Llama must lazy-load, pass the dotted `model.layers.0` path to
`shell_module_materialize`, materialize real parameters/buffers rather than
`meta`, quantize, save, reload and generate without NaNs or `AttributeError`.
For path-resolution changes, run the [input-capture tests](../../../tests/test_stage_inputs_capture.py).
For [constructor-owned buffers](../gptqmodel-regression-test-design/references/model-ports.md#native-port-checkpoint-fixtures),
compare values and alias layout across eager and both lazy paths. A check
for remaining meta tensors passes even when a loader leaves values uninitialized.

## Environment prerequisites

No credentials are needed. For a GPU run, select the device explicitly and pass
`device="cuda:N"` (see `gptqmodel-device-families`).

1. Install the Python development headers for your interpreter (for example
   `python3-dev` on Debian/Ubuntu); otherwise JIT extension builds fail with
   `Python.h: No such file or directory`.
2. On a fresh CPU-only machine, install a CPU torch build and the project:
   ```bash
   pip install -U pip
   pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
   pip install -r requirements.txt -r requirements/test.txt
   pip install -e . --no-build-isolation --no-deps
   ```
   The fixture below uses Transformers, which is a test-only dependency in
   `requirements/test.txt`, not a runtime requirement.
3. Verify `gptqmodel` is importable from the repo root:
   ```bash
   python -c "import gptqmodel; print(gptqmodel.__version__)"
   ```

## Minimal fixture

Build a tiny `LlamaForCausalLM` and save it to a temp directory. The fixture should be small enough to quantize in seconds on CPU:

```python
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
import torch, os, tempfile

config = LlamaConfig(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=1,
    num_attention_heads=4,
    max_position_embeddings=128,
)
model = LlamaForCausalLM(config)
tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.add_special_tokens(["<s>", "</s>", "<unk>", "<pad>"])
tok_trainer = trainers.WordLevelTrainer(
    special_tokens=["<s>", "</s>", "<unk>", "<pad>"], vocab_size=128
)
tok.train_from_iterator(
    ["the quick brown fox", "lorem ipsum dolor", "hello world"],
    trainer=tok_trainer,
)
hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")

tmp = tempfile.mkdtemp()
model.save_pretrained(tmp)
hf_tokenizer.save_pretrained(tmp)
```

## Lazy-load + input-capture test

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.quantization.config import QuantizeConfig

calibration = [
    {"text": "the quick brown fox jumps over the lazy dog"},
    {"text": "lorem ipsum dolor sit amet"},
    {"text": "hello world this is a test"},
]

qcfg = QuantizeConfig(
    bits=4,
    group_size=32,
    desc_act=False,
    device="cpu",
)
model = GPTQModel.load(
    tmp,
    quantize_config=qcfg,
    backend=BACKEND.TORCH,
)
assert model.checkpoint_source is not None
```

## Capture the materialization path

Wrap `model.shell_module_materialize` to record the `module_path` passed during `cache_inputs`:

```python
calls = []
orig = model.shell_module_materialize

def capture(*args, **kwargs):
    calls.append((args, kwargs))
    return orig(*args, **kwargs)

model.shell_module_materialize = capture
model.quantize(
    CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
    backend=BACKEND.GPTQ_TORCH,
)

assert any(kwargs.get("module_path") == "model.layers.0"
           and kwargs.get("target_submodule") is model.model.model.layers[0]
           for _, kwargs in calls)
```

## Verify first-layer materialization

After `model.quantize` reaches `cache_inputs`, inspect the first decoder layer:

```python
first_layer = model.model.model.layers[0]
devs = {p.device.type for p in first_layer.parameters()}
assert "meta" not in devs, f"first layer still has meta parameters: {devs}"
assert not any(torch.isnan(p).any() for p in first_layer.parameters())
```

For a changed constructor-owned buffer, compare its values with a fresh
CPU reference after materializing its owner. Parameter checks miss these
buffers entirely. Cover both [direct and recursive restoration](../gptqmodel-regression-test-design/references/model-ports.md#native-port-checkpoint-fixtures)
when the owner can load through either path.

## Save, reload, and generate

```python
quantized_dir = os.path.join(tmp, "quantized")
model.save(quantized_dir)

qmodel = GPTQModel.load(
    quantized_dir,
    backend=BACKEND.GPTQ_TORCH,
    device="cpu",
)
in_ids = torch.tensor([[2, 5, 11]])
with torch.inference_mode():
    logits = qmodel.model(input_ids=in_ids).logits
assert torch.isfinite(logits).all()
out = qmodel.generate(
    input_ids=in_ids,
    attention_mask=torch.ones_like(in_ids),
    min_new_tokens=4,
    max_new_tokens=4,
    do_sample=False,
)
assert out.shape == (1, in_ids.shape[1] + 4)
assert ((out >= 0) & (out < logits.shape[-1])).all()
```

## Expected log signals

- `Loader: using checkpoint-backed source for /tmp/...`
- `ModuleLooper: capturing layer inputs from N calibration batches`

The assertions above, not log lines, are the pass criteria.

## Common issues

- `torchao` extension load warnings (`_C_cutlass_90a.so`, `_C_mxfp8...so`) are non-fatal on CPU.
- `Calibration dataset size should be more than 256` warnings are expected for tiny smoke fixtures.
- If `module_path` is `None`, the new resolution logic in `stage_inputs_capture.py` was not reached or `layer_names` was not propagated from `module_looper.py`.
