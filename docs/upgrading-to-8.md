<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Moving from GPT-QModel 7.15 to 8.0

8.0 is under development. Keep your 7.15 environment and a known-good checkpoint
until you have compared both versions on the same inputs. For the published API,
use the [7.15 README](https://github.com/ModelCloud/GPTQModel/blob/v7.15.0/README.md).

## Start in a separate environment

Use Python 3.11 or later and install a PyTorch build for your hardware
(2.15.0 or later). From the root of an 8.0 source checkout, run
`python -m pip install .` and then `gptqmodel doctor`. Record the checkout
with `git rev-parse HEAD` so you can reproduce the run.

The main package now uses its own model definitions, generation and weight
loader. Transformers is optional for parity tests. Install [PEFT and Optimum](peft.md)
for LoRA interoperability or [Evalution](measurement.md) for task benchmarks.
Check the [model table](supported-models.md) for your exact task, processor
inputs and quantizable components, especially for speech and vision checkpoints.

## Triton dependency removal

Remove the `[triton]` extra from `gptqmodel` and `gptqmodel-torch` installs.
Neither package declares a Triton dependency. PyTorch may still install
Triton for its own compiler. The standalone runtime ships no Triton kernels.
For gated delta models, replace `triangular_solver="triton"` with
`triangular_solver="auto"`. See the [solver dispatch table](gated-delta-triangular-solve.md).

The full package still has optional Triton backends where a faster CUDA
replacement has yet to be verified for the supported formats and devices.
For example, [MDBF](mdbf-triton-kernel.md) covers additional GPU families
and [AWQ on ROCm](rocm-rdna4.md) has device-specific requirements.
Use automatic selection unless you need a specific backend.

## Port an existing script

| Task | 8.0 call or option |
| --- | --- |
| Open an existing packed checkpoint | `GPTQModel.load(src="./packed")` reads the saved quantization settings. |
| Prepare dense weights for GPTQ | `GPTQModel.load(src="./dense", quant=GPTQConfig(bits=4))` |
| Supply calibration samples and batching | `model.quantize(CalibrationConfig(dataset=texts, batch_size=1))` |
| Save the result | `model.save(dst="./packed")` uses flat output by default. Set `shard=ShardConfig(layout="single")` for one weight file. |
| Control placement and precision | Use `placement=` for device placement and `dtypes=` for storage and compute policy. |
| Load a Hub adapter | Supply a `RemoteAdapter` with a pinned revision and SHA-256 digest. |

Import the model and config classes above from `gptqmodel`. Positional source
and destination arguments still work. See the [keyword migration table](loader-quantized-redirect.md)
for old spellings, authentication and processor options, and the
[adapter guide](weight-loader.md#remote-adapters) for verification.

If you reuse a `DtypeConfig`, put specific patterns before broad ones.
The config takes a read-only snapshot of `dynamic`. Editing the original
mapping later has no effect. Use `dataclasses.replace(config, dynamic=new_rules)`
to create an updated policy. See [rule order and equality](loader-quantized-redirect.md#reusing-dtype-rules).

### Check storage after a manual cast

`model.dtypes` describes the tensors at load time. If you later cast a dense
Torch module, take a fresh snapshot of the underlying module. This offline
example shows why an earlier plan can still report FP32 after a cast.

```python
import torch
from gptqmodel import DtypePlan

layer = torch.nn.Linear(4, 2, dtype=torch.float32)
before = DtypePlan.from_model(layer, compute=torch.float32)
layer.to(dtype=torch.bfloat16)
after = DtypePlan.from_model(layer, compute=torch.float32)
assert before.for_tensor("weight") == torch.float32
assert after.for_tensor("weight") == torch.bfloat16
```

The compute argument stays fixed here to isolate the storage change.
For a loaded GPT-QModel wrapper, inspect `model.model` with the intended
compute dtype. See [resolved storage](loader-quantized-redirect.md#inspecting-resolved-storage).

## Preview a mixed recipe offline

This example shows the policy for a mixture-of-experts model before downloading
any weights. It keeps the router in its original precision and assigns three
bits to experts and four to other targeted projections.

```python
from gptqmodel import KEEP, Quantize, RecipeMix

recipe = RecipeMix("gptq:int4", experts="gptq:int3", router=KEEP)
plan = Quantize(recipe, model="org/model", data=["Sample for preview only."])
print(plan.explain())
```

Replace the placeholder model and sample with a supported checkpoint and
representative data before calling `run = plan.Run()`. Inspect `run.log` for
per-module results. Save with `saved = run.save("./packed")` and reopen with
`saved.load()`. The preview describes the rules. Actual target coverage depends
on the model. For a calibration-free first run, try `"rtn:int4"` and omit
`data=`. See [recipe syntax and rule priority](quantize-api.md).

## Validate the upgrade

1. **Check inputs first.** Compare token IDs, prompt formatting and padding
   on a fixed sample. Use boolean or integer 0/1 masks for tokenizer output.
   A standalone all-zero float mask can mean every token is visible.
   See [mask conventions](attention-mask-keep-classification.md).
2. **Compare like with like.** Keep calibration rows, batch size, device,
   backend and generation settings fixed. Start with a dense baseline and
   measure the saved, reloaded checkpoint on the same held-out inputs.
   [Evaluation](measurement.md) covers perplexity and distribution comparisons.
3. **Check the deployment runtime.** A method and its saved format can have
   different names. Verify the [backend and format combination](support-matrix.md)
   before converting a large model. Test prompt processing and token-by-token
   decoding separately. For cache changes, compare against the dense cache
   with the [KV calibration tool](../scripts/calibrate_kv_cache.py).

[8.0 change summary](changelog/recent.md#80-development) · [Documentation index](README.md)
