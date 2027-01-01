<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# The `Quantize` API

`Quantize` goes from a dense model to a saved checkpoint in one statement:

```python
from gptqmodel import Quantize

Quantize("gptq:int4", model="Qwen/Qwen3-0.6B", data=texts).Run().save("Qwen3-0.6B-GPTQ-4bit")
```

`texts` is a list of a few hundred representative texts. Everything else has a default.
You write out a setting only to change it.

## Coming from `GPTQModel.load(quantization=...)`

The earlier form keeps working, and both produce the same checkpoint:

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel

model = GPTQModel.load(src="Qwen/Qwen3-0.6B", quantization=GPTQConfig(bits=4, group_size=128))
model.quantize(CalibrationConfig(dataset=texts, batch_size=1))
model.save(dst="Qwen3-0.6B-GPTQ-4bit")
```

| Before | Now |
| --- | --- |
| `GPTQModel.load(src=M, quantization=Q)` | `Quantize(Q, model=M, ...)` |
| `GPTQConfig(bits=4, group_size=128)` | `"gptq:int4"` |
| `CalibrationConfig(dataset=texts)` | `data=texts` |
| Load options: `device=`, `dtypes=`, `backend=`, `placement=` | The same names on `Quantize(...)` |
| `model.quantize(..., checkpoint=C)` | `.Run(checkpoint=C)` |
| `model.save(dst=D)`, then `GPTQModel.load(D)` | `.save(D)`, then `.load()` on the result |
| `dynamic={r".*\.mlp\.down$": {"bits": 8}}` | `RecipeMix("gptq:int4").override(T.mlp().proj("down"), "gptq:int8")` |

Use the earlier form when you need the loaded model before quantizing it, for example
to prepare calibration data with its processor.

## Recipes

The first argument says how to quantize. It can be a string:

| String | Same as |
| --- | --- |
| `"gptq:int4"` (the default) | `GPTQConfig(bits=4)` |
| `"awq:int4"` | `AWQConfig(bits=4)` |
| `"rtn:int4"` | `RTNConfig(bits=4)`; needs no `data` |
| `"exl3:mcg@4"`, `"exl3:q4nx@2.5"` | `EXL3Config(bits=4, codebook="mcg")`, `EXL3Config(bits=2.5, codebook="q4nx")` |
| `"gguf:q4_k_m"` | `GGUFConfig(bits=4, format="q4_k_m")` |
| `"vptq"`, `"paro"`, `"nf12"`, ... | The method's config with its defaults |

A string holds a method, a format and a rate, and nothing else. For any other setting,
pass the method's config:

```python
from gptqmodel import GPTQConfig, Quantize

job = Quantize(GPTQConfig(bits=4, group_size=32, damp_percent=0.1), model="Qwen/Qwen3-0.6B", data=texts)
```

## Different settings for different parts

[Check the loaded module names](module-targets.md) before targeting individual
projections. A `RecipeMix` starts from one recipe and names the exceptions:

```python
from gptqmodel import KEEP, RecipeMix, T

mix = (
    RecipeMix(
        "exl3:mcg@4",                                   # everything not named below
        experts="exl3:q4nx@2.5",
        shared_experts="exl3:mul1@3.5",
        router=KEEP,                                    # do not quantize the router
    )
    .layers(range(0, 3), "exl3:mcg@8")                  # whole layers
    .layers(range(10, 20), experts="exl3:q4nx@3")       # one part of some layers
    .override(T.layers([30, 31]).experts().proj("down"), "exl3:mcg@4")
)
```

Pass it like any other recipe: `Quantize(mix, model=..., data=...)`. A part can also be a
full config with its own solver settings.

- **Parts:** `attn`, `attn_out`, `mlp`, `experts`, `shared_experts`, `router`, `lm_head`.
- **Targets** read from the outside in: `T.layers([12]).experts([3, 17]).proj("down")`.
  Projections are `q`, `k`, `v` and `out` in attention, and `gate`, `up` and `down` in
  feed-forward blocks. `T(path="model.layers.14.self_attn.out")` selects one module.
- **The more specific setting wins:** `override`, then `layers`, then a named part, then
  the base recipe. The order in which you write them never matters.
- **`KEEP`** leaves a part as it is in the source model. A recipe for whole layers does
  not change it. An `override` that reaches it fails.
- **A part is replaced as a whole.** It does not inherit settings from the base recipe.
- **Naming `lm_head`** quantizes the output head, which is otherwise left alone.

`explain()` shows the result without loading the model:

```python
from gptqmodel import KEEP, Quantize, RecipeMix

mix = RecipeMix("exl3:mcg@4", experts="exl3:q4nx@2.5", router=KEEP).layers(range(0, 3), "exl3:mcg@8")
print(Quantize(mix, model="org/model", data=["..."]).explain())
```

```text
router             keep
layers 0-2         exl3 mcg 8 bit
experts            exl3 q4nx 2.5 bit
(everything else)  exl3 mcg 4 bit
```

### Mistakes fail early

A regular expression in `dynamic` that matches nothing is ignored in silence. For example,
`.*\.mlp\.down_proj` matches no module, because the loaded model calls it `mlp.down`. A mix
is checked twice instead: when it is written, and against the loaded model before calibration.

| Input | Error |
| --- | --- |
| `"gptqq:int4"` | Unknown method, with the closest name |
| `experts="awq:int4"` in a GPTQ mix | One run quantizes with one method |
| `experts=GPTQConfig(device="cuda:1")` | `device` applies to the whole run |
| Two targets that partly overlap and differ | They overlap and disagree |
| `.layers([40], ...)` on a model with 28 layers | Layers 40 match no module of this model |
| `Quantize("gptq:int4", model=...)` without `data` | GPTQ needs calibration data |

## Data, options and results

- **`data`** is a list of texts, token IDs or prepared samples. Pass a
  [`CalibrationConfig`](calibration-config.md) to change batching, packing or filtering.
- **`Run(...)`** loads the model, quantizes it and returns the run. It takes the options
  of `model.quantize`, such as `checkpoint` and `fuse`. Nothing is loaded before `Run`.
- **`run.model`** is the quantized model and `run.log` the per-module results.
- **`run.save(path)`** writes the checkpoint. Its result works as a path, and
  `.load(...)` opens it with the options of `GPTQModel.load`.

## How it works

`Quantize` adds no second engine. It builds the ordinary config and calls the same
load, quantize and save steps.

**Before**

```mermaid
flowchart LR
    C1["Method config"] --> L1["GPTQModel.load"]
    R1["Hand-written dynamic patterns"] --> C1
    L1 --> Q1["model.quantize"]
    D1["CalibrationConfig"] --> Q1
    Q1 --> S1["model.save"]
```

**After**

```mermaid
flowchart LR
    X2["String, config or RecipeMix"] --> C2["Method config with generated rules"]
    C2 --> L2["GPTQModel.load"]
    L2 --> K2{"Every target matches?"}
    K2 -- no --> F2["Error before calibration"]
    K2 -- yes --> Q2["model.quantize"]
    D2["Texts or CalibrationConfig"] --> Q2
    Q2 --> S2["run.save"]
```

## Not available yet

- Several methods in one run, such as GPTQ attention with EXL3 experts.
- Separate recipes for the language, vision and draft parts of one model.
- `tune()`, `but()`, presets and recipe files from the
  [recipe mix design](quantization-recipe-mixes.md).

## Tests

`tests/test_quantize_api.py` compares the short form with the earlier form tensor by
tensor, checks the precedence rules in every order against a hand-written table, and
reads the bits back from a saved mixed checkpoint. It runs on CPU with a tiny MoE model.
