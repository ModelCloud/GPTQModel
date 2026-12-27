<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Smoother applicability

`SmootherConfig`, `smoother=`/`smooth=` and a `SmootherConfig` entry in
`preprocessors` describe one weight-clip transform. Only some recipes apply it.
This page records which ones, and why a config that cannot apply it is now
rejected before a model loads.

## What a smoother does

A smoother clamps (or rescales) each weight group before the codes are chosen,
so a few outlier weights do not stretch the group's scale and starve the rest.
It is a property of the *weight quantizer*, not of calibration, and not of the
checkpoint layout.

## Owners

| Surface | Consumer | Where it is applied |
| --- | --- | --- |
| `RTNConfig(smooth=...)` | `RTN.quantize` | `smooth_block` before `Quantizer.find_params` |
| `GGUFConfig(smoother=...)` | `pack_original` | `_apply_optional_smoother` (smooth, rescaler-refusing) |
| `BitsAndBytesConfig(smoother=...)` | `pack_original` | `_apply_optional_smoother` |
| `Fallback(smooth=...)` on GPTQ/QQQ | `_fallback_quantize` | `smooth_block` / `mse_optimal_quant` on the fallback only |
| `GPTQConfig(smoother=...)`, `AWQConfig(smoother=...)`, Paro/VPTQ/MACaQ/EXL3 | **none** | rejected at construction |
| `Fallback(smooth=...)` on RTN/GGUF/BitsAndBytes/NF12/TT block-float/FP8 | **none** | rejected at construction |
| `NF12Config(smoother=...)`, `TTBlockfloatConfig(smoother=...)`, `FP8Config(smoother=...)` | **none** | rejected at construction |

A weight-only recipe reads only its top-level `smooth`: the `fallback.smooth`
branch belongs to the GPTQ/QQQ fallback quantizer, so a weight-only config that
recorded one described smoothing its weights never got
([#5401](https://github.com/ModelCloud/GPTQModel/issues/5401)). NF12, the
Tenstorrent block-float packer and FP8 have no smoothing step at all, so their
top-level option is refused at construction instead of at pack time (NF12 used
to raise from `pack_original`, after a model load).

The calibrated GPTQ/QQQ solve and the AWQ/Paro/VPTQ/MACaQ/EXL3 solves never
read the top-level field. Before the rejection, `GPTQConfig(bits=4,
smoother=SmoothMAD(k=1.0))` validated the payload, wrote it into
`quantize_config.json` under `meta.preprocessors`, and quantized
bit-identically to no smoother.

## Old flow: accepted everywhere, applied almost nowhere

```mermaid
flowchart TD
    A["PreProcessorConfig.smoother"] --> B["_normalize_preprocessor_state"]
    B --> C["meta.preprocessors written to quantize_config.json"]
    A --> D{"method"}
    D -- RTN/GGUF/BnB --> E["pack path reads qcfg.smooth"]
    D -- GPTQ/QQQ --> F["solve ignores it; only fallback.smooth is read"]
    D -- AWQ/Paro/VPTQ/MACaQ/EXL3 --> G["no smoothing step anywhere"]
    F --> H["bit-identical weights, config claims clipping"]
    G --> H
    style H fill:#fee,stroke:#c33
```

## New flow: refused where the quantizer cannot honor it

```mermaid
flowchart TD
    A["QuantizeConfig construction"] --> B["PreProcessorConfig.__post_init__"]
    B --> C{"top-level smoother or smooth?"}
    C -- no --> D["build config"]
    C -- yes --> E{"method applies a smoother?"}
    E -- RTN / GGUF / BnB --> D
    E -- NF12 / TT block-float / FP8 --> G
    E -- GPTQ / QQQ --> F["ValueError: use Fallback(smooth=...)"]
    E -- AWQ / Paro / VPTQ / MACaQ / EXL3 --> G["ValueError: remove the option"]
    H["checkpoint load"] --> I["_drop_unapplied_smoothers"]
    I --> J["drop claim, keep tensors, warn"]
    J --> D
    style F fill:#fee,stroke:#c33
    style G fill:#fee,stroke:#c33
    style J fill:#fff4ce,stroke:#b58c00
```

Per-module `dynamic` rules follow the same decision: a rule's `smoother`,
`smooth`, or `fallback.smooth` is rejected while the rule still names the
offending pattern. Weight-only recipes keep a per-module `smoother` (their
packing path applies it) but reject a per-module `fallback.smooth`, and the
lossless/load-only formats reject both.

## Loading a checkpoint written before this change

The smoother was never applied, so those checkpoint tensors are plain
quantization outputs. Refusing the load would break an artifact whose weights
are valid, while keeping the claim would keep misdescribing it. The loader
therefore drops the unapplied claim (top-level, `meta.preprocessors` and
`dynamic` rules) and logs a warning; a save then writes the corrected config.
Weight-only top-level smoothers (RTN/GGUF/BitsAndBytes) and the GPTQ/QQQ
`fallback.smooth` are preserved because their consumers do apply them. A
weight-only `fallback.smooth`, and any smoother on NF12/TT block-float/FP8, is
dropped: those recipes never read it.

## Failure contract

| Request | Result |
| --- | --- |
| `RTNConfig(smooth=SmoothMAD(k=1.0))` | applied by `RTN.quantize` |
| `GGUFConfig(smoother=SmoothMAD(k=1.0))` | applied by the direct packer |
| `GPTQConfig(fallback=Fallback(smooth=SmoothMAD(k=1.0)))` | applied on the fallback path |
| `GPTQConfig(smoother=SmoothMAD(k=1.0))` | `ValueError` naming `Fallback(smooth=...)` |
| `AWQConfig(smoother=SmoothMAD(k=1.0))` | `ValueError`; the method has no smoothing step |
| `AWQConfig(fallback=Fallback(smooth=...))` | `ValueError`; AWQ's fallback never read it |
| `RTNConfig(fallback=Fallback(smooth=...))` | `ValueError`; point it at `smoother=` |
| `BitsAndBytesConfig(fallback=Fallback(smooth=...))` | `ValueError`; point it at `smoother=` |
| `NF12Config(smoother=SmoothMAD(k=1.0))` | `ValueError`; the format is lossless |
| `TTBlockfloatConfig(smoother=...)`, `FP8Config(smoother=...)` | `ValueError`; no smoothing step |
| pre-fix checkpoint with an unapplied smoother | loads; the claim is dropped with a warning |

The same message shape is produced by the protocol compiler, which already
refuses `weight.prepare` on the GPTQ/AWQ targets instead of dropping it.

## Related tests

- `tests/test_calibrated_smoother_unapplied_5302.py` — construction rejection,
  per-module rules, load-path correction, and the RTN control that proves the
  smoother still changes packed weights where it is supported.
- `tests/test_weight_only_smoother_unapplied_5401.py` — the weight-only
  `fallback.smooth` rejection, the NF12/TT/FP8 construction-time refusal, and
  the load-path correction for both ([#5401](https://github.com/ModelCloud/GPTQModel/issues/5401)).
- `tests/test_smooth_mse_endpoint_baseline.py` — RTN/GPTQ/QQQ consumer parity.
- `tests/test_fallback.py` — fallback thresholds and `fallback.smooth`.
- `tests/qcfg/test_config_validation_4668.py` — payload key validation.


## RMS smoothers and representable magnitudes (#6014)

`SmoothRowCol` and `SmoothSoftNorm` rescale by a root-mean-square, so the
restore multiplies the quantized block by the same factor. `SmoothRowCol` was
written as `block.pow(2).mean(dim).sqrt()`, which squares before it reduces. A
lane whose RMS is representable still overflowed: for FP32 a constant row of
`2**62` already produced `inf` from the mean's accumulator, and `2**70`
overflowed the single square. The normalized block then became `0` and the
restore `0 * inf` became `nan`.

`_safe_rms` divides each element by its lane's absolute maximum before
squaring, so every squared term is at most one and the mean of a lane's terms
is at most one; the positive lane maximum is restored afterwards. The scaled
form runs only for a lane whose elements are all finite and whose plain RMS is
not, so a representable lane keeps the previous arithmetic bit for bit and a
non-finite element still propagates `inf`/`nan`. An all-zero lane is exactly
zero; `eps` clamping is unchanged.

| Block (FP32) | Before | After | FP64 oracle |
| --- | --- | --- | --- |
| constant row `2**62` | `scale_factor=inf`, restore `nan` | `2**62` | `2**62` |
| constant row `2**70` | `scale_factor=inf`, restore `nan` | `2**70` | `2**70` |
| constant row `2**120` | `scale_factor=inf`, restore `nan` | `2**120` | `2**120` |
| `SmoothSoftNorm`, `+-2**70` zero-mean row | `nan` | `+-2**70` | `+-2**70` |
| ordinary `randn` row | unchanged | unchanged | — |

This is a pre-processing range fix, not a common-model accuracy change: weights
this large usually fail the FP16 checkpoint scale storage check later. The
benefit is a finite, clearly-bounded result for a legal BF16/FP32 source
instead of an early `nan`.

- `tests/test_smooth_rms_overflow_6014.py` — helper, both smoother consumers,
  the real `RTN.quantize` path, the representable-block control, and the
  all-zero/non-finite cases, all against an independent FP64 oracle.


## SmoothMAD must not replace a super weight (#6174)

`SmoothMAD` clamped every row of a group to `median +/- k * 1.4826 * MAD`.
For Gaussian-like rows that is a `k`-sigma window, but LLM weight rows are
heavy tailed: the largest channels carry most of the row's dot product and
the documented `SmoothMAD(k=2.75)` recipe replaced exactly those channels with
the window edge. The damage happens before any rounding, so the checkpoint is
broken regardless of the quantizer. The issue's dense-weight probe found that
even `k=8` (0.0033% of Llama-3.2-1B weights) doubled PPL.

`smooth_block()` now bounds the move: it trims a weight only when the clamp
moves it by at most half of one quantization step of its row's range
(`row_range / maxq`), which is the grid's own rounding error. A larger move is
a weight replacement, so the original weight is kept. The RTN, GPTQ and QQQ
fallbacks pass `2 ** bits - 1`; GGUF and BitsAndBytes pass their format width.
Direct callers that cannot name their grid keep the 4-bit default. Only
`SmoothMAD` reads the bound; the other smoothers are unchanged.

CPU, SmolLM2-135M, RTN 4-bit `g128`, wikitext-2 test PPL over 8 x 512-token
windows (the quantize/save/reload path, `BACKEND.TORCH`):

| weights | PPL |
| --- | --- |
| dense FP32 | 20.8463 |
| RTN, no smoother | 33.2913 |
| RTN + `SmoothMAD(k=2.75)`, before | 14863.6524 |
| RTN + `SmoothMAD(k=2.75)`, after | 33.3387 |

- `tests/test_fallback.py` — `test_smooth_mad_preserves_llm_outlier_channels`
  (synthetic super weights, bound oracle), `test_smooth_mad_bound_uses_the_callers_grid_width`,
  and `test_smooth_mad_preserves_outliers_through_the_fallback_quantizer`.


## Other options accepted but never applied (#5583)

The same audit covers the other shared fields. `desc_act`, `mse`, `gptaq` and
`act_group_aware` live on `PreProcessorConfig`/`GPTQConfig`, so every method
config accepted them and the writer copied them into `quantize_config.json`.
`mse` is a three-field dataclass, and its fields belong to different consumers:

| Field | Consumer |
| --- | --- |
| `mse.norm`, `mse.grid_budget` | the GPTQ/QUU/RTN shrink grid (`Quantizer`, `qqq.py`) |
| `mse.clip_grid_budget` | the AWQ clip grid (`awq_processor.py`) |
| `desc_act` | GPTQ/QUU/RTN activation reordering; AWQ has none |
| `gptaq` | GPTQ only (`GPTQProcessor`) |
| `act_group_aware` | GPTQ/FOEM/GPTAQ calibration; QQU has none |

A non-default value for a field its method does not read is refused at
construction with the same "is not applied by the X quantizer" wording, for
both the top-level config and `dynamic` rules. The loader drops the claim from a
checkpoint written before the fix (top level, the `meta` copy and `dynamic`
rules), so those artifacts still load and re-save a config that matches the
tensors that were actually produced.

| Request | Result |
| --- | --- |
| `AWQConfig(desc_act=True)` | `ValueError`; AWQ has no activation reordering |
| `AWQConfig(mse=2.0)` | `ValueError`; only `clip_grid_budget` is read |
| `GGUFConfig(mse=2.0)`, `BitsAndBytesConfig(mse=2.0)` | `ValueError`; no MSE search |
| `QUUConfig(gptaq=...)` | `ValueError`; QQU does not run GPTAQ |
| `QUUConfig(act_group_aware=True)` | `ValueError`; QQU has no activation-group-aware calibration |
| `GPTQConfig(mse=2.0)`, `RTNConfig(mse=2.0)`, `QUUConfig(mse=2.0)` | applied |
| pre-fix checkpoint with one of these | loads; the claim is dropped with a warning |

- `tests/test_config_unapplied_options_5583.py` - construction rejection,
  per-module rules, load-path correction, and the RTN control that proves the
  MSE grid still changes packed weights where it is accepted.

## Where the rules live

`_UNAPPLIED_SMOOTHER_RULES` and `_UNAPPLIED_OPTION_RULES` in
`gptqmodel/quantization/config.py` hold the rules above, in raise order. `mse`
stays per component in `_ignored_mse_components`. Construction, `dynamic`
validation and checkpoint loading all read the same tables:

```mermaid
flowchart LR
    T1["_UNAPPLIED_SMOOTHER_RULES"] --> S["_unapplied_smoothers"]
    T2["_UNAPPLIED_OPTION_RULES"] --> O["_unapplied_options"]
    S --> V1["validate_smoother_support"]
    S --> V2["_validate_dynamic_smoothers"]
    S --> D1["_drop_unapplied_smoothers"]
    O --> V3["validate_applied_options"]
    O --> V4["_validate_dynamic_applied_options"]
    O --> D2["_drop_unapplied_options"]
    V1 --> R["ValueError for the first hit"]
    V2 --> R
    V3 --> R
    V4 --> R
    D1 --> W["drop every hit, warn once"]
    D2 --> W
    style R fill:#fee,stroke:#c33
    style W fill:#fff4ce,stroke:#b58c00
```

A `dynamic` rule's message names `dynamic['<pattern>'].<key>`. When a rule
drops a `fallback.smooth` it removes the whole `fallback` key. Checkpoint
loading treats a payload as weight-only if it has a `weight_only` marker or
targets RTN, GGUF, BitsAndBytes, FP8, NF12 or TT block-float.

Introduced for [#5302](https://github.com/ModelCloud/GPTQModel/issues/5302).
