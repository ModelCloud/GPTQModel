<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Matched solver/format planning and CPU execution

GPT-QModel separates **how weights are optimized** (`solver`) from **what is
stored** (`format`). This first model lifecycle qualifies native dense Qwen2
with GPTQ → MXFP4 on CPU. It is a correctness implementation, not a native
MXFP4 hardware kernel or an unrestricted solver/format compatibility promise.
The existing method-based API and `GPTQModel.export` remain unchanged.

## Public API

```python
import torch
from gptqmodel import CalibrationConfig, GPTQModel, MatchedQuantizeConfig, Matcher, QuantizeConfig
from gptqmodel import formats, solvers

text = ("The capital of France is Paris. Science and mathematics explain the "
        "natural world. Good software tests verify every important result. ")
calibration = [text * 12 for _ in range(16)]

model = GPTQModel.load(
    "Qwen/Qwen2.5-0.5B-Instruct",
    device="cpu", dtype=torch.float32, attn_implementation="eager",
)
config = [
    MatchedQuantizeConfig(
        matcher=Matcher.attention(projections=("q", "k", "v")),
        solver=solvers.GPTQ(damp_percent=0.01),
        format=formats.MXFP4(),
    ),
    MatchedQuantizeConfig(
        matcher=Matcher.glob("model.layers.*.mlp.*"),
        solver=solvers.GPTQ(damp_percent=0.02, desc_act=True),
        format=formats.MXFP4(),
    ),
]

# Optional preview: prints every module/configuration and all rejection reasons.
plan = model.plan(config=config)
assert plan.success  # bool(plan) has the same meaning

# quantize() ALWAYS builds/prints a fresh plan before consuming calibration.
model.quantize(
    CalibrationConfig(dataset=calibration, exclude_attention_sinks=True),
    config=config,
)
model.save("qwen-mxfp4")
restored = GPTQModel.load("qwen-mxfp4", device="cpu")
```

Pass an unbound `CalibrationConfig`, not a bare dataset or old calibration
keywords. Its `dataset` uses the shared model-owned preparation: text, token
rows, mappings/columns, tensors and generators are normalized, filtered,
optionally concatenated and sorted before replay. The defaults are
`sort="desc"` and `min_length=10` (rows with at most ten attended tokens are
dropped); use `sort=None` for caller order and `min_length=0` for short fixtures.
The CPU runner requires `batch_size=1` and at least two tokens per prepared row.
Adapter calibration is not qualified and is rejected before consuming data.
An explicit `tokenizer=` becomes the model tokenizer through Tokenicer, as in
the existing quantization path, and is also used by save/load and generation.

`CalibrationConfig.exclude_attention_sinks=True` uses the existing policy:
every attended tokenizer
BOS token is excluded from statistics, including interior document boundaries.
The forward attention mask and tokens stay unchanged. The runner reports the
excluded count and retained sample counts. With a BOS-less tokenizer such as
Qwen2.5, the policy deliberately removes nothing; it does **not** detect or
exclude non-BOS positional sinks. All-statistics-excluded input fails before
replay or weight mutation.

A scalar, unmatched config targets **all declared eligible linears**:

```python
model.quantize(CalibrationConfig(dataset=calibration), config=QuantizeConfig(
    solver=solvers.GPTQ(), format=formats.MXFP4(),
))
```

Choose one quantization call on a dense source model; do not run the alternatives
sequentially. Pass solver/format config to `quantize`, not to `load`.
Legacy `QuantizeConfig(bits=4, group_size=128, ...)` still uses the old factory.
Choose source precision with `load(dtype=...)`, not a whole-model `.to(dtype)`
cast: native nonpersistent rotary buffers must remain FP32 for reconstruction
on reload. Planning and saving reject altered buffer precision.

## Planning contract

`MatchedQuantizeConfig` inherits `QuantizeConfig` and adds only `matcher`.
Lists require matched configs. `Matcher.glob`, `Matcher.regex`,
`Matcher.attention`, and `Matcher.moe_experts` select **declared eligible
modules**, not arbitrary descendants. Semantic matching uses `module_plan()`
roles and expert metadata. Attention excludes the output projection unless
`"o"` is requested. An unqualified expert lifecycle is rejected even if its
selector resolves successfully.

| Condition | Outcome |
| --- | --- |
| Disjoint matches | Independent complete solver/format policy per module |
| Unmatched module | Original dense weight remains unchanged |
| Empty match, overlap, bad 32-column geometry | Failed plan; no calibration or weight mutation |
| Unsupported solver, format, model, or device | Failed plan with specific reasons |
| Remote code, fusion, lazy source, already/partly quantized | Rejected before replay |
| Bare datasets or old calibration keywords | Rejected; use `CalibrationConfig(dataset=...)` |
| Unsupported `quantize`/calibration options | Rejected after printing the plan, before calibration |
| Invalid calibration | Error before weight replacement; capture hooks removed |
| Numerical error after replacement begins | Model marked incomplete; retry/save rejected; reload dense source |

Plans contain independent snapshots of resolved configs, not shared mutable
execution state. A plan validates structural/lifecycle compatibility; it cannot
guarantee good calibration, finite future activations, or quantization quality.
Qualification is declared on each concrete definition, not inherited by aliases.
`solvers.AWQ()` and `formats.MXFP8()` can describe a request but **do not have a
qualified model lifecycle yet**. Their CPU mathematical proofs are separate.

## Execution and tensor ownership

```mermaid
flowchart TD
    A["BaseQModel.quantize: validate unbound CalibrationConfig"] --> B["BaseQModel.plan: resolve_plan"]
    A -->|invalid API| X["Fail before weight mutation"]
    B --> C["ModulePlan roles and declared paths"]
    C --> D{"Solver/format/model lifecycle supported?"}
    D -->|no| X
    D -->|yes| E["Print all assignments; validate call options"]
    E -->|unsupported options| X
    E -->|valid| P["CalibrationConfig.bind: model.prepare_dataset"]
    P --> Q["Normalize, filter, concatenate, sort and batch"]
    Q -->|invalid data| X
    Q -->|valid| R["Separate statistic masks from forward masks"]
    R -->|no retained statistics| X
    R -->|valid| F["quantize_model: capture first decoder inputs"]
    F --> G["Replay stage group; Hessian.capture excludes padding and configured BOS rows"]
    G --> H["solve_gptq_hessian: legal E2M1 on stored E8M0 scales"]
    H --> I["MXFP4Linear: packed bytes and scale bytes only"]
    I --> J["Replay updated layer; propagate hidden states"]
    J -->|next group/layer| G
    J -->|complete| K["BaseQModel.save: save_checkpoint"]
    G -->|failure| Y["Remove hooks; incomplete model cannot retry/save"]
    K --> L["Staging: safetensors shards and solution manifest"]
    L -->|publish| M["GPTQModel.load: load_checkpoint"]
    M --> N["Validate schema/layout/dtypes; reconstruct packed modules"]
    N --> O["Forward with bounded temporary decode; no dense cache"]
    classDef failure fill:#fee,stroke:#c22
    class X,Y failure
```

| Boundary | Existing path | New explicit `config=` path |
| --- | --- | --- |
| Configuration | `QuantizeConfigMeta.__call__` routes method/format to legacy classes | Typed solver/format with optional inherited matcher |
| Admission | `BaseQModel.quantize` selects a method processor | `BaseQModel.plan` resolves assignments and fails closed |
| Calibration | Bound `CalibrationConfig` through the shared model preparer | Same preparation and BOS-sink policy; only batch size 1, no adapters |
| Execution | `ModuleLooper` with existing processor contracts | `quantize_model` CPU-only qualified replay adapter |
| Save | Existing `BaseQModel.save`/writer dispatch | `save_checkpoint` publishes representation plus per-module provenance |
| Load | Existing `GPTQModel.load`/loader dispatch | Versioned `solver_format` manifest reconstructs packed CPU modules |

The previous matched prototype took a raw dataset and bypassed sorting,
minimum-length filtering and concatenation. It now follows the public
[CalibrationConfig contract](calibration-config.md); `config=` still selects
solver/format targets independently of the calibration policy.

The new runner is intentionally bounded rather than pretending the legacy
method-homogeneous looper can already execute arbitrary mixed solutions.
It reuses the definition's stage groups. Q/K/V and gate/up share captured
inputs; downstream projections are replayed after upstream replacement.
It retains one Hessian per active group, not one for the whole model. GPTQ uses
FP64 Cholesky/error feedback with blocked trailing updates; activation ordering
does not regroup physical MXFP4 blocks. Scales are fixed to the stored E8M0
grid before solving. This is not globally optimal scale/code optimization.

Persistent MXFP4 storage is row-major low-nibble-first E2M1 bytes and one E8M0
scale byte per 32 weights: **4.25 bits per weight**, excluding bias. Forward
decodes at most 128 output rows at a time into operation-local scratch; no
dense/unpacked tensor remains attached to the module after forward. CPU
FP16/BF16/FP32 inputs accumulate in FP32; FP64 inputs accumulate in FP64.
This canonical layout is not a vendor-swizzled GPU layout.

Checkpoints use safetensors only. Every shard carries the version and resolved
module manifest; JSON config carries the same manifest. The loader validates
their agreement, geometry, dtype, and scale codes, installs packed modules
before assigning weights, restores tied embeddings, and rejects missing or
unexpected state. Saving requires a new/empty directory and stages the complete
artifact before publication. An I/O failure does not overwrite an old checkpoint.
The matcher is recipe metadata, not part of the encoded weight format.

## Validation

```bash
python -m pytest tests/test_matched_quantize_config.py tests/test_calibration_config.py tests/test_calibration_attention_sinks.py tests/test_mxfp4_solver_kernel.py -q -ra
python -m scripts.validate_matched_mxfp4 --output /path/to/new-validation-directory --exclude-attention-sinks
```

The model script uses Qwen2.5-0.5B-Instruct in FP32 on CPU, all 168 decoder
projections, 16×128 WikiText-2 training tokens for calibration and 8×128 test
tokens for held-out next-token loss. It checks finite logits, generation,
packed state hashes, and exact logits/generation after public save/load.
The tiny real-Qwen2 tests additionally cover repeated save/load, mixed GPTQ
settings, unmatched state preservation, padded SDPA replay, failure cleanup,
and configuration snapshot isolation. Calibration API tests cover shared
filtering/sort/concatenation, five dataset representations including one-shot
generators, BOS separators and padded tails, tokenizer override/save/reload,
and caller-owned configuration reuse. Independent scalar decoding and fresh
normal-equation solves establish the codec/kernel/blocked solver oracles.

Observed with Torch 2.15.0, Transformers 5.22.2, Python 3.12, four CPU threads:

| Measurement | Result |
| --- | ---: |
| Decoder projections solved | 168 |
| Quantization time | 227.8 seconds |
| Held-out next-token perplexity, dense FP32 | 30.108 |
| Held-out next-token perplexity, GPTQ → MXFP4 | 37.806 |
| Dense/quantized argmax agreement | 76.07% |
| Packed target weights and scales | 190,095,360 bytes |
| Full safetensors checkpoint (including dense embeddings) | 735,084,816 bytes |
| Peak process RSS | 4,206,080 KiB |
| Reload packed/dense state and logits | Exact |
| Reload greedy generated token IDs | Exact |

The public `CalibrationConfig` migration was revalidated with the same corpus
windows and sink option enabled. All 458 checkpoint tensors, held-out logit
hashes, generation and perplexity match the pre-migration run exactly;
save/load/re-save checks still pass. The shared preparation removes no rows
from these equal-length 128-token samples, and the BOS-less tokenizer still
excludes zero sink rows. This rerun took 242.3 seconds for quantization;
the table above retains the initial measurements.

Loss covers 1,016 next-token predictions with context reset per 128-token row;
the perplexity increase is real, not claimed accuracy parity. These figures are
not comparable to full-corpus WikiText benchmarks with different context lengths.
The generated smoke sample began “The capital of France is Paris”; its subsequent
population claim was inaccurate, so fluent output is not treated as quality proof.

This bounded evaluation is a lifecycle/quality smoke test, not full WikiText
perplexity, lm-eval qualification, native GPU performance, arbitrary model/MoE
support, activation quantization, or free-threaded PyTorch qualification.

### Quality diagnosis and attention sinks

Controls use the same FP32 source, target projections, 2,048 calibration tokens,
and 1,016 held-out next-token predictions as above. These are small, contiguous
WikiText windows, not representative calibration or a full-corpus benchmark.

| Control | Held-out perplexity |
| --- | ---: |
| Dense source | 30.10793 |
| RTN, existing conservative E8M0 scales | 37.93984 |
| GPTQ, existing scales | 37.80622 |
| GPTQ, existing BOS-sink exclusion enabled | 37.80622 |
| GPTQ, diagnostic first-position statistics exclusion | 38.03082 |
| RTN, per-block weight-MSE scale search | 36.37713 |

The independent normal-equation tests validate the GPTQ update on a fixed
nonuniform grid; this experiment does **not** establish a useful LLM-quality
advantage over RTN. The current solver fixes the scales before error feedback.
The scale-search control tries E8M0 exponent offsets `-2, -1, 0, +1` around
the existing scale and chooses each block's lowest squared weight error. It
changes 3,099,369 of 11,182,080 scale blocks and reduces total squared weight
error from 2,079.09 to 1,856.30. This is a diagnostic RTN control, not a newly
qualified public solver configuration. Better scales help in this sample;
their integration into solver-owned optimization remains future work.

Qwen2.5's tokenizer has no BOS. Its model-config BOS ID also occurs zero times
in these calibration rows. Enabling the existing calibration option therefore
excludes **zero** rows and reproduces the original quantized logits exactly,
including save/load/re-save. It must not be described as successful removal of
all attention sinks.

Native attention and activation inspection of four calibration windows finds
strong **non-BOS positional** sinks: the first token contributes approximately
99.74% and 99.30% of input squared energy in decoder layers 2 and 3's
`mlp.down_proj` (zero-based layers; mean of the four per-window fractions).
However, the separate diagnostic run excluding the first statistic row of
every window, while retaining all tokens in forward attention, keeps 2,032
rows and slightly **worsens** perplexity. Strong activation energy alone does
not justify changing the BOS-only policy to drop every first text token.

Thus the observed increase is not evidence that GPTQ cannot solve MXFP4.
MXFP4 representation error, a conservative fixed-scale recipe, and limited
calibration are distinct concerns. This experiment isolates a scale recipe
limitation and finds no improvement from blanket positional exclusion; it does
not prove an optimal recipe or universal attention-sink policy.
