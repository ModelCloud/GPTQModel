<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Norm-tuning teacher loading

`requantize(norm=NormConfig(teacher=...))` distills a quantized student's next-token
distribution from a dense teacher. A teacher path is a separate checkpoint:
its configuration, model family and code policy must be resolved independently
of the student's definition. Supplying an already loaded `nn.Module` bypasses
checkpoint discovery and retains caller ownership.

Introduced in [PR #4620](https://github.com/ModelCloud/GPTQModel/pull/4620).

## Selection and security

The former string path in `BaseQModel._requantize_norm` called
`AutoModelForCausalLM.from_pretrained` directly with the student's stored trust
flag. This both missed package-owned teacher implementations and allowed Hugging
Face to execute a teacher's `auto_map` without GPT-QModel's additional consent
gate. Even native teacher families could be replaced when trust was true.

| Mechanism | Before | Now |
| --- | --- | --- |
| Teacher configuration | Implicit HF discovery | `load_model_config` selects package-owned/native config |
| Teacher implementation | Always `AutoModelForCausalLM` | Teacher's package-owned `LocalModelLoader`; unsupported types raise |
| Native/package-owned trust | Raw student flag | `resolve_trust_remote_code` overrides to false |
| Unsupported model port | HF trust flag alone | Rejected before checkpoint Python; package-owned port required |
| Model load config | Read again implicitly | Selected config supplied explicitly |
| Placement | Student input-embedding device | Unchanged |
| Serving dtype | Student model dtype | Unchanged |
| Supplied module | Caller-owned teacher | Unchanged; no checkpoint lookup |

```mermaid
flowchart TD
    A["requantize(norm=NormConfig)"] --> B{"teacher is nn.Module?"}
    B -->|yes| T["Use caller-owned teacher unchanged"]
    B -->|no| C["resolve_trust_remote_code for teacher checkpoint"]
    C --> D["load_model_config with effective trust"]
    C -->|permission denied| X["Raise before checkpoint Python or norm updates"]
    D -->|invalid or ambiguous config| X
    D --> E["local_model_loader_for_config(selected config)"]
    E -->|package-owned| L["LocalModelLoader._load_source"]
    E -->|no local binding| X["Raise unsupported model port error"]
    L --> P["Load on CPU with selected config and student dtype"]
    P -->|missing or invalid payload| X
    P --> Q{"Combined with embedding quantization?"}
    Q -->|yes| R["Requantize embeddings after checkpoint load"]
    Q -->|no| S["Place teacher on student embedding device"]
    R --> S
    S --> T
    T --> U["tune_norm_params: update tagged student norms only"]
    U --> V["Release loader-owned teacher in finally"]
    V --> W["Publish tuned-module replacement prefixes after success"]
    classDef failure fill:#fdd,stroke:#b00;
    class X failure;
```

For package-owned and exact native teachers, checkpoint Python never overrides
the selected implementation, including when both consent flags are present.
Unsupported teacher model types are rejected before checkpoint configuration
Python can run. The teacher still requires a package-owned model port: there is
no `AutoModelForCausalLM` fallback and no implicit student-family fallback.

## Combined embedding and norm updates

When a request includes both operations and the teacher is a checkpoint
path, `BaseQModel.requantize` loads the teacher before the first embedding
replacement. The loaded teacher remains on CPU while embedding quantization
runs. `_requantize_norm` places it on the student's current embedding device
before tuning, and the combined request releases it on exit.

For supplied and loaded teachers, `BaseQModel.requantize` checks the output
width before starting embedding quantization when both heads declare it.
This catches incompatible vocabularies while the original endpoints and
packed state are intact. The tuner still checks the full shape of the logits
when it receives them, including for teachers without a declared output head.

| Event | Previous order | Current order |
| --- | --- | --- |
| Teacher configuration is readable | Replace embeddings, then try to load teacher weights | Load teacher weights on CPU, then replace embeddings |
| Teacher weight load fails | Cancel after the embedding was replaced | Raise with the original embeddings intact |
| Declared output widths differ | Replace embeddings before the logits check | Reject before embedding replacement |

```mermaid
flowchart LR
    A["BaseQModel.requantize resolves the teacher"] --> B{"Do both declared output widths exist and differ?"}
    B -->|Yes| E["Raise before embedding replacement"]
    B -->|No| C["Replace the requested embedding endpoints"]
    C --> D["Validate the emitted logits and tune the norms"]
    style E fill:#fee2e2,stroke:#dc2626
```

## Retry and ownership

```mermaid
stateDiagram-v2
    [*] --> ValidateStudent
    ValidateStudent --> PrepareBatches: valid runtime and selected norm tags
    PrepareBatches --> ResolveTeacher
    ResolveTeacher --> Rejected: denied policy or missing payload
    Rejected --> ResolveTeacher: caller repairs source or changes explicit consent
    ResolveTeacher --> Tune: owned, native or explicitly authorized remote teacher
    Tune --> ReleaseTeacher: success or tuning exception
    ReleaseTeacher --> PublishPrefixes: tuning succeeded
    ReleaseTeacher --> Failed: tuning raised
    PublishPrefixes --> [*]
    Failed --> [*]
```

Teacher-loading failure does not update student norms or publish new replacement
prefixes. A later attempt reads the current permission gate again, including
after an authorized remote module was cached by Hugging Face. Supplied modules
are not reloaded, moved, cast or deleted; the tuner restores their original
training mode and does not modify teacher weights or gradient flags. This does
not add a general rollback guarantee after an optimizer step has succeeded.

## Preparing the scheduled calibration batches

`tune_norm_params` draws its schedule from the configured seed and number
of steps. It snapshots each distinct batch in that schedule before the first
teacher or student forward. Repeated visits reuse the same snapshot and the
clones make caller-provided inference tensors safe for autograd.

```mermaid
flowchart TD
    A["Draw schedule using NormConfig.seed and steps"] --> B["Clone each distinct selected batch"]
    B --> C["Replay batches in the scheduled order"]
    C --> D["Release snapshots when tuning returns"]
```

Previously the tuner cloned every prepared batch before drawing any batch.

## Teacher target reuse during tuning

`tune_norm_params` can retain detached FP32 log probabilities for multiple
immutable calibration batches. A separate package-native teacher is eligible.
The least recently used targets are evicted as needed to keep their aggregate
payload within 16 MiB on the student's device. External teachers and oversized
targets continue to run on each visit.

| Selection | Previous one-entry cache | Current byte-bounded cache |
| --- | --- | --- |
| Repeat of the last batch | Reuse exact target | Reuse exact target |
| Nonconsecutive revisit | Rerun the teacher | Reuse while retained |
| Oversized target or external teacher | Run teacher | Run teacher |

```mermaid
flowchart TD
    A["tune_norm_params samples a batch"] --> B{"Target cached under batch index?"}
    B -->|Yes| E["Update recency and compute student KL"]
    B -->|No| C["Run teacher"]
    C --> D{"Native teacher and target fits the byte budget?"}
    D -->|Yes| F["Evict oldest entries as needed and retain target"]
    F --> E
    D -->|No| E
```

## Executable evidence

`tests/test_norm_teacher_loading.py` creates a real tiny Qwen3 student, quantizes
all seven decoder projections through the Torch GPTQ-v2 backend, and reloads its
safetensors checkpoint before using public `requantize(norm=...)` calls.

| Regression | Contract |
| --- | --- |
| `test_public_norm_teacher_uses_own_config_and_matches_supplied_dense_teacher` | Actual InternLM/package and GPT-2/native teachers, hostile maps, all six trust/bypass combinations; exact student state matches directly supplied dense teacher |
| `test_teacher_requested_bfloat16_device_and_supplied_module_control` | BF16 loading on CPU; supplied FP32 teacher remains caller-owned and unchanged |
| `test_teacher_missing_payload_failure_leaves_student_unchanged_and_retries` | Missing owned-teacher payload is transactional; repaired source really tunes |
| `test_unknown_teacher_rejects_unsupported_model_port` | Unsupported teacher model types fail closed for every trust/bypass combination without executing checkpoint code |
| `test_unknown_teacher_rejection_is_repeatable_and_preserves_student` | Repeated rejection keeps student state and replacement prefixes unchanged across permission changes |

Before the fix: **14 failed, 8 passed in 27.96 seconds**. Failures included actual
test checkpoint Python execution without the bypass, hostile native model-code
selection, and inability to load the package-owned teacher with trust disabled.
After the fix: **22 passed, no skips in 23.52 seconds**.

The combined norm/config/guards/requantization/review, local-loader, InternLM
and trust-isolation suite passed **269 tests**, with **105 CUDA-unavailable
skips** and **6 explicitly deselected baseline failures**, in **22.77 seconds**.
Those six `test_norm_lifecycle.py` fresh-quantization cases fail their assertion
that a model contains meta/inference tensors **before teacher loading**. A clean
unchanged `0fdfd2396646a129f165822e66fc7c5ecec90cc0` worktree independently
reproduced all six in 5.89 seconds; that complete run was not green. Parent
integration traced the stale assumption to `ModuleLooper.loop`'s successful
completion at `gptqmodel/looper/module_looper.py:2069-2078`: it restores disk
offload, materializes remaining meta tensors and repairs inference version
counters before returning. The lifecycle test now requires this materialized
state and continues through real embedding/norm tuning and exact packed-state
save/reload. `test_norm_requant.py` still injects real meta/inference tensors
and requires their rejection before teacher loading. With the corrected
lifecycle expectation, the integrated lifecycle/guards/teacher batch passes
**44 tests, no skips, in 13.70 seconds**; no production norm-tuning code changed
for that correction.

```sh
PYTHON_GIL=0 python -m pytest -q tests/test_norm_teacher_loading.py \
  --disable-warnings --tb=short

PYTHON_GIL=0 python -m pytest -q -ra \
  tests/test_norm_teacher_loading.py tests/test_norm_config.py \
  tests/test_norm_guards.py tests/test_norm_requant.py \
  tests/test_norm_lifecycle.py tests/test_norm_review_regressions.py \
  tests/test_local_model_loading.py tests/test_internlm_local_port.py \
  tests/test_trust_remote_code_isolation.py \
  -k 'not test_fresh_quantization_and_embedding_requantization_tuning_lifecycle' \
  --disable-warnings --tb=short
```

Measured on Python 3.14.6 free-threaded, Transformers 5.23.0, Torch 2.15.0 CPU,
and released Tokenicer 0.0.17. Torch eager autograd and packed storage are tested;
compilation is disabled in the test harness. No GPU, multi-device placement,
threaded PyTorch, large trained-checkpoint or model-quality qualification is
claimed. Existing norm lifecycle tests separately cover persistence. No shared
quantization algorithm, norm optimizer or model registry fixture is changed.

## Attended-token distillation

`_TokenKLDivergence` measures the forward KL from the existing FP32
log-probabilities. Its backward subtracts the two normalized probability
vectors directly, so identical teacher and student logits give an exact
zero gradient. Masked positions contribute zero divergence and zero logit
gradient. A teacher can therefore leave their logits undefined.

| Situation | Previous behavior | Current behavior |
| --- | --- | --- |
| Identical logits | Log-softmax backward could leave a rounding residual | Exact zero gradient |
| Undefined teacher values at padding | Nonfinite terms could poison the attended update | Padding contributes zero |
| Distinct finite attended logits | KL and log-softmax chain rule | Same KL with the analytical probability difference |

```mermaid
flowchart TD
    A["Read matching teacher/student logit geometry"] --> B["_TokenKLDivergence computes FP32 KL"]
    B --> C["Zero masked token losses"]
    C --> D["Backward takes the probability difference"]
    D --> E["Zero masked logit gradients and restore the logit dtype"]
```

## Norm gain probe measurements

`_probe_gain_offset` evaluates two candidate gains on a private norm copy.
Both forwards contribute finite flags and maximum errors for the plain and
offset hypotheses. These measurements stay on the device until both
forwards finish, then one transfer supplies the existing host tolerance test.

| Measurement | Previous host reads | Current host reads |
| --- | ---: | ---: |
| Finite flags and hypothesis errors from the two forwards | 8 | 1 |
| Weight validity and regularization scale outside those measurements | 2 | 2 |

```mermaid
flowchart LR
    A["_probe_gain_offset evaluates two private norm gains"] --> B["Collect flags and maximum errors on device"]
    B --> C["Read the measurements together"]
    C --> D{"Is exactly one hypothesis finite and within tolerance?"}
    D -->|Yes| E["Return its gain offset"]
    D -->|No| F["Reject the unsupported probe result"]
    style F fill:#fee2e2,stroke:#dc2626
```

## Bounded distillation scratch

The teacher target and the per-token KL loss both scale with
`tokens * vocabulary`. `_log_softmax_fp32` and `_TokenKLDivergence` process
token rows in chunks whose two FP32 planes stay within a 16 MiB budget
(`_NORM_SCRATCH_BYTES`); contiguous inputs use zero-copy views and strided
inputs gather bounded rows. The KL forward saves the original student logits
and teacher target instead of derived full planes, and backward recomputes the
probability difference per chunk into the single required gradient plane.

| Surface | Previous flow | Current flow |
| --- | --- | --- |
| Teacher target | Full `float()` plane beside the full `log_softmax` output | Required FP32 target plus bounded cast/log-softmax chunks |
| KL forward | Full student log-probs, teacher probs and subtraction temporary | Two bounded FP32 chunk planes |
| KL saved state | Full FP32 student log-probs and teacher probs | Original logits and retained target |
| KL backward | Full FP32 gradient before the dtype cast | Chunk recomputation written into one cast plane |
| Numerics | Full-plane reference | Bitwise identical on CPU and CUDA, contiguous and strided |

The teacher-target cache and its 16 MiB bound are unchanged, and no scratch
survives the tuning call. See
[norm-tuning distillation scratch](kernel-scratch-lifecycle.md#norm-tuning-distillation-scratch)
for the before/after flowcharts, measurements and regression evidence.

## Gradient validation during norm tuning

The optimizer proceeds only when every selected parameter has a gradient and
all accumulated gradients are finite. The tuner keeps the checks on each
master parameter's device until it needs the step decision.

| Stage | Previous flow | Current flow |
| --- | --- | --- |
| Combine student and regularization gradients | Add each gradient and read its finite flag on the host | Add each gradient and retain its finite flag on the parameter device |
| Decide whether to update | Use the scalar decisions already read | Reduce flags on each device and read one scalar per device |
| Invalid gradient | Skip the entire step | Skip the entire step |

```mermaid
flowchart TD
    A["tune_norm_params accumulates gradients into FP32 masters"] --> B{"Any selected gradient missing?"}
    B -->|Yes| E["Skip optimizer step"]
    B -->|No| C["Reduce finite flags per device"]
    C --> D{"All device flags finite?"}
    D -->|Yes| F["Run Adam and copy master values"]
    D -->|No| E
    style E fill:#fee2e2,stroke:#dc2626
```

## Calibration input placement during norm tuning

The student forward and the loss use the same device copy of the attention
mask. On a target-cache miss, a separate native teacher on the student's device
also reads the staged calibration input. A teacher on a different device or a
non-native teacher still receives inputs through its own placement path.

| Consumer | Previous placement | Current placement |
| --- | --- | --- |
| Student forward and loss | Copy the attention mask separately for both consumers | Use one device copy and convert it to FP32 for the loss |
| Native teacher on the student device | Stage input IDs and the mask separately on a target miss | Share the device inputs on a target miss |

```mermaid
flowchart TD
    A["tune_norm_params selects a calibration batch"] --> B{"Target miss with a separate native teacher on the student device?"}
    B -->|Yes| C["Stage IDs and mask for the teacher and student"]
    B -->|No| D["Run the teacher through its own placement only if needed"]
    C --> E["Use one student mask for forward and loss"]
    D --> E
```
