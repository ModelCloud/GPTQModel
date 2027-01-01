# OSTQuant weight quantization

OSTQuant learns an equivalent parameterization of the decoder — a global
residual rotation, per-KV-head value/output rotations, and diagonal scalings —
and fuses it into the source weights before the ordinary GPTQ weight solve.
The exported checkpoint is an ordinary GPTQ W4A16 checkpoint, so it loads on
every GPTQ kernel and needs no new runtime code.

- Paper: [OstQuant: Refining Large Language Model Quantization with Orthogonal
  and Scaling Transformations for Better Distribution
  Fitting](https://arxiv.org/abs/2501.13987), Xing Hu, Yuan Cheng, Dawei Yang,
  Zukang Xu, Zhihang Yuan, Jiangyong Yu, Chen Xu, Zhe Jiang, and Sifan Zhou
  (ICLR 2025).
- Reference implementation:
  [BrotherHappy/OSTQuant](https://github.com/BrotherHappy/OSTQuant)
  (Apache-2.0).
- GPT-QModel implementation: `gptqmodel/quantization/ost/`. This is a
  clean-room implementation from the paper's algorithm; no reference code is
  copied.

> **Defaults matter here.** `OstQuantConfig()` quantizes per-channel
> (`group_size=-1`), the paper's W4A16 setting and the configuration with the
> measured gain over plain GPTQ. Grouped weights (for example
> `group_size=128`) are still supported, but must be requested explicitly; on
> small models they can match or underperform plain GPTQ.
> `OstQuantConfig(group_size=128)` logs a warning to that effect.

## Scope

This implementation is the paper's **W4A16 weight-only** stage: the learned
transformations change the weight distribution that GPTQ sees, but activations
and the KV cache stay at their original precision. The paper's W4A4KV4 results
combine these transformations with activation and KV-cache quantizers that this
repository does not have for this method, so `OstQuantConfig` rejects
`activation` instead of silently producing a different pipeline.

Supported decoder layouts are the plain Llama/Qwen2 family:

- an `x * w` RMSNorm before attention and before the MLP,
- separate `q_proj`/`k_proj`/`v_proj`/`o_proj` and
  `gate_proj`/`up_proj`/`down_proj` projections,
- a residual stream that the embedding writes and the LM head reads.

`LlamaQModel` and `Qwen2QModel` declare `supports_ost`, and the gate is
per-model-type (never inherited), the same convention as `supports_rotation`.
Other model types are rejected before any weight is touched.

## Transformations

All transforms are exact equivalences in real arithmetic. The student forward
uses the effective weights below; fusion writes the same values back into the
model.

| Parameter | Shape | Role |
| --- | --- | --- |
| `R_res` | `[hidden, hidden]` | global residual-stream rotation |
| `R_ov` | `[kv_heads, head_dim, head_dim]` | per-KV-head value/output rotation |
| `S_norm_qkv` | `[hidden]` | input-norm / QKV channel scaling |
| `S_norm_upgate` | `[hidden]` | post-attention norm / MLP channel scaling |
| `S_qk` | `[kv_heads * (head_dim / 2)]` | one scale per Q/K rotary pair |
| `S_ov` | `[kv_heads * head_dim]` | per-V/O channel scaling |
| `S_up_down` | `[intermediate]` | up/down channel scaling |

GPT-QModel repeats each `S_qk` scale across the two channels mixed by RoPE,
which lets the reciprocal query and key scales cancel across token positions.

For one decoder layer, with the input and post-attention norm gains folded into
the projections:

```text
q     = diag(1 / S_qk)      @ (W_q * w_in)    @ R_res @ diag(S_norm_qkv)
k     = diag(S_qk)          @ (W_k * w_in)    @ R_res @ diag(S_norm_qkv)
v     = blockdiag(R_ov^T)   @ diag(1 / S_ov)  @ (W_v * w_in) @ R_res @ diag(S_norm_qkv)
o     = R_res^T             @ (W_o * S_ov)    @ blockdiag(R_ov)
up    = diag(1 / S_up_down) @ (W_up * w_post) @ R_res @ diag(S_norm_upgate)
gate  =                       (W_gate * w_post) @ R_res @ diag(S_norm_upgate)
down  = R_res^T             @ (W_down * S_up_down)
embed = W_embed @ R_res
head  = (W_lm * w_final) @ R_res
```

The fused model keeps the same function by moving the inverse scalings into the
norms:

```text
input_layernorm.weight       = 1 / S_norm_qkv
post_attn_layernorm.weight = 1 / S_norm_upgate
final_norm.weight            = 1
```

Biases follow their projections: `b_q / S_qk`, `b_k * S_qk`, `b_v / S_ov`
then `@ R_ov` per head, `b_o @ R_res`, `b_up / S_up_down`, `b_gate`
unchanged, and `b_down @ R_res`.

The paper also learns a smooth-SiLU `S_up_gate` and an online Hadamard
`R_qk`. Both are omitted here: `S_up_gate` would require a persistent
smooth-SiLU in the checkpoint and break standard GPTQ compatibility, and the
online Hadamard needs a runtime kernel that GPT-QModel does not have for GPTQ
W4A16. The remaining transforms are checkpoint-compatible.

## Initialization

Orthogonal parameters start from Weight Outlier Minimization Initialization
(WOMI):

1. Compute the mean across the rows of `q_proj`, `k_proj`, `v_proj`, `up_proj` and `gate_proj`.
2. Accumulate their centered row covariance one projection at a time in FP32, then compute its eigendecomposition.
3. Multiply the eigenvector matrix by a random orthogonal matrix — a normalized
   Hadamard matrix when the width has an exact factor, otherwise a signed QR of
   a Gaussian matrix. The random factor prevents the transform from aligning
   with a single fixed basis.

`R_ov` is initialized per KV head from the columns of `o_proj` that belong to
that head, so the value/output rotation starts from the output-side outlier
directions. All diagonal scalings start at one.

The initialization is deterministic for a given `ost_seed`.

## KL-Top training

The teacher is the unmodified model; the student is the same model evaluated
through `torch.func.functional_call` with the effective weights. Only the
transform parameters receive gradients. The loss is the KL divergence between
the teacher's top-k distribution and the student's distribution over the same
classes:

- the teacher's `top_k` (default 1000) indices are selected,
- both distributions are renormalized over that subset,
- padding positions are masked, and the KL computation is chunked over token
  positions so the top-k tensors for a long row are not materialized at once,
- the student fake-quantizes its weights with GPTQ's symmetric per-group
  grid and a straight-through gradient. When `mse > 0`, both stages use the
  same shrink search. GPTQ fits its groups on the weights available during
  the solve, including any preceding Hessian error feedback.

The default schedule is 150 steps with a cosine learning-rate decay. The
orthogonal parameters use Riemannian Adam: the gradient is projected onto the
Stiefel tangent space. Each matrix has one second moment based on its tangent
gradient norm. The step uses a sign-canonicalized QR retraction, and the first
moment is projected onto the new tangent space. The diagonal scalings use
ordinary Adam.

Each decoder layer runs inside an activation-checkpointed call that computes
and injects its effective weights only for that layer. Training therefore
holds the teacher weights, the embedding/head overrides, and one layer's
effective weights and intermediates instead of a full second model.

## MSE shrink grid

The reference's `w_clip` is the GPTQ MSE shrink-grid search. `mse` reaches
both stages, and both call the same candidate builder and selector:

| Stage | Entry point | Grid |
| --- | --- | --- |
| Training | `effective_parameters(fake_quant=True)` -> `fake_quantize_weight` | shared shrink grid |
| Solve | `Quantizer.fit_weight` | shared shrink grid |

```mermaid
flowchart TD
    C["OstQuantConfig.mse"] --> S["build_ost_state"]
    C --> Q["GPTQ Quantizer"]
    S --> F["fake_quantize_weight"]
    Q --> V["Quantizer.fit_weight"]
    F --> B["_fake_quant_groups"]
    B --> H["shared shrink-grid candidates"]
    V --> H
    H --> G["one scale/zero grid per group"]
```

| Path | Before | After |
| --- | --- | --- |
| Training fake quantizer | plain grid with `mse=0` | shared shrink search on batches of groups at their actual widths |
| Final GPTQ solve | plain grid | configured shrink grid |

`mse=0` bypasses the search in both paths. `mse.grid_budget` sets the search
workspace target. The training path batches complete groups to fit that
target and fits a short final group at its actual width. The workspace holds
at least one group and one candidate, even with a smaller budget.

## Gradient accumulation and micro-batches

The reference recipe optimizes with a global batch of 8 calibration rows.
Running all 8 rows as one forward is what exceeds device memory at 2048 tokens
per row, so the stage decouples the optimizer batch from the forward batch:

- `ost_batch_size` (default `8`) is the number of calibration rows that
  contribute to one optimizer step.
- `ost_micro_batch_size` (default `1`) is the number of rows in one
  forward/backward micro-batch. It must not exceed `ost_batch_size`.

OSTQuant regroups rows from the prepared calibration batches independently of
`CalibrationConfig.batch_size`. It trims each row to its attention-mask extent
and pads it to the micro-batch width.
Explicit position IDs follow their tokens through both operations. Implicit
positions start at zero and advance only on valid tokens, matching GPTQ input
capture even when the attention mask contains interior gaps.
Each micro-batch contributes a token-weighted KL term. For example,
`ost_batch_size=8` with `ost_micro_batch_size=3` runs micro-batches of 3, 3 and 2
rows. The row stream skips empty and fully masked rows and cycles a small
corpus to fill each step. A sweep with no usable tokens raises an error.

Raising `ost_micro_batch_size` increases throughput; lowering it reduces peak
memory. The default micro-batch of one row keeps each forward at the previous
single-row calibration width, so an 8-row optimizer batch no longer requires 8
full-length rows resident at once.

### Teacher top-k cache

OSTQuant can reuse a frozen teacher's per-row top-k across optimizer steps.
Caching requires single-row micro-batches and fixed RoPE. Larger
micro-batches retain their full teacher forwards because batch shape and
padding can change logits. Dynamic RoPE and LongRoPE also retain teacher
forwards because their frequencies can depend on the sequence length or prior
forwards. The student runs forward and backward for every draw.

- `ost_teacher_cache` defaults to `"auto"`. Use `"cpu"` or `"device"` to select
  placement explicitly, or `"none"` to disable caching.
- `"auto"` limits host cache tensors to `ost_teacher_cache_max_mb` (default
  `2048`). It estimates their size using the longest rows the schedule could
  draw and checks each insertion using the teacher's actual logit dtype.
  If either check exceeds the budget, training continues with teacher forwards.
- The cache stores up to `ost_kl_top` values and int32 indices per valid token.
  Values retain the teacher logit dtype. The lower class index wins ties
  in both cached and uncached KL-Top.
- Valid-token counts are computed once per calibration row before training.

The cache lives only during calibration. `ost_steps=0` skips cache creation.

```mermaid
flowchart TD
    A["Prepared calibration batches"] --> B["Row stream: trim to mask, seeded order"]
    B --> V{"Any usable rows in the sweep?"}
    V -- no --> R["Raise a calibration error"]
    V -- yes --> C["Gather ost_batch_size rows"]
    C --> D["Take up to ost_micro_batch_size rows"]
    D --> P{"Teacher cache enabled?"}
    P -- no --> N["Teacher forward for the full micro-batch"]
    P -- yes --> T{"Cached top-k for this row?"}
    T -- yes --> K["Reuse cached top-k"]
    T -- no --> U["Run teacher for this row"]
    U --> M{"Cache entry fits policy?"}
    M -- yes --> S["Store per-row top-k"]
    M -- no --> X["Clear and disable cache"]
    N --> E["Student forward, KL-Top loss"]
    K --> E
    S --> E
    X --> E
    E --> F["Scale by valid tokens / batch valid tokens"]
    F --> G["Backward: accumulate transform gradients"]
    G --> H{"More micro-batches?"}
    H -- yes --> D
    H -- no --> I["Optimizer step"]
    I --> J{"More steps?"}
    J -- yes --> C
    J -- no --> L["Fuse transforms"]
```

| Area | Before | After |
| --- | --- | --- |
| Optimizer batch | One prepared calibration batch per step, so the effective batch followed `CalibrationConfig.batch_size` | `ost_batch_size` rows per step, default 8 |
| Forward batch | The whole prepared batch | `ost_micro_batch_size` rows per forward, default 1 |
| Gradient | One backward per step | Token-weighted accumulation over micro-batches before one optimizer step |
| Peak activation memory | Grew with the prepared batch size | Bounded by the micro-batch size |
| Small corpus | Steps cycled over prepared batches | Steps cycle the row stream; partial micro-batches are kept |
| Teacher forward | One full forward per micro-batch on every step | Eligible calibration rows reuse top-k across steps |
| Teacher memory | Activation memory only | Optional host or device top-k cache. In `auto` mode, `ost_teacher_cache_max_mb` bounds cached tensors |
| Valid-token counts | `.item()` per row per step | Computed once per calibration row before training |
| Post-fusion neutrality | Compared the first prepared batch | Compares one micro-batch from the first prepared batch with usable rows |

## Fusion and neutrality

After training, `fuse_state` writes the effective weights into the model
transactionally:

1. Back up every parameter it will overwrite on the host. Rollback copies each
   snapshot back to its parameter's device.
2. Untie the embedding and LM head when they share storage, because the head
   absorbs the final-norm gain and the embedding does not.
3. Write the fused weights, biases and inverse-norm gains.
4. Compare the unquantized logits before and after fusion on the same
   calibration micro-batch of up to `ost_micro_batch_size` rows. This also
   bounds the check when `ost_steps=0`. A relative error above the effective
   budget rolls the model back and raises. `ost_neutrality_tol` defaults to
   `1e-2` for FP16 and FP32 storage. BF16 scales it by the dtype epsilon ratio
   (8x). The final cast to BF16, which keeps three fewer mantissa bits than
   FP16, dominates the residual. The measured residual is below `1e-5` in
   FP32, about `6e-3` in FP16 (`6e-3`-`9e-3`), and `1.4e-2`-`5.4e-2` in BF16
   depending on the model and calibration set, so the check is a
   storage-precision guard rather than a quality gate.

The fusion arithmetic runs in FP32 even when the model is BF16/FP16, then casts
once to the storage dtype. This is the same precision policy the existing
rotation stage uses, and it keeps the fused logits close to the teacher.

## Staged fused checkpoint

The transformation stage needs the source model resident on one device, but the
GPTQ loop that follows does not: it walks one decoder layer at a time and can
materialize layers from a `CheckpointSource`. Setting
`ost_stage_fused_checkpoint=True` writes the fused model to a temporary
safetensors checkpoint and reopens it as a meta shell. The loop then stages the
embedding, head, norms and each decoder layer on demand, so the fused weights
do not stay resident for the whole solve.

The temporary checkpoint is removed once the loop has materialized every
module. A staging failure (save, shell build or reopen) is a warning and leaves
the resident fused model in place; the run continues. If the loop fails while
modules are still on meta, the checkpoint is kept so the failed run's recovery
can finish, and the temporary directory is released when the owner is
collected.

```mermaid
flowchart TD
    F["Fuse transforms and pass the neutrality check"] --> S{"ost_stage_fused_checkpoint?"}
    S -- no --> R["Keep the fused model resident on the compute device"]
    S -- yes --> W["Write the fused model to a temporary safetensors checkpoint"]
    W --> M["Build a meta shell and open a CheckpointSource"]
    M --> L["GPTQ loop materializes layers on demand"]
    R --> Q["GPTQ loop consumes the resident model"]
    L --> C["Release the temporary checkpoint after the loop"]
    Q --> O["Save the GPTQ checkpoint"]
    C --> O
```

| Area | Resident fused model | Staged fused checkpoint |
| --- | --- | --- |
| Post-fusion device memory | One full fused model stays resident | Only the layer being solved is materialized |
| Temporary disk | None | One safetensors copy of the fused model |
| Layer source | In-session parameters | `CheckpointSource` reads the temporary checkpoint |
| Cleanup | Model stays in the session | Temporary checkpoint removed after the loop |
| Staging failure | Not applicable | Warning; the resident fused model is used |

## Memory and scratch

OSTQuant's training and fusion scratch is bounded without changing the
learned transforms or the exported GPTQ checkpoint:

- `fake_quantize_weight` tiles contiguous weights at 4M elements by complete
  input groups and bounded rows; small weights (at most 4M elements) keep the
  single-pass layout. The default MSE candidate workspace is capped at 32 MiB
  when `grid_budget` is unset. Candidate order, tie breaking and selected
  scale/zero are unchanged, and large-weight outputs match the previous
  full-width path bitwise. The straight-through residual is added in bounded
  row chunks rather than as a full-size difference plane. Strided inputs
  retain the column-major path.
- `_layer_weight_tensors` widens, folds, scales, rotates, casts and
  fake-quantizes one projection at a time, so only one FP32 working plane
  survives beside the stored projections. Training fills one preallocated
  storage-dtype plane tile by tile and transforms the largest projections
  first, then returns the projections in canonical q/k/v/o/gate/up/down order;
  no tile list or concatenated copy is held.
- `_iter_layer_weight_tensors` yields one projection at a time for fusion;
  `fuse_state` copies each into its parameter and releases it before the next,
  letting the parameter copy perform the storage-dtype cast.
- `_womi_matrix` releases each widened centered row after its covariance
  update, drops the eigenvalues and covariance before constructing the random
  orthogonal matrix, and releases eigenvectors and orthogonal matrix after the
  product.
- `effective_outer_parameters` tiles embedding and head rows at 4M elements
  into one storage-dtype output plane, and `fuse_state` rotates each row tile
  in place. Single-tile inputs keep the direct path.
- Training extracts compact teacher top-k rows before the student forward and
  releases the full teacher logits; cached and uncached KL share the same
  chunked loss. Masked padding and tie handling match an independent stable
  sort oracle.
- `OstOptimizer` symmetrization, Stiefel projection, update, QR retraction and
  orthogonality checks reuse owned planes; no optimizer scratch survives a
  step.
- Square Stiefel retractions above 128 rows use Cholesky QR
  (`X^T X = R^T R`, `Q = X R^-1`) when the Cholesky diagonal ratio bounds the
  matrix near orthogonality; otherwise they fall back to Householder QR.

Measured on an RTX 4090 (FP16 unless noted; peak live bytes above resident
inputs): fake-quant plain 4096x4096 drops from 256.1 to 112.0 MiB, MSE
2048x8192 drops from 383.6 to 127.0 MiB, one effective layer drops from 360.0
to 216.0 MiB plain and 707.5 to 232.9 MiB fake-quant, the 32768x2048
embedding/head transform drops from 640.0 to 288.0 MiB, `project_stiefel`
2048x2048 drops from 48.0 to 32.0 MiB, and one uncached training step drops
from 547.7 to 483.7 MiB. Latency is unchanged or faster for the fake-quant,
layer, outer and projection cases; the training step's median changed from
60.2 to 67.3 ms within a measured 15.4% noise floor. The full measurement
table, diagrams and scratch contract are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#ostquant-training-and-fusion-scratch).

A residual pass on the same RTX 4090 host drops the 11008x4096 WOMI
initialization from 492.0 to 256.0 MiB live (558.1 to 386.1 MiB CUDA), one
2048/8192 fusion layer from 340.1 to 316.1 MiB live (224.1 to 200.1 MiB CUDA),
and a 2048x2048 optimizer step from 96.0 to 64.0 MiB live and 256.0 to 56.1
MiB CUDA, with the step's median falling from 10.14 to 3.47 ms (2.92x). The
fusion and WOMI medians stay within the measured noise floor, and training
peak is unchanged. The retraction oracle and memory regressions are in
[tests/test_ostquant_memory.py](../tests/test_ostquant_memory.py).

A later pass tiles every projection transform at 4M elements (rows for
q/k/gate/up, head-aligned rows for v, head-aligned columns for o/down) and
fuses each tile straight into the live parameter, so fusion never builds a full
FP32 or storage-dtype projection copy: one 2048/8192 fusion layer drops from
316.1 to 157.1 MiB live (200.1 to 41.1 MiB CUDA), and the plain effective-layer
peak drops from 216.0 to 153.0 MiB. `apply_ostquant` also parks the pre-fusion
verification logits on the host across fusion and the second forward, moving
one 1M-element chunk back at a time for the neutrality error; its peak drops
from 72.0 to 56.0 MiB CUDA on a vocab-32768, hidden-64 model. The full table
and diagrams are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#row-tiled-projection-fusion-and-verification-logits).

A residual pass removes the two remaining full-plane training temporaries.
Training projection tiles now fill one preallocated storage-dtype plane instead
of a tile list plus `torch.cat`, and the largest projections are transformed
first while the returned tuple stays in canonical order. The fake-quant
straight-through residual is added in bounded row chunks instead of a full-size
difference plane. On a 4096/11008 FP16 layer the plain peak drops from 426.0
to 364.0 MiB live and the fake-quant peak from 512.0 to 404.9 MiB; a
4096x11008 plain fake-quant call drops from 172.0 to 134.0 MiB. Fusion, outer
transforms, optimizer scratch and the uncached training-step peak are
unchanged. The full table, conditions and red/green evidence are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#residual-trainer-projection-and-straight-through-scratch).

## Flow

### Before: GPTQ only

```mermaid
flowchart TD
    A[Load materialized model] --> B[Prepare calibration batches]
    B --> C[GPTQ processor: capture layer Hessians]
    C --> D[GPTQ weight solve and pack]
    D --> E[Save GPTQ checkpoint]
```

### After: OSTQuant before GPTQ

Transform training and GPTQ calibration share the deterministic BLAS scope.

```mermaid
flowchart TD
    A[Load materialized model] --> B[Validate method, model type, single device, materialized weights]
    B --> C[Prepare calibration batches once]
    C --> D[Build state and WOMI initialization]
    D --> E[KL-Top training with fake-quantized effective weights]
    E --> V["Select one calibration micro-batch and record pre-fusion logits"]
    V --> F[Fuse transforms into weights, biases and norms]
    F --> G{Neutrality check}
    G -- fail --> R[Rollback and raise]
    G -- pass --> S{"ost_stage_fused_checkpoint?"}
    S -- no --> H[GPTQ loop starts on the fused model device]
    S -- yes --> W[Write fused weights to a temporary safetensors checkpoint]
    W --> M[Reopen the model as a meta shell with CheckpointSource]
    M --> H
    H --> I[Capture first-layer inputs and return base modules to CPU]
    I --> J[GPTQ per-layer weight solve and pack]
    J --> K[Return each finished layer to CPU]
    K --> P{"Staged shell?"}
    P -- yes --> Q[Release the temporary checkpoint]
    P -- no --> L[Save GPTQ checkpoint with OST provenance]
    Q --> L
```

Fusion leaves the fused model on the compute device. The GPTQ loop consumes it
there: input capture returns the base modules and the first decoder layer to
CPU, and `post_quantize` returns each finished layer to CPU as the loop
advances. The model is not copied back to its original placement after fusion,
so a run avoids the whole-model device-to-host copy and the host-to-device copy
for every decoder layer except the first, which input capture still stages. A
failed fusion or neutrality check still restores the original placement before
raising. With `ost_stage_fused_checkpoint=True`, the resident model is replaced
by a meta shell and the loop reads the fused weights from the temporary
checkpoint instead; the checkpoint is released after the loop.

| Area | Before (GPTQ) | After (OSTQuant) |
| --- | --- | --- |
| Method dispatch | `METHOD.GPTQ` only | `METHOD.OSTQUANT` joins the calibrated methods and reuses `ProcessorStep.GPTQ` |
| Model gate | rotation opt-in only | new per-model-type `supports_ost` gate for `llama`/`qwen2` |
| Calibration | one preparation inside the processor | prepared once before mutation and reused by the OST stage and GPTQ |
| Model mutation | none before the layer loop | transactional transform fusion with rollback |
| Weight state | source weights | fused equivalent weights before Hessian capture |
| Checkpoint | `method: gptq` | `method: ostquant`, `quant_method: gptq`, `meta.ost` provenance |
| Runtime kernels | GPTQ | unchanged GPTQ kernels |
| Disk offload | default on | disabled for the transformation stage; the optional staged checkpoint gives the GPTQ loop a disk-backed layer source |
| Device placement | single or multi-device | transformation stage single device; the GPTQ loop may use the configured quantization pool |
| Post-fusion placement | fused model copied back to its original device | fused model stays on the compute device, or becomes a meta shell backed by the temporary checkpoint |
| Temporary disk | none | optional fused safetensors copy, released after the loop |
| Post-fusion transfers | whole-model device-to-host copy, then one host-to-device copy per staged layer | per-layer device-to-host copy as layers finish; no whole-model copy back |

## Usage

Pass the model source, representative calibration rows, the output directory,
and the target device. For example, the source can be
`Qwen/Qwen2.5-0.5B-Instruct`.

```python
import torch

from gptqmodel import CalibrationConfig, DtypeConfig, OstQuantConfig, Quantize


def quantize_ostquant(source, calibration, output_dir, *, device):
    qcfg = OstQuantConfig(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=device,
        ost_steps=150,
        ost_kl_top=1000,
        ost_batch_size=8,
        ost_micro_batch_size=1,
        ost_teacher_cache="auto",
        ost_seed=42,
    )
    data = CalibrationConfig(dataset=calibration, min_length=1)
    job = Quantize(qcfg, model=source, data=data, dtypes=DtypeConfig(compute=torch.bfloat16))
    return job.Run().save(output_dir)
```

The stage reuses the calibration batches that the GPTQ processor would have
built, so the corpus is tokenized once; training regroups their rows into
optimizer batches of `ost_batch_size` rows and `ost_micro_batch_size`-row
forwards. With `lm_head=True`, OSTQuant trains and packs the output head with
the configured `bits` and `group_size`. `ost_steps=0` fuses the WOMI
initialization without training. The example sets `group_size=-1` explicitly;
that is also the default. Grouped weights are supported, but the group scale
already absorbs much of the outlier structure the transforms target, so the
per-channel setting is where the measured gain is largest.

Set `ost_stage_fused_checkpoint=True` when the fused model does not leave
enough device memory for the GPTQ loop. It writes one temporary safetensors
copy of the fused model and lets the loop materialize layers on demand; the
copy is removed when the loop finishes. The transformation stage still needs
the whole source model resident on one device.

## Measured results

The measurements below use the merged OSTQuant implementation and predate the
gradient-accumulation default.

WikiText-2 test perplexity, 32 × 2048 tokens, 4-bit symmetric weights,
`desc_act=False`. Calibration is 64 × 2048-token rows from the WikiText-2
training split, batch size 1. FP is the unquantized BF16 model; GPTQ and
OSTQuant use the same calibration rows, and OSTQuant uses the default 150
steps with a 1000-class KL-Top loss.

Per-channel weights (`group_size=-1`) are the paper's W4A16 setting and the
`OstQuantConfig()` default. The learned transforms matter most there because
the quantization grid has no group scale to absorb outlier structure:

| Model | FP | GPTQ | OSTQuant | Change |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 14.497 | 17.941 | 16.617 | −7.4% |
| Llama-3.2-1B-Instruct | 13.574 | 18.963 | 15.907 | −16.1% |

The 0.5B per-channel result also improved on ROCm (`17.893 -> 16.238`,
−9.3%), so the portable PyTorch path is not NVIDIA-specific.

Nine-task zero-shot average (`arc_challenge`, `arc_easy`, `boolq`, `hellaswag`,
`lambada_openai`, `openbookqa`, `piqa`, `social_iqa`, `winogrande`; `acc_norm`
where the task defines it, otherwise `acc`), 4-bit per-channel, same calibration
rows, every checkpoint reloaded before scoring:

| Model | FP | GPTQ | OSTQuant | OSTQuant vs GPTQ |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 52.20 | 46.64 | **48.54** | +1.90 (+4.1%) |
| Llama-3.2-1B-Instruct | 56.88 | 50.35 | **51.52** | +1.17 (+2.3%) |

OSTQuant recovers 34% of the FP-to-GPTQ gap on Qwen2.5-0.5B and 18% on
Llama-3.2-1B. The per-task table shows where the recovery comes from:

| Task | Qwen FP | Qwen GPTQ | Qwen OST | Llama FP | Llama GPTQ | Llama OST |
| --- | ---: | ---: | ---: | ---: | ---: | ----: |
| arc_challenge | 33.53 | 32.08 | 31.40 | 37.71 | 34.90 | 35.07 |
| arc_easy | 59.18 | 53.91 | 56.86 | 63.89 | 55.51 | 52.48 |
| boolq | 67.58 | 62.69 | 63.15 | 71.13 | 59.79 | 63.85 |
| hellaswag | 52.37 | 47.61 | 48.84 | 61.75 | 53.50 | 56.07 |
| lambada_openai | 49.64 | 32.04 | 37.12 | 59.46 | 46.19 | 51.04 |
| openbookqa | 34.20 | 33.20 | 34.60 | 37.80 | 34.40 | 33.40 |
| piqa | 70.40 | 65.72 | 69.15 | 74.81 | 69.97 | 71.76 |
| social_iqa | 46.52 | 40.02 | 41.86 | 43.55 | 40.28 | 40.53 |
| winogrande | 56.35 | 52.49 | 53.91 | 61.80 | 58.64 | 59.51 |
| **Average** | **52.20** | **46.64** | **48.54** | **56.88** | **50.35** | **51.52** |

The gain is consistent in aggregate but per-task. On the 1B model the largest
recoveries are `lambada_openai` (+4.9), `boolq` (+4.1) and `hellaswag` (+2.6),
while `arc_easy` and `openbookqa` are below GPTQ. On the 0.5B model the largest
recoveries are `lambada_openai` (+5.1), `piqa` (+3.4) and `arc_easy` (+3.0),
while `arc_challenge` is slightly below GPTQ. That variance is why the aggregate
and the perplexity both matter.

Grouped weights (`group_size=128`, requested explicitly) absorb much of that
structure. The result is model-dependent: on the 0.5B model the merged
implementation still improves over GPTQ, while on the 1B model it is slightly
behind, within the run-to-run spread observed for grouped weights:

| Model | FP | GPTQ | OSTQuant |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 14.497 | 15.901 | 15.584 |
| Llama-3.2-1B-Instruct | 13.574 | 14.504 | 14.714 |

The fused checkpoints report post-fusion neutrality errors of `1.4e-2`-`2.6e-2`
on these runs (up to `5.4e-2` on Qwen2.5-0.5B with a larger calibration set),
and orthogonality drift below `2e-6`. The residual tracks the storage dtype:
fusing the same transforms in FP32 moves the logits by below `1e-5`, and
casting that exact fused model to BF16 reproduces almost all of the error. It
is the single cast back to the storage dtype, not a transform error.
Grouped-weight results are close enough to GPTQ that each model should be
measured before choosing between the two; the per-channel setting is the one
the paper targets.

## Limitations

- W4A16 weight-only. The paper's W4A4KV4 pipeline needs activation and KV
  kernels that are not part of this method.
- 3–8 bits. Pure weight-only 2-bit is rejected as below the usable range.
- Plain Llama/Qwen2 decoder layout only. The model gate rejects everything
  else before mutation.
- The transformation stage needs the whole source model materialized on one
  device. Lazy checkpoint shells, meta parameters, disk offload, `p2p`,
  `device_map` and checkpoint resume are rejected before mutation. After
  fusion, `ost_stage_fused_checkpoint=True` can trade temporary disk space for
  a lower GPTQ-loop peak; it does not reduce the training or fusion peak.
  Fusion keeps its rollback copy on the host, so the fusion peak no longer
  includes a second full model on the accelerator.
- `S_up_gate` and the online `R_qk` Hadamard are not implemented, so the
  quality gain is smaller than the paper's full W4A16 recipe.
- The reference's `w_clip` is modeled as the shared GPTQ MSE shrink-grid
  search (`mse`). It is applied to both the training fake quantizer and the
  final solve; `mse=0` keeps the plain grid.
- Effective weights are streamed one decoder layer at a time and recomputed
  during backward, trading extra layer-forward compute for a lower peak.
  Fake-quant tiles, outer row transforms and optimizer scratch are bounded as
  described in [memory and scratch](#memory-and-scratch).
- The stage is incompatible with activation quantization, model-wide
  `rotation`, per-module `dynamic` rules, preprocessors, smoothers, GPTAQ,
  FOEM, G2PTQ, JointQ, MoEQuant, GSQ, `mock_quantization`, `static_groups` and
  `act_group_aware`.

## Citation

```bibtex
@inproceedings{hu2025ostquant,
  title     = {OstQuant: Refining Large Language Model Quantization with
               Orthogonal and Scaling Transformations for Better Distribution
               Fitting},
  author    = {Xing Hu and Yuan Cheng and Dawei Yang and Zukang Xu and
               Zhihang Yuan and Jiangyong Yu and Chen Xu and Zhe Jiang and
               Sifan Zhou},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.13987}
}
```
