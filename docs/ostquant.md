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
post_attention_layernorm.weight = 1 / S_norm_upgate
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
- the student weights are fake-quantized with the final GPTQ grid
  (symmetric, per-group, straight-through gradient) so the transform is
  optimized for the quantized model, not the FP model.

The default schedule is 150 steps with a cosine learning-rate decay. The
orthogonal parameters use Riemannian Adam: the gradient is projected onto the
Stiefel tangent space. Each matrix has one second moment based on its tangent
gradient norm. The step uses a sign-canonicalized QR retraction, and the first
moment is projected onto the new tangent space. The diagonal scalings use
ordinary Adam.

The FP32 transform chain is recomputed during backward with activation
checkpointing, so training holds the final storage-dtype weights and one
layer's intermediates instead of the full effective-weight graph.

## Fusion and neutrality

After training, `fuse_state` writes the effective weights into the model
transactionally:

1. Back up every parameter it will overwrite.
2. Untie the embedding and LM head when they share storage, because the head
   absorbs the final-norm gain and the embedding does not.
3. Write the fused weights, biases and inverse-norm gains.
4. Compare the unquantized logits before and after fusion on one calibration
   batch. A relative error above the effective budget rolls the model back and
   raises. `ost_neutrality_tol` defaults to `1e-2` for FP16 and FP32 storage;
   BF16 scales it by the dtype epsilon ratio (8x), because the final cast to
   BF16, which keeps three fewer mantissa bits than FP16, dominates the
   residual. The measured residual is below `1e-5` in FP32, about `6e-3` in
   FP16 (`6e-3`-`9e-3`), and `1.4e-2`-`5.4e-2` in BF16 depending on the model
   and calibration set, so the check is a storage-precision guard rather than
   a quality gate.

The fusion arithmetic runs in FP32 even when the model is BF16/FP16, then casts
once to the storage dtype. This is the same precision policy the existing
rotation stage uses, and it keeps the fused logits close to the teacher.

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
    E --> F[Fuse transforms into weights, biases and norms]
    F --> G{Neutrality check}
    G -- pass --> H[GPTQ processor: capture layer Hessians]
    G -- fail --> R[Rollback and raise]
    H --> I[GPTQ weight solve and pack]
    I --> J[Save GPTQ checkpoint with OST provenance]
```

| Area | Before (GPTQ) | After (OSTQuant) |
| --- | --- | --- |
| Method dispatch | `METHOD.GPTQ` only | `METHOD.OSTQUANT` joins the calibrated methods and reuses `ProcessorStep.GPTQ` |
| Model gate | rotation opt-in only | new per-model-type `supports_ost` gate for `llama`/`qwen2` |
| Calibration | one preparation inside the processor | prepared once before mutation and reused by the OST stage and GPTQ |
| Model mutation | none before the layer loop | transactional transform fusion with rollback |
| Weight state | source weights | fused equivalent weights before Hessian capture |
| Checkpoint | `method: gptq` | `method: ostquant`, `quant_method: gptq`, `meta.ost` provenance |
| Runtime kernels | GPTQ | unchanged GPTQ kernels |
| Disk offload | default on | disabled; the stage needs the whole model resident |
| Device placement | single or multi-device | single device only |

## Usage

Pass the model source, representative calibration rows, the output directory,
and the target device. For example, the source can be
`Qwen/Qwen2.5-0.5B-Instruct`.

```python
import torch

from gptqmodel import CalibrationConfig, GPTQModel, OstQuantConfig


def quantize_ostquant(source, calibration, output_dir, *, device):
    qcfg = OstQuantConfig(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=device,
        ost_steps=150,
        ost_kl_top=1000,
        ost_seed=42,
    )
    model = GPTQModel.load(source, quantize_config=qcfg, dtype=torch.bfloat16)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1))
    model.save(output_dir)
```

The stage reuses the calibration batches that the GPTQ processor would have
built, so the corpus is tokenized once. With `lm_head=True`, OSTQuant trains
and packs the output head with the configured `bits` and `group_size`.
`ost_steps=0` fuses the WOMI initialization without training. The example sets
`group_size=-1` explicitly; that is also the default. Grouped weights are
supported, but the group scale already absorbs much of the outlier structure
the transforms target, so the per-channel setting is where the measured gain is largest.

## Measured results

The measurements below use the initial OSTQuant implementation at `f9d34ed9f`.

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
| Qwen2.5-0.5B-Instruct | 14.497 | 17.812 | 16.543 | −7.1% |
| Llama-3.2-1B-Instruct | 13.574 | 17.405 | 15.867 | −8.8% |

The 0.5B per-channel result also reproduced on ROCm (`17.807 -> 16.612`,
−6.7%), so the portable PyTorch path is not NVIDIA-specific.

Nine-task zero-shot average (`arc_challenge`, `arc_easy`, `boolq`, `hellaswag`,
`lambada_openai`, `openbookqa`, `piqa`, `social_iqa`, `winogrande`; `acc_norm`
where the task defines it, otherwise `acc`), 4-bit per-channel, same calibration
rows, every checkpoint reloaded before scoring:

| Model | FP | GPTQ | OSTQuant | OSTQuant vs GPTQ |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 52.20 | 44.30 | **47.43** | +3.13 (+7.1%) |
| Llama-3.2-1B-Instruct | 56.88 | 50.07 | **51.43** | +1.36 (+2.7%) |

OSTQuant recovers 40% of the FP-to-GPTQ gap on Qwen2.5-0.5B and 20% on
Llama-3.2-1B. The per-task table shows where the recovery comes from:

| Task | Qwen FP | Qwen GPTQ | Qwen OST | Llama FP | Llama GPTQ | Llama OST |
| --- | ---: | ---: | ---: | ---: | ---: | ----: |
| arc_challenge | 33.53 | 30.63 | 32.25 | 37.71 | 32.85 | 35.24 |
| arc_easy | 59.18 | 48.70 | 58.25 | 63.89 | 55.72 | 57.87 |
| boolq | 67.58 | 47.09 | 51.68 | 71.13 | 60.18 | 67.37 |
| hellaswag | 52.37 | 47.37 | 48.59 | 61.75 | 53.39 | 55.77 |
| lambada_openai | 49.64 | 30.51 | 38.07 | 59.46 | 44.65 | 43.84 |
| openbookqa | 34.20 | 32.40 | 33.00 | 37.80 | 34.40 | 34.20 |
| piqa | 70.40 | 66.38 | 68.72 | 74.81 | 70.02 | 69.86 |
| social_iqa | 46.52 | 40.48 | 40.94 | 43.55 | 40.84 | 41.15 |
| winogrande | 56.35 | 55.17 | 55.33 | 61.80 | 58.56 | 57.54 |
| **Average** | **52.20** | **44.30** | **47.43** | **56.88** | **50.07** | **51.43** |

The gain is consistent in aggregate but per-task: on Llama-3.2-1B the largest
recoveries are `boolq` (+7.2), `arc_challenge` (+2.4) and `hellaswag` (+2.4),
while `winogrande` and `lambada_openai` are slightly below GPTQ. That variance
is why the aggregate and the perplexity both matter.

Grouped weights (`group_size=128`, requested explicitly) already absorb much of
that structure, so the gain shrinks and can be within run-to-run variance:

| Model | FP | GPTQ | OSTQuant |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 14.497 | 15.834 | 15.860 |
| Llama-3.2-1B-Instruct | 13.574 | 14.544 | 14.693 |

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
- The whole model must be materialized on one device. Lazy checkpoint shells,
  meta parameters, disk offload, `p2p`, `device_map` and checkpoint resume are
  rejected. Fusion keeps a rollback copy of every tensor it mutates, so peak
  memory is roughly the materialized model plus its own size.
- `S_up_gate` and the online `R_qk` Hadamard are not implemented, so the
  quality gain is smaller than the paper's full W4A16 recipe.
- The reference's `w_clip` (its MSE shrink-grid search) is not modeled.
  `OstQuantConfig` rejects `mse > 0`, so both the training fake quantizer and
  the final GPTQ solve use the plain grid.
- The stage reuses the calibration batch size and accumulates no gradient
  across micro-batches; the reference trains with a larger global batch.
  The per-layer FP32 transform chain is recomputed during backward, so memory
  scales with the model and one layer's intermediates rather than the full
  effective-weight graph.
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
