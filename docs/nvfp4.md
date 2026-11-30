<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# NVFP4 weight-only quantization

NVFP4 stores each weight as a 4-bit E2M1 code, with one E4M3 block scale per
16 input columns and one FP32 per-tensor multiplier. GPT-QModel produces that
layout from a dense model with GPTQ's sequential error-feedback solve; the
block scale of every 16-column group is chosen by **Schur Replay**
([arXiv:2609.36654](https://arxiv.org/abs/2609.36654)) or by the max-scaled
baseline. Activations keep the model's dtype.

## What changed

GPT-QModel already decoded NVFP4 checkpoints written by ModelOpt/torchao
(`TorchFP4Linear`) and could quantize *activations* to NVFP4 for a GPTQ INT4
weight. Neither path could produce NVFP4 **weights**.

| Area | Before | After |
| --- | --- | --- |
| Weight format | INT4 affine (GPTQ) or MXFP4 (MACaQ); NVFP4 only loadable | `FORMAT.NVFP4` with E2M1 nibbles, E4M3 block scales, FP32 multiplier |
| Solver | — | GPTQ recursion with a per-group scale selector (`schur_replay` or `max`) |
| Checkpoint | — | GPT-QModel NVFP4 `weight` / `weight_scale` / `weight_scale_2` |
| Kernel | `TorchFP4Linear` (load-only) | `NVFP4Linear` packs, runs, and re-saves |
| Config | — | `QuantizeConfig(method="nvfp4")` → `NVFP4Config` |

## Quantization flow

```mermaid
flowchart TD
    A["QuantizeConfig method=nvfp4"] --> B["_resolve_quantize_config_class"]
    B --> C["NVFP4Config validates bits=4, group_size=16, desc_act=False"]
    C --> D["QuantizationRunPlan picks ProcessorStep.NVFP4"]
    D --> E["NVFP4Processor captures X^T X per device"]
    E --> F["NVFP4Task.quantize"]
    F --> G["_damped_inverse_factor gives U = chol of inverse H"]
    G --> H["Per 16-column group: schur_replay_group"]
    H --> I["Compute conditional curvature from the upper factor and score replay candidates"]
    I --> J["GPTQ error feedback into the remaining columns"]
    J --> K["NVFP4QuantResult"]
    K --> N["Reconstructed weights for calibration replay"]
    K --> P["NVFP4PackedWeights"]
    P --> L["NVFP4Linear.pack"]
    L --> M["Checkpoint: weight, weight_scale, weight_scale_2"]
```

The selector never needs a second Hessian inverse: `U` is the same factor the
GPTQ recursion already uses, and each group's conditional curvature
`S_G = (U_GG^T U_GG)^-1` is computed from the upper-triangular `U_GG` once
per group. The `max` selector uses the same GPTQ recursion and skips the
conditional curvature calculation.

## Load and save lifecycle

```mermaid
stateDiagram-v2
    [*] --> Dense
    Dense --> Calibrating: quantize starts
    Calibrating --> Packed: NVFP4Linear.pack
    Packed --> Packed: forward decodes tiles in FP32
    Packed --> Saved: save writes packed NVFP4 tensors
    Saved --> Packed: GPTQModel.load rebuilds the kernel
    Packed --> [*]
```

The saved method is `nvfp4`. GPT-QModel reads `weight_scale` as raw E4M3
bytes during inference, source materialization for requantization, and dense
export. ModelOpt exports typed FP8 scales and uses its own checkpoint
configuration. [ModelOpt exporter](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/export/unified_export_hf.py)

## End-to-end scores

The tables and timings below are from the initial implementation, whose
Schur Replay scores used diagonal curvature. The current solver uses the
full conditional curvature. The corrected end-to-end measurements are pending.

Two scripts score saved checkpoints: `scripts/benchmark_nvfp4_ppl.py` for
WikiText-2 perplexity and `scripts/benchmark_nvfp4_arc_easy.py` for ARC-Easy
accuracy. Both reload the checkpoint with `GPTQModel.load` before scoring, so
the pack/save/load path is included.

The perplexity protocol matches the INT4 comparison in #6063: 24 x 2048
calibration windows from the WikiText-2 train split, 32768 evaluation tokens
from the test split in 2048-token windows, and the same tokenizer for every
row. GPTQ uses `group_size=128`; NVFP4 uses its fixed block of 16. Lower is
better.

| Model | dtype | FP16/BF16 | GPTQ g128 | NVFP4 max | NVFP4 Schur | Quant s (GPTQ / max / Schur) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | fp16 | 14.7108 | 18.8363 | 17.2553 | **16.4093** | 19.2 / 114.1 / 213.8 |
| Qwen2.5-0.5B-Instruct | fp16 | 13.7697 | 14.9897 | 14.5192 | **14.1240** | 33.2 / 286.3 / 681.8 |
| Llama-3.2-1B-Instruct | bf16 | 13.7819 | — | 14.9608 | **14.4576** | — / 277.4 / 375.2 |

The dense and GPTQ rows reproduce the values reported in #6063
(14.711 / 18.836 and 13.770 / 14.990), so the harness is directly comparable.
Schur Replay lowers perplexity by 4.9% / 2.7% / 3.4% versus max-scaled NVFP4
and by 12.9% / 5.8% versus GPTQ on the first two models. The Llama-3.2-1B
GPTQ row is omitted because the INT4 baseline for that checkpoint is
pathological in this build (39.2 in fp16, 45.4 in bf16, against 13.78 dense);
it does not involve the NVFP4 path.

ARC-Easy (Qwen2.5-0.5B-Instruct, 400 test questions, fixed prompt):

| Config | acc | acc_norm |
| --- | ---: | ---: |
| dense | 0.6275 | 0.5950 |
| GPTQ g128 | 0.5775 | 0.5500 |
| NVFP4 max | 0.6525 | 0.6225 |
| NVFP4 Schur | 0.6300 | 0.6000 |

At 400 samples the one-sigma binomial noise is about 2.4 points, so both
NVFP4 rows are within noise of dense and Schur is not distinguishable from
max on this sample size. The perplexity gap is the stronger signal.

Schur Replay costs about 1.4-2.4x the max-scaled solve in these single-process
runs. That is the portable Torch path, not a tuned kernel, and the absolute
times include calibration, packing and saving.

## Failure contracts

* `desc_act=True` is rejected: the block scale covers 16 consecutive input
  columns, and a global activation-order permutation would break the
  checkpoint layout. `static_groups` is not offered for the same reason.
* The format fixes `group_size=16` and `bits=4`. A group size of `-1` selects
  the format's fixed block width.
* `in_features` must be divisible by 16.
* The LM head is not quantized.
* Load the checkpoint through `GPTQModel.load`. The writer warns about
  unsupported loading through plain Transformers.
* With fallback enabled and triggered, a layer uses max-scaled RTN under an
  identity metric.

## Storage contract

The module keeps only packed storage: `weight` is `uint8 [out, in/2]`,
`weight_scale` is `uint8 [out, in/16]`, and `weight_scale_2` is a scalar.
The forward decodes output-channel tiles to FP32, multiplies, adds the bias,
and rounds once to the activation dtype; no decoded weight survives the call.

## Extension points

The portable Torch forward is the correctness path on every supported family
(CPU, NVIDIA CUDA, AMD ROCm). A fused dequant-GEMM kernel can replace
`NVFP4Linear._wide_forward` without changing the checkpoint or the solver; it
must keep the same packed storage and the same forward-dtype contract.
