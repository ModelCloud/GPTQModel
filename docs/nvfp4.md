<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# NVFP4 weight-only quantization

NVFP4 stores each weight as a 4-bit E2M1 code, with one E4M3 block scale per
16 input columns and one FP32 per-tensor multiplier. GPT-QModel produces that
layout from a dense model with GPTQ's sequential error-feedback solve; the
block scale of every 16-column group is chosen by **Schur Replay**
([arXiv:2609.36654](https://arxiv.org/abs/2609.36654)) or by the max-scaled
baseline. Activations stay BF16, so this is a W4A16 format.

## What changed

GPT-QModel already decoded NVFP4 checkpoints written by ModelOpt/torchao
(`TorchFP4Linear`) and could quantize *activations* to NVFP4 for a GPTQ INT4
weight. Neither path could produce NVFP4 **weights**.

| Area | Before | After |
| --- | --- | --- |
| Weight format | INT4 affine (GPTQ) or MXFP4 (MACaQ); NVFP4 only loadable | `FORMAT.NVFP4` with E2M1 nibbles, E4M3 block scales, FP32 multiplier |
| Solver | — | GPTQ recursion with a per-group scale selector (`schur_replay` or `max`) |
| Checkpoint | — | ModelOpt-compatible `weight` / `weight_scale` / `weight_scale_2` |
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
    H --> I["Proposal, replay window, commit with old-scale retention"]
    I --> J["GPTQ error feedback into the remaining columns"]
    J --> K["NVFP4QuantResult: packed bytes, E4M3 codes, global scale"]
    K --> L["NVFP4Linear.pack"]
    L --> M["Checkpoint: weight, weight_scale, weight_scale_2"]
```

The selector never needs a second Hessian inverse: `U` is the same factor the
GPTQ recursion already uses, and each group's conditional curvature
`S_G = (U_GG^T U_GG)^-1` is computed once per group.

## Load and save lifecycle

```mermaid
stateDiagram-v2
    [*] --> Dense
    Dense --> Calibrating: quantize starts
    Calibrating --> Packed: NVFP4Linear.pack
    Packed --> Packed: forward decodes tiles in FP32
    Packed --> Saved: save writes ModelOpt tensors
    Saved --> Packed: GPTQModel.load rebuilds the kernel
    Packed --> [*]
```

## Failure contracts

* `desc_act=True` is rejected: the block scale covers 16 consecutive input
  columns, and a global activation-order permutation would break the
  checkpoint layout. `static_groups` is not offered for the same reason.
* `group_size` other than 16 and `bits` other than 4 are rejected; the format
  fixes both.
* `in_features` must be divisible by 16.
* The LM head is not quantized.
* Plain `transformers` cannot read the checkpoint. `quant_method: nvfp4` is in
  the refused-HF list and the remedy points at `GPTQModel.load`, so a
  transformers load fails instead of returning randomly initialized weights.
* A layer whose Hessian has no calibration signal falls back to max-scaled
  RTN under an identity metric, matching the GPTQ/MACaQ fallback contract.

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
