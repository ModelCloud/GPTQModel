<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Schur Replay NVFP4 A/B gate

This page records the small-model A/B used to decide whether the full
NVFP4 weight-format work is justified. It compares two block-scale selectors
inside the same GPTQ solve:

* `max`: max-scaled NVFP4 block scales, the GPTQ baseline.
* `schur_replay`: the proposal/replay/commit selector from
  [arXiv:2609.36654](https://arxiv.org/abs/2609.36654) (Section 4.1,
  Algorithm 1).

The implementation is in `gptqmodel/quantization/nvfp4.py`; the harness is
`scripts/ab_schur_replay_nvfp4.py`.

## Method

* **Format**: NVFP4 weights, block size 16, E2M1 codes, E4M3 block scales,
  FP32 global scale; activations stay BF16 (W4A16).
* **Coverage**: every `nn.Linear` except the language-model head.
* **Calibration**: WikiText-2 train windows; held-out: WikiText-2 validation
  windows. The same windows and Hessians are used by both selectors.
* **Hessians**: captured once from the original model. Both selectors solve
  the same layer-independent GPTQ problem; this isolates the scale selector.
* **Evaluation**: each layer's weight is replaced by its dequantized NVFP4
  value, then the model's held-out cross-entropy and perplexity are measured.
* **Settings**: `h=4`, `J=3`, 1% mean-diagonal damping.

This is a quality gate, not a packed-kernel or checkpoint benchmark.

## Results

| Model | Calibration / held-out | Selector | Weight rel. MSE | Held-out loss | Perplexity | Changed row-groups |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 32 x 512 / 16 x 512 | `max` | 1.5151e-2 | 3.042014 | 20.9474 | 0.00% |
| Qwen3-0.6B | 32 x 512 / 16 x 512 | `schur_replay` | 1.1293e-2 | 3.011078 | 20.3093 | 68.88% |
| Qwen3-0.6B | 64 x 512 / 32 x 512 | `max` | 1.4413e-2 | 2.972712 | 19.5449 | 0.00% |
| Qwen3-0.6B | 64 x 512 / 32 x 512 | `schur_replay` | 1.0785e-2 | 2.958024 | 19.2599 | 68.66% |
| Llama-3.2-1B-Instruct | 32 x 512 / 16 x 512 | `max` | 1.4625e-2 | 2.657587 | 14.2618 | 0.00% |
| Llama-3.2-1B-Instruct | 32 x 512 / 16 x 512 | `schur_replay` | 1.1008e-2 | 2.621343 | 13.7542 | 68.49% |

Per-layer weight reconstruction:

| Model | Layers | Improved | Worst layer | Best layer | Mean improvement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B (32 x 512) | 196 | 196 | 10.82% | 35.45% | 24.94% |
| Qwen3-0.6B (64 x 512) | 196 | 196 | 7.54% | 35.23% | 24.73% |
| Llama-3.2-1B-Instruct | 112 | 112 | 20.16% | 32.96% | 24.46% |

The Schur selector reduced the surrogate score (sum of per-group
`delta^T S_G delta`) by about 30% in the 32 x 512 Qwen run and changed
roughly 69% of row-groups. The solve is about 1.9x-2.9x slower than the
max-scale baseline; the production path will need batched replay and a
packed kernel before performance is representative.

## Interpretation

The gate is positive: on both model families and two calibration sizes,
Schur Replay reduced weight reconstruction error by about 25% and improved
held-out loss/perplexity, with no layer regressions. This supports proceeding
with the full NVFP4 weight format, checkpoint writer/loader, and inference
kernel.

The numbers are not a reproduction of the paper's 70B/397B results. The
models and calibration sets are small, the weights are evaluated through a
dequantized path rather than a packed kernel, and activation quantization
(W4A4) is out of scope for this gate.

## Shipped path

The gate above uses the solver directly. The same selector now ships as
`FORMAT.NVFP4` under `METHOD.NVFP4`: `QuantizeConfig(method="nvfp4")` runs it
per layer, packs the result into `NVFP4Linear`, and writes the ModelOpt
checkpoint layout. See [NVFP4 weight-only quantization](nvfp4.md) for the
quantization and load flows, and
[end-to-end scores](nvfp4.md#end-to-end-scores) for the saved-checkpoint
perplexity and ARC-Easy results.
