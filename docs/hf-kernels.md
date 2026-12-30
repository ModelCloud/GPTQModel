<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Vendored Mamba and causal-conv1d kernels

`gptqmodel/hf_kernels/` packages the Torch reference implementations adapted
from Hugging Face `kernels-community/causal-conv1d` and `mamba-ssm`.  The
`mamba_ssm/ops/triton/` directory is a legacy module path: these files contain
portable Torch implementations, not custom Triton or CUDA launches.  They are
used by standalone ports and tests that need the SSM math without external
kernel packages.

## Kernel contract

| Field | causal_conv1d | selective_scan / mamba_inner | selective_state_update | mamba_chunk_scan / mamba_split / rmsnorm |
| --- | --- | --- | --- | --- |
| Operation | Depthwise causal convolution, incremental state update, variable-length state extraction, optional SiLU | Selective scan recurrence over `(u, delta, A, B, C, D, z)`; fused input projection wrapper | One-step recurrent state update with optional `dt_bias`, softplus, `D`, `z` and batch-state indices | Chunked scan reference, split conv-scan combined reference and FP32 RMSNorm/gate |
| Regimes | Decode (`seqlen = 1`), prefill (long `seqlen`), varlen segments | Decode and prefill; variable `B`/`C` groups (`dim` 3 or 4) | Decode (`batch = 1`) and batched update | Decode (`seqlen = 1`) and prefill (`seqlen` up to thousands) |
| Dispatch domain | Direct Torch call; no backend selector | Direct Torch call; no backend selector | Direct Torch call; no backend selector | Direct Torch call; no backend selector |
| Layouts | `x [B, D, L]`, `weight [D, W]`, `conv_state [B, D, state_len]` | `u/delta [B, D, L]`; `B/C` layouts 2D, 3D `[B, N, L]`, or 4D `[B, G, N, L]`; complex A/B/C accepted | `state [B, H, P, N]`; `x/dt/z [B, H, P]` | `x/z [B, L, H, P]`, `dt [B, L, H]`, `B/C [B, L, G, N]` |
| Numerics | Input/weight dtype; FP32 accumulation for grouped conv/update; optional SiLU | FP32 state and reductions; complex `A`/`B`/`C` supported; output cast to input dtype | FP32 state, `dB` and readout; output cast to input dtype | FP32 state and `rmsnorm_fn` working plane; output cast to input dtype |
| Determinism | Deterministic per-device; `causal_conv1d_varlen_states` copies by sorted `cu_seqlens` | Deterministic; no sorting/top-k | Deterministic; `state_batch_indices` writes one row per index | Deterministic; per-step sequential scan |
| Arch coverage | Portable Torch on CPU/CUDA/ROCm; no arch gate | Portable Torch on CPU/CUDA/ROCm; no arch gate | Portable Torch on CPU/CUDA/ROCm; no arch gate | Portable Torch on CPU/CUDA/ROCm; no arch gate |
| Resources | Call-local scratch only; no persistent cache; bounded by the scratch section below | Call-local scratch; bounded by the scratch section below | Call-local scratch; no persistent state | Call-local scratch; bounded output staging and in-place RMSNorm plane |
| Runtime contract | No host sync in `causal_conv1d_fn`/`update`; `causal_conv1d_varlen_states` reads `cu_seqlens.tolist()`; current stream only; no graph-capture claim | No host sync; current stream only; no graph-capture claim | No host sync; current stream only; no graph-capture claim | No host sync; current stream only; no graph-capture claim |
| Selectability | Call `gptqmodel.hf_kernels.causal_conv1d` directly; compare against independent Torch reference in tests | Call `selective_scan_ref`/`selective_scan_fn` directly | Call `selective_state_update` directly | Call `mamba_chunk_scan_combined`/`mamba_split_conv1d_scan_combined`/`rmsnorm_fn` directly |

## Scratch lifecycle

The kernels keep no persistent buffers.  Their transient window, state-history
and output-staging allocations are bounded as documented in
[vendored Mamba and causal-conv1d reference scratch](kernel-scratch-lifecycle.md#vendored-mamba-and-causal-conv1d-reference-scratch).
The regression and benchmark entry points are
[`tests/test_hf_kernels_scratch.py`](../tests/test_hf_kernels_scratch.py) and
[`scripts/bench_hf_kernels_scratch.py`](../scripts/bench_hf_kernels_scratch.py).
