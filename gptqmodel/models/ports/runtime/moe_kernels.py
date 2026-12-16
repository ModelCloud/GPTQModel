# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Optional fused MoE kernel bridges used by the package expert dispatch.

The kernels come from the Kernel Hub and remain optional. Importing this module
does not import any kernel package; loading happens on the first routed call.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_ACTIVATION_NAMES = {"silu": "swiglu", "gelu": "geglu", "relu": "reglu"}

_SONICMOE = None
_DEEPGEMM = None


@dataclass(frozen=True)
class _DeepGemmKernel:
    grouped_bf16_matmul_nt: object
    grouped_bf16_matmul_nn: object
    m_alignment: int


def _load_hub_kernel(repo_id: str, version: int):
    from kernels import get_kernel

    return get_kernel(repo_id, version=version)


def _sonicmoe_kernel():
    global _SONICMOE
    if _SONICMOE is None:
        kernel = _load_hub_kernel("kernels-community/sonic-moe", version=4)
        activation_type = getattr(getattr(kernel, "enums", None), "ActivationType", None)
        routing = getattr(kernel, "moe_general_routing_inputs", None)
        if activation_type is None or routing is None:
            raise ImportError(
                "The sonic-moe kernel is missing `enums.ActivationType` or `moe_general_routing_inputs`."
            )
        _SONICMOE = (activation_type, routing)
    return _SONICMOE


def _deepgemm_kernel() -> _DeepGemmKernel:
    global _DEEPGEMM
    if _DEEPGEMM is None:
        kernel = _load_hub_kernel("kernels-community/deep-gemm", version=2)
        nt = getattr(kernel, "m_grouped_bf16_gemm_nt_contiguous", None)
        nn = getattr(kernel, "m_grouped_bf16_gemm_nn_contiguous", None)
        alignment = getattr(kernel, "get_mk_alignment_for_contiguous_layout", None)
        if nt is None or nn is None or alignment is None:
            raise ImportError(
                "The deep-gemm kernel is missing BF16 grouped matmul or alignment entry points."
            )
        _DEEPGEMM = _DeepGemmKernel(
            grouped_bf16_matmul_nt=nt,
            grouped_bf16_matmul_nn=nn,
            m_alignment=int(alignment()),
        )
    return _DEEPGEMM


def _is_sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 10


def _build_grouped_layout(expert_ids: torch.Tensor, num_experts: int, alignment: int, use_psum: bool):
    device = expert_ids.device
    num_rows = expert_ids.numel()
    histogram_input = expert_ids.float() if device.type == "cpu" else expert_ids.int()
    counts = torch.histc(histogram_input, bins=num_experts, min=0, max=num_experts - 1).long()
    aligned = ((counts + alignment - 1) // alignment) * alignment
    total_padded = num_rows + min(num_rows, num_experts) * (alignment - 1)
    padding = aligned - counts
    cumulative = F.pad(padding.cumsum(0), (1, 0))
    sorted_to_padded = torch.arange(num_rows, device=device) + cumulative[expert_ids]
    if use_psum:
        grouped_layout = aligned.cumsum(0).int()
    else:
        grouped_layout = torch.full((total_padded,), -1, device=device, dtype=torch.int32)
        grouped_layout[sorted_to_padded] = torch.where(
            expert_ids < num_experts, expert_ids.int(), torch.tensor(-1, device=device)
        )
    return sorted_to_padded, grouped_layout, total_padded


def _dispatch_routed(hidden_states, top_k_index, top_k_weights, num_experts, alignment, use_psum, expert_parallel):
    num_top_k = top_k_index.size(-1)
    expert_ids = top_k_index.reshape(-1)
    weights = top_k_weights.reshape(-1)
    expert_ids_sorted, permutation = torch.sort(expert_ids, stable=True)
    sorted_hidden = hidden_states[permutation // num_top_k]
    sorted_weights = weights[permutation]
    sorted_to_padded, grouped_layout, total_padded = _build_grouped_layout(
        expert_ids_sorted, num_experts, alignment, use_psum
    )
    sentinel_mask = None
    if expert_parallel:
        sentinel_mask = (expert_ids_sorted >= num_experts).unsqueeze(-1)
        expert_ids_sorted.clamp_(max=num_experts - 1)
    return (
        sorted_hidden,
        sorted_weights,
        expert_ids_sorted,
        sentinel_mask,
        permutation,
        sorted_to_padded,
        grouped_layout,
        total_padded,
    )


def _pad_rows(tensor, sorted_to_padded, total_padded):
    padded = torch.empty(total_padded, *tensor.shape[1:], device=tensor.device, dtype=tensor.dtype)
    padded[sorted_to_padded] = tensor
    return padded


def _combine_routed(out, sorted_weights, sentinel_mask, permutation, num_tokens, num_top_k, hidden_dim, dtype):
    weighted = out * sorted_weights.to(out.dtype).unsqueeze(-1)
    if sentinel_mask is not None:
        weighted = weighted.masked_fill(sentinel_mask, 0.0)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel(), device=out.device)
    return weighted[inverse].view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(dtype)


def deepgemm_bf16_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(
            f"DeepGEMM experts path requires bfloat16 hidden states, got {hidden_states.dtype}"
        )
    kernel = _deepgemm_kernel()
    matmul = kernel.grouped_bf16_matmul_nn if self.is_transposed else kernel.grouped_bf16_matmul_nt
    use_psum = _is_sm100()
    device = hidden_states.device
    num_top_k = top_k_index.size(-1)
    num_tokens, hidden_dim = hidden_states.shape

    (
        sorted_hidden,
        sorted_weights,
        expert_ids,
        sentinel_mask,
        permutation,
        sorted_to_padded,
        grouped_layout,
        total_padded,
    ) = _dispatch_routed(
        hidden_states,
        top_k_index,
        top_k_weights,
        self.num_experts,
        kernel.m_alignment,
        use_psum,
        self._is_expert_parallel,
    )

    up_weight = self.gate_up_proj if self.has_gate else self.up_proj
    up_bias = (self.gate_up_proj_bias if self.has_gate else self.up_proj_bias) if self.has_bias else None
    down_bias = self.down_proj_bias if self.has_bias else None

    up_dim = up_weight.shape[-1] if self.is_transposed else up_weight.shape[1]
    up_input = _pad_rows(sorted_hidden, sorted_to_padded, total_padded)
    up_output = torch.empty(total_padded, up_dim, device=device, dtype=hidden_states.dtype)
    matmul(up_input, up_weight, up_output, grouped_layout, use_psum_layout=use_psum)
    if self.has_bias:
        up_output.index_add_(0, sorted_to_padded, up_bias[expert_ids])
    if self.has_gate:
        up_output = self._apply_gate(up_output)
    else:
        up_output = self.act_fn(up_output)

    output = torch.empty(total_padded, hidden_dim, device=device, dtype=hidden_states.dtype)
    matmul(up_output, self.down_proj, output, grouped_layout, use_psum_layout=use_psum)
    if self.has_bias:
        output.index_add_(0, sorted_to_padded, down_bias[expert_ids])
    output = output[sorted_to_padded]
    if self.has_post_expert_norm:
        output = self._apply_post_expert_norm(output, expert_ids)
    return _combine_routed(
        output,
        sorted_weights,
        sentinel_mask,
        permutation,
        num_tokens,
        num_top_k,
        hidden_dim,
        hidden_states.dtype,
    )


def sonicmoe_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    if not self.has_gate:
        raise ValueError("sonicmoe requires gated experts (has_gate=True)")
    if self.has_post_expert_norm:
        raise ValueError(
            "The `sonicmoe` experts implementation does not support experts with a post-expert norm."
        )
    if getattr(self, "limit", None) is not None:
        raise ValueError("The `sonicmoe` experts implementation does not support expert clipping.")

    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    token_indices = (
        torch.arange(num_tokens, device=hidden_states.device)
        .unsqueeze(1)
        .expand(-1, num_top_k)
        .reshape(-1)
        .int()
    )
    router_scores = top_k_weights.reshape(-1).to(hidden_states.dtype)
    expert_ids = top_k_index.reshape(-1).int()

    up_bias = self.gate_up_proj_bias if self.has_bias else None
    down_bias = self.down_proj_bias if self.has_bias else None
    activation = getattr(self.config, "hidden_act", "silu").lower()
    if activation not in _ACTIVATION_NAMES:
        raise ValueError(
            f"sonicmoe does not support the {activation!r} activation; "
            f"expected one of {sorted(_ACTIVATION_NAMES)}."
        )

    permutation = (2, 1, 0) if self.is_transposed else (1, 2, 0)
    up_weight = self.gate_up_proj.permute(*permutation)
    down_weight = self.down_proj.permute(*permutation)

    activation_enum, routing = _sonicmoe_kernel()
    output, _ = routing(
        hidden_states,
        router_scores,
        token_indices,
        expert_ids,
        up_weight,
        up_bias,
        down_weight,
        down_bias,
        E=self.num_experts,
        activation_type=getattr(activation_enum, _ACTIVATION_NAMES[activation].upper()),
        is_inference_mode_enabled=not torch.is_grad_enabled(),
        concat_layout=self.is_concatenated,
        stream_id=None,
    )
    return output


__all__ = ["deepgemm_bf16_experts_forward", "sonicmoe_experts_forward"]
