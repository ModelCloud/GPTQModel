# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned IQuest-Q1 decoder on the Transformers 5.26 ABI."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix

from ..native.auto import NativeModelBase
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    can_return_tuple,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_iquest_q1 import IQuestQ1Config
from .generation_iquest_q1 import IQuestQ1GenerationConfig


_NEG_INF = float("-inf")


def _diag_batch(tensor: torch.Tensor) -> torch.Tensor:
    """Fixture diagnostics omit a singleton batch axis."""
    return tensor.squeeze(0) if tensor.shape[0] == 1 else tensor


def _put_diag(diagnostics, key: str, value: torch.Tensor) -> None:
    if diagnostics is not None:
        diagnostics[key] = _diag_batch(value)


class IQuestQ1Cache(DynamicCache):
    """Dynamic cache retaining all entries plus per-key positions."""

    def __init__(self):
        super().__init__()
        self.key_positions: dict[int, torch.Tensor] = {}

    def update(
        self, key_states, value_states, layer_idx, *args, positions=None, **kwargs
    ):
        past_length = self.get_seq_length(layer_idx)
        incoming_length = key_states.shape[-2]
        batch = key_states.shape[0]
        if positions is None:
            positions = (
                torch.arange(
                    past_length,
                    past_length + incoming_length,
                    device=key_states.device,
                    dtype=torch.long,
                )
                .unsqueeze(0)
                .expand(batch, -1)
            )
        else:
            positions = positions.to(device=key_states.device, dtype=torch.long)
            if positions.ndim == 1:
                positions = positions.unsqueeze(0).expand(batch, -1)
            if positions.shape != (batch, incoming_length):
                raise ValueError(
                    "cache positions must match the incoming batch and sequence length"
                )
        keys, values = super().update(
            key_states, value_states, layer_idx, *args, **kwargs
        )
        previous = self.key_positions.get(layer_idx)
        if previous is None:
            self.key_positions[layer_idx] = positions
        else:
            self.key_positions[layer_idx] = torch.cat((previous, positions), dim=-1)
        return keys, values

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if tokens_to_remove:
            for layer_idx, positions in list(self.key_positions.items()):
                self.key_positions[layer_idx] = positions[:, :tokens_to_remove]

    def reset(self) -> None:
        super().reset()
        self.key_positions.clear()

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        for layer_idx, positions in list(self.key_positions.items()):
            self.key_positions[layer_idx] = positions.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        for layer_idx, positions in list(self.key_positions.items()):
            self.key_positions[layer_idx] = positions.index_select(
                0, indices.to(positions.device)
            )

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        for layer_idx, positions in list(self.key_positions.items()):
            self.key_positions[layer_idx] = positions.index_select(
                0, beam_idx.to(positions.device)
            )


class IQuestQ1RMSNorm(nn.Module):
    """RMSNorm with an FP32-promoted gain and one final rounding."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        normed = values * torch.rsqrt(
            values.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return (normed * self.weight.float()).to(hidden_states.dtype)


def _resize_mask(
    mask: torch.Tensor, batch: int, heads: int, queries: int, keys: int
) -> torch.Tensor:
    if mask.ndim != 4:
        raise ValueError(
            "4-D attention masks must have shape [batch, heads, query, key]"
        )
    if mask.shape[0] not in (1, batch):
        raise ValueError(
            f"4-D attention mask batch {mask.shape[0]} does not match {batch}"
        )
    if mask.shape[1] not in (1, heads):
        raise ValueError(
            f"4-D attention mask heads {mask.shape[1]} does not match {heads}"
        )
    if mask.shape[2] not in (1, queries):
        raise ValueError(
            f"4-D attention mask query length {mask.shape[2]} does not match {queries}"
        )
    if mask.shape[3] not in (1, keys):
        raise ValueError(
            f"4-D attention mask key length {mask.shape[3]} does not match {keys}"
        )
    permitted = mask.bool() if mask.dtype == torch.bool else mask == 0
    if mask.shape[0] == 1:
        permitted = permitted.expand(batch, -1, -1, -1)
    if mask.shape[1] == 1:
        permitted = permitted.expand(-1, heads, -1, -1)
    if mask.shape[2] == 1:
        permitted = permitted.expand(-1, -1, queries, -1)
    if mask.shape[3] == 1:
        permitted = permitted.expand(-1, -1, -1, keys)
    return permitted


class IQuestQ1Attention(nn.Module):
    def __init__(self, config: IQuestQ1Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = (
            float(config.softmax_scale)
            if config.softmax_scale is not None
            else float(self.head_dim) ** -0.5
        )
        self.q = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.v = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.out = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.q_norm = IQuestQ1RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = IQuestQ1RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if config.enable_sink_attention:
            self.sink_key = nn.Parameter(
                torch.empty(self.num_key_value_heads, self.head_dim)
            )
        else:
            self.sink_key = None

    def _head_sink(self) -> torch.Tensor:
        groups = self.num_heads // self.num_key_value_heads
        head_ids = torch.arange(
            self.num_heads, device=self.sink_key.device, dtype=torch.long
        )
        return self.sink_key[head_ids // groups]

    def _allowed_mask(
        self,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        attention_mask,
    ) -> torch.Tensor:
        batch = query_positions.shape[0]
        queries = query_positions.shape[1]
        keys = key_positions.shape[1]
        allowed = key_positions.unsqueeze(1) <= query_positions.unsqueeze(2)
        if self.layer_type == "sliding_attention":
            window = self.config.sliding_window
            allowed = allowed & (
                (query_positions.unsqueeze(2) - key_positions.unsqueeze(1)) < window
            )
        allowed = allowed.unsqueeze(1).expand(
            batch, self.num_heads, queries, keys
        )
        if attention_mask is None:
            return allowed
        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            if attention_mask.shape != (batch, keys):
                raise ValueError(
                    "2-D attention_mask must have shape "
                    f"[{batch}, {keys}], got {tuple(attention_mask.shape)}"
                )
            return allowed & attention_mask.to(device=allowed.device).bool()[
                :, None, None, :
            ].expand_as(allowed)
        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
            return allowed & _resize_mask(
                attention_mask.to(device=allowed.device),
                batch,
                self.num_heads,
                queries,
                keys,
            )
        raise ValueError(
            "attention_mask must be a 2-D padding mask or a 4-D attention mask"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        cache=None,
        rotary_emb: PatternRotaryEmbedding | None = None,
        output_attentions: bool = False,
        diagnostics: dict | None = None,
    ):
        batch, seq_len, _ = hidden_states.shape
        prefix = f"layers/{self.layer_idx}/"

        q_pre = self.q(hidden_states).view(
            batch, seq_len, self.num_heads, self.head_dim
        )
        k_pre = self.k(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        v_pre = self.v(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        _put_diag(diagnostics, prefix + "q_pre", q_pre)
        _put_diag(diagnostics, prefix + "k_pre", k_pre)
        _put_diag(diagnostics, prefix + "v_pre", v_pre)
        _put_diag(
            diagnostics,
            prefix + "qkv_proj",
            torch.cat(
                (
                    q_pre.reshape(batch, seq_len, -1),
                    k_pre.reshape(batch, seq_len, -1),
                    v_pre.reshape(batch, seq_len, -1),
                ),
                dim=-1,
            ),
        )

        q_norm = self.q_norm(q_pre)
        k_norm = self.k_norm(k_pre)
        _put_diag(diagnostics, prefix + "q_norm", q_norm)
        _put_diag(diagnostics, prefix + "k_norm", k_norm)

        if (
            rotary_emb is not None
            and self.layer_idx not in self.config.no_rope_layers
        ):
            cos, sin = rotary_emb(hidden_states, position_ids, self.layer_type)
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
            q_rope = apply_rotary_prefix(
                q_norm.float(), cos, sin
            ).to(q_norm.dtype)
            k_rope = apply_rotary_prefix(
                k_norm.float(), cos, sin
            ).to(k_norm.dtype)
        else:
            q_rope = q_norm
            k_rope = k_norm
        _put_diag(diagnostics, prefix + "q_rope", q_rope)
        _put_diag(diagnostics,
                   prefix + "k_rope", k_rope)

        q = q_rope.transpose(1, 2)
        k = k_rope.transpose(1, 2)
        v = v_pre.transpose(1, 2)

        if cache is not None:
            past_length = int(cache.get_seq_length(self.layer_idx))
            if isinstance(cache, IQuestQ1Cache):
                k, v = cache.update(k, v, self.layer_idx, positions=position_ids)
                key_positions = cache.key_positions[self.layer_idx]
            else:
                k, v = cache.update(k, v, self.layer_idx)
                key_positions = torch.cat(
                    (
                        torch.arange(
                            past_length, device=position_ids.device, dtype=torch.long
                        )
                        .unsqueeze(0)
                        .expand(batch, -1),
                        position_ids,
                    ),
                    dim=1,
                )
        else:
            key_positions = position_ids

        allowed = self._allowed_mask(position_ids, key_positions, attention_mask)
        _put_diag(
            diagnostics,
            prefix + "attention_mask",
            allowed.permute(0, 2, 1, 3),
        )

        key_states = repeat_kv(k, self.num_key_value_groups)
        value_states = repeat_kv(v, self.num_key_value_groups)
        qf = q.float()
        kf = key_states.float()
        vf = value_states.float()
        scores = torch.matmul(qf, kf.transpose(-2, -1)) * self.scaling
        masked_scores = scores.masked_fill(~allowed, _NEG_INF)
        if diagnostics is not None:
            diagnostics[prefix + "attention_scores"] = _diag_batch(
                masked_scores.permute(0, 2, 1, 3).contiguous()
            )

        lse = torch.logsumexp(masked_scores, dim=-1)
        finite = torch.isfinite(lse)
        safe_lse = torch.where(finite, lse, torch.zeros_like(lse))
        base_weights = torch.exp(masked_scores - safe_lse.unsqueeze(-1))
        base_weights = torch.where(
            finite.unsqueeze(-1), base_weights, torch.zeros_like(base_weights)
        )

        # The released CUDA reference uses FlashAttention-style online softmax:
        # probabilities are rounded to the model dtype before the value matmul,
        # then renormalized by the FP32 sum.  Diagnostics also retain the exact
        # FP32 reconstruction from the logged scores and values.
        row_max = masked_scores.max(dim=-1, keepdim=True).values
        row_max_finite = torch.isfinite(row_max)
        safe_row_max = torch.where(row_max_finite, row_max, torch.zeros_like(row_max))
        probabilities = torch.exp(masked_scores - safe_row_max)
        probabilities = torch.where(
            row_max_finite, probabilities, torch.zeros_like(probabilities)
        )
        probability_dtype = q_rope.dtype
        probabilities_rounded = probabilities.to(probability_dtype).float()
        denominator = probabilities.sum(dim=-1, keepdim=True)
        safe_denominator = torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        pre_context_flash_fp32 = (
            torch.matmul(probabilities_rounded, vf) / safe_denominator
        )
        pre_context_flash_fp32 = torch.where(
            denominator > 0, pre_context_flash_fp32, torch.zeros_like(pre_context_flash_fp32)
        )
        pre_context_reconstructed_fp32 = torch.matmul(base_weights, vf)

        if self.sink_key is not None:
            sink = self._head_sink().float()
            sink_logits = (
                (qf * sink.unsqueeze(0).unsqueeze(2)).sum(dim=-1) * self.scaling
            )
            phi = torch.sigmoid(lse - sink_logits)
        else:
            sink_logits = None
            phi = torch.ones_like(lse)

        real_weights = base_weights * phi.unsqueeze(-1)
        sink_weight = (1.0 - phi).unsqueeze(-1)
        weights = torch.cat((real_weights, sink_weight), dim=-1)

        pre_context = pre_context_flash_fp32.to(v_pre.dtype)
        context_fp32 = pre_context.float() * phi.unsqueeze(-1)
        reconstructed_context_fp32 = (
            pre_context_reconstructed_fp32 * phi.unsqueeze(-1)
        )
        context = context_fp32.to(v_pre.dtype).transpose(1, 2).reshape(
            batch, seq_len, self.num_heads * self.head_dim
        )
        raw_output = context
        output = self.out(context)

        if diagnostics is not None:
            diagnostics[prefix + "attention_lse"] = _diag_batch(lse)
            diagnostics[prefix + "attention_weights"] = _diag_batch(
                weights.permute(0, 2, 1, 3).contiguous()
            )
            diagnostics[prefix + "attention_context"] = _diag_batch(
                context_fp32.to(v_pre.dtype).transpose(1, 2)
            )
            diagnostics[prefix + "attention_context_pre_sink"] = _diag_batch(
                pre_context.transpose(1, 2)
            )
            diagnostics[
                prefix + "attention_context_reconstructed_fp32"
            ] = _diag_batch(reconstructed_context_fp32.transpose(1, 2))
            diagnostics[
                prefix + "attention_context_pre_sink_reconstructed_fp32"
            ] = _diag_batch(pre_context_reconstructed_fp32.transpose(1, 2))
            if sink_logits is not None:
                diagnostics[prefix + "attention_sink_logits"] = _diag_batch(
                    sink_logits.transpose(1, 2)
                )
                diagnostics[prefix + "attention_phi"] = _diag_batch(
                    phi.transpose(1, 2)
                )
                diagnostics[prefix + "sink_key"] = self.sink_key
            diagnostics[prefix + "attention_raw_output"] = _diag_batch(raw_output)
            diagnostics[prefix + "self_attn_output"] = _diag_batch(output)
            diagnostics[prefix + "o_proj_output"] = _diag_batch(output)

        return output, weights if output_attentions else None


class IQuestQ1MLP(nn.Module):
    """Dense SwiGLU branch used by layer 0."""

    def __init__(self, config: IQuestQ1Config, width: int):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, diagnostics=None, layer_idx: int = 0
    ) -> torch.Tensor:
        prefix = f"layers/{layer_idx}/"
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        activated = F.silu(gate) * up
        output = self.down(activated)
        if diagnostics is not None:
            diagnostics[prefix + "dense_gate"] = _diag_batch(gate)
            diagnostics[prefix + "dense_up"] = _diag_batch(up)
            diagnostics[prefix + "dense_act"] = _diag_batch(activated)
            diagnostics[prefix + "dense_down"] = _diag_batch(output)
        return output


class IQuestQ1Router(nn.Linear):
    def __init__(self, config: IQuestQ1Config):
        super().__init__(config.hidden_size, config.experts, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.float(), self.weight.float())


class IQuestQ1Experts(nn.Module):
    """Packed routed-expert projections with generic expert defusion metadata."""

    def __init__(self, config: IQuestQ1Config):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.expert_width
        self.gate = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.up = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.is_transposed = False
        self.has_gate = True
        self.has_bias = False
        self.is_concatenated = True
        self._is_expert_parallel = False

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        diagnostics=None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        tokens = flat.shape[0]
        selected = top_k_index.shape[-1]
        dtype = hidden_states.dtype
        prefix = f"layers/{layer_idx}/"

        if diagnostics is not None:
            gates = torch.empty(
                (tokens, selected, self.intermediate_dim),
                dtype=dtype,
                device=flat.device,
            )
            ups = torch.empty_like(gates)
            acts = torch.empty_like(gates)
            downs = torch.empty(
                (tokens, selected, self.hidden_dim),
                dtype=dtype,
                device=flat.device,
            )
            contribs = torch.empty_like(downs)
            weighted = torch.zeros(
                (tokens, self.hidden_dim), dtype=torch.float32, device=flat.device
            )
            weighted_output = torch.zeros(
                (tokens, self.hidden_dim), dtype=torch.float32, device=flat.device
            )
            for token in range(tokens):
                row = flat[token]
                for slot in range(selected):
                    expert_id = int(top_k_index[token, slot].item())
                    weight = top_k_weights[token, slot].float()
                    gate = F.linear(row, self.gate[expert_id])
                    up = F.linear(row, self.up[expert_id])
                    # The reconstructed per-slot diagnostics use a single FP32
                    # activation rounding and BF16 down output.  The fused
                    # captured kernel uses a BF16 activation buffer and keeps
                    # the down accumulation in FP32 until the weighted result
                    # is rounded to the model dtype.
                    act = (F.silu(gate.float()) * up.float()).to(dtype)
                    kernel_act = F.silu(gate) * up
                    down = F.linear(act, self.down[expert_id])
                    down_fp32 = F.linear(
                        kernel_act.float(), self.down[expert_id].float()
                    )
                    contribution = down.float() * weight
                    weighted_contribution = (down_fp32 * weight).to(dtype)
                    gates[token, slot] = gate
                    ups[token, slot] = up
                    acts[token, slot] = act
                    downs[token, slot] = down
                    contribs[token, slot] = contribution.to(dtype)
                    weighted[token] += contribution
                    weighted_output[token] += weighted_contribution.float()
            out = weighted_output.to(dtype)
            seq_shape = original_shape[:-1]
            diagnostics[prefix + "expert_gate"] = _diag_batch(
                gates.reshape(*seq_shape, selected, self.intermediate_dim)
            )
            diagnostics[prefix + "expert_up"] = _diag_batch(ups.reshape(
                *seq_shape, selected, self.intermediate_dim
            ))
            diagnostics[prefix + "expert_act"] = _diag_batch(acts.reshape(
                *seq_shape, selected, self.intermediate_dim
            ))
            diagnostics[prefix + "expert_down"] = _diag_batch(downs.reshape(
                *seq_shape, selected, self.hidden_dim
            ))
            diagnostics[prefix + "expert_weighted_contributions"] = _diag_batch(  # noqa: E501
                contribs.reshape(*seq_shape, selected, self.hidden_dim)
            )
            diagnostics[prefix + "expert_weighted_sum_fp32"] = _diag_batch(  # noqa: E501
                weighted.reshape(*seq_shape, self.hidden_dim)
            )
            diagnostics[prefix + "expert_weighted_sum_bf16"] = _diag_batch(  # noqa: E501
                weighted.to(dtype).reshape(*seq_shape, self.hidden_dim)
            )
            return out.reshape(original_shape)

        expert_ids, slots = top_k_index.flatten().sort(stable=True)
        experts = torch.arange(1, self.num_experts + 1, device=expert_ids.device)
        ends = torch.searchsorted(expert_ids, experts).tolist()
        flat_weights = top_k_weights.flatten()
        accumulation = torch.zeros(
            (tokens, self.hidden_dim), dtype=torch.float32, device=flat.device
        )
        start = 0
        for expert_idx, end in enumerate(ends):
            if start == end:
                continue
            token_rows = slots[start:end] // selected
            expert_hidden = flat[token_rows]
            gate = F.linear(expert_hidden, self.gate[expert_idx])
            up = F.linear(expert_hidden, self.up[expert_idx])
            act = F.silu(gate) * up
            down_fp32 = F.linear(act.float(), self.down[expert_idx].float())
            weight = flat_weights[slots[start:end]].float().unsqueeze(-1)
            weighted = (down_fp32 * weight).to(dtype)
            accumulation.index_add_(0, token_rows, weighted.float())
            start = end
        return accumulation.to(dtype).reshape(original_shape)


class IQuestQ1MoE(nn.Module):
    def __init__(self, config: IQuestQ1Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.router = IQuestQ1Router(config)
        self.experts = IQuestQ1Experts(config)

    def _route(self, router_logits: torch.Tensor):
        order = torch.argsort(router_logits, dim=-1, descending=True, stable=True)
        top_k_index = order[:, : self.config.experts_per_token]
        selected = router_logits.gather(-1, top_k_index)
        top_k_weights = torch.softmax(selected, dim=-1)
        return top_k_index, top_k_weights

    def forward(
        self, hidden_states: torch.Tensor, diagnostics=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = f"layers/{self.layer_idx}/"
        original_shape = hidden_states.shape
        seq_shape = original_shape[:-1]
        flat = hidden_states.reshape(-1, original_shape[-1])
        router_logits = self.router(flat)
        top_k_index, top_k_weights = self._route(router_logits)
        if diagnostics is not None:
            diagnostics[prefix + "moe_input_hidden"] = _diag_batch(hidden_states)
            diagnostics[prefix + "router_logits"] = _diag_batch_flat(
                router_logits.reshape(*seq_shape, router_logits.shape[-1])
            )
            diagnostics[prefix + "moe_router_gating_output"] = diagnostics[
                prefix + "router_logits"
            ]
            diagnostics[prefix + "router_topk_ids"] = _diag_batch_flat(
                top_k_index.to(torch.int32).reshape(
                    *seq_shape, top_k_index.shape[-1]
                )
            )
            diagnostics[prefix + "router_topk_weights"] = _diag_batch_flat(
                top_k_weights.reshape(*seq_shape, top_k_weights.shape[-1])
            )
        if diagnostics is None:
            routed = self.experts(
                flat, top_k_index, top_k_weights
            ).reshape(original_shape)
        else:
            routed = self.experts(
                flat,
                top_k_index,
                top_k_weights,
                diagnostics=diagnostics,
                layer_idx=self.layer_idx,
            ).reshape(original_shape)
        return routed, router_logits


def _diag_batch_flat(tensor: torch.Tensor) -> torch.Tensor:
    return _diag_batch(tensor)


class IQuestQ1DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: IQuestQ1Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_dense = layer_idx in config.mlp_only_layers
        self.input_layernorm = IQuestQ1RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = IQuestQ1Attention(config, layer_idx)
        self.attn_out_norm = IQuestQ1RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = IQuestQ1RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if self.is_dense:
            self.mlp = IQuestQ1MLP(config, config.dense_intermediate_size)
        else:
            self.mlp = IQuestQ1MoE(config, layer_idx)
        if layer_idx == 0:
            self.ffn_out_norm = IQuestQ1RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        cache=None,
        rotary_emb=None,
        output_attentions: bool = False,
        diagnostics: dict | None = None,
        **kwargs,
    ):
        del kwargs
        prefix = f"layers/{self.layer_idx}/"
        _put_diag(diagnostics, prefix + "hidden_states_in", hidden_states)

        attention_norm = self.input_layernorm(hidden_states)
        _put_diag(diagnostics, prefix + "attention_norm", attention_norm)
        attn_output, attn_weights = self.self_attn(
            attention_norm,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            rotary_emb=rotary_emb,
            output_attentions=output_attentions,
            diagnostics=diagnostics,
        )
        attn_out_norm = self.attn_out_norm(attn_output)
        _put_diag(diagnostics, prefix + "attn_out_norm", attn_out_norm)
        if self.layer_idx == 0:
            attn_scale = self.config.first_layer_attn_out_scale
            residual_base = hidden_states
        else:
            attn_scale = self.config.attn_out_scale
            residual_base = attention_norm
        attn_out_scaled = attn_out_norm * attn_scale
        _put_diag(diagnostics, prefix + "attn_out_scaled", attn_out_scaled)
        residual_after_attn = residual_base + attn_out_scaled
        _put_diag(
            diagnostics, prefix + "residual_after_attn", residual_after_attn
        )

        feed_forward_norm = self.post_attention_layernorm(residual_after_attn)
        _put_diag(
            diagnostics, prefix + "feed_forward_norm", feed_forward_norm
        )
        router_logits = None
        if self.is_dense:
            mlp_raw = self.mlp(
                feed_forward_norm,
                diagnostics=diagnostics,
                layer_idx=self.layer_idx,
            )
        else:
            mlp_raw, router_logits = self.mlp(
                feed_forward_norm, diagnostics=diagnostics
            )
            _put_diag(
                diagnostics, prefix + "experts_output_captured", mlp_raw
            )
        _put_diag(diagnostics, prefix + "mlp_raw", mlp_raw)

        if self.layer_idx == 0:
            ffn_out_norm = self.ffn_out_norm(mlp_raw)
            _put_diag(diagnostics, prefix + "ffn_out_norm", ffn_out_norm)
            ffn_out_scaled = ffn_out_norm * self.config.first_layer_ffn_out_scale
        else:
            ffn_out_scaled = mlp_raw * self.config.ffn_out_scale
        _put_diag(diagnostics, prefix + "ffn_out_scaled", ffn_out_scaled)

        layer_output = residual_after_attn + ffn_out_scaled
        _put_diag(diagnostics, prefix + "layer_output", layer_output)
        return layer_output, attn_weights, router_logits


class IQuestQ1Model(NativeModelBase):
    config_class = IQuestQ1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _no_split_modules = ["IQuestQ1DecoderLayer"]

    def __init__(self, config: IQuestQ1Config):
        super().__init__(config)
        if config.use_over_encoding:
            raise NotImplementedError(
                "IQuest-Q1 over-encoding is not implemented in this port"
            )
        self.gradient_checkpointing = False
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                IQuestQ1DecoderLayer(config, layer_idx)
                for layer_idx in range(config.layers_hidden)
            ]
        )
        self.norm = IQuestQ1RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.rotary_emb = PatternRotaryEmbedding(
            config,
            layer_types=list(dict.fromkeys(config.layer_types)),
        )
        describe_text_model(self)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.02
        if isinstance(module, IQuestQ1RMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, IQuestQ1Experts):
            for parameter in module.parameters(recurse=False):
                init.normal_(parameter, mean=0.0, std=std)
        elif isinstance(module, IQuestQ1Attention):
            if module.sink_key is not None:
                init.normal_(module.sink_key, mean=0.0, std=std)
        elif isinstance(module, nn.Linear):
            if module.weight is not None:
                init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=std)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @deprecate_kwarg(
        "past_key_values", "5.40.0", new_name="cache", expose_in_signature=True
    )
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        cache=None,
        use_cache=None,
        output_hidden_states=None,
        output_attentions=None,
        output_router_logits=None,
        return_dict=None,
        diagnostics=None,
        **kwargs,
    ):
        del return_dict, kwargs
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Provide exactly one of `input_ids` or `inputs_embeds`"
            )

        if input_ids is not None:
            if not isinstance(input_ids, torch.Tensor):
                raise ValueError("`input_ids` must be a tensor")
            if input_ids.ndim != 2:
                raise ValueError(
                    "`input_ids` must have shape [batch, sequence], got "
                    f"{tuple(input_ids.shape)}"
                )
            if (
                input_ids.is_floating_point()
                or input_ids.is_complex()
                or input_ids.dtype == torch.bool
            ):
                raise ValueError("`input_ids` must be an integer tensor")
            if input_ids.numel():
                low = int(input_ids.amin().item())
                high = int(input_ids.amax().item())
                if low < 0 or high >= self.config.vocab:
                    raise ValueError(
                        "`input_ids` contains an id outside the embedding table"
                    )
            batch_size, seq_len = input_ids.shape
            device = input_ids.device
            hidden_states = self.token_embedding(input_ids)
        else:
            if not isinstance(inputs_embeds, torch.Tensor):
                raise ValueError("`inputs_embeds` must be a tensor")
            if inputs_embeds.ndim != 3:
                raise ValueError(
                    "`inputs_embeds` must have shape "
                    "[batch, sequence, hidden_size], got "
                    f"{tuple(inputs_embeds.shape)}"
                )
            if not inputs_embeds.is_floating_point():
                raise ValueError("`inputs_embeds` must be floating point")
            if inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ValueError(
                    "`inputs_embeds` hidden dimension does not match config"
                )
            batch_size, seq_len = inputs_embeds.shape[:2]
            device = inputs_embeds.device
            hidden_states = inputs_embeds

        if seq_len == 0:
            raise ValueError("The input sequence must be nonempty")

        if use_cache is None:
            use_cache = bool(self.config.use_cache)
        if cache is not None and not isinstance(cache, DynamicCache):
            raise ValueError(
                "`cache` must be a DynamicCache-compatible instance"
            )
        if not use_cache:
            cache = None
        elif cache is None:
            cache = IQuestQ1Cache()

        past_length = int(cache.get_seq_length(0)) if cache is not None else 0
        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            expected = past_length + seq_len
            if attention_mask.shape != (batch_size, expected):
                raise ValueError(
                    "2-D `attention_mask` must have shape "
                    f"[{batch_size}, {expected}], got "
                    f"{tuple(attention_mask.shape)}"
                )

        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + seq_len,
                    dtype=torch.long,
                    device=device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
        else:
            if not isinstance(position_ids, torch.Tensor):
                raise ValueError("`position_ids` must be a tensor")
            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)
            if position_ids.ndim != 2:
                raise ValueError(
                    "`position_ids` must have shape [sequence] or "
                    "[batch, sequence]"
                )
            if position_ids.shape[-1] != seq_len or position_ids.shape[0] not in (
                1,
                batch_size,
            ):
                raise ValueError(
                    "`position_ids` must have shape "
                    f"[{seq_len}] or [1 or {batch_size}, {seq_len}], got "
                    f"{tuple(position_ids.shape)}"
                )
            position_ids = position_ids.to(device=device, dtype=torch.long)
            if position_ids.shape[0] == 1 and batch_size != 1:
                position_ids = position_ids.expand(batch_size, -1)
            if position_ids.numel():
                low = int(position_ids.amin().item())
                high = int(position_ids.amax().item())
                if low < 0 or high >= self.config.max_position_embeddings:
                    raise ValueError(
                        "`position_ids` must be nonnegative and below "
                        "`max_position_embeddings`"
                    )

        if output_hidden_states is None:
            output_hidden_states = bool(self.config.output_hidden_states)
        if output_attentions is None:
            output_attentions = bool(self.config.output_attentions)
        if output_router_logits is None:
            output_router_logits = False

        hidden_states_history = [hidden_states] if output_hidden_states else None
        all_attentions = [] if output_attentions else None
        all_router_logits = [] if output_router_logits else None
        _put_diag(
            diagnostics, "model/embedding_output", hidden_states
        )

        for layer in self.layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                rotary_emb=self.rotary_emb,
                output_attentions=output_attentions,
                diagnostics=diagnostics,
            )
            hidden_states = layer_outputs[0]
            if output_hidden_states:
                hidden_states_history.append(hidden_states)
            if output_attentions and layer_outputs[1] is not None:
                all_attentions.append(layer_outputs[1])
            if output_router_logits and layer_outputs[2] is not None:
                all_router_logits.append(layer_outputs[2])

        last_hidden_state = self.norm(hidden_states)
        _put_diag(
            diagnostics, "model/final_norm_output", last_hidden_state
        )
        _put_diag(
            diagnostics, "model/model_output", last_hidden_state
        )
        return MoeModelOutputWithPast(
            last_hidden_state=last_hidden_state,
            cache=cache,
            hidden_states=tuple(hidden_states_history)
            if output_hidden_states
            else None,
            attentions=tuple(all_attentions) if output_attentions else None,
            router_logits=tuple(all_router_logits)
            if output_router_logits
            else None,
        )


class IQuestQ1ForCausalLM(NativeModelBase, GenerationMixin):
    config_class = IQuestQ1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _no_split_modules = ["IQuestQ1DecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    generation_config_class = IQuestQ1GenerationConfig

    def __init__(self, config: IQuestQ1Config):
        super().__init__(config)
        self.gradient_checkpointing = False
        self.model = IQuestQ1Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab, bias=False
        )
        describe_text_model(self)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(
            self.model.token_embedding, value
        )

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    def _init_weights(self, module: nn.Module) -> None:
        self.model._init_weights(module)

    @staticmethod
    def _select_positions(tensor: torch.Tensor, logits_to_keep):
        if logits_to_keep is None:
            return tensor
        if isinstance(logits_to_keep, bool):
            raise ValueError(
                "`logits_to_keep` must be an integer, tensor, or zero"
            )
        if isinstance(logits_to_keep, int):
            if logits_to_keep == 0:
                return tensor
            if logits_to_keep < 0:
                raise ValueError("`logits_to_keep` must be nonnegative")
            return tensor[:, -logits_to_keep:, :]
        if isinstance(logits_to_keep, torch.Tensor):
            return slice_logits_to_keep(tensor, logits_to_keep)
        raise ValueError(
            "`logits_to_keep` must be zero, a positive integer, or a tensor of positions"
        )

    def _logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.enable_lm_head_fp32:
            logits = F.linear(
                hidden_states.float(), self.lm_head.weight.float()
            )
        else:
            logits = self.lm_head(hidden_states)
        if self.config.logit_scale != 1.0:
            logits = logits * self.config.logit_scale
        return logits

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ) -> bool:
        implementation = generation_config.cache_implementation
        if (
            model_kwargs.get("cache") is None
            and generation_config.use_cache is not False
            and implementation in (None, "dynamic", "offloaded")
        ):
            model_kwargs["cache"] = IQuestQ1Cache()
            return
        return super()._prepare_cache_for_generation(
            generation_config,
            model_kwargs,
            generation_mode,
            batch_size,
            max_cache_length,
        )

    @can_return_tuple
    @deprecate_kwarg(
        "past_key_values", "5.40.0", new_name="cache", expose_in_signature=True
    )
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        logits_to_keep=0,
        return_dict=None,
        diagnostics=None,
        **kwargs,
    ):
        del return_dict, kwargs
        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
            diagnostics=diagnostics,
        )
        hidden_states = model_output.last_hidden_state
        all_logits = self._logits(hidden_states)

        loss = None
        if labels is not None:
            if labels.shape[-1] == all_logits.shape[-2]:
                shift_logits = all_logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
            else:
                shift_logits = all_logits.contiguous()
                shift_labels = labels.contiguous()
            loss = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if diagnostics is not None:
            diagnostics["model/final_logits_all_tokens"] = _diag_batch(
                all_logits
            )
            diagnostics["model/final_logits_last_token"] = _diag_batch(
                all_logits[:, -1:, :]
            )
            diagnostics["model/logits_input_last_token"] = _diag_batch(
                hidden_states[:, -1:, :]
            )

        selected = self._select_positions(all_logits, logits_to_keep)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=selected,
            cache=model_output.cache,
            hidden_states=model_output.hidden_states,
            attentions=model_output.attentions,
            router_logits=model_output.router_logits,
        )


__all__ = [
    "IQuestQ1Attention",
    "IQuestQ1Cache",
    "IQuestQ1DecoderLayer",
    "IQuestQ1Experts",
    "IQuestQ1ForCausalLM",
    "IQuestQ1MLP",
    "IQuestQ1Model",
    "IQuestQ1MoE",
    "IQuestQ1RMSNorm",
    "IQuestQ1Router",
]
