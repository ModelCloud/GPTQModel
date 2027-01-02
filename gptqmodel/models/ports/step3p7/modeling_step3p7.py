# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# See NOTICE for the pinned StepFun reference and its upstream attribution.
"""Step-3.7-Flash multimodal decoder implemented for GPT-QModel's native runtime."""

from __future__ import annotations

import math
from itertools import accumulate
from operator import index

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel.capabilities import SDPA_FLEX
from gptqmodel.utils.deterministic_order import deterministic_topk
from gptqmodel_torch.attention import eager_gqa_forward
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits
from gptqmodel_torch.expert_storage import ExpertStorageTraits
from gptqmodel_torch.model_nodes import describe_multimodal_model, describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_partial_rotary_pos_emb
from gptqmodel_torch.norm import offset_rms
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    Cache,
    DynamicCache,
    FlashAttnKwargs,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    TransformersKwargs,
    Unpack,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
    use_experts_implementation,
)
from ..runtime import initialization as init
from ..runtime.moe import (
    ExpertsInterface,
    _batched_linear,
    _grouped_linear,
    _unsort,
    _weighted_sum,
)
from .configuration_step3p7 import (
    Step3p7Config,
    Step3p7TextConfig,
    Step3p7VisionConfig,
)


def eager_attn_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    if attention_mask is not None:
        attention_mask = attention_mask[..., : key.shape[-2]]
    return eager_gqa_forward(
        module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
    )


class Step3p7RMSNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return offset_rms(hidden_states, self.weight, self.variance_epsilon)


class Step3p7RotaryEmbedding(PatternRotaryEmbedding):
    def __init__(self, config: Step3p7TextConfig):
        super().__init__(config, layer_types=list(dict.fromkeys(config.layer_types)))


class Step3p7MLP(nn.Module):
    def __init__(
        self,
        config: Step3p7TextConfig,
        intermediate_size: int | None = None,
        limit: float | None = None,
    ):
        super().__init__()
        inner = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate = nn.Linear(config.hidden_size, inner, bias=False)
        self.up = nn.Linear(config.hidden_size, inner, bias=False)
        self.down = nn.Linear(inner, config.hidden_size, bias=False)
        self.limit = float(limit) if limit is not None and limit > 0 else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up = self.up(hidden_states)
        gate = F.silu(self.gate(hidden_states))
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down(gate * up)


class _Step3p7FusedExpertsView:
    """Expose fused weights to kernels that require the standard layout."""

    def __init__(self, experts: "Step3p7Experts"):
        self._experts = experts
        self.gate_up_proj = torch.cat((experts.gate, experts.up), dim=1)
        self.down_proj = experts.down

    def __getattr__(self, name):
        return getattr(self._experts, name)


def _step3p7_batched_mm_experts_forward(
    self: "Step3p7Experts",
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return hidden_states
    original_shape = hidden_states.shape
    hidden_dim = hidden_states.size(-1)
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)

    selected_hidden_states = hidden_states.repeat_interleave(num_top_k, dim=0)
    expert_ids = top_k_index.reshape(-1)
    gate = _batched_linear(selected_hidden_states, self.gate[expert_ids])
    up = _batched_linear(selected_hidden_states, self.up[expert_ids])
    proj_out = _batched_linear(
        self._apply_gate(torch.cat((gate, up), dim=-1)),
        self.down[expert_ids],
    )
    final_hidden_states = _weighted_sum(
        proj_out.view(num_tokens, num_top_k, hidden_dim),
        top_k_weights.reshape(-1).view(num_tokens, num_top_k),
    )
    return final_hidden_states.to(hidden_states.dtype).reshape(original_shape)


def _step3p7_grouped_mm_experts_forward(
    self: "Step3p7Experts",
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return hidden_states
    original_shape = hidden_states.shape
    hidden_dim = hidden_states.size(-1)
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)

    sample_weights = top_k_weights.reshape(-1)
    expert_ids = top_k_index.reshape(-1)
    expert_ids_g, perm = torch.sort(expert_ids, stable=True)
    selected_hidden_states_g = hidden_states[perm // num_top_k]

    device = hidden_states.device
    histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
    tokens_per_expert = torch.histc(
        histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1
    )
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    gate = _grouped_linear(selected_hidden_states_g, self.gate, offsets)
    up = _grouped_linear(selected_hidden_states_g, self.up, offsets)
    proj_out = _grouped_linear(
        self._apply_gate(torch.cat((gate, up), dim=-1)),
        self.down,
        offsets,
    )
    proj_out = _unsort(proj_out, perm)
    final_hidden_states = _weighted_sum(
        proj_out.view(num_tokens, num_top_k, hidden_dim),
        sample_weights.view(num_tokens, num_top_k),
    )
    return final_hidden_states.to(hidden_states.dtype).reshape(original_shape)


def _step3p7_fused_experts_forward(
    forward,
    experts: Step3p7Experts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if top_k_index.numel() == 0:
        return torch.zeros_like(hidden_states)
    rows = hidden_states.reshape(-1, experts.hidden_dim)
    output = forward(_Step3p7FusedExpertsView(experts), rows, top_k_index, top_k_weights)
    return output.reshape_as(hidden_states)


def _step3p7_deepgemm_experts_forward(
    self: "Step3p7Experts",
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    from ..runtime.moe_kernels import deepgemm_bf16_experts_forward

    return _step3p7_fused_experts_forward(
        deepgemm_bf16_experts_forward, self, hidden_states, top_k_index, top_k_weights
    )


def _step3p7_sonicmoe_experts_forward(
    self: "Step3p7Experts",
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if self.limit is not None:
        # SonicMoE's fused activation cannot apply Step3p7's clipping limits.
        return _step3p7_grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    from ..runtime.moe_kernels import sonicmoe_experts_forward

    return _step3p7_fused_experts_forward(
        sonicmoe_experts_forward, self, hidden_states, top_k_index, top_k_weights
    )


class _Step3p7ExpertsInterface(ExpertsInterface):
    _global_mapping = {
        "batched_mm": _step3p7_batched_mm_experts_forward,
        "grouped_mm": _step3p7_grouped_mm_experts_forward,
        "deepgemm": _step3p7_deepgemm_experts_forward,
        "sonicmoe": _step3p7_sonicmoe_experts_forward,
    }


_STEP3P7_EXPERTS_FUNCTIONS = _Step3p7ExpertsInterface()


@use_experts_implementation(experts_interface=_STEP3P7_EXPERTS_FUNCTIONS)
class Step3p7Experts(nn.Module):
    """Packed routed experts, expanded into canonical per-expert linears by Defuser."""
    expert_storage = ExpertStorageTraits()


    _unfused_experts = False
    is_transposed = False

    def __init__(self, config: Step3p7TextConfig, limit: float | None = None):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.limit = float(limit) if limit is not None and limit > 0 else None
        self.gate = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.up = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )

    def __len__(self) -> int:
        return sum(1 for name in self._modules if name.isdigit())

    def __iter__(self):
        for name in sorted(
            self._modules,
            key=lambda value: int(value) if value.isdigit() else -1,
        ):
            if name.isdigit():
                yield self._modules[name]

    def _apply_gate(self, fused: torch.Tensor) -> torch.Tensor:
        gate, up = fused.chunk(2, dim=-1)
        gate = F.silu(gate)
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return gate * up

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        original_shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        indices = top_k_index.reshape(tokens.size(0), -1)
        weights = top_k_weights.reshape(tokens.size(0), -1)
        output = torch.zeros_like(tokens)

        for expert_idx in range(self.num_experts):
            slot, token = torch.where(indices.transpose(0, 1) == expert_idx)
            if token.numel() == 0:
                continue
            expert_input = tokens[token]
            gate = F.linear(expert_input, self.gate[expert_idx])
            up = F.linear(expert_input, self.up[expert_idx])
            gate = F.silu(gate)
            if self.limit is not None:
                gate = gate.clamp(max=self.limit)
                up = up.clamp(min=-self.limit, max=self.limit)
            expert_output = F.linear(gate * up, self.down[expert_idx])
            expert_output = expert_output * weights[token, slot, None].float()
            output.index_add_(0, token, expert_output.to(output.dtype))

        return output.reshape(original_shape)


class Step3p7Router(nn.Module):
    def __init__(self, config: Step3p7TextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.routed_experts = config.experts
        self.top_k = config.experts_per_token
        self.activation = config.moe_router_activation
        self.need_fp32_gate = config.need_fp32_gate
        self.scaling_factor = float(config.moe_router_scaling_factor)
        self.weight = nn.Parameter(torch.empty(self.routed_experts, self.hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = hidden_states.reshape(-1, self.hidden_size)
        logits = F.linear(tokens.to(self.weight.dtype), self.weight)

        use_sigmoid = router_bias is not None or self.activation == "sigmoid"
        if use_sigmoid:
            probabilities = torch.sigmoid(logits.float())
        else:
            probabilities = F.softmax(logits.float(), dim=-1)

        selection = probabilities
        if router_bias is not None:
            selection = selection + router_bias.float()
        _, selected = deterministic_topk(selection, self.top_k, dim=-1)
        weights = probabilities.gather(-1, selected)
        if use_sigmoid:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights, selected


class Step3p7MoE(nn.Module):
    def __init__(
        self,
        config: Step3p7TextConfig,
        routed_limit: float | None = None,
        shared_limit: float | None = None,
    ):
        nn.Module.__init__(self)
        self.router = Step3p7Router(config)
        if config.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(config.experts, dtype=torch.float32), requires_grad=False
            )
        else:
            self.router_bias = None
        self.experts = Step3p7Experts(config, limit=routed_limit)
        self.shared_experts = Step3p7MLP(
            config,
            intermediate_size=config.share_expert_dim,
            limit=shared_limit,
        )

    def _forward_defused(
        self,
        tokens: torch.Tensor,
        selected: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(tokens)
        for expert_idx in range(self.experts.num_experts):
            slot, token = torch.where(selected.transpose(0, 1) == expert_idx)
            if token.numel() == 0:
                continue
            expert = self.experts.get_submodule(str(expert_idx))
            expert_input = tokens[token]
            gate_out = expert.gate(expert_input)
            up_out = expert.up(expert_input)
            gated = self.experts._apply_gate(torch.cat((gate_out, up_out), dim=-1))
            expert_output = expert.down(gated)
            expert_output = expert_output * weights[token, slot, None].float()
            output[token] = output[token] + expert_output.to(output.dtype)
        return output

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_dim = hidden_states.shape[-1]
        tokens = hidden_states.reshape(-1, hidden_dim)
        _, weights, selected = self.router(tokens, self.router_bias)
        if self.experts._unfused_experts:
            routed = self._forward_defused(tokens, selected, weights)
        else:
            routed = self.experts(tokens, selected, weights)
        routed = routed * self.router.scaling_factor
        routed = routed.reshape_as(hidden_states)
        return routed + self.shared_experts(hidden_states)


class Step3p7Attn(nn.Module):
    def __init__(self, config: Step3p7TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        sliding = self.layer_type == "sliding_attention"
        self.attn_heads = (
            config.sliding_attn_heads if sliding else config.attn_heads
        )
        self.kv_heads = (
            config.sliding_attn_kv_heads
            if sliding
            else config.kv_heads
        )
        self.head_dim = (
            config.sliding_attn_head_dim if sliding else config.head_dim
        )
        if self.attn_heads % self.kv_heads:
            raise ValueError("Attention heads must be divisible by key-value heads")
        self.kv_groups = self.attn_heads // self.kv_heads
        pre_attn_scalar = getattr(config, "query_pre_attn_scalar", None)
        self.scaling = (self.head_dim if pre_attn_scalar is None else pre_attn_scalar) ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.sliding_window = config.sliding_window if sliding else None
        self.use_rope = config.use_rope_layers[layer_idx]

        q_width = self.attn_heads * self.head_dim
        kv_width = self.kv_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(q_width, config.hidden_size, bias=False)
        if config.use_qk_norm:
            self.q_norm = Step3p7RMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = Step3p7RMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        if config.use_head_wise_attn_gate:
            self.gate = nn.Linear(config.hidden_size, self.attn_heads, bias=False)
        else:
            self.gate = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttnKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, length, _ = hidden_states.shape
        query = (
            self.q(hidden_states)
            .view(batch, length, self.attn_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            self.k(hidden_states)
            .view(batch, length, self.kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.v(hidden_states)
            .view(batch, length, self.kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.use_rope:
            query, key = apply_partial_rotary_pos_emb(
                query, key, *position_embeddings
            )
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        attend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        if self.gate is not None:
            gate = self.gate(hidden_states).sigmoid()
            context = context * gate.unsqueeze(-1)
        return self.out(context.reshape(batch, length, -1)), weights


class Step3p7DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Step3p7TextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Step3p7Attn(config, layer_idx)
        self.input_layernorm = Step3p7RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = Step3p7RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

        routed_limit = config.swiglu_limits[layer_idx]
        shared_limit = config.swiglu_limits_shared[layer_idx]
        if config.use_moe and layer_idx in config.moe_layers:
            self.mlp = Step3p7MoE(
                config,
                routed_limit=routed_limit,
                shared_limit=shared_limit,
            )
        else:
            self.mlp = Step3p7MLP(
                config,
                intermediate_size=config.intermediate_size,
                limit=shared_limit,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        hidden_states = residual + attended
        residual = hidden_states
        hidden_states = self.post_attn_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)


class Step3p7TextModelBase(TypedModelBase):
    supports_experts = True

    config_class = Step3p7TextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Step3p7DecoderLayer"]
    placement_skip_keys = ["cache"]
    attn_features = SDPA_FLEX
    compile_traits = CompileTraits(fullgraph=False)
    strict_fp32_patterns = ["router_bias"]
    _can_record_outputs = {
        "hidden_states": Step3p7DecoderLayer,
        "attentions": Step3p7Attn,
        "router_logits": OutputRecorder(Step3p7Router, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Step3p7RotaryEmbedding):
            module.reset_frequencies()
        elif isinstance(module, Step3p7Experts):
            for parameter in (module.gate, module.up, module.down):
                init.normal_(parameter, std=self.config.initializer_range)
        elif isinstance(module, Step3p7Router):
            init.normal_(module.weight, std=self.config.initializer_range)
        elif isinstance(module, Step3p7MoE) and module.router_bias is not None:
            init.zeros_(module.router_bias)


class Step3p7TextModel(Step3p7TextModelBase):
    def __init__(self, config: Step3p7TextConfig):
        super().__init__(config)
        if config.layer_types is None:
            raise ValueError("Step3p7 requires an explicit layer_types schedule")
        if len(config.layer_types) < config.layers_hidden:
            raise ValueError("Step3p7 layer_types does not cover every backbone layer")
        if (
            config.sliding_window is None
            and "sliding_attention"
            in config.layer_types[: config.layers_hidden]
        ):
            raise ValueError(
                "Step3p7 sliding attention requires a positive sliding_window"
            )

        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, padding_idx=self.padding_idx
        )
        self.layers = nn.ModuleList(
            Step3p7DecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.norm = Step3p7RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Step3p7RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        hidden_states = (
            self.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(
                offset, offset + hidden_states.shape[1], device=hidden_states.device
            ).unsqueeze(0)

        layer_types = self.config.layer_types[: self.config.layers_hidden]
        kinds = tuple(dict.fromkeys(layer_types))
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            masks = {}
            for kind in kinds:
                mask_builder = (
                    create_sliding_window_causal_mask
                    if kind == "sliding_attention"
                    else create_causal_mask
                )
                masks[kind] = mask_builder(
                    self.config,
                    hidden_states,
                    attention_mask,
                    cache,
                    position_ids,
                )
        angles = {
            kind: self.rotary_emb(hidden_states, position_ids, kind)
            for kind in kinds
        }

        for layer, kind in zip(self.layers, layer_types):
            hidden_states = layer(
                hidden_states,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles[kind],
                **kwargs,
            )
        return MoeModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            cache=cache,
        )


class Step3p7LayerScale(nn.Module):
    def __init__(self, hidden_size: int, init_value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(hidden_size))
        init.constant_(self.gamma, init_value)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.gamma


def _rotate_adjacent_pairs(tensor: torch.Tensor) -> torch.Tensor:
    pairs = tensor.reshape(*tensor.shape[:-1], -1, 2)
    first = pairs[..., 0]
    second = pairs[..., 1]
    return torch.stack((-second, first), dim=-1).reshape_as(tensor)


def _vision_axial_rope(
    tensor: torch.Tensor, grid_h: int, grid_w: int, theta: float
) -> torch.Tensor:
    """Apply column-then-row axial rotary phases to vision attention states."""

    head_dim = tensor.shape[-1]
    axis_dim = head_dim // 2
    if axis_dim % 2:
        raise ValueError("vision head dimension must be divisible by four")
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(
                0, axis_dim, 2, device=tensor.device, dtype=torch.float32
            )
            / axis_dim
        )
    )
    rows = (
        torch.arange(grid_h, device=tensor.device, dtype=torch.float32)
        .view(-1, 1)
        .expand(-1, grid_w)
        .reshape(-1)
    )
    columns = (
        torch.arange(grid_w, device=tensor.device, dtype=torch.float32)
        .view(1, -1)
        .expand(grid_h, -1)
        .reshape(-1)
    )
    width_phase = (columns[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
    height_phase = (rows[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
    angles = torch.cat((width_phase, height_phase), dim=-1)
    cos = angles.cos().view(1, 1, angles.shape[0], angles.shape[1])
    sin = angles.sin().view(1, 1, angles.shape[0], angles.shape[1])
    values = tensor.float()
    rotated = values * cos + _rotate_adjacent_pairs(values) * sin
    return rotated.to(tensor.dtype)


class Step3p7VisionAttn(nn.Module):
    def __init__(self, config: Step3p7VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = self.hidden_size // self.attn_heads
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
        theta: float,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        q = self.q(hidden_states).view(
            batch, length, self.attn_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k(hidden_states).view(
            batch, length, self.attn_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(hidden_states).view(
            batch, length, self.attn_heads, self.head_dim
        ).transpose(1, 2)
        q = _vision_axial_rope(q, grid_h, grid_w, theta)
        k = _vision_axial_rope(k, grid_h, grid_w, theta)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        context = torch.matmul(probabilities, v)
        context = context.transpose(1, 2).reshape(batch, length, self.hidden_size)
        return self.out(context)


class Step3p7VisionMLP(nn.Module):
    def __init__(self, config: Step3p7VisionConfig):
        super().__init__()
        hidden = int(math.floor(config.hidden_size * config.mlp_ratio))
        self.up = nn.Linear(config.hidden_size, hidden, bias=True)
        self.down = nn.Linear(hidden, config.hidden_size, bias=True)

    @staticmethod
    def _quick_gelu(values: torch.Tensor) -> torch.Tensor:
        return values * torch.sigmoid(1.702 * values)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(self._quick_gelu(self.up(hidden_states)))


class Step3p7VisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: Step3p7VisionConfig):
        super().__init__()
        self.config = config
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.self_attn = Step3p7VisionAttn(config)
        self.layer_scale_1 = Step3p7LayerScale(
            config.hidden_size, config.layer_scale_init_value
        )
        self.post_attn_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.mlp = Step3p7VisionMLP(config)
        self.layer_scale_2 = Step3p7LayerScale(
            config.hidden_size, config.layer_scale_init_value
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
        theta: float,
    ) -> torch.Tensor:
        attn = self.self_attn(
            self.input_layernorm(hidden_states), grid_h, grid_w, theta
        )
        hidden_states = hidden_states + self.layer_scale_1(attn)
        return hidden_states + self.layer_scale_2(
            self.mlp(self.post_attn_layernorm(hidden_states))
        )


class Step3p7VisionModelBase(TypedModelBase):
    supports_experts = True

    config_class = Step3p7VisionConfig
    base_model_prefix = "vision_model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Step3p7VisionBlock"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Step3p7LayerScale):
            init.constant_(module.gamma, self.config.layer_scale_init_value)


class Step3p7VisionModel(Step3p7VisionModelBase):
    def __init__(self, config: Step3p7VisionConfig):
        super().__init__(config)
        if config.hidden_act != "quick_gelu":
            raise ValueError(
                f"Unsupported Step3p7 vision activation {config.hidden_act!r}"
            )
        if config.use_cls_token:
            raise ValueError("Step3p7 vision does not support a class token")
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.position_embedding = nn.Embedding(
            (config.image_size // config.patch_size) ** 2,
            config.hidden_size,
        )
        self.position_grid_size = config.image_size // config.patch_size
        self.patch_layernorm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if config.use_ln_pre
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            Step3p7VisionBlock(config) for _ in range(config.layers_hidden)
        )
        self.final_layernorm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if config.use_ln_post
            else nn.Identity()
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(
                config.hidden_size,
                config.hidden_size * 2,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=True,
            ),
            nn.Conv2d(
                config.hidden_size * 2,
                config.hidden_size * 4,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=True,
            ),
        )
        self.post_init()

    def _sample_position_embedding(
        self, grid_h: int, grid_w: int
    ) -> torch.Tensor:
        positions = self.position_embedding.weight
        base = self.position_grid_size
        if grid_h == base and grid_w == base:
            return positions.reshape(1, base * base, self.hidden_size)
        positions = positions.reshape(1, base, base, self.hidden_size).permute(
            0, 3, 1, 2
        )
        positions = F.interpolate(
            positions.float(),
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        ).to(self.position_embedding.weight.dtype)
        return positions.permute(0, 2, 3, 1).reshape(
            1, grid_h * grid_w, self.hidden_size
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError(
                "Step3p7 vision input must have shape [batch, 3, height, width]"
            )
        batch, channels, height, width = pixel_values.shape
        if channels != self.config.num_channels:
            raise ValueError(
                f"Step3p7 vision expects {self.config.num_channels} input channels, got {channels}"
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                "Step3p7 image height and width must be divisible by patch_size"
            )
        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        hidden_states = self.patch_embedding(pixel_values)
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
            batch, grid_h * grid_w, self.hidden_size
        )
        positions = self._sample_position_embedding(grid_h, grid_w)
        hidden_states = hidden_states + positions.to(
            hidden_states.device, hidden_states.dtype
        )
        hidden_states = self.patch_layernorm(hidden_states)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                grid_h,
                grid_w,
                self.config.rope_theta,
            )
        hidden_states = self.final_layernorm(hidden_states)
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch, self.hidden_size, grid_h, grid_w
        )
        hidden_states = self.downsample(hidden_states)
        return hidden_states.flatten(2).transpose(1, 2)


class Step3p7Model(TypedModelBase):
    supports_experts = True

    config_class = Step3p7Config
    base_model_prefix = "model"
    no_split_modules = ["Step3p7DecoderLayer", "Step3p7VisionBlock"]

    def __init__(self, config: Step3p7Config):
        super().__init__(config)
        self.language_model = Step3p7TextModel(config.text_config)
        self.vision_model = Step3p7VisionModel(config.vision_config)
        self.modality_projector = nn.Linear(
            config.vision_config.hidden_size * 4,
            config.text_config.hidden_size,
            bias=config.projector_bias,
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def _project_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision_dtype = self.vision_model.patch_embedding.weight.dtype
        features = self.vision_model(pixel_values.to(dtype=vision_dtype))
        return self.modality_projector(
            features.to(dtype=self.modality_projector.weight.dtype)
        )

    def _image_slots(self, input_ids, inputs_embeds):
        if inputs_embeds is None:
            return input_ids.eq(self.config.image_token_id)
        image_id = torch.tensor(self.config.image_token_id, device=inputs_embeds.device)
        image_vector = self.language_model.token_embedding(image_id)
        return inputs_embeds.eq(image_vector).all(dim=-1)

    @staticmethod
    def _image_inputs(pixel_values, pixel_values_local, patch_pixel_values, num_local_patches):
        if pixel_values_local is not None and patch_pixel_values is not None:
            raise ValueError(
                "Supply only one of pixel_values_local and patch_pixel_values"
            )
        local_pixels = (
            pixel_values_local
            if pixel_values_local is not None
            else patch_pixel_values
        )

        if pixel_values is not None and pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape [images, channels, height, width]")
        if local_pixels is not None:
            if local_pixels.ndim == 5:
                local_pixels = local_pixels.flatten(0, 1)
            if local_pixels.ndim != 4:
                raise ValueError("pixel_values_local must have shape [crops, channels, height, width]")

        global_count = len(pixel_values) if pixel_values is not None else None
        local_count = len(local_pixels) if local_pixels is not None else 0
        if num_local_patches is not None:
            if isinstance(num_local_patches, torch.Tensor):
                num_local_patches = num_local_patches.flatten().tolist()
            try:
                counts = [index(value) for value in num_local_patches]
            except TypeError as exc:
                raise ValueError("num_local_patches must contain integer counts") from exc
            if global_count is not None and len(counts) != global_count:
                raise ValueError(
                    "num_local_patches must match the number of global images"
                )
            if any(count < 0 for count in counts) or sum(counts) != local_count:
                raise ValueError(
                    "num_local_patches does not match the number of local crops"
                )
        elif not local_count:
            counts = [0] * (global_count or 0)
        elif global_count is None or global_count == 1:
            counts = [local_count]
        else:
            raise ValueError("num_local_patches is required to associate local crops with images")
        return local_pixels, counts

    @staticmethod
    def _prompt_image_groups(slots, counts, global_tokens, local_tokens):
        image_boundaries = {
            offset: end for end, offset in enumerate(
                accumulate((global_tokens + count * local_tokens for count in counts), initial=0)
            )
        }
        prompt_offsets = list(accumulate(slots.sum(dim=-1).tolist()))
        if (prompt_offsets[-1] if prompt_offsets else 0) != max(image_boundaries) or any(
            offset not in image_boundaries for offset in prompt_offsets
        ):
            raise ValueError("Each prompt must contain complete image token groups")
        image_ends = [0, *(image_boundaries[offset] for offset in prompt_offsets)]
        return list(zip(image_ends[:-1], image_ends[1:]))

    def _image_features(
        self,
        slots,
        pixel_values: torch.Tensor | None,
        pixel_values_local: torch.Tensor | None,
        patch_pixel_values: torch.Tensor | None,
        num_local_patches,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        local_pixels, counts = self._image_inputs(
            pixel_values, pixel_values_local, patch_pixel_values, num_local_patches
        )
        global_features = self._project_vision(pixel_values) if pixel_values is not None and len(pixel_values) else None
        local_features = self._project_vision(local_pixels) if local_pixels is not None and len(local_pixels) else None

        self._prompt_image_groups(
            slots,
            counts,
            global_features.shape[1] if global_features is not None else 0,
            local_features.shape[1] if local_features is not None else 0,
        )
        chunks = []
        local_offset = 0
        hidden = self.config.text_config.hidden_size
        for image_index, crop_count in enumerate(counts):
            if crop_count:
                end = local_offset + crop_count
                chunks.append(local_features[local_offset:end].reshape(-1, hidden))
                local_offset = end
            if global_features is not None:
                chunks.append(global_features[image_index].reshape(-1, hidden))
        if not chunks:
            return None
        features = torch.cat(chunks, dim=0)
        return features.to(dtype=hidden_dtype)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        patch_pixel_values: torch.Tensor | None = None,
        num_local_patches=None,
        patch_newline_masks=None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        del patch_newline_masks
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        embeddings = (
            self.language_model.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if (
            pixel_values is not None
            or pixel_values_local is not None
            or patch_pixel_values is not None
        ):
            slots = self._image_slots(input_ids, inputs_embeds)
            features = self._image_features(
                slots,
                pixel_values,
                pixel_values_local,
                patch_pixel_values,
                num_local_patches,
                embeddings.dtype,
            )
            if features is not None:
                embeddings = embeddings.masked_scatter(
                    slots.unsqueeze(-1),
                    features.to(device=embeddings.device),
                )
        else:
            slots = self._image_slots(input_ids, inputs_embeds)
            if int(slots.sum().item()) > 0:
                raise ValueError(
                    "image tokens are present but no image features were supplied"
                )

        return self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=embeddings,
            use_cache=use_cache,
            **kwargs,
        )


class Step3p7ForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    supports_experts = True

    text_traits = PAGED_TEXT
    config_class = Step3p7Config
    base_model_prefix = "model"
    _tied_weights_keys = {
        "lm_head.weight": "model.language_model.token_embedding.weight"
    }
    no_split_modules = ["Step3p7DecoderLayer", "Step3p7VisionBlock"]

    def __init__(self, config: Step3p7Config):
        super().__init__(config)
        self.model = Step3p7Model(config)
        self.vocab = config.text_config.vocab
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        self.post_init()
        describe_multimodal_model(
            self, tower_paths={"model.language_model": "text", "model.vision_model": "vision"}
        )

    def save(self, *args, save_original_format=False, **kwargs):
        return super().save(*args, save_original_format=save_original_format, **kwargs)

    def get_input_embeddings(self):
        return self.model.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def _image_token_count(self, pixels):
        if pixels is None or not len(pixels):
            return 0
        patch_size = self.config.vision_config.patch_size
        height, width = pixels.shape[-2:]
        # The vision tower applies two stride-2, padding-1 convolutions to the patch grid.
        return ((height // patch_size + 3) // 4) * ((width // patch_size + 3) // 4)

    def _expand_inputs_for_generation(
        self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs
    ):
        pixel_keys = ("pixel_values", "pixel_values_local", "patch_pixel_values")
        if expand_size == 1 or all(model_kwargs.get(key) is None for key in pixel_keys):
            return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **model_kwargs)

        pixels, local_pixels, patch_pixels = (model_kwargs.pop(key, None) for key in pixel_keys)
        local_pixels, counts = self.model._image_inputs(
            pixels, local_pixels, patch_pixels, model_kwargs.pop("num_local_patches", None)
        )
        newline_masks = model_kwargs.pop("patch_newline_masks", None)
        slots = self.model._image_slots(input_ids, model_kwargs.get("inputs_embeds"))
        global_tokens = self._image_token_count(pixels)
        local_tokens = self._image_token_count(local_pixels)
        groups = self.model._prompt_image_groups(slots, counts, global_tokens, local_tokens)
        repeated = [(start, end) for start, end in groups for _ in range(expand_size)]
        crop_offsets = list(accumulate(counts, initial=0))

        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size, is_encoder_decoder, input_ids, **model_kwargs
        )
        if pixels is not None:
            model_kwargs["pixel_values"] = torch.cat([pixels[start:end] for start, end in repeated])
        if local_pixels is not None:
            model_kwargs["pixel_values_local"] = torch.cat(
                [local_pixels[crop_offsets[start]:crop_offsets[end]] for start, end in repeated]
            )
        if newline_masks is not None:
            model_kwargs["patch_newline_masks"] = torch.cat(
                [newline_masks[start:end] for start, end in repeated]
            )
        model_kwargs["num_local_patches"] = [count for start, end in repeated for count in counts[start:end]]
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        next_sequence_length=None,
        cache=None,
        attention_mask=None,
        inputs_embeds=None,
        is_first_iteration=False,
        **kwargs,
    ):
        result = super().prepare_inputs_for_generation(
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        active_cache = result.get("cache")
        if active_cache is not None and active_cache.get_seq_length():
            for key in (
                "pixel_values",
                "pixel_values_local",
                "patch_pixel_values",
                "num_local_patches",
                "patch_newline_masks",
            ):
                result.pop(key, None)
        return result

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        patch_pixel_values: torch.Tensor | None = None,
        num_local_patches=None,
        patch_newline_masks=None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            patch_pixel_values=patch_pixel_values,
            num_local_patches=num_local_patches,
            patch_newline_masks=patch_newline_masks,
            **kwargs,
        )
        logits = self.lm_head(
            slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        )
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab,
                **kwargs,
            )
        )
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Step3p7Attn",
    "Step3p7Config",
    "Step3p7DecoderLayer",
    "Step3p7Experts",
    "Step3p7ForConditionalGeneration",
    "Step3p7MLP",
    "Step3p7MoE",
    "Step3p7Model",
    "Step3p7RMSNorm",
    "Step3p7Router",
    "Step3p7TextConfig",
    "Step3p7TextModel",
    "Step3p7VisionBlock",
    "Step3p7VisionConfig",
    "Step3p7VisionModel",
]
