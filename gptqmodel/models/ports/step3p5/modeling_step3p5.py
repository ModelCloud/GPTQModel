# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix

from ..native.auto import NativePreTrainedModel
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import (
    initialization as init,
)
from .configuration_step3p5 import Step3p5Config


def _schedule_value(schedule, index: int, default=0.0):
    if isinstance(schedule, list):
        if index < len(schedule):
            return schedule[index]
        return default
    return schedule


def _rope_enabled(schedule, index: int) -> bool:
    if schedule is None:
        return True
    if isinstance(schedule, list):
        if not schedule:
            return True
        return bool(schedule[index])
    return bool(schedule)


def _attention_shape(config, layer_type: str):
    if layer_type == "sliding_attention":
        geometry = config.sliding_attention
        return (
            geometry.attention_heads,
            geometry.key_value_heads,
            geometry.head_dim,
        )
    return (
        config.attention_heads,
        config.key_value_heads,
        config.head_dim,
    )


def _freeze_router_bias(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, Step3p5MoE) and module.router_bias is not None:
            module.router_bias.requires_grad_(False)


class Step3p5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, zero_centered: bool = True):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.empty(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        normed = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        gain = self.weight.float()
        if self.zero_centered:
            gain = 1.0 + gain
        return (normed * gain).to(hidden_states.dtype)


def _eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout=0.0,
    scaling=None,
    **kwargs,
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    scores = torch.matmul(query, key.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return output, weights


class Step3p5Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_causal = config.is_causal
        self.num_heads, self.num_key_value_heads, self.head_dim = _attention_shape(
            config, self.layer_type
        )
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.q = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.out = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.gate = None
        self.q_norm = None
        self.k_norm = None
        if config.use_head_wise_attn_gate:
            self.gate = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        if config.use_qk_norm:
            self.q_norm = Step3p5RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, zero_centered=config.zero_centered
            )
            self.k_norm = Step3p5RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, zero_centered=config.zero_centered
            )

    def _layer_mask(self, attention_mask):
        if not isinstance(attention_mask, dict):
            return attention_mask
        if self.layer_type in attention_mask:
            return attention_mask[self.layer_type]
        short = self.layer_type.removesuffix("_attention")
        if short in attention_mask:
            return attention_mask[short]
        if "default" in attention_mask:
            return attention_mask["default"]
        raise ValueError(
            f"Prepared attention mask is missing layer type {self.layer_type!r}"
        )

    @staticmethod
    def _normalize_prepared_mask(mask, dtype: torch.dtype):
        if isinstance(mask, torch.Tensor) and mask.ndim == 4 and mask.dtype == torch.bool:
            minimum = torch.finfo(dtype).min
            return torch.where(mask, torch.zeros((), dtype=dtype, device=mask.device), minimum)
        return mask

    def _attention_mask(
        self,
        hidden_states: torch.Tensor,
        attention_mask,
        cache,
    ):
        mask = self._layer_mask(attention_mask)
        if isinstance(mask, torch.Tensor) and mask.ndim == 4:
            if self.config._attn_implementation == "sdpa":
                return mask
            return self._normalize_prepared_mask(mask, hidden_states.dtype)
        if self.layer_type == "sliding_attention":
            return create_sliding_window_causal_mask(
                self.config,
                hidden_states,
                mask,
                cache=cache,
                position_ids=None,
                layer_idx=self.layer_idx,
            )
        return create_causal_mask(
            self.config,
            hidden_states,
            mask,
            cache=cache,
            position_ids=None,
            layer_idx=self.layer_idx,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        cache=None,
        rotary_emb=None,
        position_embeddings=None,
        output_attentions=False,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        gate = None
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(hidden_states))

        q = self.q(hidden_states).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        k = self.k(hidden_states).view(
            batch_size, seq_len, self.num_key_value_heads, self.head_dim
        )
        v = self.v(hidden_states).view(
            batch_size, seq_len, self.num_key_value_heads, self.head_dim
        )

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if position_embeddings is not None:
            cos, sin = position_embeddings
        elif rotary_emb is not None:
            cos, sin = rotary_emb(q, position_ids, self.layer_type)
        else:
            cos = sin = None

        if cos is not None and _rope_enabled(
            self.config.use_rope_layers, self.layer_idx
        ):
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
            q = apply_rotary_prefix(q, cos, sin).to(q.dtype)
            k = apply_rotary_prefix(k, cos, sin).to(k.dtype)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Build the mask before updating the cache: mask sizing uses the
        # pre-update cache length and offsets.
        mask = self._attention_mask(hidden_states, attention_mask, cache)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, _eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            q,
            k,
            v,
            attention_mask=mask,
            dropout=self.config.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            is_causal=self.is_causal,
            output_attentions=output_attentions,
        )

        if gate is not None:
            attn_output = attn_output * gate.unsqueeze(-1)
        attn_output = attn_output.reshape(batch_size, seq_len, -1)
        return self.out(attn_output), attn_weights


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate = F.silu(gate)
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return gate * up


class Step3p5MLP(nn.Module):
    """Dense or shared-expert SwiGLU branch."""

    def __init__(self, config, layer_idx: int, width: int | None = None):
        super().__init__()
        width = config.intermediate_size if width is None else width
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)
        self.swiglu_limit = float(
            _schedule_value(config.swiglu_limits_shared, layer_idx, 0.0)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        return self.down(_swiglu(gate, up, self.swiglu_limit))


class Step3p5Router(nn.Linear):
    def __init__(self, config):
        super().__init__(
            config.hidden_size, config.experts, bias=False
        )
        self.need_fp32_gate = config.need_fp32_gate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.need_fp32_gate:
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                return F.linear(hidden_states.float(), self.weight.float())
        return F.linear(hidden_states, self.weight).float()


class Step3p5Experts(nn.Module):
    """Packed routed-expert projections with stable per-expert defusion."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.up = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.swiglu_limit = float(
            _schedule_value(config.swiglu_limits, layer_idx, 0.0)
        )
        # Explicit metadata for defusion and quantization planning.
        self.is_transposed = False
        self.has_gate = True
        self.has_bias = False
        self.is_concatenated = True
        self._is_expert_parallel = False

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return _swiglu(gate, up, self.swiglu_limit)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.numel() == 0:
            return hidden_states
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        experts_per_token = top_k_index.shape[-1]
        expert_ids, slots = top_k_index.flatten().sort(stable=True)
        experts = torch.arange(1, self.num_experts + 1, device=expert_ids.device)
        ends = torch.searchsorted(expert_ids, experts).tolist()

        # Group token rows so each projection reads a view of one expert's weights.
        outputs = []
        start = 0
        for expert_idx, end in enumerate(ends):
            if start == end:
                continue
            expert_hidden = hidden[slots[start:end] // experts_per_token]
            gate = F.linear(expert_hidden, self.gate[expert_idx])
            up = F.linear(expert_hidden, self.up[expert_idx])
            activated = _swiglu(gate, up, self.swiglu_limit)
            outputs.append(F.linear(activated, self.down[expert_idx]))
            start = end

        grouped = torch.cat(outputs, dim=0)
        # Restore each token's original routing order before its weighted reduction.
        expert_output = torch.empty_like(grouped).index_copy_(0, slots, grouped)
        expert_output = expert_output.reshape(hidden.shape[0], experts_per_token, hidden.shape[-1])
        routing_weights = top_k_weights.reshape(hidden.shape[0], experts_per_token, 1)
        output = (expert_output * routing_weights).sum(dim=1)
        return output.to(hidden_states.dtype).reshape(hidden_states.shape)


class Step3p5MoE(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.router = Step3p5Router(config)
        self.router_bias = None
        if config.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(config.experts), requires_grad=False
            )
        self.experts = Step3p5Experts(config, layer_idx)
        self.shared_experts = Step3p5MLP(
            config, layer_idx, width=config.share_expert_dim
        )

    def _route(self, router_logits: torch.Tensor):
        config = self.config
        bias = (
            self.router_bias.float()
            if self.router_bias is not None
            else None
        )
        use_sigmoid = config.moe_router_activation == "sigmoid" or bias is not None
        if use_sigmoid:
            probabilities = torch.sigmoid(router_logits)
        else:
            probabilities = torch.softmax(router_logits, dim=-1)

        ranking = probabilities
        if bias is not None:
            ranking = ranking + bias.unsqueeze(0)

        # Stable descending sort breaks ties by lower expert index.
        order = torch.argsort(ranking, dim=-1, descending=True, stable=True)
        top_k_index = order[:, : config.experts_per_token]
        selected = probabilities.gather(-1, top_k_index)
        if use_sigmoid:
            weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            weights = selected
        weights = weights * config.moe_router_scaling_factor
        return top_k_index, weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        return_router_logits: bool = False,
    ):
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        router_logits = self.router(flat)
        top_k_index, top_k_weights = self._route(router_logits)
        routed = self.experts(flat, top_k_index, top_k_weights)
        shared = self.shared_experts(flat)
        output = (routed + shared).reshape(original_shape)
        if return_router_logits:
            return output, router_logits
        return output


class Step3p5DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = Step3p5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.self_attn = Step3p5Attention(config, layer_idx)
        self.post_attention_layernorm = Step3p5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        if layer_idx in config.moe_layers:
            self.mlp = Step3p5MoE(config, layer_idx)
        else:
            self.mlp = Step3p5MLP(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        cache=None,
        rotary_emb=None,
        position_embeddings=None,
        output_attentions=False,
        **kwargs,
    ):
        del kwargs
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_output, attn_weights = self.self_attn(
            normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            rotary_emb=rotary_emb,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        if isinstance(self.mlp, Step3p5MoE):
            mlp_output, router_logits = self.mlp(
                normed, return_router_logits=True
            )
        else:
            mlp_output = self.mlp(normed)
            router_logits = None
        hidden_states = residual + mlp_output
        return hidden_states, attn_weights, router_logits


def _ensure_dynamic_cache_layout(cache, config):
    if isinstance(cache, DynamicCache) and not cache.layers:
        configured = DynamicCache(config=config)
        cache.layers = configured.layers
        cache.layer_class_to_replicate = None
    return cache


class Step3p5Model(NativePreTrainedModel):
    config_class = Step3p5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _keep_in_fp32_modules_strict = ["router_bias"]
    _no_split_modules = ["Step3p5DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": OutputRecorder(
            target_class=Step3p5DecoderLayer,
            index=0,
            capture_initial_hidden_state=True,
        ),
        "attentions": OutputRecorder(
            target_class=Step3p5DecoderLayer,
            index=1,
            capture_initial_hidden_state=False,
        ),
        "router_logits": OutputRecorder(
            target_class=Step3p5DecoderLayer,
            index=2,
            capture_initial_hidden_state=False,
        ),
    }

    def __init__(self, config):
        super().__init__(config)
        if config.sink:
            raise NotImplementedError("Step-3.5-Flash attention does not support `sink=True`")
        self.gradient_checkpointing = False
        layer_types = config.layer_types
        if layer_types is None:
            raise ValueError("`layer_types` must be provided explicitly")
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            raise ValueError("Step3p5Model requires a nonempty `layer_types` schedule")
        if len(layer_types) not in (
            config.layers_hidden,
            config.layers_hidden + config.num_nextn_predict_layers,
        ):
            raise ValueError(
                "`layer_types` must have one entry per backbone layer or one per backbone "
                "plus next-token layer"
            )
        backbone_types = list(layer_types[: config.layers_hidden])
        if any(kind not in ("full_attention", "sliding_attention") for kind in backbone_types):
            raise ValueError(f"Unsupported backbone layer type in {backbone_types!r}")
        if "sliding_attention" in backbone_types and (
            config.sliding_window is None or config.sliding_window <= 0
        ):
            raise ValueError(
                "Sliding attention layers require a positive `sliding_window`"
            )

        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(
            [
                Step3p5DecoderLayer(config, layer_idx)
                for layer_idx in range(config.layers_hidden)
            ]
        )
        self.norm = Step3p5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.rotary_emb = PatternRotaryEmbedding(config)
        describe_text_model(self)
        self.post_init()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        _freeze_router_bias(self)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range or 0.02
        if isinstance(module, Step3p5RMSNorm):
            if module.zero_centered:
                init.zeros_(module.weight)
            else:
                init.ones_(module.weight)
        elif isinstance(module, Step3p5Experts):
            for parameter in module.parameters(recurse=False):
                init.normal_(parameter, mean=0.0, std=std)
        elif isinstance(module, Step3p5MoE):
            if module.router_bias is not None:
                init.zeros_(module.router_bias)
        elif isinstance(module, nn.Linear):
            if module.weight is not None:
                init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            super()._init_weights(module)

    @capture_outputs
    @merge_with_config_defaults
    @deprecate_kwarg(
        "past_key_values", "5.40.0", new_name="cache", expose_in_signature=True
    )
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
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of `input_ids` or `inputs_embeds`")

        if input_ids is not None:
            if not isinstance(input_ids, torch.Tensor):
                raise ValueError("`input_ids` must be a tensor")
            if input_ids.ndim != 2:
                raise ValueError(
                    f"`input_ids` must have shape [batch, sequence], got {tuple(input_ids.shape)}"
                )
            if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
                raise ValueError("`input_ids` must be an integer tensor")
            batch_size, seq_len = input_ids.shape
            device = input_ids.device
            hidden_states = self.token_embedding(input_ids)
        else:
            if not isinstance(inputs_embeds, torch.Tensor):
                raise ValueError("`inputs_embeds` must be a tensor")
            if inputs_embeds.ndim != 3:
                raise ValueError(
                    "`inputs_embeds` must have shape [batch, sequence, hidden_size], "
                    f"got {tuple(inputs_embeds.shape)}"
                )
            if not inputs_embeds.is_floating_point():
                raise ValueError("`inputs_embeds` must have a floating-point dtype")
            if inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ValueError(
                    "`inputs_embeds` hidden dimension does not match config.hidden_size"
                )
            batch_size, seq_len = inputs_embeds.shape[:2]
            device = inputs_embeds.device
            hidden_states = inputs_embeds

        if cache is not None:
            cache = _ensure_dynamic_cache_layout(cache, self.config)
        elif use_cache:
            cache = DynamicCache(config=self.config)

        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            past_length = int(cache.get_seq_length(0)) if cache is not None else 0
            expected = past_length + seq_len
            if attention_mask.shape[0] != batch_size or attention_mask.shape[1] != expected:
                raise ValueError(
                    "2D `attention_mask` must have shape "
                    f"[{batch_size}, {expected}], got {tuple(attention_mask.shape)}"
                )
        elif isinstance(attention_mask, dict):
            for kind, mask in attention_mask.items():
                if (
                    isinstance(mask, torch.Tensor)
                    and mask.ndim == 2
                    and mask.shape[0] != batch_size
                ):
                    raise ValueError(
                        f"Prepared mask for {kind!r} has batch {mask.shape[0]}, expected {batch_size}"
                    )

        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
            if cache is not None:
                past_length = cache.get_seq_length(0)
                if torch.is_tensor(past_length):
                    past_length = past_length.to(device)
                position_ids = position_ids + past_length
        else:
            if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2:
                raise ValueError("`position_ids` must have shape [1, sequence] or [batch, sequence]")
            if position_ids.shape[-1] != seq_len or position_ids.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"`position_ids` must have shape [1, {seq_len}] or [{batch_size}, {seq_len}], "
                    f"got {tuple(position_ids.shape)}"
                )
            position_ids = position_ids.to(device=device, dtype=torch.long)

        layer_types = list(self.config.layer_types[: self.config.layers_hidden])
        full_layers = [
            index
            for index, kind in enumerate(layer_types)
            if kind == "full_attention"
        ]
        sliding_layers = [
            index
            for index, kind in enumerate(layer_types)
            if kind == "sliding_attention"
        ]
        prepared_masks = None
        if not isinstance(attention_mask, dict):
            full_mask = None
            sliding_mask = None
            if full_layers:
                full_mask = create_causal_mask(
                    self.config,
                    hidden_states,
                    attention_mask,
                    cache=cache,
                    position_ids=None,
                    layer_idx=full_layers[0],
                )
            if sliding_layers:
                sliding_mask = create_sliding_window_causal_mask(
                    self.config,
                    hidden_states,
                    attention_mask,
                    cache=cache,
                    position_ids=None,
                    layer_idx=sliding_layers[0],
                )
            prepared_masks = {
                "full_attention": full_mask,
                "sliding_attention": sliding_mask,
            }
        position_cache = {}

        def position_embeddings_for(kind):
            if kind not in position_cache:
                position_cache[kind] = self.rotary_emb(
                    hidden_states, position_ids, kind
                )
            return position_cache[kind]

        for layer in self.layers:
            kind = self.config.layer_types[layer.layer_idx]
            if isinstance(attention_mask, dict):
                layer_mask = attention_mask
            else:
                layer_mask = prepared_masks[kind]
            layer_outputs = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=position_embeddings_for(kind),
                output_attentions=output_attentions,
            )
            hidden_states = layer_outputs[0]

        last_hidden_state = self.norm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=last_hidden_state,
            cache=cache if use_cache else None,
        )


class Step3p5ForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = Step3p5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _keep_in_fp32_modules_strict = ["router_bias"]
    _no_split_modules = ["Step3p5DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.gradient_checkpointing = False
        self.model = Step3p5Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        describe_text_model(self)
        self.post_init()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        _freeze_router_bias(self)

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
            raise ValueError("`logits_to_keep` must be an integer, tensor, or zero")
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
        **kwargs,
    ):
        config = self.config
        if output_attentions is None:
            output_attentions = bool(config.output_attentions)
        if output_hidden_states is None:
            output_hidden_states = bool(config.output_hidden_states)
        if output_router_logits is None:
            output_router_logits = bool(config.output_router_logits)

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
            return_dict=True,
        )
        hidden_states = model_output.last_hidden_state

        loss = None
        if labels is not None:
            logits = self.lm_head(hidden_states)
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=config.vocab, **kwargs
            )
            logits = self._select_positions(logits, logits_to_keep)
        else:
            selected_hidden = self._select_positions(hidden_states, logits_to_keep)
            logits = self.lm_head(selected_hidden)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=model_output.cache,
            hidden_states=model_output.hidden_states,
            attentions=model_output.attentions,
            router_logits=model_output.router_logits,
        )


__all__ = [
    "Step3p5Attention",
    "Step3p5DecoderLayer",
    "Step3p5Experts",
    "Step3p5ForCausalLM",
    "Step3p5MLP",
    "Step3p5Model",
    "Step3p5MoE",
    "Step3p5RMSNorm",
    "Step3p5Router",
]
