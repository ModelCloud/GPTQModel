# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent MiniCPM-SALA decoder implementation for the 5.26 ABI."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedPreTrainedModel
from ..rotary import RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from .cache import (
    MiniCPMSALACache,
    _build_windows,
)
from .configuration_minicpm_sala import MiniCPMSALAConfig


class MiniCPMSALARMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        normalized = values * torch.rsqrt(
            values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (normalized * self.weight.float()).to(input_dtype)


class MiniCPMSALATokenEmbedding(nn.Embedding):
    pass


class MiniCPMSALARotaryEmbedding(RotaryEmbedding):
    pass


class MiniCPMSALAMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down(self.activation(self.gate(hidden_states)) * self.up(hidden_states))


def _sparse_block_output(query, keys, values, config, scale):
    """Return one query's output using selected original keys/values."""

    sparse = config.sparse_config
    kernel_size = sparse["kernel_size"]
    kernel_stride = sparse["kernel_stride"]
    block_size = sparse["block_size"]
    window_size = sparse["window_size"]
    topk = sparse["topk"]
    init_blocks = sparse["init_blocks"]

    tokens = keys.shape[1]
    query_heads, head_dim = query.shape
    kv_heads = keys.shape[0]
    groups = query_heads // kv_heads

    fine, _ = _build_windows(keys, kernel_size, kernel_stride)
    coarse, _ = _build_windows(keys, 4 * kernel_size, 4 * kernel_stride)
    num_fine = fine.shape[1]
    num_coarse = coarse.shape[1]

    q_grouped = query.reshape(kv_heads, groups, head_dim)
    fine_scores = query.new_zeros((kv_heads, groups, num_fine), dtype=torch.float32)
    if num_fine and num_coarse:
        fine_dots = torch.einsum(
            "kgd,ksd->kgs", q_grouped.float(), fine.float()
        ) * scale
        coarse_dots = torch.einsum(
            "kgd,ksd->kgs", q_grouped.float(), coarse.float()
        ) * scale
        denominators = torch.exp(coarse_dots).sum(dim=-1, keepdim=True)
        fine_scores = torch.exp(fine_dots) / denominators
    summed = fine_scores.sum(dim=1)
    # The semantic BF16 rounding boundary precedes block pooling.
    summed = summed.to(torch.bfloat16).to(torch.float32)

    ratio = block_size // kernel_stride
    num_blocks = (tokens + block_size - 1) // block_size
    block_scores = torch.full(
        (kv_heads, num_blocks), float("-inf"), dtype=torch.float32, device=keys.device
    )
    if num_fine:
        for block in range(num_blocks):
            lo = max(block * ratio - 1, 0)
            hi = min((block + 1) * ratio - 1, num_fine - 1)
            if lo <= hi:
                block_scores[:, block] = summed[:, lo : hi + 1].max(dim=-1).values

    query_block = (tokens - 1) // block_size
    window_blocks = window_size // block_size
    priorities = block_scores.clone()
    for block in range(num_blocks):
        if block < init_blocks or query_block - window_blocks <= block <= query_block:
            priorities[:, block] = float("inf")

    selected_by_kv = []
    capacity = topk + window_blocks
    for kv in range(kv_heads):
        priority_list = priorities[kv].tolist()
        ordered = sorted(
            range(num_blocks), key=lambda index: (-priority_list[index], index)
        )
        selected = sorted(ordered[:capacity])
        selected_by_kv.append(selected)

    outputs = query.new_zeros((query_heads, head_dim), dtype=torch.float32)
    for kv in range(kv_heads):
        selected_tokens = []
        for block in selected_by_kv[kv]:
            start = block * block_size
            end = min(start + block_size, tokens)
            selected_tokens.extend(range(start, end))
        if not selected_tokens:
            continue
        selected_keys = keys[kv][selected_tokens]
        selected_values = values[kv][selected_tokens]
        head_slice = slice(kv * groups, (kv + 1) * groups)
        head_queries = query[head_slice].float()
        scores = torch.matmul(head_queries, selected_keys.float().transpose(0, 1)) * scale
        probabilities = torch.softmax(scores, dim=-1)
        outputs[head_slice] = torch.matmul(probabilities, selected_values.float())
    return outputs.to(query.dtype)


class MiniCPMSALAAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.is_causal = True

        bias = config.attention_bias
        self.q = nn.Linear(config.hidden_size, self.q_dim, bias=bias)
        self.k = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.v = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.out = nn.Linear(self.q_dim, config.hidden_size, bias=bias)
        self.gate = (
            nn.Linear(config.hidden_size, self.q_dim, bias=bias)
            if config.attn_use_output_gate
            else None
        )

    def _dense_mask(self, attention_mask, custom_mask, past_len, query_len):
        if custom_mask is not None:
            return custom_mask
        key_len = attention_mask.shape[-1]
        query_positions = torch.arange(
            past_len, past_len + query_len, device=attention_mask.device
        )
        key_positions = torch.arange(key_len, device=attention_mask.device)
        causal = key_positions[None, :] <= query_positions[:, None]
        return attention_mask[:, None, None, :] & causal[None, None, :, :]

    @staticmethod
    def _dense_attention(query, key, value, mask, scaling, dropout, training):
        if mask is not None:
            if mask.dtype == torch.bool:
                visible = mask
                has_visible = visible.any(dim=-1, keepdim=True)
                scores = torch.matmul(query, key.transpose(2, 3)) * scaling
                scores = scores.masked_fill(~visible, float("-inf"))
                scores = torch.where(
                    has_visible, scores, torch.zeros_like(scores)
                )
                probabilities = torch.softmax(scores, dim=-1)
                probabilities = probabilities.masked_fill(~has_visible, 0)
            else:
                additive = mask
                scores = torch.matmul(query, key.transpose(2, 3)) * scaling + additive
                finite = torch.isfinite(scores)
                has_visible = finite.any(dim=-1, keepdim=True)
                scores = torch.where(has_visible, scores, torch.zeros_like(scores))
                probabilities = torch.softmax(scores, dim=-1)
                probabilities = probabilities.masked_fill(~has_visible, 0)
        else:
            scores = torch.matmul(query, key.transpose(2, 3)) * scaling
            probabilities = torch.softmax(scores, dim=-1)
        probabilities = F.dropout(
            probabilities, p=dropout, training=training and dropout > 0
        )
        context = torch.matmul(probabilities, value)
        return context, probabilities

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        custom_attention_mask=None,
        position_embeddings=None,
        cache=None,
        past_len=0,
        current_mask=None,
        **kwargs,
    ):
        if attention_mask is not None and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask != 0
        if current_mask is not None and current_mask.dtype != torch.bool:
            current_mask = current_mask != 0
        batch, length, _ = hidden_states.shape
        query = self.q(hidden_states).view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.config.attn_use_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            query_f = query.float()
            key_f = key.float()
            query_f, key_f = apply_rotary_pos_emb(query_f, key_f, cos, sin)
            query = query_f.to(query.dtype)
            key = key_f.to(key.dtype)

        valid = current_mask
        if valid is not None:
            key = key * valid[:, None, :, None]
            value = value * valid[:, None, :, None]

        if cache is not None:
            key_full, value_full = cache.update_full(self.layer_idx, key, value)
            if attention_mask is not None and custom_attention_mask is None:
                cache.layers[self.layer_idx].update_sparse_state(attention_mask)
        else:
            key_full, value_full = key, value

        sparse_config = self.config.sparse_config
        sparse_mode = (
            sparse_config is not None
            and custom_attention_mask is None
            and attention_mask is not None
            and not (self.training and self.config.attention_dropout > 0)
        )
        zero_output = torch.zeros(
            (batch, length), dtype=torch.bool, device=hidden_states.device
        )
        weights = None

        if sparse_mode:
            # Sparse prefill never materializes a batch-wide quadratic score
            # mask. Each query either selects blocks or falls back to a
            # single-query causal softmax over its visible prefix.
            key_rep = repeat_kv(key_full, self.num_key_value_groups)
            value_rep = repeat_kv(value_full, self.num_key_value_groups)
            context = query.new_zeros(query.shape)
            for row in range(batch):
                for local in range(length):
                    physical = past_len + local
                    visible_positions = torch.nonzero(
                        attention_mask[row, : physical + 1], as_tuple=False
                    ).flatten()
                    visible_count = visible_positions.numel()
                    if visible_count == 0:
                        zero_output[row, local] = True
                        continue
                    if (
                        visible_count < sparse_config["dense_len"]
                        or visible_count < sparse_config["kernel_size"]
                    ):
                        query_row = query[row : row + 1, :, local : local + 1, :]
                        key_prefix = key_rep[row : row + 1, :, : physical + 1, :]
                        value_prefix = value_rep[row : row + 1, :, : physical + 1, :]
                        prefix_mask = attention_mask[
                            row : row + 1, : physical + 1
                        ].view(1, 1, 1, -1)
                        dense_context, _ = self._dense_attention(
                            query_row,
                            key_prefix,
                            value_prefix,
                            prefix_mask,
                            self.scaling,
                            self.config.attention_dropout,
                            self.training,
                        )
                        context[row, :, local, :] = dense_context[0, :, 0, :]
                        continue
                    if not attention_mask[row, physical]:
                        zero_output[row, local] = True
                        continue
                    valid_keys = key_full[row][:, visible_positions, :]
                    valid_values = value_full[row][:, visible_positions, :]
                    sparse_output = _sparse_block_output(
                        query[row, :, local, :].float(),
                        valid_keys,
                        valid_values,
                        self.config,
                        self.scaling,
                    )
                    context[row, :, local, :] = sparse_output.to(context.dtype)
        else:
            key_rep = repeat_kv(key_full, self.num_key_value_groups)
            value_rep = repeat_kv(value_full, self.num_key_value_groups)
            mask = self._dense_mask(
                attention_mask if attention_mask is not None else torch.ones(
                    (batch, key_full.shape[-2]),
                    dtype=torch.bool,
                    device=hidden_states.device,
                ),
                custom_attention_mask,
                past_len,
                length,
            )
            context, weights = self._dense_attention(
                query,
                key_rep,
                value_rep,
                mask,
                self.scaling,
                self.config.attention_dropout,
                self.training,
            )
            if mask.dtype == torch.bool:
                has_visible = mask.any(dim=-1).any(dim=1)
            else:
                has_visible = torch.isfinite(
                    mask + torch.matmul(query, key_rep.transpose(2, 3)) * self.scaling
                ).any(dim=-1).any(dim=1)
            zero_output = ~has_visible

        # Flatten heads in contiguous KV-group order.
        flat = context.transpose(1, 2).reshape(batch, length, self.q_dim)
        if self.gate is not None:
            flat = flat * torch.sigmoid(self.gate(hidden_states))
        output = self.out(flat)
        if zero_output.any():
            output = output.masked_fill(zero_output[:, :, None], 0)
        return output, weights


class MiniCPMSALALightningAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        lightning = config.lightning
        self.head_dim = lightning.head_dim
        self.num_heads = lightning.attention_heads
        self.num_key_value_heads = lightning.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        if lightning.scale == "1/sqrt(d)":
            self.output_scale = 1.0 / math.sqrt(self.head_dim)
        elif lightning.scale == "1/d":
            self.output_scale = 1.0 / self.head_dim
        else:
            self.output_scale = 1.0

        bias = config.attention_bias
        self.q = nn.Linear(config.hidden_size, self.q_dim, bias=bias)
        self.k = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.v = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.out = nn.Linear(self.q_dim, config.hidden_size, bias=bias)
        if lightning.output_gate:
            self.gate = nn.Linear(config.hidden_size, self.q_dim, bias=bias)
        else:
            self.gate = None
        if lightning.qk_norm:
            self.q_norm = MiniCPMSALARMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = MiniCPMSALARMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        if lightning.output_norm:
            self.o_norm = MiniCPMSALARMSNorm(self.q_dim, config.rms_norm_eps)
        else:
            self.o_norm = None

        power = 1 << (self.num_heads.bit_length() - 1)
        rates = [2.0 ** (-8.0 * i / power) for i in range(1, power + 1)]
        rates.extend(
            2.0 ** (-4.0 * (2 * j + 1) / power)
            for j in range(self.num_heads - power)
        )
        self.register_buffer(
            "head_decay",
            torch.tensor([math.exp(-rate) for rate in rates], dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        custom_attention_mask=None,
        position_embeddings=None,
        cache=None,
        past_len=0,
        current_mask=None,
        **kwargs,
    ):
        if attention_mask is not None and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask != 0
        if current_mask is not None and current_mask.dtype != torch.bool:
            current_mask = current_mask != 0
        batch, length, _ = hidden_states.shape
        query = self.q(hidden_states).view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
        if self.k_norm is not None:
            key = self.k_norm(key)
        query = query.float()
        key = key.float()
        value = value.float()
        if self.config.lightning.use_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            query, key = apply_rotary_pos_emb(query, key, cos, sin)

        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        valid = current_mask
        if cache is not None:
            layer = cache.layers[self.layer_idx]
            previous_length = layer.length
            state = layer.state
            if state is None:
                state = torch.zeros(
                    (batch, self.num_heads, self.head_dim, self.head_dim),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
            elif state.shape[0] != batch:
                raise ValueError("Lightning cache batch size changed without reset")
        else:
            state = torch.zeros(
                (batch, self.num_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=hidden_states.device,
            )

        decay = self.head_decay.to(state.device).view(1, self.num_heads, 1, 1)
        outputs = []
        for token in range(length):
            q_t = query[:, :, token, :]
            k_t = key[:, :, token, :]
            v_t = value[:, :, token, :]
            outer = k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
            proposed = state * decay + outer
            if valid is not None:
                active = valid[:, token].view(batch, 1, 1, 1)
                state = torch.where(active, proposed, state)
            else:
                state = proposed
            out_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)
            if valid is not None:
                out_t = torch.where(valid[:, token].view(batch, 1, 1), out_t, 0.0)
            outputs.append(out_t)

        context = torch.stack(outputs, dim=2) * self.output_scale
        if cache is not None:
            layer.state = state
            layer.length = previous_length + length
            layer.batch_size = batch
            layer.is_initialized = True
        context = context.transpose(1, 2).reshape(batch, length, self.q_dim).to(
            hidden_states.dtype
        )
        if self.o_norm is not None:
            context = self.o_norm(context)
        if self.gate is not None:
            context = context * torch.sigmoid(self.gate(hidden_states))
        output = self.out(context)
        if valid is not None:
            output = output * valid[:, :, None]
        return output, None


class MiniCPMSALADecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.residual_gain = config.scale_depth / math.sqrt(config.layers_hidden)
        self.input_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        if self.layer_type == "full_attention":
            self.self_attn = MiniCPMSALAAttention(config, layer_idx)
        else:
            self.self_attn = MiniCPMSALALightningAttention(config, layer_idx)
        self.mlp = MiniCPMSALAMLP(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        custom_attention_mask=None,
        position_embeddings=None,
        cache=None,
        past_len=0,
        current_mask=None,
        **kwargs,
    ):
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        attention_output, _ = self.self_attn(
            normalized,
            attention_mask=attention_mask,
            custom_attention_mask=custom_attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            past_len=past_len,
            current_mask=current_mask,
        )
        hidden_states = residual + self.residual_gain * attention_output
        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        mlp_output = self.mlp(normalized)
        hidden_states = residual + self.residual_gain * mlp_output
        return hidden_states


class MiniCPMSALAPreTrainedModel(TypedPreTrainedModel):
    config_class = MiniCPMSALAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["MiniCPMSALADecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _can_record_outputs = {
        "hidden_states": MiniCPMSALADecoderLayer,
        "attentions": [MiniCPMSALAAttention, MiniCPMSALALightningAttention],
    }


class MiniCPMSALAModel(MiniCPMSALAPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = MiniCPMSALATokenEmbedding(
            config.vocab,
            config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            MiniCPMSALADecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.final_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.rotary_emb = MiniCPMSALARotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @staticmethod
    def _prepare_masks(attention_mask, batch, past_len, query_len, has_lightning, device):
        total = past_len + query_len
        if attention_mask is None:
            full = torch.ones((batch, total), dtype=torch.bool, device=device)
            return full, None, torch.ones((batch, query_len), dtype=torch.bool, device=device)
        if attention_mask.ndim == 2:
            if attention_mask.shape[0] != batch:
                raise ValueError("attention_mask batch size does not match inputs")
            mask = attention_mask.to(device=device) != 0
            width = mask.shape[-1]
            if width < total:
                mask = F.pad(mask, (total - width, 0), value=True)
            elif width > total:
                mask = mask[:, -total:]
            return mask, None, mask[:, -query_len:]
        if attention_mask.ndim == 4:
            if has_lightning:
                raise ValueError("MiniCPM-SALA Lightning layers require a 2D attention mask")
            custom = attention_mask.to(device=device)
            if custom.shape[0] != batch:
                raise ValueError("attention_mask batch size does not match inputs")
            if custom.shape[-2] != query_len or custom.shape[-1] != total:
                raise ValueError("custom 4D attention_mask must match query and cached lengths")
            return None, custom, None
        raise ValueError("attention_mask must be a 2D or 4D tensor")

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if cache is not None and not isinstance(cache, MiniCPMSALACache):
            raise TypeError("MiniCPM-SALA requires a MiniCPMSALACache")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if not use_cache:
            cache = None
        elif cache is None:
            cache = MiniCPMSALACache(self.config)

        if inputs_embeds is None:
            hidden_states = self.token_embedding(input_ids) * self.config.scale_emb
        else:
            hidden_states = inputs_embeds
            if hidden_states.ndim != 3:
                raise ValueError("inputs_embeds must have shape [batch, sequence, hidden]")
        batch, length, _ = hidden_states.shape
        past_len = cache.get_seq_length() if cache is not None else 0

        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + length, dtype=torch.long, device=hidden_states.device
            ).unsqueeze(0).expand(batch, -1)
        else:
            if position_ids.ndim != 2 or position_ids.shape[-1] != length:
                raise ValueError("position_ids must have shape [1, sequence] or [batch, sequence]")
            if position_ids.shape[0] not in (1, batch):
                raise ValueError("position_ids batch dimension must be 1 or match inputs")
            if position_ids.shape[0] == 1 and batch != 1:
                position_ids = position_ids.expand(batch, -1)

        has_lightning = "linear_attention" in self.config.layer_types
        full_mask, custom_mask, current_mask = self._prepare_masks(
            attention_mask, batch, past_len, length, has_lightning, hidden_states.device
        )
        position_embeddings = None
        if self.config.attn_use_rope or self.config.lightning_use_rope:
            cos, sin = self.rotary_emb(hidden_states.float(), position_ids)
            position_embeddings = (cos, sin)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=full_mask,
                custom_attention_mask=custom_mask,
                position_embeddings=position_embeddings,
                cache=cache,
                past_len=past_len,
                current_mask=current_mask,
            )

        hidden_states = self.final_layernorm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


class MiniCPMSALAForCausalLM(MiniCPMSALAPreTrainedModel, GenerationMixin):
    config_class = MiniCPMSALAConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = MiniCPMSALAModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        # Canonical GPT-QModel exports keep the runtime vocabulary; loading
        # still accepts released checkpoint spellings through the definition.
        return super().save_pretrained(
            *args, save_original_format=save_original_format, **kwargs
        )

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

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = inherit_module_node(self.model, decoder)

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        if generation_config.use_cache is False:
            return
        if model_kwargs.get("cache") is None:
            model_kwargs["cache"] = MiniCPMSALACache(self.config)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        scale = self.config.dim_model_base / self.config.hidden_size
        logits = self.lm_head(hidden_states * scale).float()
        loss = None
        if labels is not None:
            loss_kwargs = dict(kwargs)
            if not self.config.shift_labels:
                loss_kwargs["shift_labels"] = labels
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **loss_kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "MiniCPMSALACache",
    "MiniCPMSALAConfig",
    "MiniCPMSALAForCausalLM",
    "MiniCPMSALAModel",
    "MiniCPMSALAPreTrainedModel",
]
