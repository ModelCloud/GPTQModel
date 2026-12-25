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
from gptqmodel_torch.lightning import lightning_blocks, lightning_head_rates
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedPreTrainedModel
from ..rotary import RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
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


def _visible_windows(visible_lengths, windows, width, stride):
    ends = torch.arange(windows.shape[1], device=visible_lengths.device) * stride + width
    return ends[None, :] <= visible_lengths[:, None]


def _sparse_block_output(q, k, v, compressed_k1, compressed_k2, visible_lengths, sparse, scale):
    """Select original blocks for a chunk of queries in one compact key sequence."""

    width, stride = sparse["kernel_size"], sparse["kernel_stride"]
    block_size = sparse["block_size"]
    window_blocks = sparse["window_size"] // block_size
    key_value_heads, tokens, _ = k.shape
    q_grouped = q.unflatten(0, (key_value_heads, -1)).float()
    fine_visible = _visible_windows(visible_lengths, compressed_k1, width, stride)
    fine_scores = q_grouped.new_zeros((key_value_heads, q.shape[1], compressed_k1.shape[1]))
    if compressed_k2.shape[1]:
        coarse_visible = _visible_windows(visible_lengths, compressed_k2, 4 * width, 4 * stride)
        coarse_scores = torch.einsum("hgqd,hkd->hgqk", q_grouped, compressed_k2.float()) * scale
        coarse_scores = coarse_scores.masked_fill(~coarse_visible, -torch.inf)
        has_coarse = coarse_visible.any(-1, keepdim=True)
        # Leave ordinary ratios bit-exact. For extreme rows, cancel a common
        # offset so the FP32 exponential sum neither overflows nor vanishes.
        peak = coarse_scores.amax(dim=-1, keepdim=True)
        shift = torch.where(has_coarse & (peak.abs() > 60), peak, 0.0)
        normalizer = (coarse_scores - shift).exp().sum(-1, keepdim=True)
        normalizer = normalizer.masked_fill(~has_coarse, 1.0)
        fine_logits = torch.einsum("hgqd,hkd->hgqk", q_grouped, compressed_k1.float()) * scale
        # Form the FP32 ratio before the BF16 rounding that determines block rank.
        fine_scores = ((fine_logits - shift).exp() / normalizer).masked_fill(~has_coarse, 0.0).sum(dim=1)

    # Pool adjacent compressed windows after the reference BF16 rounding step.
    fine_scores = fine_scores.to(torch.bfloat16).float().masked_fill(~fine_visible, -torch.inf)
    ratio = block_size // stride
    blocks = (tokens + block_size - 1) // block_size
    if blocks == 1:
        block_scores = fine_scores.amax(dim=-1, keepdim=True)
    else:
        padded = F.pad(fine_scores, (1, blocks * ratio - fine_scores.shape[-1]), value=-torch.inf)
        block_scores = padded.unfold(-1, ratio + 1, ratio).amax(dim=-1)
    block_ids = torch.arange(blocks, device=k.device)
    query_blocks = (visible_lengths[:, None] - 1) // block_size
    pinned = (block_ids < sparse["init_blocks"]) | (block_ids >= query_blocks - window_blocks)
    # Reserve infinity for pinned blocks even when a BF16 ratio saturates.
    block_scores = block_scores.clamp_max(torch.finfo(torch.bfloat16).max)
    priorities = block_scores.masked_fill(pinned, torch.inf).masked_fill(block_ids > query_blocks, -torch.inf)
    capacity = min(sparse["topk"] + window_blocks, blocks)
    selected = priorities.argsort(dim=-1, descending=True, stable=True)[..., :capacity]
    selected = selected.sort(dim=-1, stable=True).values

    offsets = torch.arange(min(block_size, tokens), device=k.device)
    indices = (selected[..., None] * block_size + offsets).flatten(-2)
    visible = indices < visible_lengths[None, :, None]
    indices = indices.clamp(max=tokens - 1)
    head_ids = torch.arange(key_value_heads, device=k.device)[:, None, None]
    selected_k = k[head_ids, indices].float()
    selected_v = v[head_ids, indices].float()
    scores = torch.einsum("hgqd,hqkd->hgqk", q_grouped, selected_k) * scale
    weights = scores.masked_fill(~visible[:, None], -torch.inf).softmax(dim=-1)
    context = torch.einsum("hgqk,hqkd->hgqd", weights, selected_v)
    return context.flatten(0, 1).to(q.dtype)


class MiniCPMSALAAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.attention_heads = config.attention_heads
        self.key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.attention_heads // self.key_value_heads
        self.q_dim = self.attention_heads * self.head_dim
        self.kv_dim = self.key_value_heads * self.head_dim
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

    def _dense_attention(self, q, k, v, mask, output_attentions):
        possible = mask if mask.dtype == torch.bool else mask.isfinite()
        has_keys = possible.any(dim=-1, keepdim=True)
        dropout = self.config.attention_dropout if self.training else 0.0
        if (
            self.config._attn_implementation == "sdpa"
            and not output_attentions
            and mask.dtype in (torch.bool, q.dtype)
        ):
            attend = ALL_ATTENTION_FUNCTIONS["sdpa"]
            context, weights = attend(self, q, k, v, mask, dropout=dropout, scaling=self.scaling)
            context = context.transpose(1, 2)
        else:
            k = repeat_kv(k, self.num_key_value_groups)
            v = repeat_kv(v, self.num_key_value_groups)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
            scores = torch.where(has_keys, scores, 0.0)
            weights = scores.softmax(dim=-1).to(v.dtype).masked_fill(~has_keys, 0.0)
            weights = F.dropout(weights, p=dropout, training=self.training)
            context = torch.matmul(weights, v)
        return context, weights, ~has_keys.any(dim=1).squeeze(-1)

    def _sparse_attention(self, q, k, v, attention_mask, past_len, positions, cache_layer):
        sparse = self.config.sparse_config
        threshold = max(sparse["dense_len"], sparse["kernel_size"])
        batch, _, length, _ = q.shape
        context = q.new_zeros(q.shape)
        zero_output = torch.zeros((batch, length), dtype=torch.bool, device=q.device)
        for row in range(batch):
            indices = positions[row] if positions is not None else None
            sparse_start = length
            if indices is not None and indices.numel() >= threshold:
                sparse_start = max(0, int(indices[threshold - 1]) - past_len)

            for start in range(0, sparse_start, 128):
                stop = min(start + 128, sparse_start)
                end = past_len + stop
                mask = self._dense_mask(attention_mask[row:row + 1, :end], None, past_len + start, stop - start)
                dense, _, masked = self._dense_attention(
                    q[row:row + 1, :, start:stop], k[row:row + 1, :, :end], v[row:row + 1, :, :end],
                    mask, output_attentions=False,
                )
                context[row, :, start:stop] = dense[0]
                zero_output[row, start:stop] = masked[0]

            if sparse_start == length:
                continue
            valid_k = k[row].index_select(1, indices)
            valid_v = v[row].index_select(1, indices)
            if cache_layer is None:
                width, stride = sparse["kernel_size"], sparse["kernel_stride"]
                compressed_k1, _ = _build_windows(valid_k, width, stride)
                compressed_k2, _ = _build_windows(valid_k, 4 * width, 4 * stride)
            else:
                compressed_k1 = cache_layer.compressed_k1[row]
                compressed_k2 = cache_layer.compressed_k2[row]

            # Bound both window-score and gathered-K/V workspaces in FP32 elements.
            tokens = indices.numel()
            block_size = sparse["block_size"]
            blocks = (tokens + block_size - 1) // block_size
            selected_blocks = min(blocks, sparse["topk"] + sparse["window_size"] // block_size)
            selected_tokens = selected_blocks * min(tokens, block_size)
            elements_per_query = max(
                selected_tokens * self.key_value_heads * self.head_dim,
                compressed_k1.shape[1] * self.attention_heads,
            )
            chunk = max(1, min(128, (8 * 1024 * 1024) // elements_per_query))
            visible_lengths = attention_mask[row].cumsum(dim=-1)[past_len:]
            for start in range(sparse_start, length, chunk):
                stop = min(start + chunk, length)
                context[row, :, start:stop] = _sparse_block_output(
                    q[row, :, start:stop], valid_k, valid_v, compressed_k1, compressed_k2,
                    visible_lengths[start:stop], sparse, self.scaling,
                )
            zero_output[row, sparse_start:] = ~attention_mask[row, past_len + sparse_start:]
        return context, zero_output

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        custom_attention_mask=None,
        position_embeddings=None,
        cache=None,
        past_len=0,
        current_mask=None,
        output_attentions=False,
        **kwargs,
    ):
        if attention_mask is not None and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask != 0
        if current_mask is not None and current_mask.dtype != torch.bool:
            current_mask = current_mask != 0
        batch, length, _ = hidden_states.shape
        q = self.q(hidden_states).view(
            batch, length, self.attention_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k(hidden_states).view(
            batch, length, self.key_value_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(hidden_states).view(
            batch, length, self.key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.config.attn_use_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            q_rope, k_rope = apply_rotary_pos_emb(q.float(), k.float(), cos, sin)
            q = q_rope.to(q.dtype)
            k = k_rope.to(k.dtype)

        valid = current_mask
        if valid is not None:
            k = k * valid[:, None, :, None]
            v = v * valid[:, None, :, None]

        cache_layer = None
        if cache is not None:
            k, v = cache.update_full(self.layer_idx, k, v)
            cache_layer = cache.layers[self.layer_idx]

        sparse_config = self.config.sparse_config
        sparse_mode = sparse_config is not None and attention_mask is not None
        positions = None
        if sparse_mode and k.shape[-2] >= sparse_config["dense_len"]:
            positions = [row.nonzero(as_tuple=False).flatten() for row in attention_mask]
            if cache_layer is not None:
                cache_layer.update_sparse_state(attention_mask, positions)
        weights = None

        if sparse_mode and not (self.training and self.config.attention_dropout > 0):
            context, zero_output = self._sparse_attention(q, k, v, attention_mask, past_len, positions, cache_layer)
        else:
            if attention_mask is None and custom_attention_mask is None:
                attention_mask = q.new_ones((batch, k.shape[-2]), dtype=torch.bool)
            mask = self._dense_mask(attention_mask, custom_attention_mask, past_len, length)
            context, weights, zero_output = self._dense_attention(q, k, v, mask, output_attentions)

        # Flatten heads in contiguous KV-group order.
        flat = context.transpose(1, 2).reshape(batch, length, self.q_dim)
        if self.gate is not None:
            flat = flat * torch.sigmoid(self.gate(hidden_states))
        output = self.out(flat)
        output = output.masked_fill(zero_output[:, :, None], 0)
        return output, weights


class MiniCPMSALALightningAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        lightning = config.lightning
        self.head_dim = lightning.head_dim
        self.attention_heads = lightning.attention_heads
        self.key_value_heads = lightning.key_value_heads
        self.num_key_value_groups = self.attention_heads // self.key_value_heads
        self.q_dim = self.attention_heads * self.head_dim
        self.kv_dim = self.key_value_heads * self.head_dim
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

        # Preserve exact FP32 decay rates when loading or moving a half-precision model.
        self.register_buffer("slope_bits", lightning_head_rates(self.attention_heads).view(torch.int32), persistent=False)

    def _attend(self, q, k, v, recurrent_state, valid):
        slope = self.slope_bits.to(q.device).view(torch.float32)[:, None, None]
        with torch.autocast(device_type=q.device.type, enabled=False):
            if valid is None:
                return lightning_blocks(q, k, v, recurrent_state, slope, block_size=64)

            # Padding consumes neither a recurrent update nor a decay step.
            context = torch.zeros_like(q)
            states = []
            for row, row_mask in enumerate(valid):
                indices = row_mask.nonzero(as_tuple=False).flatten()
                state = recurrent_state[row:row + 1]
                if indices.numel():
                    row_context, state = lightning_blocks(
                        q[row:row + 1].index_select(2, indices),
                        k[row:row + 1].index_select(2, indices),
                        v[row:row + 1].index_select(2, indices),
                        state, slope, block_size=64,
                    )
                    context[row, :, indices] = row_context[0]
                states.append(state)
            return context, torch.cat(states, dim=0)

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
        if current_mask is not None and current_mask.dtype != torch.bool:
            current_mask = current_mask != 0
        batch, length, _ = hidden_states.shape
        q = self.q(hidden_states).view(
            batch, length, self.attention_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k(hidden_states).view(
            batch, length, self.key_value_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(hidden_states).view(
            batch, length, self.key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q, k, v = q.float(), k.float(), v.float()
        if self.config.lightning.use_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)
        recurrent_state = None
        if cache is not None:
            layer = cache.layers[self.layer_idx]
            recurrent_state = layer.state
            if recurrent_state is not None and recurrent_state.shape[0] != batch:
                raise ValueError("Lightning cache batch size changed without reset")
        if recurrent_state is None:
            recurrent_state = q.new_zeros((batch, self.attention_heads, self.head_dim, self.head_dim))

        context, recurrent_state = self._attend(q, k, v, recurrent_state, current_mask)
        context = context * self.output_scale
        if cache is not None:
            layer.state = recurrent_state
            layer.length += length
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
        if current_mask is not None:
            output = output.masked_fill(~current_mask[:, :, None], 0.0)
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
        output_attentions=False,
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
            output_attentions=output_attentions,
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

    def _prepare_masks(self, attention_mask, batch, past_len, query_len, has_lightning, device):
        total = past_len + query_len
        if attention_mask is None:
            full = torch.ones((batch, total), dtype=torch.bool, device=device)
            return full, None, None
        if attention_mask.ndim == 2:
            if attention_mask.shape[0] != batch:
                raise ValueError("attention_mask batch size does not match inputs")
            mask = attention_mask.to(device=device) != 0
            width = mask.shape[-1]
            if width < total:
                mask = F.pad(mask, (total - width, 0), value=True)
            elif width > total:
                mask = mask[:, -total:]
            current_mask = mask[:, -query_len:]
            return mask, None, None if current_mask.all() else current_mask
        if attention_mask.ndim == 4:
            if has_lightning:
                raise ValueError("MiniCPM-SALA Lightning layers require a 2D attention mask")
            custom = attention_mask.to(device=device)
            if custom.shape[0] != batch:
                raise ValueError("attention_mask batch size does not match inputs")
            if custom.shape[-2] != query_len or custom.shape[-1] != total:
                raise ValueError("custom 4D attention_mask must match query and cached lengths")
            if custom.shape[1] not in (1, self.config.attention_heads):
                raise ValueError("custom 4D attention_mask head dimension must be 1 or match attention_heads")
            if custom.dtype != torch.bool and not custom.is_floating_point():
                raise ValueError("custom 4D attention_mask must be boolean or floating point")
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
        if length == 0:
            raise ValueError("MiniCPM-SALA requires at least one input token")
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
        if self.config.attn_use_rope or (has_lightning and self.config.lightning.use_rope):
            cos, sin = self.rotary_emb(hidden_states.float(), position_ids)
            position_embeddings = (cos, sin)

        output_attentions = kwargs.get("output_attentions", self.config.output_attentions)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=full_mask,
                custom_attention_mask=custom_mask,
                position_embeddings=position_embeddings,
                cache=cache,
                past_len=past_len,
                current_mask=current_mask,
                output_attentions=output_attentions,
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
