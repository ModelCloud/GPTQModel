# SPDX-FileCopyrightText: Microsoft Corporation
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""Independent Phi-3-small decoder for the package-owned Transformers 5.26 ABI."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedPreTrainedModel
from ..rotary import SPLIT_HALF, RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_phi3small import SUPPRESSED_TOKEN_IDS, Phi3SmallConfig


_END_TOKEN_ID = 100266


def gegelu(values, limit=None):
    """Phi-3-small GEGLU activation with finite-only clipping.

    ``values`` is either a ``(gate, linear)`` pair or a tensor whose final
    dimension is 2.  Non-finite operands are preserved unchanged.
    """

    if isinstance(values, (tuple, list)):
        if len(values) != 2:
            raise ValueError("gegelu expects a (gate, linear) pair")
        gate, linear = values
    elif torch.is_tensor(values):
        if values.shape[-1] != 2:
            raise ValueError("gegelu tensor input must have last dimension 2")
        gate, linear = values[..., 0], values[..., 1]
    else:
        raise TypeError("gegelu expects a tensor or a (gate, linear) pair")
    if not torch.is_tensor(gate) or not torch.is_tensor(linear):
        raise TypeError("gegelu operands must be tensors")

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            raise ValueError("gegelu limit must be a finite positive number or None")
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("gegelu limit must be a finite positive number or None")
        gate_limit = torch.as_tensor(limit, dtype=gate.dtype, device=gate.device)
        linear_limit = torch.as_tensor(limit, dtype=linear.dtype, device=linear.device)
        gate = torch.where(torch.isfinite(gate), torch.clamp(gate, max=gate_limit), gate)
        linear = torch.where(
            torch.isfinite(linear),
            torch.clamp(linear, min=-linear_limit, max=linear_limit),
            linear,
        )
    return gate * torch.sigmoid(1.702 * gate) * (1 + linear)


class Phi3SmallRotaryEmbedding(RotaryEmbedding):
    layout = SPLIT_HALF

    def __init__(self, config):
        super().__init__(config)
        self.output_dtype = None if self.rope_type == "longrope" else torch.float32

    def compute_frequencies(self, device=None):
        inverse, scale = super().compute_frequencies(device)
        if self.rope_type == "default":
            inverse = inverse * self.config.rope_position_scale
        return inverse, scale


class Phi3SmallDownLinear(nn.Linear):
    """Marker class for the residual-depth-scaled down projection initializer."""


class Phi3SmallAttention(nn.Module):
    def __init__(self, config: Phi3SmallConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.qkv_width = (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim
        self.is_dense = (
            config.dense_attention_every_n_layers is not None
            and (layer_idx + 1) % config.dense_attention_every_n_layers == 0
        )
        self.is_sparse = not self.is_dense
        self.is_causal = True

        if config.mup_use_scaling:
            multiplier = 1.0 if config.mup_attn_multiplier is None else config.mup_attn_multiplier
            self.scaling = multiplier / self.head_dim
        else:
            self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.fused_qkv = nn.Linear(config.hidden_size, self.qkv_width, bias=True)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def _split_qkv(self, projected, batch, length):
        groups = projected.reshape(
            batch,
            length,
            self.num_key_value_heads,
            self.num_key_value_groups + 2,
            self.head_dim,
        )
        q = groups[..., : self.num_key_value_groups, :].reshape(
            batch, length, self.num_heads, self.head_dim
        )
        k = groups[..., self.num_key_value_groups, :]
        v = groups[..., self.num_key_value_groups + 1, :]
        return q, k, v

    def _apply_rotary(self, q, k, position_embeddings):
        if position_embeddings is None:
            raise ValueError("Phi3Small attention requires position_embeddings")
        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        return (
            apply_rotary(q, cos, sin).to(q.dtype),
            apply_rotary(k, cos, sin).to(k.dtype),
        )

    @staticmethod
    def _mask_to_keep(mask):
        if mask.dtype == torch.bool:
            return mask
        if not mask.is_floating_point():
            return mask != 0
        return None

    def _dense_attention(self, query, key, value, attention_mask):
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scaling
        if attention_mask is not None:
            mask = attention_mask
            if mask.shape[-1] != key.shape[-2]:
                mask = mask[..., : key.shape[-2]]
            keep = self._mask_to_keep(mask)
            if keep is not None:
                if keep.shape[-2] != scores.shape[-2]:
                    keep = keep[..., -scores.shape[-2] :, :]
                scores = scores.masked_fill(
                    ~keep.to(scores.device),
                    torch.finfo(scores.dtype).min,
                )
            else:
                if mask.shape[-2] != scores.shape[-2]:
                    mask = mask[..., -scores.shape[-2] :, :]
                mask = mask.to(dtype=scores.dtype, device=scores.device)
                # Match the uniform softmax of a fully masked boolean row.
                scores = (scores + mask).masked_fill(torch.isneginf(mask.amax(dim=-1, keepdim=True)), 0.0)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        weights = F.dropout(
            weights,
            p=self.config.attention_dropout_prob,
            training=self.training,
        )
        context = torch.matmul(weights, value)
        return context, weights

    def _dense_attention_sdpa(self, query, key, value, attention_mask):
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        mask = attention_mask
        fully_masked = None
        if mask is not None:
            if mask.shape[-1] != key.shape[-2]:
                mask = mask[..., : key.shape[-2]]
            if mask.shape[-2] != query.shape[-2]:
                mask = mask[..., -query.shape[-2] :, :]
            if mask.dtype == torch.bool:
                keep = mask
                fully_masked = ~keep.any(dim=-1, keepdim=True)
                mask = torch.zeros(
                    keep.shape, dtype=query.dtype, device=query.device
                ).masked_fill(~keep, torch.finfo(query.dtype).min)
            elif mask.is_floating_point():
                mask = mask.to(dtype=query.dtype, device=query.device)
                threshold = torch.finfo(mask.dtype).min / 2
                fully_masked = mask.amax(dim=-1, keepdim=True) <= threshold
            else:
                keep = mask != 0
                fully_masked = ~keep.any(dim=-1, keepdim=True)
                mask = torch.zeros(
                    keep.shape, dtype=query.dtype, device=query.device
                ).masked_fill(~keep, torch.finfo(query.dtype).min)
            if mask.ndim == 4 and mask.shape[1] == 1 and query.shape[1] > 1:
                mask = mask.expand(-1, query.shape[1], -1, -1)
                if fully_masked is not None:
                    fully_masked = fully_masked.expand(-1, query.shape[1], -1, -1)
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=self.config.attention_dropout_prob if self.training else 0.0,
            is_causal=False,
            scale=self.scaling,
        )
        if fully_masked is not None and fully_masked.any():
            # Eager masking uses finite `finfo.min`, so an all-masked query row
            # attends uniformly over every key. SDPA kernels may instead return
            # zeros for such rows; preserve the eager result explicitly.
            mean_value = value.mean(dim=-2, keepdim=True)
            context = torch.where(fully_masked, mean_value, context)
        return context, None

    @staticmethod
    def _grid_to_keep(mask):
        if mask.dtype == torch.bool:
            return mask
        if mask.is_floating_point():
            minimum = torch.finfo(mask.dtype).min
            return torch.isfinite(mask) & (mask > minimum)
        return mask != 0

    @staticmethod
    def _packed_grid_keep(attention_mask, batch, heads, query_length, total):
        if attention_mask.ndim != 4:
            raise ValueError("Phi3Small packed attention grid must have rank 4")
        if attention_mask.shape[0] not in (1, batch):
            raise ValueError("Phi3Small packed attention grid batch does not match input batch")
        if attention_mask.shape[1] not in (1, heads):
            raise ValueError("Phi3Small packed attention grid head count is invalid")
        if attention_mask.shape[-2] < query_length or attention_mask.shape[-1] < total:
            raise ValueError("Phi3Small packed attention grid is shorter than the query or key sequence")
        grid = attention_mask[..., -query_length:, :total]
        if grid.shape[0] == 1 and batch > 1:
            grid = grid.expand(batch, -1, -1, -1)
        if grid.shape[1] == 1 and heads > 1:
            grid = grid.expand(-1, heads, -1, -1)
        return Phi3SmallAttention._grid_to_keep(grid)

    def _sparse_grid_attention(self, query, key, value, allowed_grid):
        batch, heads, query_length, _ = query.shape
        total = key.shape[-2]
        device = query.device
        context = torch.zeros_like(query)
        query_positions = torch.arange(
            total - query_length, total, device=device, dtype=torch.long
        )
        block_size = self.config.blocksparse_block_size
        local_blocks = self.config.blocksparse_num_local_blocks
        stride = self.config.blocksparse_vert_stride
        for batch_index in range(batch):
            for head in range(heads):
                allowed = allowed_grid[batch_index, head]
                diagonal = torch.diagonal(allowed, dim1=-2, dim2=-1)
                valid_positions = torch.nonzero(diagonal, as_tuple=False).flatten()
                if valid_positions.numel() == 0:
                    continue
                row_counts = allowed[valid_positions].sum(dim=-1, dtype=torch.long)
                local_rank = torch.full((total,), -1, dtype=torch.long, device=device)
                local_rank[valid_positions] = row_counts - 1
                valid_queries = query_positions[local_rank[query_positions] >= 0]
                if valid_queries.numel() == 0:
                    continue
                offset = 0 if self.config.blocksparse_homo_head_pattern else head * max(
                    1, stride // self.num_heads
                )
                key_head = key[batch_index, head]
                value_head = value[batch_index, head]
                query_head = query[batch_index, head]
                for query_position in valid_queries.tolist():
                    query_rank = int(local_rank[query_position].item())
                    query_block = query_rank // block_size
                    key_positions = torch.nonzero(
                        allowed[query_position], as_tuple=False
                    ).flatten()
                    if key_positions.numel() == 0:
                        continue
                    key_positions = key_positions[local_rank[key_positions] >= 0]
                    if key_positions.numel() == 0:
                        continue
                    key_ranks = local_rank[key_positions]
                    key_blocks = torch.div(key_ranks, block_size, rounding_mode="floor")
                    visible = (
                        ((query_block - key_blocks) < local_blocks)
                        & (key_blocks <= query_block)
                    )
                    visible |= (
                        ((key_blocks + 1 + offset) % stride == 0)
                        & (key_blocks <= query_block)
                    )
                    key_positions = key_positions[visible]
                    key_ranks = key_ranks[visible]
                    keep = key_ranks <= query_rank
                    key_positions = key_positions[keep]
                    if key_positions.numel() == 0:
                        continue
                    keys = key_head.index_select(0, key_positions)
                    values = value_head.index_select(0, key_positions)
                    scores = torch.matmul(
                        query_head[query_position].float(),
                        keys.float().transpose(-1, -2),
                    ) * self.scaling
                    weights = torch.softmax(scores, dim=-1)
                    output = torch.matmul(weights, values.float()).to(query.dtype)
                    context[batch_index, head, query_position] = output
        return context

    def _sparse_attention(self, q, k, v, attention_mask):
        batch, heads, query_length, _ = q.shape
        key_length = k.shape[-2]
        device = q.device
        if attention_mask is not None and attention_mask.ndim == 4:
            grid = self._packed_grid_keep(
                attention_mask.to(device=device), batch, heads, query_length, key_length
            )
            return self._sparse_grid_attention(
                q, repeat_kv(k, self.num_key_value_groups), repeat_kv(v, self.num_key_value_groups), grid
            )
        if attention_mask is None:
            key_valid = torch.ones((1, key_length), dtype=torch.bool, device=device)
        else:
            if attention_mask.ndim != 2:
                raise ValueError("Phi3Small sparse attention mask must have rank 2 or 4")
            key_valid = attention_mask.to(device=device, dtype=torch.bool)
        key_valid = key_valid.expand(batch, -1)
        key_positions = key_valid.long().cumsum(-1) - 1

        block_size = self.config.blocksparse_block_size
        local_blocks = self.config.blocksparse_num_local_blocks
        stride = self.config.blocksparse_vert_stride
        head_step = max(1, stride // heads)
        period = 1 if self.config.blocksparse_homo_head_pattern else stride // math.gcd(stride, head_step)
        head_patterns = []
        for start in range(min(heads, period)):
            q_heads = torch.arange(start, heads, period, device=device).unsqueeze(1)
            k_heads = q_heads // self.num_key_value_groups
            head_patterns.append((q_heads, k_heads, (-start * head_step) % stride))

        context = torch.zeros_like(q)
        for batch_index in range(batch):
            k_positions = key_positions[batch_index]
            q_positions = k_positions[-query_length:]
            k_valid = key_valid[batch_index]
            q_valid = k_valid[-query_length:]
            k_blocks = k_positions // block_size
            q_blocks = k_blocks[-query_length:]
            k_phases = (k_blocks + 1) % stride
            for block in torch.unique(q_blocks[q_valid]).tolist():
                q_indices = torch.where(q_valid & (q_blocks == block))[0]
                eligible = k_valid & (k_blocks <= block)
                local = block - k_blocks < local_blocks
                for q_heads, k_heads, phase in head_patterns:
                    k_indices = torch.where(eligible & (local | (k_phases == phase)))[0]
                    if k_indices.numel() == 0:
                        continue
                    keep = k_positions[k_indices][None, :] <= q_positions[q_indices][:, None]
                    attended = F.scaled_dot_product_attention(
                        q[batch_index, q_heads, q_indices].unsqueeze(0),
                        k[batch_index, k_heads, k_indices].unsqueeze(0),
                        v[batch_index, k_heads, k_indices].unsqueeze(0),
                        attn_mask=keep,
                        scale=self.scaling,
                    )
                    context[batch_index, q_heads, q_indices] = attended.squeeze(0)
        return context

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        sdpa_mask=None,
        **kwargs,
    ):
        batch, length, _ = hidden_states.shape
        if self.is_dense and attention_mask is None and self.config._attn_implementation == "sdpa":
            if sdpa_mask is None:
                position_ids = kwargs.get("position_ids")
                if (
                    position_ids is not None
                    and position_ids.shape[-1] > 1
                    and not (position_ids[:, 1:] < position_ids[:, :-1]).any()
                ):
                    position_ids = None
                attention_mask = create_causal_mask(
                    self.config,
                    hidden_states,
                    None,
                    cache=cache,
                    position_ids=position_ids,
                    layer_idx=self.layer_idx,
                    allow_is_causal_skip=False,
                )
            else:
                attention_mask = sdpa_mask
        if self.is_dense and attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = create_causal_mask(
                self.config,
                hidden_states,
                attention_mask,
                cache=cache,
                position_ids=kwargs.get("position_ids"),
                layer_idx=self.layer_idx,
                allow_is_causal_skip=False,
            )
        projected = self.fused_qkv(hidden_states)
        query, key, value = self._split_qkv(projected, batch, length)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        query, key = self._apply_rotary(query, key, position_embeddings)

        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        if self.is_dense:
            if (
                self.config._attn_implementation == "sdpa"
                and not kwargs.get("output_attentions", False)
                and (
                    not self.training
                    or self.config.attention_dropout_prob == 0
                )
            ):
                context, weights = self._dense_attention_sdpa(
                    query, key, value, attention_mask
                )
            else:
                context, weights = self._dense_attention(
                    query, key, value, attention_mask
                )
        else:
            context = self._sparse_attention(
                query, key, value, attention_mask
            )
            weights = None

        context = context.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return self.out(context), weights


class Phi3SmallMLP(nn.Module):
    def __init__(self, config: Phi3SmallConfig):
        super().__init__()
        self.config = config
        self.fused_gate_up = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=True
        )
        self.down = Phi3SmallDownLinear(
            config.intermediate_size, config.hidden_size, bias=True
        )

    def forward(self, hidden_states, **kwargs):
        projected = self.fused_gate_up(hidden_states)
        projected = projected.reshape(
            *projected.shape[:-1], self.config.intermediate_size, 2
        )
        activated = gegelu(
            (projected[..., 0], projected[..., 1]), self.config.gegelu_limit
        )
        hidden_states = self.down(activated)
        return F.dropout(
            hidden_states,
            p=self.config.ffn_dropout_prob,
            training=self.training,
        )


class Phi3SmallDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Phi3SmallConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.self_attn = Phi3SmallAttention(config, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.mlp = Phi3SmallMLP(config)
        self.is_sparse = self.self_attn.is_sparse
        self.is_dense = self.self_attn.is_dense

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        sdpa_mask=None,
        **kwargs,
    ):
        residual = hidden_states
        if not self.is_sparse and attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = create_causal_mask(
                self.config,
                hidden_states,
                attention_mask,
                cache=cache,
                position_ids=kwargs.get("position_ids"),
                layer_idx=self.self_attn.layer_idx,
                allow_is_causal_skip=False,
            )
        normalized = self.input_layernorm(hidden_states)
        attention_output, _ = self.self_attn(
            normalized,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            sdpa_mask=sdpa_mask,
            **kwargs,
        )
        hidden_states = residual + attention_output
        normalized = self.post_attention_layernorm(hidden_states)
        hidden_states = hidden_states + self.mlp(normalized, **kwargs)
        return hidden_states


class Phi3SmallPreTrainedModel(TypedPreTrainedModel):
    config_class = Phi3SmallConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    _no_split_modules = ["Phi3SmallDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _keys_to_ignore_on_load_unexpected = [r"\.self_attn\.rotary_emb\.inv_freq$"]
    _can_record_outputs = {
        "hidden_states": Phi3SmallDecoderLayer,
        "attentions": Phi3SmallAttention,
    }

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(
            *args, save_original_format=save_original_format, **kwargs
        )

    def _init_weights(self, module):
        if isinstance(module, Phi3SmallDownLinear):
            std = (self.config.initializer_range or 0.02) / math.sqrt(
                2 * self.config.layers_hidden
            )
            if module.weight is not None:
                init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
            return
        super()._init_weights(module)


class Phi3SmallModel(Phi3SmallPreTrainedModel):
    def __init__(self, config: Phi3SmallConfig):
        super().__init__(config)
        padding_idx = config.pad_token_id
        if (
            isinstance(padding_idx, bool)
            or not isinstance(padding_idx, int)
            or padding_idx < 0
            or padding_idx >= config.vocab
        ):
            padding_idx = None
        self.padding_idx = padding_idx
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, padding_idx=padding_idx
        )
        self.embedding_dropout = nn.Dropout(config.embedding_dropout_prob)
        self.layers = nn.ModuleList(
            Phi3SmallDecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.final_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.rotary_embeddings = Phi3SmallRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    @property
    def rotary_emb(self):
        return self.rotary_embeddings

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @staticmethod
    def _is_integer_token_tensor(tensor):
        return torch.is_tensor(tensor) and not tensor.is_floating_point() and not tensor.is_complex() and tensor.dtype != torch.bool

    def _validate_inputs(self, input_ids, inputs_embeds, position_ids):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            if not self._is_integer_token_tensor(input_ids):
                raise ValueError("input_ids must be an integer tensor")
            if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
                raise ValueError("input_ids must have shape [batch, sequence]")
            batch, length = input_ids.shape
        else:
            if not torch.is_tensor(inputs_embeds):
                raise ValueError("inputs_embeds must be a tensor")
            if inputs_embeds.ndim != 3 or inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ValueError("inputs_embeds must have shape [batch, sequence, hidden_size]")
            if inputs_embeds.shape[0] < 1 or inputs_embeds.shape[1] < 1:
                raise ValueError("inputs_embeds batch and sequence dimensions must be non-empty")
            batch, length = inputs_embeds.shape[:2]
        if position_ids is not None:
            if not self._is_integer_token_tensor(position_ids):
                raise ValueError("position_ids must be an integer tensor")
            if position_ids.ndim != 2 or position_ids.shape[-1] != length or position_ids.shape[0] not in (1, batch):
                raise ValueError("position_ids must have shape [1 or batch, sequence]")
        return batch, length

    @staticmethod
    def _cache_length(cache):
        if cache is None:
            return 0
        length = cache.get_seq_length()
        if torch.is_tensor(length):
            length = length.item()
        return int(length)

    def _validate_cache_and_mask(self, cache, attention_mask, batch, length, past_length, requested_attentions):
        has_sparse = any(layer.is_sparse for layer in self.layers)
        total_length = past_length + length
        if cache is not None:
            if has_sparse:
                if not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
                    raise ValueError(
                        "Phi3Small sparse attention requires a growing cache "
                        "(package DynamicCache or paged dispatch cache)"
                    )
            elif not isinstance(cache, Cache) and not is_dispatch_cache(cache):
                raise ValueError("Phi3Small requires a package Cache")
        if has_sparse:
            if requested_attentions:
                raise ValueError("Phi3Small sparse attention does not expose attention weights")
            if past_length > 0 and length != 1:
                raise ValueError(
                    "Phi3Small sparse attention prefill requires single-token decode; "
                    "only single-token continuation is supported"
                )
            if attention_mask is not None:
                if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
                    raise ValueError("Phi3Small sparse attention requires a 2D attention mask")
                if attention_mask.shape[0] not in (1, batch):
                    raise ValueError("Phi3Small sparse attention mask batch does not match input batch")
                if attention_mask.shape[1] != total_length:
                    raise ValueError(
                        "Phi3Small sparse attention mask must cover the complete key sequence"
                    )
        elif attention_mask is not None:
            if not torch.is_tensor(attention_mask):
                raise ValueError("Phi3Small attention_mask must be a tensor")
            if attention_mask.ndim == 2:
                if attention_mask.shape[0] not in (1, batch):
                    raise ValueError("Phi3Small attention mask batch does not match input batch")
                if attention_mask.shape[1] != total_length:
                    raise ValueError("Phi3Small attention mask must cover past and query tokens")
            elif attention_mask.ndim == 4:
                if attention_mask.shape[0] not in (1, batch):
                    raise ValueError("Phi3Small attention grid batch does not match input batch")
                if attention_mask.shape[1] not in (1, self.config.attention_heads):
                    raise ValueError("Phi3Small attention grid head count is invalid")
                if attention_mask.shape[-2] != 1 and attention_mask.shape[-2] < length:
                    raise ValueError("Phi3Small attention grid is shorter than the query sequence")
                if attention_mask.shape[-1] < total_length:
                    raise ValueError("Phi3Small attention grid is shorter than the key sequence")
            else:
                raise ValueError("Phi3Small attention_mask must have rank 2 or 4")

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache: Cache | None = None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        batch, length = self._validate_inputs(input_ids, inputs_embeds, position_ids)
        past_length = self._cache_length(cache)
        requested_attentions = kwargs.get("output_attentions", self.config.output_attentions)
        self._validate_cache_and_mask(
            cache, attention_mask, batch, length, past_length, requested_attentions
        )

        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        inputs_embeds = self.embedding_dropout(inputs_embeds)
        multiplier = self.config.mup_embedding_multiplier
        if multiplier is not None and multiplier > 0:
            inputs_embeds = inputs_embeds * multiplier

        if use_cache and cache is None:
            cache = DynamicCache()

        if position_ids is None:
            position_ids = torch.arange(
                past_length, past_length + length, device=inputs_embeds.device, dtype=torch.long
            ).unsqueeze(0)

        position_embeddings = self.rotary_embeddings(inputs_embeds, position_ids)

        dense_mask = None
        if any(not layer.is_sparse for layer in self.layers):
            dense_layer_idx = next(
                index for index, layer in enumerate(self.layers) if not layer.is_sparse
            )
            dense_mask = create_causal_mask(
                self.config,
                inputs_embeds,
                attention_mask,
                cache=cache,
                position_ids=position_ids,
                layer_idx=dense_layer_idx,
                allow_is_causal_skip=False,
            )

        sdpa_dense = self.config._attn_implementation == "sdpa"
        unpadded = attention_mask is None or (
            attention_mask.ndim == 2 and bool(attention_mask.bool().all())
        )
        hidden_states = inputs_embeds
        for layer in self.layers:
            layer_mask = attention_mask if layer.is_sparse else dense_mask
            layer_sdpa_mask = None
            if layer.is_dense and sdpa_dense and unpadded:
                layer_mask = None
                layer_sdpa_mask = dense_mask
            hidden_states = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_embeddings=position_embeddings,
                cache=cache,
                sdpa_mask=layer_sdpa_mask,
                position_ids=position_ids,
                **kwargs,
            )
        hidden_states = self.final_layernorm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


def _configure_generation_config(generation_config, config):
    if generation_config is None:
        return
    vocab_size = config.vocab

    eos = generation_config.eos_token_id
    if eos is None:
        eos = config.eos_token_id
    eos_list = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
    if _END_TOKEN_ID < vocab_size and _END_TOKEN_ID not in eos_list:
        eos_list.append(_END_TOKEN_ID)
    if eos_list:
        generation_config.eos_token_id = eos_list[0] if len(eos_list) == 1 else eos_list

    suppressed = [token for token in SUPPRESSED_TOKEN_IDS if token < vocab_size]
    current = generation_config.suppress_tokens
    if current is None:
        generation_config.suppress_tokens = suppressed or None
    elif suppressed:
        merged = list(dict.fromkeys([*current, *suppressed]))
        generation_config.suppress_tokens = merged


class Phi3SmallForCausalLM(Phi3SmallPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config: Phi3SmallConfig):
        super().__init__(config)
        self.model = Phi3SmallModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        dummy_mask = torch.zeros(config.vocab, dtype=torch.bool)
        for index in config.dummy_token_indices:
            if 0 <= index < config.vocab:
                dummy_mask[index] = True
        self.register_buffer("dummy_tokens_mask", dummy_mask, persistent=False)
        self.post_init()
        describe_text_model(self)
        _configure_generation_config(self.generation_config, self.config)

    def adjust_generation_fn(self, generation_config, *args, **kwargs):
        super().adjust_generation_fn(generation_config, *args, **kwargs)
        _configure_generation_config(self.generation_config, self.config)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = inherit_module_node(self.model, decoder)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache: Cache | None = None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        if not isinstance(logits_to_keep, int):
            logits_to_keep = torch.as_tensor(logits_to_keep, device=hidden_states.device)
            if logits_to_keep.ndim == 0:
                logits_to_keep = int(logits_to_keep.item())
        if isinstance(logits_to_keep, int) and logits_to_keep < 0:
            raise ValueError("logits_to_keep must be non-negative")
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)

        logits = self.lm_head(hidden_states).float()
        width_multiplier = self.config.mup_width_multiplier
        if width_multiplier is not None and width_multiplier != 0:
            logits = logits / width_multiplier

        dummy_mask = self.dummy_tokens_mask.to(device=logits.device)
        logits = logits.masked_fill(dummy_mask, torch.finfo(torch.float32).min)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


Phi3Small = Phi3SmallModel

__all__ = [
    "Phi3Small",
    "Phi3SmallAttention",
    "Phi3SmallConfig",
    "Phi3SmallDecoderLayer",
    "Phi3SmallForCausalLM",
    "Phi3SmallMLP",
    "Phi3SmallModel",
    "Phi3SmallPreTrainedModel",
    "Phi3SmallRotaryEmbedding",
    "gegelu",
]
