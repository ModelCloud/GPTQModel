# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned MiniCPM-SALA hybrid sparse/linear decoder.

The port follows the released MiniCPM-SALA architecture: full ``minicpm4``
layers (NoPE GQA with an output sigmoid gate) alternate with Lightning
linear-attention layers (per-head RMS q/k norm, RoPE, output norm and gate).
The released checkpoint is bf16 and has no attention bias.

For long contexts the full-attention layers use an InfLLM-v2 style block
selector implemented in pure PyTorch. The original upstream extension is a
CUDA-only kernel; this port keeps the same block score, local-window, top-k,
and causal-mask semantics on every device and documents the divergence in the
port specification. Short contexts use the dense attention backend.
"""

from __future__ import annotations

import math
from typing import ClassVar, Unpack

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.attention import eager_gqa_forward, repeat_kv
from gptqmodel_torch.lightning import lightning_blocks, lightning_head_rates
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import rotate_half

from ..model_entry import TypedPreTrainedModel
from ..native.dense_mlp import DenseDecoderMLP
from ..rotary import SPLIT_HALF, RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicCache,
    DynamicLayer,
    GenerationMixin,
    GradientCheckpointingLayer,
    LinearAttentionLayer,
    TransformersKwargs,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_minicpm_sala import MiniCPMSALAConfig
from .sparse_attention import _compressed_keys, sparse_gqa_attention


class MiniCPMSALARMSNorm(LlamaRMSNorm):
    pass


class MiniCPMSALARotaryEmbedding(RotaryEmbedding):
    layout = SPLIT_HALF
    output_dtype = torch.float32


class MiniCPMSALAMLP(DenseDecoderMLP):
    pass


def _apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE in FP32 and restore each input's dtype."""

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    query_32 = query.to(torch.float32)
    key_32 = key.to(torch.float32)
    query_rot = query_32 * cos + rotate_half(query_32) * sin
    key_rot = key_32 * cos + rotate_half(key_32) * sin
    return query_rot.to(query.dtype), key_rot.to(key.dtype)


def _append_compressed_chunks(
    buffer: torch.Tensor | None,
    new_keys: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Feed keys into an overlapping-window buffer and return emitted means."""

    combined = new_keys if buffer is None else torch.cat((buffer, new_keys), dim=1)
    chunks = _compressed_keys(combined, kernel_size, stride)
    # Keep the rolling buffer's backing storage proportional to the live tail.
    tail = combined[:, chunks.size(1) * stride :, :].clone()
    return chunks, tail


class MiniCPMSALAAttention(nn.Module):
    """Released ``minicpm4`` full attention with an optional output gate."""

    def __init__(self, config: MiniCPMSALAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.use_rope = config.attn_use_rope
        self.use_output_gate = config.attn_use_output_gate
        self.is_causal = True

        bias = config.attention_bias
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        self.q = nn.Linear(self.hidden_size, q_width, bias=bias)
        self.k = nn.Linear(self.hidden_size, kv_width, bias=bias)
        self.v = nn.Linear(self.hidden_size, kv_width, bias=bias)
        self.out = nn.Linear(q_width, self.hidden_size, bias=bias)
        self.gate = nn.Linear(self.hidden_size, q_width, bias=bias) if self.use_output_gate else None

    def _dense_sequence(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Dense causal attention for one unpadded sequence."""

        groups = self.num_key_value_groups
        key = repeat_kv(key.unsqueeze(0), groups).squeeze(0)
        value = repeat_kv(value.unsqueeze(0), groups).squeeze(0)
        scores = torch.einsum("hqd,hkd->hqk", query, key) * self.scaling
        allowed = key_positions[None, None, :] <= query_positions[None, :, None]
        scores = scores.float().masked_fill(~allowed, float("-inf"))
        weights = scores.softmax(dim=-1).to(query.dtype)
        weights = F.dropout(weights, p=self.attention_dropout, training=self.training)
        return torch.einsum("hqk,hkd->hqd", weights, value)

    def _sparse_batch(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        past_length: int,
        compressed_layer: "MiniCPMSALAFullAttentionLayer | None" = None,
    ) -> torch.Tensor:
        """Apply per-sequence sparse or dense attention over the cached keys."""

        batch, q_heads, q_len, head_dim = query.shape
        key_length = key.size(-2)
        result = query.new_zeros((batch, q_heads, q_len, head_dim))
        sparse_config = self.config.sparse_config

        if key_padding_mask is None:
            valid_key = torch.ones(
                (batch, key_length), dtype=torch.bool, device=query.device
            )
        else:
            valid_key = key_padding_mask.to(device=query.device, dtype=torch.bool)

        key_indices = torch.arange(key_length, device=query.device)
        query_positions = past_length + torch.arange(q_len, device=query.device)

        for batch_idx in range(batch):
            mask = valid_key[batch_idx]
            valid_keys = key_indices[mask]
            if valid_keys.numel() == 0:
                continue

            query_slice = query[batch_idx]
            key_slice = key[batch_idx, :, valid_keys, :]
            value_slice = value[batch_idx, :, valid_keys, :]
            query_valid = mask[key_length - q_len :] if q_len <= key_length else mask[-q_len:]
            if not bool(query_valid.any()):
                continue
            local_indices = torch.nonzero(query_valid, as_tuple=False).flatten()

            if key_padding_mask is None:
                positions = query_positions[local_indices]
                key_positions = torch.arange(valid_keys.numel(), device=query.device)
            else:
                rank = mask.long().cumsum(dim=0) - 1
                absolute = local_indices + (key_length - q_len)
                positions = rank.index_select(0, absolute)
                key_positions = torch.arange(valid_keys.numel(), device=query.device)

            q_seq = query_slice[:, local_indices, :]
            use_sparse = (
                sparse_config is not None
                and valid_keys.numel() >= sparse_config.dense_len
                and (not self.training or self.attention_dropout == 0.0)
            )
            output = None
            if use_sparse:
                compressed = None
                if compressed_layer is not None:
                    if (
                        batch_idx < len(compressed_layer.compressed_k1)
                        and compressed_layer.compressed_k1[batch_idx] is not None
                        and compressed_layer.compressed_k2[batch_idx] is not None
                    ):
                        compressed = (
                            compressed_layer.compressed_k1[batch_idx],
                            compressed_layer.compressed_k2[batch_idx],
                        )
                output = sparse_gqa_attention(
                    q_seq,
                    key_slice,
                    value_slice,
                    positions,
                    sparse_config,
                    self.scaling,
                    compressed=compressed,
                )
            if output is None:
                output = self._dense_sequence(
                    q_seq,
                    key_slice,
                    value_slice,
                    positions,
                    key_positions,
                )
            result[batch_idx, :, local_indices, :] = output

        return result

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        key_padding_mask: torch.Tensor | None = None,
        use_sparse: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, q_len, _ = hidden_states.shape
        query = self.q(hidden_states).view(batch, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k(hidden_states).view(batch, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = self.v(hidden_states).view(batch, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos, sin = position_embeddings
            query, key = _apply_rotary_pos_emb(query, key, cos, sin)

        past_length = 0
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
            past_length = key.size(-2) - q_len

        compressed_layer = None
        if (
            cache is not None
            and isinstance(cache, MiniCPMSALACache)
            and isinstance(cache.layers[self.layer_idx], MiniCPMSALAFullAttentionLayer)
        ):
            compressed_layer = cache.layers[self.layer_idx]
            if self.config.sparse_config is not None:
                compressed_layer.update_compressed(
                    key,
                    key_padding_mask,
                    q_len,
                    self.config.sparse_config,
                )

        attn_weights = None
        if use_sparse:
            attn_output = self._sparse_batch(
                query,
                key,
                value,
                key_padding_mask,
                past_length,
                compressed_layer,
            ).transpose(1, 2)
        else:
            if kwargs.get("output_attentions", False):
                attention_interface = eager_gqa_forward
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation, eager_gqa_forward
                )
            attn_output, attn_weights = attention_interface(
                self,
                query,
                key,
                value,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )

        attn_output = attn_output.reshape(batch, q_len, -1).contiguous()
        if self.gate is not None:
            attn_output = attn_output * torch.sigmoid(self.gate(hidden_states))
        return self.out(attn_output), attn_weights


class MiniCPMSALALightningAttention(nn.Module):
    """Recurrent linear attention used by the released ``lightning-attn`` layers."""

    def __init__(self, config: MiniCPMSALAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        lightning = config.lightning
        self.num_heads = lightning.attention_heads
        self.num_key_value_heads = lightning.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = lightning.head_dim
        self.use_rope = lightning.use_rope
        self.use_output_gate = lightning.output_gate
        self.use_output_norm = lightning.output_norm
        self.qk_norm = lightning.qk_norm
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        if lightning.scale == "1/sqrt(d)":
            self.scaling = self.head_dim**-0.5
        elif lightning.scale == "1/d":
            self.scaling = self.head_dim**-1.0
        else:
            self.scaling = 1.0

        q_width = self.num_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        bias = config.attention_bias
        self.q = nn.Linear(self.hidden_size, q_width, bias=bias)
        self.k = nn.Linear(self.hidden_size, kv_width, bias=bias)
        self.v = nn.Linear(self.hidden_size, kv_width, bias=bias)
        self.out = nn.Linear(q_width, self.hidden_size, bias=bias)
        if self.use_output_gate:
            self.gate = nn.Linear(self.hidden_size, q_width, bias=bias)
        else:
            self.gate = None
        if self.use_output_norm:
            self.o_norm = MiniCPMSALARMSNorm(q_width, eps=config.rms_norm_eps)
        else:
            self.o_norm = None
        if self.qk_norm:
            self.q_norm = MiniCPMSALARMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = MiniCPMSALARMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        # Kept as a plain FP32 attribute: a module buffer would be cast by
        # ``model.to(dtype=...)``, changing the per-head decay schedule.
        self.slope = lightning_head_rates(self.num_heads)

    @staticmethod
    def _read_recurrent_state(cache: Cache | None, layer_idx: int) -> torch.Tensor | None:
        if cache is None:
            return None
        state = cache.get_recurrent_state(layer_idx)
        if state is not None:
            return state
        layer = cache.layers[layer_idx]
        if isinstance(layer, LinearAttentionLayer) and layer.is_recurrent_states_initialized[0]:
            return layer.recurrent_states[0]
        return None

    @staticmethod
    def _write_recurrent_state(
        cache: Cache | None, state: torch.Tensor, layer_idx: int, num_new_tokens: int
    ) -> None:
        if cache is None:
            return
        cache.update_recurrent_state(state, layer_idx, num_new_tokens=num_new_tokens)
        layer = cache.layers[layer_idx]
        if isinstance(layer, LinearAttentionLayer) and not isinstance(
            layer, MiniCPMSALALightningLayer
        ):
            layer.has_previous_state[0] = True
            layer.cumulative_length_linear.add_(num_new_tokens)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, None]:
        batch, seq_len, _ = hidden_states.shape
        query = self.q(hidden_states).view(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.use_rope:
            cos, sin = position_embeddings
            query, key = _apply_rotary_pos_emb(query, key, cos, sin)

        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)

        query_f32 = query.to(torch.float32) * self.scaling
        key_f32 = key.to(torch.float32)
        value_f32 = value.to(torch.float32)
        slope = self.slope.to(device=query.device, dtype=torch.float32)[:, None, None]
        state = self._read_recurrent_state(cache, self.layer_idx)

        mask = attention_mask
        if mask is not None:
            mask = mask.to(device=query.device)
            if mask.dtype != torch.bool:
                mask = mask != 0
        if mask is None or bool(mask.all()):
            output_f32, final_state = lightning_blocks(
                query_f32, key_f32, value_f32, state, slope, 64
            )
        else:
            output_f32 = torch.zeros_like(query_f32)
            if state is None:
                final_state = torch.zeros(
                    batch,
                    self.num_heads,
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.float32,
                    device=query.device,
                )
            else:
                final_state = state.clone()
            for batch_idx in range(batch):
                valid = mask[batch_idx]
                if not bool(valid.any()):
                    continue
                initial = None if state is None else state[batch_idx : batch_idx + 1]
                part_output, part_state = lightning_blocks(
                    query_f32[batch_idx : batch_idx + 1, :, valid, :],
                    key_f32[batch_idx : batch_idx + 1, :, valid, :],
                    value_f32[batch_idx : batch_idx + 1, :, valid, :],
                    initial,
                    slope,
                    64,
                )
                output_f32[batch_idx, :, valid, :] = part_output[0]
                final_state[batch_idx] = part_state[0]

        if cache is not None:
            self._write_recurrent_state(cache, final_state, self.layer_idx, seq_len)

        output = output_f32.transpose(1, 2).contiguous().to(hidden_states.dtype)
        output = output.reshape(batch, seq_len, -1)
        if self.o_norm is not None:
            output = self.o_norm(output)
        if self.gate is not None:
            output = output * torch.sigmoid(self.gate(hidden_states))
        return self.out(output), None


class MiniCPMSALALightningLayer(LinearAttentionLayer):
    """Recurrent cache layer with explicit token counting and batch transforms."""

    is_compileable = False

    def __init__(self, **kwargs):
        super().__init__(number_of_states=1)
        self.cumulative_length = 0

    def update_recurrent_state(
        self,
        recurrent_states: torch.Tensor,
        state_idx: int = 0,
        num_new_tokens: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        self.recurrent_states[state_idx] = recurrent_states
        self.is_recurrent_states_initialized[state_idx] = True
        self.has_previous_state[state_idx] = True
        self.device = recurrent_states.device
        self.dtype = recurrent_states.dtype
        self.cumulative_length += num_new_tokens
        return recurrent_states

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.cumulative_length + query_length, 0

    def reset(self) -> None:
        super().reset()
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.has_previous_state[0]:
            state = self.recurrent_states[0]
            self.recurrent_states[0] = state.index_select(
                0, beam_idx.to(state.device)
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.has_previous_state[0]:
            state = self.recurrent_states[0]
            self.recurrent_states[0] = state.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.has_previous_state[0]:
            state = self.recurrent_states[0]
            self.recurrent_states[0] = state.index_select(
                0, indices.to(state.device)
            )

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove != 0:
            raise NotImplementedError(
                "MiniCPM-SALA recurrent cache cannot be cropped; replay the prefix"
            )


class MiniCPMSALAFullAttentionLayer(DynamicLayer):
    """Full-attention cache with derived K1/K2 compression state.

    The dense KV history remains authoritative.  The compressed K1/K2 chunks
    and their rolling raw-key buffers are updated incrementally once a
    sequence's visible length reaches ``sparse_config.dense_len``.
    """

    is_croppable = False

    def __init__(self):
        super().__init__()
        self.compressed_k1: list[torch.Tensor | None] = []
        self.compressed_k2: list[torch.Tensor | None] = []
        self.buffer_k1: list[torch.Tensor | None] = []
        self.buffer_k2: list[torch.Tensor | None] = []

    def _ensure_batch(self, batch: int) -> None:
        if len(self.compressed_k1) == batch:
            return
        if self.compressed_k1:
            raise ValueError(
                "MiniCPM-SALA cache batch size changed without a cache batch operation"
            )
        self.compressed_k1 = [None] * batch
        self.compressed_k2 = [None] * batch
        self.buffer_k1 = [None] * batch
        self.buffer_k2 = [None] * batch

    def update_compressed(
        self,
        key: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        q_len: int,
        sparse_config,
    ) -> None:
        batch, _, total_len, _ = key.shape
        self._ensure_batch(batch)
        if total_len < sparse_config.dense_len:
            return

        new_keys = key[:, :, -q_len:, :]
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(device=key.device)
        kernel_size = sparse_config.kernel_size
        stride = sparse_config.kernel_stride

        for batch_idx in range(batch):
            if self.compressed_k1[batch_idx] is None:
                keys = key[batch_idx]
                if key_padding_mask is not None:
                    mask = key_padding_mask[batch_idx]
                    if int(mask.sum().item()) < sparse_config.dense_len:
                        continue
                    keys = keys[:, mask, :]
                k1, buffer1 = _append_compressed_chunks(
                    None, keys, kernel_size, stride
                )
                k2, buffer2 = _append_compressed_chunks(
                    None, keys, kernel_size * 4, stride * 4
                )
                self.compressed_k1[batch_idx] = k1
                self.buffer_k1[batch_idx] = buffer1
                self.compressed_k2[batch_idx] = k2
                self.buffer_k2[batch_idx] = buffer2
                continue

            keys = new_keys[batch_idx]
            if key_padding_mask is not None:
                keys = keys[:, key_padding_mask[batch_idx, -q_len:], :]
            k1, buffer1 = _append_compressed_chunks(
                self.buffer_k1[batch_idx], keys, kernel_size, stride
            )
            k2, buffer2 = _append_compressed_chunks(
                self.buffer_k2[batch_idx],
                keys,
                kernel_size * 4,
                stride * 4,
            )
            if k1.size(1):
                self.compressed_k1[batch_idx] = torch.cat(
                    (self.compressed_k1[batch_idx], k1), dim=1
                )
            if k2.size(1):
                self.compressed_k2[batch_idx] = torch.cat(
                    (self.compressed_k2[batch_idx], k2), dim=1
                )
            self.buffer_k1[batch_idx] = buffer1
            self.buffer_k2[batch_idx] = buffer2

    def _select_batch(self, indices: list[int]) -> None:
        if not self.compressed_k1:
            return
        self.compressed_k1 = [self.compressed_k1[index] for index in indices]
        self.compressed_k2 = [self.compressed_k2[index] for index in indices]
        self.buffer_k1 = [self.buffer_k1[index] for index in indices]
        self.buffer_k2 = [self.buffer_k2[index] for index in indices]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        self._select_batch(beam_idx.cpu().tolist())

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if not self.compressed_k1:
            return
        self.compressed_k1 = [
            item for item in self.compressed_k1 for _ in range(repeats)
        ]
        self.compressed_k2 = [
            item for item in self.compressed_k2 for _ in range(repeats)
        ]
        self.buffer_k1 = [
            item for item in self.buffer_k1 for _ in range(repeats)
        ]
        self.buffer_k2 = [
            item for item in self.buffer_k2 for _ in range(repeats)
        ]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        self._select_batch(indices.cpu().tolist())

    def reset(self) -> None:
        super().reset()
        self.compressed_k1 = []
        self.compressed_k2 = []
        self.buffer_k1 = []
        self.buffer_k2 = []

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove != 0:
            raise NotImplementedError(
                "MiniCPM-SALA compressed cache cannot be cropped; rebuild from KV"
            )


class MiniCPMSALACache(DynamicCache):
    """Hybrid cache with recurrent Lightning layers and explicit sequence lengths."""

    def __init__(self, config: MiniCPMSALAConfig, **kwargs):
        super().__init__(config=config, **kwargs)
        self.layers = [
            MiniCPMSALALightningLayer()
            if type(layer) is LinearAttentionLayer
            else MiniCPMSALAFullAttentionLayer()
            if type(layer) is DynamicLayer
            else layer
            for layer in self.layers
        ]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + query_length, 0

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove != 0:
            raise NotImplementedError(
                "MiniCPM-SALA recurrent cache cannot be cropped; replay the prefix"
            )


class MiniCPMSALADecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MiniCPMSALAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "full_attention":
            self.self_attn = MiniCPMSALAAttention(config, layer_idx)
        elif self.layer_type == "linear_attention":
            self.self_attn = MiniCPMSALALightningAttention(config, layer_idx)
        else:
            raise ValueError(f"Unsupported layer type: {self.layer_type}")
        self.mlp = MiniCPMSALAMLP(config)
        self.input_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.residual_scale = config.scale_depth / math.sqrt(config.layers_hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        key_padding_mask: torch.Tensor | None = None,
        use_sparse: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache=cache,
            key_padding_mask=key_padding_mask,
            use_sparse=use_sparse,
            **kwargs,
        )
        hidden_states = residual + hidden_states * self.residual_scale

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states * self.residual_scale
        return hidden_states, attn_weights


class MiniCPMSALAPreTrainedModel(TypedPreTrainedModel):
    config_class = MiniCPMSALAConfig
    config: MiniCPMSALAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules: ClassVar[list[str]] = ["MiniCPMSALADecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = False
    _supports_sdpa = True
    _supports_flex_attn = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": MiniCPMSALADecoderLayer,
        "attentions": [MiniCPMSALAAttention, MiniCPMSALALightningAttention],
    }
    _is_stateful = True

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, MiniCPMSALARMSNorm):
            init.ones_(module.weight)


class MiniCPMSALAModel(MiniCPMSALAPreTrainedModel):
    def __init__(self, config: MiniCPMSALAConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                MiniCPMSALADecoderLayer(config, layer_idx)
                for layer_idx in range(config.layers_hidden)
            ]
        )
        self.final_layernorm = MiniCPMSALARMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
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
    def _key_padding_mask(
        attention_mask: torch.Tensor | None, total_length: int, device: torch.device
    ) -> torch.Tensor | None:
        if attention_mask is None or attention_mask.ndim != 2:
            return None
        mask = attention_mask.to(device=device)
        if mask.size(1) < total_length:
            mask = F.pad(mask, (total_length - mask.size(1), 0), value=1)
        elif mask.size(1) > total_length:
            mask = mask[:, -total_length:]
        return mask != 0

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        layer_types = self.config.layer_types
        if (
            "linear_attention" in layer_types
            and attention_mask is not None
            and attention_mask.ndim != 2
        ):
            raise ValueError("MiniCPM-SALA Lightning layers require a 2D padding mask")

        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids) * self.config.scale_emb

        _, seq_length = inputs_embeds.shape[:2]
        if use_cache and cache is None:
            cache = MiniCPMSALACache(config=self.config)

        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(
                past_seen_tokens,
                past_seen_tokens + seq_length,
                dtype=torch.long,
                device=inputs_embeds.device,
            ).unsqueeze(0)

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        total_length = past_seen_tokens + seq_length
        key_padding_mask = self._key_padding_mask(
            attention_mask, total_length, inputs_embeds.device
        )
        sparse_config = self.config.sparse_config
        use_sparse = (
            sparse_config is not None
            and total_length >= sparse_config.dense_len
            and (attention_mask is None or attention_mask.ndim == 2)
            and (not self.training or self.config.attention_dropout == 0.0)
        )
        causal_mask = None
        if not use_sparse and "full_attention" in layer_types:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=key_padding_mask if key_padding_mask is not None else attention_mask,
                cache=cache,
                position_ids=position_ids,
                allow_is_causal_skip=not kwargs.get("output_attentions", False),
            )
        recurrent_mask = (
            key_padding_mask[:, -seq_length:] if key_padding_mask is not None else None
        )
        mask_by_type = {
            "full_attention": causal_mask,
            "linear_attention": recurrent_mask,
        }

        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states, _ = decoder_layer(
                hidden_states,
                attention_mask=mask_by_type[decoder_layer.layer_type],
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                cache=cache,
                key_padding_mask=key_padding_mask,
                use_sparse=use_sparse,
                **kwargs,
            )

        hidden_states = self.final_layernorm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=cache,
        )


class MiniCPMSALAForCausalLM(MiniCPMSALAPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def __init__(self, config: MiniCPMSALAConfig):
        super().__init__(config)
        self.model = MiniCPMSALAModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        hidden_states = hidden_states / (
            self.config.hidden_size / self.config.dim_model_base
        )
        logits = self.lm_head(hidden_states).float()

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
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "MiniCPMSALAAttention",
    "MiniCPMSALACache",
    "MiniCPMSALADecoderLayer",
    "MiniCPMSALAForCausalLM",
    "MiniCPMSALALightningAttention",
    "MiniCPMSALALightningLayer",
    "MiniCPMSALAMLP",
    "MiniCPMSALAModel",
    "MiniCPMSALAPreTrainedModel",
    "MiniCPMSALARMSNorm",
    "MiniCPMSALARotaryEmbedding",
]
