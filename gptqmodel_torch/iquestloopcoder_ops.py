# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared state, masks and attention math for the IQuest looped Coder decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class IQuestLoopGeometry:
    """Normalized physical loop geometry shared by both decoder implementations."""

    layers: int
    passes: int
    window: int
    attn_heads: int
    kv_heads: int
    head_dim: int


class _LayerState:
    __slots__ = ("record_past", "is_initialized")

    def __init__(self):
        self.record_past = False
        self.is_initialized = False


class _LayerView:
    """Minimal cache-layer view used by the generation runtime."""

    is_compileable = False
    is_croppable = True
    is_sliding = True
    supports_early_init = False

    def __init__(self, owner, index):
        self._owner = owner
        self._index = index

    @property
    def keys(self):
        pair = self._owner.global_key_value(self._index)
        return None if pair is None else pair[0]

    @property
    def values(self):
        pair = self._owner.global_key_value(self._index)
        return None if pair is None else pair[1]

    @property
    def is_initialized(self):
        return self._owner._state.layer_states[self._index].is_initialized

    @property
    def record_past(self):
        return self._owner._state.layer_states[self._index].record_past

    @record_past.setter
    def record_past(self, value):
        self._owner._state.layer_states[self._index].record_past = bool(value)

    def get_seq_length(self):
        return self._owner.get_seq_length(self._index)

    def get_max_length(self):
        return -1

    def get_mask_sizes(self, query_length):
        return self._owner.get_mask_sizes(query_length, self._index)


class IQuestLoopState:
    """Mutable loop history shared by the standalone and integrated caches."""
    supports_beam_reorder = True


    def __init__(self, geometry: IQuestLoopGeometry, *, expose_empty_local: bool):
        self.geometry = geometry
        self.layer_count = geometry.layers
        self.passes = geometry.passes
        self.window = geometry.window
        self.attn_heads = geometry.attn_heads
        self.kv_heads = geometry.kv_heads
        self.head_dim = geometry.head_dim
        self.expose_empty_local = expose_empty_local
        self.layer_states = [_LayerState() for _ in range(self.layer_count)]
        self.global_keys = [None] * self.layer_count
        self.global_values = [None] * self.layer_count
        self.global_lengths = [0] * self.layer_count
        self.local_keys = [[None] * self.passes for _ in range(self.layer_count)]
        self.local_values = [[None] * self.passes for _ in range(self.layer_count)]
        self.local_lengths = [[0] * self.passes for _ in range(self.layer_count)]

    def _layer(self, layer_idx):
        if type(layer_idx) is not int or not 0 <= layer_idx < self.layer_count:
            raise ValueError(f"Invalid layer index {layer_idx!r}")
        return layer_idx

    def _pass(self, pass_index):
        if type(pass_index) is not int or not 1 <= pass_index < self.passes:
            raise ValueError(f"Invalid loop pass {pass_index!r}")
        return pass_index

    def _validate_kv(self, key, value, label):
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            raise TypeError(f"{label} key and value must be tensors")
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(f"{label} key and value must have rank 4")
        if key.shape != value.shape:
            raise ValueError(
                f"{label} key and value shapes differ: {tuple(key.shape)} != {tuple(value.shape)}"
            )
        if key.shape[1] != self.kv_heads or key.shape[-1] != self.head_dim:
            raise ValueError(
                f"{label} shape {tuple(key.shape)} does not match {self.kv_heads} KV heads of width "
                f"{self.head_dim}"
            )
        if not key.is_floating_point() or not value.is_floating_point():
            raise TypeError(f"{label} key and value must be floating-point tensors")

    def _validate_append(self, old_key, old_value, key, value, label):
        if old_key is None:
            return
        if (
            old_key.shape[0] != key.shape[0]
            or old_key.shape[1] != key.shape[1]
            or old_key.shape[-1] != key.shape[-1]
        ):
            raise ValueError(f"Incompatible {label} geometry for append")
        if old_key.dtype != key.dtype or old_value.dtype != value.dtype:
            raise ValueError(f"Incompatible {label} dtype for append")
        if old_key.device != key.device or old_value.device != value.device:
            raise ValueError(f"Incompatible {label} device for append")

    def snapshot(self):
        return (
            [state.record_past for state in self.layer_states],
            [state.is_initialized for state in self.layer_states],
            list(self.global_keys),
            list(self.global_values),
            list(self.global_lengths),
            [list(row) for row in self.local_keys],
            [list(row) for row in self.local_values],
            [list(row) for row in self.local_lengths],
        )

    def restore(self, snapshot):
        records, initialized, keys, values, lengths, local_keys, local_values, local_lengths = snapshot
        for state, record, init in zip(self.layer_states, records, initialized, strict=True):
            state.record_past = record
            state.is_initialized = init
        self.global_keys = keys
        self.global_values = values
        self.global_lengths = lengths
        self.local_keys = local_keys
        self.local_values = local_values
        self.local_lengths = local_lengths

    def update_global(self, layer_idx, key, value):
        layer_idx = self._layer(layer_idx)
        self._validate_kv(key, value, "global")
        old_key, old_value = self.global_keys[layer_idx], self.global_values[layer_idx]
        self._validate_append(old_key, old_value, key, value, "global")
        if old_key is None:
            full_key, full_value = key, value
            self.global_lengths[layer_idx] = key.shape[-2]
        else:
            full_key = torch.cat((old_key, key), dim=-2)
            full_value = torch.cat((old_value, value), dim=-2)
            self.global_lengths[layer_idx] += key.shape[-2]
        self.global_keys[layer_idx], self.global_values[layer_idx] = full_key, full_value
        self.layer_states[layer_idx].is_initialized = True
        return full_key, full_value

    def update_local(self, layer_idx, pass_index, key, value):
        layer_idx = self._layer(layer_idx)
        pass_index = self._pass(pass_index)
        self._validate_kv(key, value, "local")
        retained = self.window - 1
        if retained == 0:
            return key, value
        old_key = self.local_keys[layer_idx][pass_index]
        old_value = self.local_values[layer_idx][pass_index]
        self._validate_append(old_key, old_value, key, value, "local")
        full_key = key if old_key is None else torch.cat((old_key, key), dim=-2)
        full_value = value if old_value is None else torch.cat((old_value, value), dim=-2)
        current = key.shape[-2]
        stored_key, stored_value = full_key, full_value
        if self.layer_states[layer_idx].record_past:
            visible = full_key[..., -(retained + current) :, :]
            visible_value = full_value[..., -(retained + current) :, :]
        else:
            if full_key.shape[-2] > retained:
                # Own the suffix so the window can release the prefill allocation.
                stored_key = full_key[..., -retained:, :].clone()
                stored_value = full_value[..., -retained:, :].clone()
            visible, visible_value = full_key, full_value
        self.local_keys[layer_idx][pass_index] = stored_key
        self.local_values[layer_idx][pass_index] = stored_value
        self.local_lengths[layer_idx][pass_index] = stored_key.shape[-2]
        return visible, visible_value

    def global_key_value(self, layer_idx):
        layer_idx = self._layer(layer_idx)
        key, value = self.global_keys[layer_idx], self.global_values[layer_idx]
        if key is None:
            return None
        return key, value

    def local_key_value(self, layer_idx, pass_index):
        layer_idx = self._layer(layer_idx)
        pass_index = self._pass(pass_index)
        key, value = self.local_keys[layer_idx][pass_index], self.local_values[layer_idx][pass_index]
        retained = max(self.window - 1, 0)
        if key is None:
            if not self.expose_empty_local:
                return None
            global_key, global_value = self.global_keys[layer_idx], self.global_values[layer_idx]
            if global_key is None:
                return None
            return global_key[..., :0, :], global_value[..., :0, :]
        if retained:
            key, value = key[..., -retained:, :], value[..., -retained:, :]
        else:
            key, value = key[..., :0, :], value[..., :0, :]
        if key.shape[-2] == 0 and not self.expose_empty_local:
            return None
        return key, value

    def get_seq_length(self, layer_idx=0):
        if layer_idx is None:
            layer_idx = 0
        layer_idx = self._layer(layer_idx)
        return self.global_lengths[layer_idx]

    def local_seq_length(self, layer_idx=0, pass_index=None):
        layer_idx = self._layer(layer_idx)
        if pass_index is None:
            return max(
                (
                    min(self.local_lengths[layer_idx][i], max(self.window - 1, 0))
                    for i in range(1, self.passes)
                ),
                default=0,
            )
        pass_index = self._pass(pass_index)
        return min(self.local_lengths[layer_idx][pass_index], max(self.window - 1, 0))

    def get_query_offset(self, layer_idx=0):
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length(layer_idx) + query_length, 0

    @property
    def batch_size(self):
        for key in self.global_keys:
            if key is not None:
                return key.shape[0]
        return -1

    def reset(self):
        self.global_keys = [None] * self.layer_count
        self.global_values = [None] * self.layer_count
        self.global_lengths = [0] * self.layer_count
        self.local_keys = [[None] * self.passes for _ in range(self.layer_count)]
        self.local_values = [[None] * self.passes for _ in range(self.layer_count)]
        self.local_lengths = [[0] * self.passes for _ in range(self.layer_count)]
        for layer in self.layer_states:
            layer.record_past = False
            layer.is_initialized = False

    def activate_past_recording(self, recurrent_states_to_keep=0, **kwargs):
        del recurrent_states_to_keep, kwargs
        for layer in self.layer_states:
            layer.record_past = True

    def is_recording_past(self, layer_idx=None):
        if layer_idx is None:
            return any(layer.record_past for layer in self.layer_states)
        return self.layer_states[self._layer(layer_idx)].record_past

    def stop_recording(self):
        retained = self.window - 1
        for layer_idx, layer in enumerate(self.layer_states):
            layer.record_past = False
            for pass_index in range(1, self.passes):
                self._retain_local(layer_idx, pass_index, retained)

    def _retain_local(self, layer_idx, pass_index, retained, removed=0):
        key = self.local_keys[layer_idx][pass_index]
        if key is None:
            return
        length = key.shape[-2]
        end = max(0, length - removed)
        start = max(0, end - retained)
        if start == 0 and end == length:
            return
        value = self.local_values[layer_idx][pass_index]
        self.local_keys[layer_idx][pass_index] = key[..., start:end, :].clone()
        self.local_values[layer_idx][pass_index] = value[..., start:end, :].clone()
        self.local_lengths[layer_idx][pass_index] = end - start

    def crop(self, tokens_to_remove):
        if type(tokens_to_remove) is not int:
            raise TypeError("crop count must be an integer")
        if tokens_to_remove > 0:
            raise ValueError("crop requires a nonpositive token count")
        removed = -tokens_to_remove
        retained = max(self.window - 1, 0)
        for layer_idx in range(self.layer_count):
            total = self.global_lengths[layer_idx]
            if removed > total:
                raise RuntimeError("Cannot crop more tokens than the recorded history")
            remaining = total - removed
            needed = min(retained, remaining)
            for pass_index in range(1, self.passes):
                key = self.local_keys[layer_idx][pass_index]
                available = 0 if key is None else key.shape[-2]
                if needed and available - removed < needed:
                    raise RuntimeError("Cropping requires local history that was already discarded")
        for layer_idx in range(self.layer_count):
            total = self.global_lengths[layer_idx]
            remaining = total - removed
            key = self.global_keys[layer_idx]
            if key is not None:
                self.global_keys[layer_idx] = key[..., :remaining, :]
                self.global_values[layer_idx] = self.global_values[layer_idx][..., :remaining, :]
            self.global_lengths[layer_idx] = remaining
            needed = min(retained, remaining)
            for pass_index in range(1, self.passes):
                self._retain_local(layer_idx, pass_index, needed, removed)

    def reorder_cache(self, beam_idx):
        if not torch.is_tensor(beam_idx) or beam_idx.ndim != 1:
            raise ValueError("beam_idx must be a 1-D tensor")
        if beam_idx.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("beam_idx must have an integer dtype")
        batch = self.batch_size
        if batch > 0 and beam_idx.numel():
            low, high = int(beam_idx.min()), int(beam_idx.max())
            if low < 0 or high >= batch:
                raise IndexError("beam_idx selects a batch entry outside the cache")
        for layer_idx in range(self.layer_count):
            key, value = self.global_keys[layer_idx], self.global_values[layer_idx]
            if key is not None:
                indices = beam_idx.to(device=key.device, dtype=torch.long)
                self.global_keys[layer_idx] = key.index_select(0, indices)
                self.global_values[layer_idx] = value.index_select(0, indices)
            for pass_index in range(1, self.passes):
                key = self.local_keys[layer_idx][pass_index]
                if key is None:
                    continue
                value = self.local_values[layer_idx][pass_index]
                indices = beam_idx.to(device=key.device, dtype=torch.long)
                self.local_keys[layer_idx][pass_index] = key.index_select(0, indices)
                self.local_values[layer_idx][pass_index] = value.index_select(0, indices)

    def batch_repeat_interleave(self, repeats):
        if type(repeats) is not int or repeats <= 0:
            raise ValueError("repeats must be a positive integer")
        for layer_idx in range(self.layer_count):
            key, value = self.global_keys[layer_idx], self.global_values[layer_idx]
            if key is not None:
                self.global_keys[layer_idx] = key.repeat_interleave(repeats, dim=0)
                self.global_values[layer_idx] = value.repeat_interleave(repeats, dim=0)
            for pass_index in range(1, self.passes):
                key = self.local_keys[layer_idx][pass_index]
                if key is None:
                    continue
                value = self.local_values[layer_idx][pass_index]
                self.local_keys[layer_idx][pass_index] = key.repeat_interleave(repeats, dim=0)
                self.local_values[layer_idx][pass_index] = value.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices):
        if not torch.is_tensor(indices) or indices.ndim != 1:
            raise ValueError("indices must be a 1-D tensor")
        if indices.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("indices must have an integer dtype")
        batch = self.batch_size
        if batch > 0 and indices.numel():
            low, high = int(indices.min()), int(indices.max())
            if low < 0 or high >= batch:
                raise IndexError("indices select a batch entry outside the cache")
        for layer_idx in range(self.layer_count):
            key, value = self.global_keys[layer_idx], self.global_values[layer_idx]
            if key is not None:
                selected = indices.to(device=key.device, dtype=torch.long)
                self.global_keys[layer_idx] = key[selected]
                self.global_values[layer_idx] = value[selected]
            for pass_index in range(1, self.passes):
                key = self.local_keys[layer_idx][pass_index]
                if key is None:
                    continue
                value = self.local_values[layer_idx][pass_index]
                selected = indices.to(device=key.device, dtype=torch.long)
                self.local_keys[layer_idx][pass_index] = key[selected]
                self.local_values[layer_idx][pass_index] = value[selected]


def split_heads(projected, head_dim):
    return projected.unflatten(-1, (-1, head_dim))


def repeat_kv(states, repeats):
    if repeats == 1:
        return states
    return states.repeat_interleave(repeats, dim=1)


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(x, cos, sin):
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return x * cos + rotate_half(x) * sin


def rotate_qk(query, key, cos, sin):
    return apply_rotary(query, cos, sin), apply_rotary(key, cos, sin)


def _mask_minimum(dtype):
    return torch.finfo(dtype).min if dtype.is_floating_point else -torch.inf


def _center_attn_bias(bias, visible):
    minimum = _mask_minimum(bias.dtype)
    bias = bias.masked_fill(~visible, minimum)
    # A common row offset does not affect softmax. Removing it before adding
    # the dot products preserves their precision.
    return (bias - bias.amax(dim=-1, keepdim=True)).masked_fill(~visible, minimum)


def prepare_attn_mask(
    heads,
    attention_mask,
    position_ids,
    past,
    length,
    batch,
    device,
    dtype,
):
    """Build one additive mask for the current query chunk."""
    heads = int(heads)
    total = past + length
    minimum = _mask_minimum(dtype)
    if attention_mask is None or attention_mask.ndim == 2:
        query = torch.arange(past, past + length, device=device)
        key = torch.arange(total, device=device)
        visible = query[:, None] >= key[None, :]
        visible = visible[None, :, :]
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[-1] != total:
                raise ValueError("2-D attention_mask must cover all current and cached keys")
            if attention_mask.shape[0] not in (1, batch):
                raise ValueError("2-D attention_mask batch does not match inputs")
            padding = attention_mask.to(device=device).bool()
            visible = visible & padding[:, None, :]
        if attention_mask is None and past == 0 and position_ids is not None:
            if position_ids.ndim == 1:
                rows = position_ids.unsqueeze(0)
            else:
                rows = position_ids
            if rows.shape[0] not in (1, batch) or rows.shape[1] != length:
                raise ValueError("position_ids must match the current sequence and batch")
            steps = rows[:, 1:] - rows[:, :-1]
            starts = torch.cat(
                (
                    torch.zeros((rows.shape[0], 1), dtype=torch.bool, device=device),
                    steps != 1,
                ),
                dim=-1,
            )
            segments = starts.long().cumsum(-1)
            same = segments[:, :, None] == segments[:, None, :]
            if visible.shape[0] == 1 and same.shape[0] > 1:
                visible = visible.expand(same.shape[0], -1, -1)
            visible = visible & same
        shape = (visible.shape[0], 1, length, total)
        visible = visible[:, None, :, :].expand(shape).contiguous()
        mask = torch.zeros(shape, dtype=dtype, device=device)
        mask.masked_fill_(~visible, minimum)
        return mask
    if attention_mask.ndim != 4:
        raise ValueError("attention_mask must be a 2-D padding mask or a 4-D additive/boolean mask")
    if attention_mask.shape[0] not in (1, batch) or attention_mask.shape[1] not in (1, heads):
        raise ValueError("4-D attention_mask has incompatible batch or head dimensions")
    if tuple(attention_mask.shape[-2:]) != (length, total):
        raise ValueError("4-D attention_mask must cover current queries and all cached keys")
    mask = attention_mask.to(device=device)
    if mask.dtype == torch.bool:
        out = torch.zeros(mask.shape, dtype=dtype, device=device)
        out.masked_fill_(~mask, minimum)
        return out
    if not mask.is_floating_point():
        raise ValueError("4-D attention masks must be boolean or additive floating-point masks")
    if torch.isnan(mask).any() or torch.isposinf(mask).any():
        raise ValueError("4-D attention mask contains NaN or positive infinity")
    visible = torch.isfinite(mask) & (mask > _mask_minimum(mask.dtype))
    # A finite additive bias can exceed the FP16 activation range.
    bias_dtype = torch.promote_types(dtype, mask.dtype)
    if bias_dtype == torch.float64 and dtype != torch.float64:
        bias_dtype = torch.float32
    bias = mask.to(dtype=bias_dtype)
    if dtype in (torch.float16, torch.bfloat16):
        return _center_attn_bias(bias, visible)
    return bias.masked_fill(~visible, _mask_minimum(bias_dtype))


def is_additive_attn_mask(attention_mask):
    return (
        torch.is_tensor(attention_mask)
        and attention_mask.ndim == 4
        and attention_mask.is_floating_point()
    )


def _mask_visibility(mask):
    return torch.isfinite(mask) & (mask > _mask_minimum(mask.dtype))


def _mask_parts(mask, device):
    mask = mask.to(device=device)
    visible = _mask_visibility(mask)
    return visible, torch.where(visible, mask, torch.zeros_like(mask))


def local_attn_masks(
    mask,
    *,
    explicit_additive,
    query_offset,
    query_length,
    local_length,
    window,
    query_dtype,
    device,
):
    """Return eager and SDPA local masks for the absolute sequence window."""
    if local_length > mask.shape[-1]:
        raise ValueError("Local attention length exceeds the prepared global mask")
    local = mask[..., -local_length:] if local_length else mask[..., :0]
    minimum = _mask_minimum(local.dtype)
    visible, bias = _mask_parts(local, device)
    queries = query_offset + torch.arange(query_length, device=device)
    keys = query_offset + query_length - local_length + torch.arange(local_length, device=device)
    distance = queries[:, None] - keys[None, :]
    window = (distance >= 0) & (distance < window)
    window = window[None, None, :, :]
    local_visible = visible & window
    eager = bias.masked_fill(~local_visible, minimum)
    if explicit_additive:
        if query_dtype in (torch.float16, torch.bfloat16):
            eager = _center_attn_bias(bias, local_visible)
        allowed_bias = torch.where(visible, bias, torch.zeros_like(bias))
        fallback = torch.where(window, allowed_bias, torch.full_like(bias, minimum))
        has_allowed = local_visible.any(dim=-1, keepdim=True)
        sdpa = torch.where(has_allowed, eager, fallback)
    else:
        sdpa = local_visible
    return eager, sdpa


def attn_context(
    query,
    key,
    value,
    attention_mask,
    *,
    scaling,
    backend,
    dropout,
    training,
    explicit_additive=False,
    sdpa_mask=None,
):
    """Compute context and eager probabilities from one additive mask."""
    groups = query.shape[1] // key.shape[1]
    key = repeat_kv(key, groups)
    value = repeat_kv(value, groups)
    if backend == "eager":
        scores = (query @ key.transpose(-2, -1)) * scaling
        if attention_mask is not None:
            visible, bias = _mask_parts(attention_mask, query.device)
            scores = scores + bias
            scores = torch.where(visible, scores, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        weights = F.dropout(weights, p=dropout, training=training)
        return weights @ value, weights
    if backend == "sdpa":
        if attention_mask is not None and sdpa_mask is None:
            sdpa_mask = attention_mask if explicit_additive else _mask_visibility(attention_mask)
        if sdpa_mask is not None:
            sdpa_mask = sdpa_mask.to(device=query.device)
            if sdpa_mask.is_floating_point() and sdpa_mask.dtype != query.dtype:
                visible = _mask_visibility(sdpa_mask)
                sdpa_mask = sdpa_mask.to(dtype=query.dtype).masked_fill(~visible, _mask_minimum(query.dtype))
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=sdpa_mask,
            dropout_p=dropout if training else 0.0,
            scale=scaling,
        )
        return context, None
    raise ValueError(f"Unsupported attention backend {backend!r}")


def mix_loop_attn(
    query,
    global_key,
    global_value,
    global_mask,
    local_key,
    local_value,
    local_mask,
    gate,
    *,
    scaling,
    backend,
    dropout,
    training,
    explicit_additive=False,
    local_sdpa_mask=None,
    output_attentions=False,
):
    """Combine global and local attention by the per-head query gate."""
    global_context, global_weights = attn_context(
        query,
        global_key,
        global_value,
        global_mask,
        scaling=scaling,
        backend=backend,
        dropout=dropout,
        training=training,
        explicit_additive=explicit_additive,
    )
    local_context, local_weights = attn_context(
        query,
        local_key,
        local_value,
        local_mask,
        scaling=scaling,
        backend=backend,
        dropout=dropout,
        training=training,
        explicit_additive=explicit_additive,
        sdpa_mask=local_sdpa_mask,
    )
    gate = gate.unsqueeze(-1)
    context = gate * global_context + (1.0 - gate) * local_context
    if not output_attentions or global_weights is None:
        return context, None
    embedded = torch.zeros_like(global_weights)
    embedded[..., -local_weights.shape[-1] :] = local_weights
    weights = gate * global_weights + (1.0 - gate) * embedded
    return context, weights


class LoopCache:
    """Plain loop history cache shared by standalone and integrated decoders."""
    supports_beam_reorder = True


    def __init__(self, geometry: IQuestLoopGeometry, *, expose_empty_local=False):
        self.geometry = geometry
        self.expose_empty_local = expose_empty_local
        self._state = IQuestLoopState(geometry, expose_empty_local=expose_empty_local)
        self.layers = tuple(_LayerView(self, index) for index in range(self._state.layer_count))

    def __len__(self):
        return self._state.layer_count

    def validate_geometry(self, geometry: IQuestLoopGeometry):
        actual = IQuestLoopGeometry(
            layers=self._state.layer_count,
            passes=self._state.passes,
            window=self._state.window,
            attn_heads=self._state.attn_heads,
            kv_heads=self._state.kv_heads,
            head_dim=self._state.head_dim,
        )
        if geometry != actual:
            raise ValueError("Cache geometry does not match the model configuration")

    def snapshot(self):
        return self._state.snapshot()

    def restore(self, snapshot):
        self._state.restore(snapshot)

    def update_global(self, layer_idx, key, value):
        return self._state.update_global(layer_idx, key, value)

    def update_local(self, layer_idx, pass_index, key, value):
        return self._state.update_local(layer_idx, pass_index, key, value)

    def global_key_value(self, layer_idx):
        return self._state.global_key_value(layer_idx)

    def local_key_value(self, layer_idx, pass_index):
        return self._state.local_key_value(layer_idx, pass_index)

    def get_seq_length(self, layer_idx=0):
        return self._state.get_seq_length(layer_idx)

    def local_seq_length(self, layer_idx=0, pass_index=None):
        return self._state.local_seq_length(layer_idx, pass_index)

    def get_query_offset(self, layer_idx=0):
        return self._state.get_query_offset(layer_idx)

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self._state.get_mask_sizes(query_length, layer_idx)

    def reset(self):
        self._state.reset()

    def activate_past_recording(self, recurrent_states_to_keep=0, **kwargs):
        self._state.activate_past_recording(recurrent_states_to_keep=recurrent_states_to_keep, **kwargs)

    def is_recording_past(self, layer_idx=None):
        return self._state.is_recording_past(layer_idx)

    def stop_recording(self):
        self._state.stop_recording()

    def crop(self, tokens_to_remove):
        self._state.crop(tokens_to_remove)

    def reorder_cache(self, beam_idx):
        self._state.reorder_cache(beam_idx)

    def batch_repeat_interleave(self, repeats):
        self._state.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices):
        self._state.batch_select_indices(indices)

    @property
    def is_compileable(self):
        return False

    @property
    def is_croppable(self):
        return True

    @property
    def is_sliding(self):
        return [True] * self._state.layer_count

    @property
    def is_linear(self):
        return [False] * self._state.layer_count

    @property
    def is_dummy(self):
        return [False] * self._state.layer_count

    @property
    def batch_size(self):
        return self._state.batch_size


__all__ = [
    "IQuestLoopGeometry",
    "IQuestLoopState",
    "LoopCache",
    "apply_rotary",
    "attn_context",
    "is_additive_attn_mask",
    "local_attn_masks",
    "mix_loop_attn",
    "prepare_attn_mask",
    "repeat_kv",
    "rotate_half",
    "rotate_qk",
    "split_heads",
]
