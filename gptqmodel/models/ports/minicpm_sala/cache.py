# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Hybrid full-attention, Lightning, and sparse cache state for MiniCPM-SALA."""

from __future__ import annotations

import torch

from ..runtime.cache import Cache, CacheLayerMixin


def _build_windows(valid_keys, width, stride):
    """Build complete sliding-window means and the compact unfinished tail."""

    heads, tokens, dim = valid_keys.shape
    if tokens >= width:
        windows = valid_keys.unfold(1, width, stride).mean(dim=-1)
    else:
        windows = valid_keys.new_empty((heads, 0, dim))
    tail = valid_keys[:, windows.shape[1] * stride:, :].clone(memory_format=torch.contiguous_format)
    return windows, tail


def _extend_windows(new_keys, windows, tail, width, stride):
    if not new_keys.shape[1]:
        return windows, tail
    completed, tail = _build_windows(torch.cat((tail, new_keys), dim=1), width, stride)
    if completed.shape[1]:
        windows = torch.cat((windows, completed), dim=1)
    return windows, tail


class MiniCPMSALAFullCacheLayer(CacheLayerMixin):
    """Full-attention KV state with optional per-row sparse compression."""

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self, sparse_config=None):
        super().__init__()
        self.sparse_config = sparse_config
        self.length = 0
        self.compressed_k1 = []
        self.compressed_k2 = []
        self.tail1 = []
        self.tail2 = []
        self.sparse_visibility = None
        self.batch_size = -1

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        batch_size, heads = key_states.shape[:2]
        self.keys = key_states.new_empty((batch_size, heads, 0, key_states.shape[-1]))
        self.values = value_states.new_empty((batch_size, heads, 0, value_states.shape[-1]))
        self.compressed_k1 = [None] * batch_size
        self.compressed_k2 = [None] * batch_size
        self.tail1 = [None] * batch_size
        self.tail2 = [None] * batch_size
        self.batch_size = batch_size
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if key_states.shape[0] != self.keys.shape[0]:
            raise ValueError("Cache batch size changed without reset")
        keys = torch.cat((self.keys, key_states), dim=-2)
        values = torch.cat((self.values, value_states), dim=-2)
        self.keys, self.values = keys, values
        self.length = self.keys.shape[-2]
        return self.keys, self.values

    def update_sparse_state(self, valid_mask, visible_positions):
        """Append windows for unchanged histories and rebuild changed rows."""

        config = self.sparse_config
        width = config["kernel_size"]
        stride = config["kernel_stride"]
        previous_mask = self.sparse_visibility
        compatible = previous_mask is not None and torch.equal(
            previous_mask, valid_mask[:, :previous_mask.shape[-1]]
        )
        for row, indices in enumerate(visible_positions):
            if indices.numel() < config["dense_len"]:
                self.compressed_k1[row] = None
                self.compressed_k2[row] = None
                self.tail1[row] = None
                self.tail2[row] = None
                continue
            compressed_k1 = self.compressed_k1[row]
            if compatible and compressed_k1 is not None:
                previous_tokens = compressed_k1.shape[1] * stride + self.tail1[row].shape[1]
                new_keys = self.keys[row].index_select(1, indices[previous_tokens:])
                self.compressed_k1[row], self.tail1[row] = _extend_windows(
                    new_keys, compressed_k1, self.tail1[row], width, stride
                )
                self.compressed_k2[row], self.tail2[row] = _extend_windows(
                    new_keys, self.compressed_k2[row], self.tail2[row], 4 * width, 4 * stride
                )
            else:
                valid_keys = self.keys[row].index_select(1, indices)
                self.compressed_k1[row], self.tail1[row] = _build_windows(valid_keys, width, stride)
                self.compressed_k2[row], self.tail2[row] = _build_windows(valid_keys, 4 * width, 4 * stride)
        self.sparse_visibility = valid_mask.clone()

    @staticmethod
    def _select_rows(values, indices):
        return [
            None if values[index] is None else values[index].clone()
            for index in indices
        ]

    def reorder_cache(self, beam_idx):
        if not self.is_initialized:
            return
        device = self.keys.device
        beam_idx = beam_idx.to(device)
        indices = beam_idx.tolist()
        self.keys = self.keys.index_select(0, beam_idx)
        self.values = self.values.index_select(0, beam_idx)
        if self.sparse_visibility is not None:
            self.sparse_visibility = self.sparse_visibility.index_select(0, beam_idx)
        for name in ("compressed_k1", "compressed_k2", "tail1", "tail2"):
            setattr(self, name, self._select_rows(getattr(self, name), indices))
        self.batch_size = self.keys.shape[0]

    def batch_repeat_interleave(self, repeats):
        if not self.is_initialized:
            return
        self.keys = self.keys.repeat_interleave(repeats, dim=0)
        self.values = self.values.repeat_interleave(repeats, dim=0)
        if self.sparse_visibility is not None:
            self.sparse_visibility = self.sparse_visibility.repeat_interleave(repeats, dim=0)
        indices = torch.arange(len(self.compressed_k1)).repeat_interleave(
            repeats.to("cpu") if isinstance(repeats, torch.Tensor) else repeats
        ).tolist()
        for name in ("compressed_k1", "compressed_k2", "tail1", "tail2"):
            values = getattr(self, name)
            setattr(self, name, self._select_rows(values, indices))
        self.batch_size = self.keys.shape[0]

    def batch_select_indices(self, indices):
        if not self.is_initialized:
            return
        indices = indices.to(self.keys.device)
        self.keys = self.keys[indices]
        self.values = self.values[indices]
        if self.sparse_visibility is not None:
            self.sparse_visibility = self.sparse_visibility[indices]
        index_list = indices.tolist()
        for name in ("compressed_k1", "compressed_k2", "tail1", "tail2"):
            setattr(self, name, self._select_rows(getattr(self, name), index_list))
        self.batch_size = self.keys.shape[0]

    def reset(self):
        self.keys = None
        self.values = None
        self.compressed_k1 = []
        self.compressed_k2 = []
        self.tail1 = []
        self.tail2 = []
        self.sparse_visibility = None
        self.length = 0
        self.batch_size = -1
        self.is_initialized = False

    def get_seq_length(self):
        return self.length

    def get_max_length(self):
        return -1

    def get_mask_sizes(self, query_length):
        return self.length + query_length, 0

    def crop(self, tokens_to_remove):
        if tokens_to_remove != 0:
            raise NotImplementedError("MiniCPM-SALA cache does not support nonzero crop")


class MiniCPMSALALightningCacheLayer(CacheLayerMixin):
    """FP32 recurrent state for one Lightning-attention layer."""

    is_sliding = False
    is_compileable = False
    is_croppable = False

    def __init__(self):
        super().__init__()
        self.state = None
        self.length = 0
        self.batch_size = -1

    def lazy_initialization(self, key_states=None, value_states=None):
        self.is_initialized = True

    def update(self, *args, **kwargs):
        raise NotImplementedError("Lightning state is updated by the attention module")

    def get_seq_length(self):
        return self.length

    def get_max_length(self):
        return -1

    def get_mask_sizes(self, query_length):
        return self.length + query_length, 0

    def reorder_cache(self, beam_idx):
        if self.state is not None:
            self.state = self.state.index_select(0, beam_idx.to(self.state.device)).clone()
            self.batch_size = self.state.shape[0]

    def batch_repeat_interleave(self, repeats):
        if self.state is not None:
            self.state = self.state.repeat_interleave(repeats, dim=0).clone()
            self.batch_size = self.state.shape[0]

    def batch_select_indices(self, indices):
        if self.state is not None:
            self.state = self.state[indices.to(self.state.device)].clone()
            self.batch_size = self.state.shape[0]

    def reset(self):
        self.state = None
        self.length = 0
        self.batch_size = -1
        self.is_initialized = False

    def crop(self, tokens_to_remove):
        if tokens_to_remove != 0:
            raise NotImplementedError("MiniCPM-SALA cache does not support nonzero crop")


class MiniCPMSALACache(Cache):
    """Hybrid cache with full KV, Lightning recurrent state, and sparse rows."""

    def __init__(self, config=None, layers=None):
        if layers is None:
            if config is None:
                raise ValueError("MiniCPMSALACache requires a config or explicit layers")
            sparse_config = config.sparse_config
            layers = []
            for layer_type in config.layer_types:
                if layer_type == "full_attention":
                    layers.append(
                        MiniCPMSALAFullCacheLayer(
                            sparse_config=sparse_config if sparse_config is not None else None
                        )
                    )
                elif layer_type == "linear_attention":
                    layers.append(MiniCPMSALALightningCacheLayer())
                else:
                    raise ValueError(f"Unsupported layer type {layer_type!r}")
        super().__init__(layers=layers)
        self._seq_length = 0

    def get_seq_length(self, layer_idx=0):
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, query_length, layer_idx=0):
        if layer_idx >= len(self.layers):
            return query_length, 0
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def update_full(self, layer_idx, key_states, value_states):
        return self.layers[layer_idx].update(key_states, value_states)

    @property
    def batch_size(self):
        for layer in self.layers:
            if isinstance(layer, MiniCPMSALAFullCacheLayer) and layer.is_initialized:
                return layer.keys.shape[0]
            if isinstance(layer, MiniCPMSALALightningCacheLayer) and layer.state is not None:
                return layer.state.shape[0]
        return -1

    @property
    def is_compileable(self):
        return False

    @property
    def is_croppable(self):
        return False

    @property
    def is_linear(self):
        return [
            isinstance(layer, MiniCPMSALALightningCacheLayer)
            for layer in self.layers
        ]

    def reset(self):
        super().reset()
        self._seq_length = 0

    def crop(self, tokens_to_remove):
        if tokens_to_remove != 0:
            raise NotImplementedError("MiniCPM-SALA cache does not support nonzero crop")


__all__ = [
    "MiniCPMSALACache",
    "MiniCPMSALAFullCacheLayer",
    "MiniCPMSALALightningCacheLayer",
]
