# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned key/value cache classes for the modeling ports.

Adapted from ``transformers.cache_utils`` (Apache-2.0, Copyright The
HuggingFace Team).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import UserDict, defaultdict
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from .compiler import is_torchdynamo_compiling
from .configuration import ConfigBase
from .import_utils import (
    is_hqq_available,
    is_optimum_quanto_available,
    is_quanto_greater,
    is_torch_greater_or_equal,
)
from .pytorch_utils import id_tensor_storage


_is_torch_greater_or_equal_than_2_7 = is_torch_greater_or_equal("2.7", accept_dev=True)

def cache_multimodal_rope_delta(cache):
    """Read a request's rotary offset, including caches supplied by Transformers."""
    delta = getattr(cache, "multimodal_rope_delta", None)
    return delta if delta is not None and cache.get_seq_length() else None


def is_exact_cache_class(value, package_cls) -> bool:
    """Only exact native types have known rollback behavior."""
    return (value if isinstance(value, type) else type(value)) is package_cls


@dataclass(frozen=True, slots=True, kw_only=True)
class RollbackTraits:
    """Rollback requirements for deferred stopping and assisted verification."""

    record_history: bool
    capture_safe: bool
    recurrent: bool = False
    compressed: bool = False


_DIRECT_CROP = RollbackTraits(record_history=False, capture_safe=True)
_RECORD_CROP = RollbackTraits(record_history=True, capture_safe=True)


class CacheLayerMixin(ABC):
    """Base, abstract class for a single layer's cache."""

    is_compileable = False
    is_croppable = False
    supports_early_init = True
    # Subclasses can set `_layer_type` to auto-register themselves in the mappings, if the class definition lives in a modeling
    # file instead of this file. This allows to update the mapping only when the modeling file is imported, which simplifies imports
    _layer_type: str | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls._layer_type is not None:
            if issubclass(cls, StaticLayer):
                STATIC_LAYER_TYPE_MAPPING[cls._layer_type] = cls
            else:
                DYNAMIC_LAYER_TYPE_MAPPING[cls._layer_type] = cls

    def __init__(self, **kwargs):
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.is_initialized = False

    def __repr__(self):
        return f"{self.__class__.__name__}"

    @abstractmethod
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None: ...

    @abstractmethod
    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def get_mask_sizes(self, query_length: int) -> tuple[int, int]: ...

    @abstractmethod
    def get_seq_length(self) -> int: ...

    @abstractmethod
    def get_max_length(self) -> int:
        """
        Returns the maximum sequence length the layer can hold. A value of `-1` means no maximum, or an undefined
        maximum, for example a dynamic attention layer that grows indefinitely or a linear attention layer that has no
        sequence length dimension.
        """
        ...

    def offload(self):
        """Offload this layer's data to CPU device."""
        if self.is_initialized:
            self.keys = self.keys.to("cpu", non_blocking=True)
            self.values = self.values.to("cpu", non_blocking=True)

    def prefetch(self):
        """In case of layer offloading, this allows to move the data back to the layer's device ahead of time."""
        if self.is_initialized and self.keys.device != self.device:
            self.keys = self.keys.to(self.device, non_blocking=True)
            self.values = self.values.to(self.device, non_blocking=True)

    def reset(self) -> None:
        """Resets the cache values while preserving the objects"""
        if self.is_initialized:
            self.keys.zero_()
            self.values.zero_()
        # This attribute is set on several Layers
        if hasattr(self, "cumulative_length"):
            # It can either be an int for dynamic layers, or a tensor for static layers
            if isinstance(self.cumulative_length, int):
                self.cumulative_length = 0
            else:
                self.cumulative_length.zero_()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorders this layer's cache for beam search."""
        if self.get_seq_length() > 0:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = self.values.index_select(0, beam_idx.to(self.values.device))


class DynamicLayer(CacheLayerMixin):
    """
    A cache layer that grows dynamically as more tokens are generated. This is the default for generative models.
    It stores the key and value states as tensors of shape `[batch_size, kv_heads, seq_len, head_dim]`.
    """

    rollback = _DIRECT_CROP

    is_sliding = False
    is_croppable = True

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.keys = torch.tensor([], dtype=key_states.dtype, device=self.device)
        self.values = torch.tensor([], dtype=value_states.dtype, device=self.device)
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the mask"""
        kv_offset = 0
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        if not self.is_initialized or self.keys.numel() == 0:
            return 0
        return self.keys.shape[-2]

    def get_max_length(self) -> int:
        """Returns the maximum sequence length of the cache object. DynamicLayer does not have a maximum length."""
        return -1

    def reset(self) -> None:
        """Resets the cache values while preserving the objects."""
        # Dropped rather than zeroed, as `update` grows them by concatenation. Clearing `is_initialized` first skips
        # the zeroing in `super`, which is still called to reset the `cumulative_length` of the inheriting layers.
        self.keys = self.values = None
        self.is_initialized = False
        super().reset()

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        # Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )

        # Nothing to do in these cases: 0 tokens to crop or the layer is not initialized (can happen with KV sharing)
        if tokens_to_remove == 0 or not self.is_initialized:
            return

        # Crop the cache
        self.keys = self.keys[..., : -abs(tokens_to_remove), :]
        self.values = self.values[..., : -abs(tokens_to_remove), :]

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat the cache `repeats` times in the batch dimension."""
        if self.get_seq_length() > 0:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Only keep the `indices` in the batch dimension of the cache."""
        if self.get_seq_length() > 0:
            self.keys = self.keys[indices, ...]
            self.values = self.values[indices, ...]


class DynamicSlidingWindowLayer(DynamicLayer):
    """
    A cache layer that grows dynamically as more tokens are generated, up until the sliding window size.
    It stores the key and value states as tensors of shape `[batch_size, kv_heads, min(seq_len, sliding_window), head_dim]`.
    """

    rollback = _RECORD_CROP

    is_sliding = True

    def __init__(self, sliding_window: int, **kwargs):
        super().__init__()
        self.sliding_window = sliding_window
        self.cumulative_length = 0
        self._sliding_window_tensor = torch.tensor(self.sliding_window, dtype=torch.long)
        self.record_past = False

    def activate_past_recording(self, **kwargs):
        """
        Calling this function will activate past state recording, meaning that a call to `update` will wait for a call to `crop`
        before restricting the size of the `k/v_states` to `sliding_window`, to be able to retrieve previous full states.
        """
        self.record_past = True

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        self._sliding_window_tensor = self._sliding_window_tensor.to(self.device)

    @staticmethod
    def _empty_states(states: torch.Tensor) -> torch.Tensor:
        """Return an empty sequence tensor without aliasing a larger allocation."""
        return states.new_empty((*states.shape[:-2], 0, states.shape[-1]))

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        self.cumulative_length += key_states.shape[-2]

        # Compute the full states
        full_key_states = torch.cat([self.keys, key_states], dim=-2)
        full_value_states = torch.cat([self.values, value_states], dim=-2)
        # Only cache the last `self.sliding_window - 1` tokens (or all of them if lower than that)
        retained = max(self.sliding_window - 1, 0)
        if not self.record_past:
            if retained == 0:
                self.keys = self._empty_states(full_key_states)
                self.values = self._empty_states(full_value_states)
            else:
                self.keys = full_key_states[:, :, -retained:, :]
                self.values = full_value_states[:, :, -retained:, :]
            # Return the full states
            return full_key_states, full_value_states
        # If we record the past, we keep them all for now, and they'll be restricted to the window size in `crop`
        else:
            self.keys = full_key_states
            self.values = full_value_states
            # In theory, when we record the past we always have a call to `crop` after every `forward`, so returning the full states
            # similar to the non-past case should be enough. However, in case several `forward` are run in a row without calling `crop`
            # in-between (as is the case in some assisted decoding method, where the assistant itself calls `generate` with a past-aware
            # Cache), we need to slice to only return the necesary states that are advertized to the mask by `get_mask_sizes`
            num_visible = retained + key_states.shape[-2]
            if num_visible == 0:
                return full_key_states[:, :, :0, :], full_value_states[:, :, :0, :]
            return full_key_states[:, :, -num_visible:, :], full_value_states[:, :, -num_visible:, :]

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        is_full = self.cumulative_length >= self.sliding_window

        kv_offset = max(self.cumulative_length - self.sliding_window + 1, 0)
        if is_full:
            kv_length = self.sliding_window - 1 + query_length
        else:
            kv_length = self.cumulative_length + query_length

        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length

    def get_max_length(self) -> int:
        """Return the maximum cache shape of the cache"""
        return self.sliding_window

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer. This will also restrict the size of the cached states back to their
        minimal working size, i.e. `sliding_window - 1` if they reached the sliding window length. This means that `crop(0)` will not
        necessarily always be a no-op, as it may still remove useless states (i.e. states that are not needed for the next `forward`).
        """
        # Nothing to do for an untouched or reset layer: delegate validation and keep the cache empty
        if not self.is_initialized:
            super().crop(tokens_to_remove)
            return

        # If we are beyond the sliding window, we need to be more careful
        if self.get_seq_length() >= self.sliding_window:
            if not self.record_past:
                raise RuntimeError(
                    "`crop` was called, but the current layer does not track past states, and the sliding window size was already "
                    "reached. Call `activate_past_recording` before `crop` to be able to rollback the cache."
                )
            if tokens_to_remove > 0:
                raise RuntimeError(
                    "Once the sliding window size has been reached, `DynamicSlidingWindowLayer` can only be cropped by passing a "
                    "negative int, to specify how many tokens to remove"
                )
            retained = max(self.sliding_window - 1, 0)
            # In this case, simply restrict the size back to sliding window without cropping
            if tokens_to_remove == 0:
                if retained == 0:
                    self.keys = self._empty_states(self.keys)
                    self.values = self._empty_states(self.values)
                else:
                    self.keys = self.keys[:, :, -retained:, :]
                    self.values = self.values[:, :, -retained:, :]
            # In this case, we crop and restrict the size back to the sliding window if still larger
            else:
                tokens_to_remove = abs(tokens_to_remove)
                if retained == 0:
                    self.keys = self._empty_states(self.keys)
                    self.values = self._empty_states(self.values)
                else:
                    self.keys = self.keys[:, :, -retained - tokens_to_remove : -tokens_to_remove, :]
                    self.values = self.values[:, :, -retained - tokens_to_remove : -tokens_to_remove, :]
                self.cumulative_length = self.cumulative_length - tokens_to_remove

        # If we did not reach the sliding window, we can do the same as for a full attention layer
        else:
            super().crop(tokens_to_remove)
            self.cumulative_length = self.keys.shape[-2]


def _transform_compression_history(history, transform):
    """Keep recorded group boundaries and raw candidates aligned with live batch rows."""
    for records in history.values():
        for i, (size, counts, groups) in enumerate(records):
            records[i] = (size, transform(counts), transform(groups))


class DynamicCompressedLayer(DynamicLayer):
    """
    Dynamic KV cache with compressed state streams. Note that a state is not necessarily only the key but
    also anything needed to compress the groups afterwards, e.g. qwen4's RoPE cos/sin, glm 5 next's gates, etc.

    Each stream can have compressed states, and the remaining tail. On subsequent updates, the tail can become
    new groups and we store the new tail.

    Example with group_size=4:
        Tokens:      A B C D E F
        Compressed:  [pool(ABCD), pool(EF00)]
        Tail:        [E, F, 0, 0]

    With overlap_groups=1 (dsv4):
        Tail:        [A, B, C, D, E, F, 0, 0]

    Note that an incomplete pool as in the first case will not be selected at the end.
    """

    rollback = RollbackTraits(record_history=True, capture_safe=True, compressed=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compressed_states = {}
        self.compression_tails = {}
        self.record_past = False
        self.compression_history = defaultdict(list)

    def activate_past_recording(self, **kwargs):
        """Retain raw compression candidates until the next crop."""
        self.record_past = True

    def update_compressed_states(
        self,
        states: torch.Tensor,
        attention_mask: torch.Tensor,
        query_length: int,
        group_size: int = 1,
        name: str = "indexer",
        tail: torch.Tensor | None = None,
        groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Store compressed candidates after the previously completed groups and retain the new tail.

        Example with group_size=4:
            Previous states: [pool(ABCD), pool(EF00)]
            New candidates:  [pool(EFGH)]
            Updated states:  [pool(ABCD), pool(EFGH), 0]
            New tail:        [I, 0, 0, 0]

        Note that incomplete groups can be overwritten, but completed groups are never overwritten.
        If no tail is provided, the previous tail is left unchanged.
        When recording the past, `groups` contains the raw candidates before pooling.
        """

        if self.record_past and tail is not None:
            counts = attention_mask[:, -(query_length + 1) :].clone()
            raw_groups = torch.cat((groups, tail[:, None]), dim=1)
            self.compression_history[name].append((group_size, counts, raw_groups))

        if tail is not None:
            self.compression_tails[name] = tail

        compressed = self.compressed_states.get(name)

        if compressed is None:
            self.compressed_states[name] = states.contiguous()
            self.device = states.device
            return self.compressed_states[name]

        capacity = (attention_mask.shape[1] + group_size - 2) // group_size

        # Pre-allocate storage for next groups
        if capacity > compressed.shape[1]:
            compressed = torch.nn.functional.pad(compressed, (0, 0, 0, capacity - compressed.shape[1]))

        past_groups = attention_mask[:, -(query_length + 1) : -query_length] // group_size

        batch_indices = torch.arange(states.shape[0], device=states.device)[:, None]
        group_indices = past_groups + torch.arange(states.shape[1], device=states.device)

        compressed[batch_indices, group_indices] = states
        self.compressed_states[name] = compressed

        return compressed

    def crop(self, tokens_to_remove: int) -> None:
        """Roll back speculative tokens and restore the incomplete group."""
        if tokens_to_remove >= 0:
            super().crop(tokens_to_remove)
            self.compression_history.clear()
            return

        length = max(self.get_seq_length() + tokens_to_remove, 0)
        for name, compressed in self.compressed_states.items():
            if name not in self.compression_tails:
                self.compressed_states[name] = compressed[:, :length]
                continue

            # Find the forward containing the accepted boundary.
            remaining = abs(tokens_to_remove)
            for group_size, counts, raw_groups in reversed(self.compression_history[name]):
                if remaining < counts.shape[1]:
                    break
                remaining -= counts.shape[1] - 1
            else:
                raise RuntimeError("Cannot crop compressed states beyond the recorded history.")

            accepted_counts = counts[:, -remaining - 1]
            group_indices = accepted_counts // group_size - counts[:, 0] // group_size
            batch_indices = torch.arange(counts.shape[0], device=counts.device)
            tail = raw_groups[batch_indices, group_indices]

            # Preserve overlapping history and clear rejected tokens.
            slots = torch.arange(group_size - tail.shape[1], group_size, device=tail.device)
            rejected = slots >= (accepted_counts % group_size)[:, None]
            self.compression_tails[name] = tail.masked_fill(rejected[..., None], 0)

            capacity = (length + group_size - 1) // group_size
            self.compressed_states[name] = compressed[:, :capacity]

        super().crop(tokens_to_remove)
        self.compression_history.clear()

    def reset(self):
        super().reset()
        self.compression_history.clear()
        self.compressed_states.clear()
        self.compression_tails.clear()

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)

        for stream in (self.compressed_states, self.compression_tails):
            for name, tensor in stream.items():
                stream[name] = tensor.index_select(0, beam_idx.to(tensor.device))
        _transform_compression_history(self.compression_history, lambda t: t.index_select(0, beam_idx.to(t.device)))

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)

        for stream in (self.compressed_states, self.compression_tails):
            for name, tensor in stream.items():
                stream[name] = tensor.repeat_interleave(repeats, dim=0)
        _transform_compression_history(self.compression_history, lambda t: t.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)

        for stream in (self.compressed_states, self.compression_tails):
            for name, tensor in stream.items():
                stream[name] = tensor[indices]
        _transform_compression_history(self.compression_history, lambda t: t[indices])


# Compression and sliding-window methods compose through cooperative super() calls
class DynamicSlidingWindowCompressedLayer(DynamicCompressedLayer, DynamicSlidingWindowLayer):
    """Sliding-window KV storage with full-context compressed streams."""


class StaticLayer(CacheLayerMixin):
    """
    A static cache layer that stores the key and value states as static tensors of shape `[batch_size, kv_heads, max_cache_len, head_dim]`.
    It lazily allocates its full backing tensors, and then mutates them in-place. Built for `torch.compile` support.

    Args:
        max_cache_len (`int`):
            Maximum number of tokens that can be stored, used for tensor preallocation.
    """

    rollback = _DIRECT_CROP

    is_compileable = True
    is_croppable = True
    is_sliding = False
    cumulative_length: torch.Tensor

    def __init__(self, max_cache_len: int, **kwargs):
        super().__init__()
        self.max_cache_len = max_cache_len
        # Very important that it's a tensor here, to avoid recompiling when we update it and use it to create positions
        self.cumulative_length = torch.tensor(0, dtype=int)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """
        Lazy initialization of the keys and values tensors. This allows to get all properties (dtype, device,
        kv_heads in case of TP etc...) at runtime directly, which is extremely practical as it avoids moving
        devices, dtypes etc later on for each `update` (which could break the static dynamo addresses as well).

        If this is unwanted, one can call `early_initialization(...)` on the Cache directly, which will call this
        function ahead-of-time (this is required for `torch.export` for example). It is also required whenever the
        prefill itself ends up in a compiled region (with chunked prefill for instance).
        """
        self.device = key_states.device
        self.batch_size, self.kv_heads = key_states.shape[:2]
        self.value_head_dim = value_states.shape[-1]
        self.key_head_dim = key_states.shape[-1]

        self.keys = torch.zeros(
            (self.batch_size, self.kv_heads, self.max_cache_len, self.key_head_dim),
            dtype=key_states.dtype,
            device=self.device,
        )
        self.values = torch.zeros(
            (self.batch_size, self.kv_heads, self.max_cache_len, self.value_head_dim),
            dtype=value_states.dtype,
            device=self.device,
        )
        self.cumulative_length = self.cumulative_length.to(self.device)
        # Note: `mark_static_address` is used to tag the tensors as a fixed data pointer, preventing compiled graph
        # breaks or cudagraph skips due to inplace mutations when updating the cache. However, it is not supported when
        # tracing the graph, so we skip it in this case. As prefill should never be compiled, this is not an issue and it
        # will still be run (except when users compile prefill explicitly, but this should be avoided!)
        # Without this, we cannot use cudagraphs!!
        if not is_torchdynamo_compiling():
            torch._dynamo.mark_static_address(self.keys)
            torch._dynamo.mark_static_address(self.values)
            torch._dynamo.mark_static_address(self.cumulative_length)

        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        # Create a tensor to slice the static kv at the correct indices
        kv_length = key_states.shape[-2]
        positions = torch.arange(kv_length, device=self.device) + self.cumulative_length
        # Note that has to be performed in-place, as we have a static address that we need to keep
        self.cumulative_length.add_(kv_length)

        # Update the cache
        try:
            self.keys.index_copy_(2, positions, key_states)
            self.values.index_copy_(2, positions, value_states)
        except NotImplementedError:
            # Fallback for devices like MPS where index_copy_ might not be supported.
            self.keys[:, :, positions] = key_states
            self.values[:, :, positions] = value_states

        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        kv_offset = 0
        kv_length = self.max_cache_len
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        """Return the maximum cache shape of the cache"""
        return self.max_cache_len

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        if tokens_to_remove > 0:
            raise RuntimeError(
                "Static layers can only be cropped by passing a negative int, to specify how many tokens to remove"
            )
        # Note that we do not touch the actual `keys` and `values` tensors, we simply take care of updating `cumulative_length` so that
        # the next `update` will overwrite the stale states
        # Note that has to be performed in-place, as we have a static address that we need to keep
        self.cumulative_length.sub_(abs(tokens_to_remove))


class StaticSlidingWindowLayer(StaticLayer):
    """
    A static cache layer that stores the key and value states as static tensors of shape
    `[batch_size, kv_heads, min(max_cache_len, sliding_window), head_dim]`. It lazily allocates its full backing
    tensors, and then mutates them in-place. Built for `torch.compile` support.

    Args:
        max_cache_len (`int`):
            Maximum number of tokens that can be stored, used for tensor preallocation.
        sliding_window (`int`):
            The size of the sliding window.
    """

    is_sliding = True

    def __init__(self, max_cache_len: int, sliding_window: int, **kwargs):
        effective_max_cache_len = min(sliding_window, max_cache_len)
        super().__init__(max_cache_len=effective_max_cache_len)
        # Here, to avoid data-dependent control flows, we also need to use a python int to keep track of the cumulative length
        self.cumulative_length_int = 0
        # This needs to be checked dynamically, as it's only True if we never go beyond the window
        self._is_croppable = max_cache_len <= sliding_window

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = key_states.shape[-2]
        current_length = self.cumulative_length_int
        is_full = current_length >= self.max_cache_len
        # Update it now that we saved the value above
        self.cumulative_length_int += kv_length

        if is_full:
            # In general, we should use a much simpler `cat` here as well, independently of the states size. However,
            # dynamo is currently bugged when doing it - see https://github.com/pytorch/pytorch/issues/159855 for more details
            if key_states.shape[-2] == 1:
                # Roll all values to the left by 1 position
                new_keys = self.keys.roll(-1, dims=-2)
                new_values = self.values.roll(-1, dims=-2)
                # Overwrite the last position with new states
                # (note: very important to use a tensor to index here, see https://github.com/pytorch/pytorch/issues/159855)
                index = torch.tensor([-1], dtype=int, device=self.device)
                new_keys[:, :, index] = key_states
                new_values[:, :, index] = value_states

                # Copy back into `self` (do not just assign again) in order to keep the static dynamo address
                self.keys.copy_(new_keys)
                self.values.copy_(new_values)

                # Very important to return the `self` tensors here, as they have the static dynamo address
                return self.keys, self.values
            # Already full but using more than 1 new token (e.g. prefill caching, chat continuation, etc...)
            else:
                full_key_states = torch.cat((self.keys[:, :, 1:, :], key_states), dim=-2)
                full_value_states = torch.cat((self.values[:, :, 1:, :], value_states), dim=-2)
        # Not yet full, but becoming full on this update
        elif current_length + kv_length > self.max_cache_len:
            # Fast prefill path, no need to cat() in this case, as the cache is currently empty
            if current_length == 0:
                full_key_states = key_states
                full_value_states = value_states
            else:
                full_key_states = torch.cat((self.keys[:, :, :current_length, :], key_states), dim=-2)
                full_value_states = torch.cat((self.values[:, :, :current_length, :], value_states), dim=-2)
        else:
            # Note: very important to use the tensor version of the cumulative length here, as otherwise cudagraphs
            # (triggered by mode="reduced_overhead") will lead to random crashes, as the int would be overwritten
            positions = torch.arange(kv_length, device=self.device) + self.cumulative_length
            try:
                self.keys.index_copy_(2, positions, key_states)
                self.values.index_copy_(2, positions, value_states)
            except NotImplementedError:
                self.keys[:, :, positions] = key_states
                self.values[:, :, positions] = value_states

            # Update the tensor version of the length in-place (we don't need to update it if we are already outside
            # of this branch, as we don't need the tensor anymore)
            self.cumulative_length.add_(kv_length)

            # Very important to return the `self` tensors here, as they have the static dynamo address
            return self.keys, self.values

        # We only cache the last `sliding_window` tokens
        self.keys.copy_(full_key_states[:, :, -self.max_cache_len :, :])
        self.values.copy_(full_value_states[:, :, -self.max_cache_len :, :])
        # we should return the whole states instead of `self.keys/values` here, as otherwise we lose some context
        return full_key_states, full_value_states

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        sliding_window = self.max_cache_len
        is_full = self.cumulative_length_int >= self.max_cache_len

        kv_offset = max(self.cumulative_length_int - sliding_window + 1, 0)
        # The cache is already full
        if is_full:
            kv_length = sliding_window + query_length - 1
        # Not yet full, but becoming full on this update
        elif self.cumulative_length_int + query_length > sliding_window:
            kv_length = self.cumulative_length_int + query_length
        # Here the Cache is still smaller than the local size, but we return the local size as it's static
        else:
            kv_length = sliding_window

        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length_int

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        # Note that this is only correct as long as we never went beyond the window, which `is_croppable` guarantees - otherwise the
        # evicted states cannot be recovered
        super().crop(tokens_to_remove)
        self.cumulative_length_int -= abs(tokens_to_remove)

    def reset(self):
        super().reset()
        self.cumulative_length_int = 0

    @property
    def is_croppable(self) -> bool:
        """Whether `crop` can put this layer back as it was."""
        # Note: since LinearAttention layers have this as a `property`, we also need to access it as a `property` here for mixed classes
        # such as `LinearAttnAndStaticSlidingWindowAttnLayer`, otherwise they complain if we try to set `self.is_croppable` directly
        # in the `__init__`
        return self._is_croppable


class StaticCompressedLayer(StaticLayer):
    """
    Static KV cache with compressed state streams. Note that a state is not necessarily only the key but
    also anything needed to compress the groups afterwards, e.g. qwen4's RoPE cos/sin, glm 5 next's gates, etc.

    Each stream can have compressed states, and the remaining tail. On subsequent updates, the tail can become
    new groups and we store the new tail.

    Unlike the dynamic cache, compressed states and tails are allocated once and updated in-place to preserve
    their storage addresses.

    Example with capacity=128 and group_size=4:
        Compressed capacity: 32
        Tail capacity:       4

    With overlap_groups=1 (dsv4):
        Tail capacity:       8

    Note that incomplete pools and unoccupied entries will not be selected at the end.
    """

    rollback = RollbackTraits(record_history=True, capture_safe=False, compressed=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compressed_states = {}
        self.compression_tails = {}
        self.record_past = False
        self.compression_history = defaultdict(list)

    def activate_past_recording(self, **kwargs):
        """Retain raw compression candidates until the next crop."""
        self.record_past = True

    @property
    def is_compileable(self) -> bool:
        # TODO: We should change defaults to non cuda graph and add another flag to indicate cuda graph compatibility
        return not self.record_past

    def update_compressed_states(
        self,
        states: torch.Tensor,
        attention_mask: torch.Tensor,
        query_length: int,
        group_size: int = 1,
        name: str = "indexer",
        tail: torch.Tensor | None = None,
        groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Store compressed candidates after the previously completed groups and retain the new tail.

        Example with max_cache_len=16 and group_size=4:
            Previous states: [pool(ABCD), pool(EF00), 0, 0]
            New candidates:  [pool(EFGH)]
            Updated states:  [pool(ABCD), pool(EFGH), 0, 0]
            New tail:        [I, 0, 0, 0]

        Both compressed states and tails are updated in-place once initialized to preserve static addresses.
        If no tail is provided, the previous tail is left unchanged.
        When recording the past, `groups` contains the raw candidates before pooling.
        """

        if self.record_past and tail is not None:
            counts = attention_mask[:, -(query_length + 1) :].clone()
            raw_groups = torch.cat((groups, tail[:, None]), dim=1)
            self.compression_history[name].append((group_size, counts, raw_groups))

        if tail is not None:
            if name not in self.compression_tails:
                self.compression_tails[name] = tail

                if not is_torchdynamo_compiling():
                    torch._dynamo.mark_static_address(tail)
            else:
                self.compression_tails[name].copy_(tail)

        compressed = self.compressed_states.get(name)

        if compressed is None:
            capacity = (attention_mask.shape[1] + group_size - 2) // group_size

            # Pre-allocate storage for next groups
            compressed = states.new_zeros(states.shape[0], capacity, states.shape[-1])
            self.compressed_states[name] = compressed
            self.device = states.device

            if not is_torchdynamo_compiling():
                torch._dynamo.mark_static_address(compressed)

        past_groups = attention_mask[:, -(query_length + 1) : -query_length] // group_size

        batch_indices = torch.arange(states.shape[0], device=states.device)[:, None]
        group_indices = past_groups + torch.arange(states.shape[1], device=states.device)

        compressed[batch_indices, group_indices] = states

        return compressed

    def crop(self, tokens_to_remove: int) -> None:
        """Roll back speculative tokens and restore the incomplete group."""
        if tokens_to_remove >= 0:
            super().crop(tokens_to_remove)
            self.compression_history.clear()
            return

        # Streams without a tail do not need to be restored, as stale states
        # are masked out and overwritten on the next update.
        for name in self.compression_tails:
            # Find the forward containing the accepted boundary.
            remaining = -tokens_to_remove
            for group_size, counts, raw_groups in reversed(self.compression_history[name]):
                if remaining < counts.shape[1]:
                    break
                remaining -= counts.shape[1] - 1
            else:
                raise RuntimeError("Cannot crop compressed states beyond the recorded history.")

            accepted_counts = counts[:, -remaining - 1]
            group_indices = accepted_counts // group_size - counts[:, 0] // group_size
            batch_indices = torch.arange(counts.shape[0], device=counts.device)
            tail = raw_groups[batch_indices, group_indices]

            # Preserve overlapping history and clear rejected tokens.
            slots = torch.arange(group_size - tail.shape[1], group_size, device=tail.device)
            rejected = slots >= (accepted_counts % group_size)[:, None]
            self.compression_tails[name].copy_(tail.masked_fill(rejected[..., None], 0))

        super().crop(tokens_to_remove)
        self.compression_history.clear()

    def reset(self):
        super().reset()
        self.compression_history.clear()

        for stream in (self.compressed_states, self.compression_tails):
            for tensor in stream.values():
                tensor.zero_()

    def reorder_cache(self, beam_idx):
        if self.is_initialized:
            self.keys.copy_(self.keys.index_select(0, beam_idx.to(self.keys.device)))
            self.values.copy_(self.values.index_select(0, beam_idx.to(self.values.device)))

        for stream in (self.compressed_states, self.compression_tails):
            for tensor in stream.values():
                tensor.copy_(tensor.index_select(0, beam_idx.to(tensor.device)))
        _transform_compression_history(self.compression_history, lambda t: t.index_select(0, beam_idx.to(t.device)))


# Compression and sliding-window methods compose through cooperative super() calls
class StaticSlidingWindowCompressedLayer(StaticCompressedLayer, StaticSlidingWindowLayer):
    """Fixed-capacity sliding KV and full-context compressed streams."""

    def __init__(self, max_cache_len, **kwargs):
        super().__init__(max_cache_len=max_cache_len, **kwargs)
        self._is_croppable = True  # Override SWA flag
        self.max_compression_len = max_cache_len
        self.keys_history = []
        self.values_history = []

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.record_past:
            # Keep the initial window and all subsequent states until crop
            if not self.keys_history and self.is_initialized:
                length = min(self.get_seq_length(), self.max_cache_len)
                self.keys_history.append(self.keys[..., :length, :].clone())
                self.values_history.append(self.values[..., :length, :].clone())

            self.keys_history.append(key_states.clone())
            self.values_history.append(value_states.clone())

        return super().update(key_states, value_states, *args, **kwargs)

    def crop(self, tokens_to_remove: int) -> None:
        """Roll back speculative tokens and restore the sliding window."""
        length = self.get_seq_length()
        kv_length = min(length + tokens_to_remove, self.max_cache_len)

        if tokens_to_remove < 0 and length > self.max_cache_len and kv_length > 0:
            start = tokens_to_remove - kv_length
            if sum(keys.shape[-2] for keys in self.keys_history) < -start:
                raise RuntimeError("Cannot crop sliding window states beyond the recorded history.")

            keys = torch.cat(self.keys_history, dim=-2)
            values = torch.cat(self.values_history, dim=-2)

            self.keys[..., :kv_length, :].copy_(keys[..., start:tokens_to_remove, :])
            self.values[..., :kv_length, :].copy_(values[..., start:tokens_to_remove, :])

        super().crop(tokens_to_remove)

        # Restore the tensor write offset if we cropped below the window
        self.cumulative_length.fill_(self.get_seq_length())
        self.keys_history.clear()
        self.values_history.clear()

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        for history in (self.keys_history, self.values_history):
            for i, tensor in enumerate(history):
                history[i] = tensor.index_select(0, beam_idx.to(tensor.device))

    def reset(self):
        super().reset()
        self.keys_history.clear()
        self.values_history.clear()


class BaseQuantizedLayer(DynamicLayer):
    """
    Base class for the cache layers that store their key and value states in a quantized form, in
    `_quantized_keys` and `_quantized_values`. Their layout is left to the backend, so the sequence length is
    tracked separately, in `cumulative_length`.
    """

    is_croppable = False

    def __init__(self):
        super().__init__()
        self.cumulative_length = 0
        self._quantized_keys = self._quantized_values = None

    @abstractmethod
    def _quantize(self, tensor): ...

    @abstractmethod
    def _dequantize(self, q_tensor): ...

    def reset(self) -> None:
        """Resets the cache values while preserving the objects."""
        super().reset()
        # The quantized states are dropped instead of zeroed, so that the next `update` quantizes from scratch
        self._quantized_keys = self._quantized_values = None

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return self.cumulative_length


class QuantizedLayer(BaseQuantizedLayer):
    """
    A quantized layer similar to what is described in the [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache paper](https://huggingface.co/papers/2402.02750).
    It allows the model to generate longer sequence length without allocating too much memory for the key and value caches by
    applying quantization.

    The cache has two types of storage, one for original precision and one for the quantized cache. A `residual length`
    is set as a maximum capacity for the original precision cache. When the length goes beyond maximum capacity, the original
    precision cache is discarded and moved into the quantized cache. The quantization is done per-channel with a set `q_group_size`
    for both Keys and Values, in contrast to what was described in the paper.

    Note that a beam reordering is only applied to the quantized states on the next `update`, so they may be left in a
    stale batch order in between, see `reorder_cache`.

    What is shared here is the residual window, not the grouping itself: a backend whose quantized states can be
    appended to, as FP8 does, has no use for it and subclasses `BaseQuantizedLayer` directly instead.
    """

    def __init__(
        self,
        nbits: int = 4,
        axis_key: int = 0,
        axis_value: int = 0,
        q_group_size: int = 64,
        residual_length: int = 128,
    ):
        super().__init__()
        self.nbits = nbits
        self.axis_key = axis_key
        self.axis_value = axis_value
        self.q_group_size = q_group_size
        self.residual_length = residual_length
        # Beam reordering of the quantized states is deferred until the next `update`, see `reorder_cache`
        self._pending_beam_idx = None

    @abstractmethod
    def _quantize(self, tensor, axis): ...

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        self.cumulative_length += key_states.shape[-2]

        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self._quantized_keys = self._quantize(key_states.contiguous(), axis=self.axis_key)
            self._quantized_values = self._quantize(value_states.contiguous(), axis=self.axis_value)
            return key_states, value_states

        dequant_keys = self._dequantize(self._quantized_keys)
        dequant_values = self._dequantize(self._quantized_values)
        # Beam idx reordering is deferred to here, to avoid a lossy round trip around quantization
        dequant_keys, dequant_values = self._apply_pending_reorder(dequant_keys, dequant_values)

        keys_to_return = torch.cat([dequant_keys, self.keys, key_states], dim=-2)
        values_to_return = torch.cat([dequant_values, self.values, value_states], dim=-2)
        residual_length = self.keys.shape[-2] if self.keys.dim() == 4 else 0
        if residual_length + key_states.shape[-2] >= self.residual_length:
            self._quantized_keys = self._quantize(keys_to_return.contiguous(), axis=self.axis_key)
            self._quantized_values = self._quantize(values_to_return.contiguous(), axis=self.axis_value)
            self.keys = torch.tensor([], dtype=key_states.dtype, device=key_states.device)
            self.values = torch.tensor([], dtype=key_states.dtype, device=key_states.device)
            # The reordering is now baked into the quantized states
            self._pending_beam_idx = None
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)

        return keys_to_return, values_to_return

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorders this layer's cache for beam search."""
        if not self.is_initialized:
            return

        # Deferred to the next `update`, which dequantizes the states anyway. It is cloned as `beam_idx` belongs to
        # the caller, and composed with any pending one to cover several reorders in a row.
        beam_idx = beam_idx.to(self.device)
        self._pending_beam_idx = (
            beam_idx.clone() if self._pending_beam_idx is None else self._pending_beam_idx.index_select(0, beam_idx)
        )

        # Optional, as the residual cache is emptied whenever it is flushed into the quantized states
        if self.keys.numel() > 0:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = self.values.index_select(0, beam_idx.to(self.values.device))

    def _apply_pending_reorder(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Applies the reordering deferred by `reorder_cache` to freshly dequantized states."""
        if self._pending_beam_idx is None:
            return keys, values
        beam_idx = self._pending_beam_idx.to(keys.device)
        return keys.index_select(0, beam_idx), values.index_select(0, beam_idx)

    def reset(self) -> None:
        """Resets the cache values while preserving the objects."""
        super().reset()
        self._pending_beam_idx = None


class QuantoQuantizedLayer(QuantizedLayer):
    def __init__(
        self,
        nbits: int = 4,
        axis_key: int = 0,
        axis_value: int = 0,
        q_group_size: int = 64,
        residual_length: int = 128,
    ):
        super().__init__(
            nbits=nbits,
            axis_key=axis_key,
            axis_value=axis_value,
            q_group_size=q_group_size,
            residual_length=residual_length,
        )

        # We need to import quanto here to avoid circular imports due to optimum/quanto/models/transformers_models.py
        if not is_optimum_quanto_available():
            raise ImportError(
                "You need to install optimum-quanto in order to use KV cache quantization with optimum-quanto "
                "backend. Please install it via  with `pip install optimum-quanto`"
            )
        elif is_quanto_greater("0.2.5", accept_dev=True):
            from optimum.quanto import MaxOptimizer, qint2, qint4
        else:
            raise ImportError(
                "You need optimum-quanto package version to be greater or equal than 0.2.5 to use `QuantoQuantizedLayer`. "
            )

        if self.nbits not in [2, 4]:
            raise ValueError(f"`nbits` for `quanto` backend has to be one of [`2`, `4`] but got {self.nbits}")

        if self.axis_key not in [0, -1]:
            raise ValueError(f"`axis_key` for `quanto` backend has to be one of [`0`, `-1`] but got {self.axis_key}")

        if self.axis_value not in [0, -1]:
            raise ValueError(
                f"`axis_value` for `quanto` backend has to be one of [`0`, `-1`] but got {self.axis_value}"
            )

        self.qtype = qint4 if self.nbits == 4 else qint2
        self.optimizer = MaxOptimizer()  # hardcode as it's the only one for per-channel quantization

    def _quantize(self, tensor, axis):
        from optimum.quanto import quantize_weight

        scale, zeropoint = self.optimizer(tensor, self.qtype, axis, self.q_group_size)
        qtensor = quantize_weight(tensor, self.qtype, axis, scale, zeropoint, self.q_group_size)
        return qtensor

    def _dequantize(self, qtensor):
        return qtensor.dequantize()


class HQQQuantizedLayer(QuantizedLayer):
    def __init__(
        self,
        nbits: int = 4,
        axis_key: int = 0,
        axis_value: int = 0,
        q_group_size: int = 64,
        residual_length: int = 128,
    ):
        super().__init__(
            nbits=nbits,
            axis_key=axis_key,
            axis_value=axis_value,
            q_group_size=q_group_size,
            residual_length=residual_length,
        )

        if not is_hqq_available():
            raise ImportError(
                "You need to install `HQQ` in order to use KV cache quantization with HQQ backend. "
                "Please install it via  with `pip install hqq`"
            )

        if self.nbits not in [1, 2, 3, 4, 8]:
            raise ValueError(
                f"`nbits` for `HQQ` backend has to be one of [`1`, `2`, `3`, `4`, `8`] but got {self.nbits}"
            )

        if self.axis_key not in [0, 1]:
            raise ValueError(f"`axis_key` for `HQQ` backend has to be one of [`0`, `1`] but got {self.axis_key}")

        if self.axis_value not in [0, 1]:
            raise ValueError(f"`axis_value` for `HQQ` backend has to be one of [`0`, `1`] but got {self.axis_value}")

        from hqq.core.quantize import Quantizer

        self.quantizer = Quantizer

    def _quantize(self, tensor, axis):
        qtensor, meta = self.quantizer.quantize(
            tensor,
            axis=axis,
            device=self.keys.device,
            compute_dtype=self.keys.dtype,
            nbits=self.nbits,
            group_size=self.q_group_size,
        )
        meta["compute_dtype"] = self.keys.dtype
        self.quantizer.cuda(qtensor, meta=meta, device=self.keys.device)  # Move to device and cast to dtype
        meta["scale"] = meta["scale"].to(qtensor.device)
        meta["zero"] = meta["zero"].to(qtensor.device)
        return qtensor, meta

    def _dequantize(self, qtensor):
        quant_tensor, meta = qtensor
        tensor = self.quantizer.dequantize(quant_tensor, meta)
        return tensor


class Fp8QuantizedLayer(BaseQuantizedLayer):
    """
    A quantized layer storing the key and value states in 8-bit floating point. The per-tensor scale is frozen
    after the first `update`, so new states are appended as-is: no residual cache, no re-quantization.

    A finer-grained variant belongs here rather than under `QuantizedLayer`, as grouping along the head
    dimension keeps states appendable and only turns the stored scale into a tensor.
    """

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        self._quantized_keys = self._quantize(key_states)
        self._quantized_values = self._quantize(value_states)

    def _quantize(self, tensor, scale=None):
        """Quantize `tensor` to FP8, calibrating the scale on its amplitude if it is not provided."""
        if scale is None:
            # `clamp` guards against an all-zeros tensor, which would give a null scale
            scale = (tensor.abs().amax().float() / self.fp8_max).clamp(min=torch.finfo(torch.float32).tiny)
        return (tensor.float() / scale).to(self.fp8_dtype), scale

    def _dequantize(self, qtensor):
        quant_tensor, scale = qtensor
        return (quant_tensor.float() * scale).to(self.keys.dtype)

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        self.cumulative_length += key_states.shape[-2]

        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            return key_states, value_states

        quantized_keys, key_scale = self._quantized_keys
        quantized_values, value_scale = self._quantized_values
        new_keys, _ = self._quantize(key_states, scale=key_scale)
        new_values, _ = self._quantize(value_states, scale=value_scale)
        self._quantized_keys = (torch.cat([quantized_keys, new_keys], dim=-2), key_scale)
        self._quantized_values = (torch.cat([quantized_values, new_values], dim=-2), value_scale)

        keys_to_return = self._dequantize(self._quantized_keys)
        values_to_return = self._dequantize(self._quantized_values)
        return keys_to_return, values_to_return

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.is_initialized:
            keys, _ = self._quantized_keys
            rows = torch.arange(keys.size(0), device=keys.device).repeat_interleave(repeats)
            self.reorder_cache(rows)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorders the cache for beam search. The per-tensor scale lets the FP8 states be reordered as-is."""
        if not self.is_initialized:
            return

        quantized_keys, key_scale = self._quantized_keys
        quantized_values, value_scale = self._quantized_values
        beam_idx = beam_idx.to(quantized_keys.device)
        self._quantized_keys = (quantized_keys.index_select(0, beam_idx), key_scale)
        self._quantized_values = (quantized_values.index_select(0, beam_idx), value_scale)


class LinearAttnCacheLayerMixin(ABC):
    """Base, abstract class for a linear attention single layer's cache."""

    rollback = RollbackTraits(record_history=True, capture_safe=False, recurrent=True)

    is_croppable = True
    # Linear attention layers track their own conv/recurrent states; they don't use the key/value early-init path.
    supports_early_init = False

    def __init__(self, number_of_states: int = 1, **kwargs):
        self.number_of_states = number_of_states
        # We allow to have an arbitrary number of cached states inside a single layer
        self.conv_states: dict[int, torch.Tensor | None] = dict.fromkeys(range(number_of_states))
        self.recurrent_states: dict[int, torch.Tensor | None] = dict.fromkeys(range(number_of_states))
        self.is_conv_states_initialized = dict.fromkeys(range(number_of_states), False)
        self.is_recurrent_states_initialized = dict.fromkeys(range(number_of_states), False)
        self.has_previous_state = dict.fromkeys(range(number_of_states), False)
        self.conv_kernel_size = dict.fromkeys(range(number_of_states))
        # We name it differently than attention cache so that hybrid linear+full attention layers do not collide on it
        self.cumulative_length_linear = torch.tensor(0, dtype=int)
        self.device = None
        self.dtype = None
        self.recurrent_states_to_keep = 0
        self.recurrent_states_history = {}
        self.record_past = False

    def __repr__(self):
        return f"{self.__class__.__name__}"

    @abstractmethod
    def lazy_initialization(
        self,
        conv_states: torch.Tensor | None = None,
        recurrent_states: torch.Tensor | None = None,
        state_idx: int = 0,
    ) -> None: ...

    @abstractmethod
    def update_conv_state(self, conv_states: torch.Tensor, state_idx: int = 0) -> torch.Tensor: ...

    @abstractmethod
    def update_recurrent_state(self, recurrent_states: torch.Tensor, state_idx: int = 0) -> torch.Tensor: ...

    def offload(self):
        """Offload this layer's data to CPU device."""
        for i in range(self.number_of_states):
            if self.is_conv_states_initialized[i]:
                self.conv_states[i] = self.conv_states[i].to("cpu", non_blocking=True)
            if self.is_recurrent_states_initialized[i]:
                self.recurrent_states[i] = self.recurrent_states[i].to("cpu", non_blocking=True)

    def prefetch(self):
        """In case of layer offloading, this allows to move the data back to the layer's device ahead of time."""
        for i in range(self.number_of_states):
            if self.is_conv_states_initialized[i] and self.conv_states[i].device != self.device:
                self.conv_states[i] = self.conv_states[i].to(self.device, non_blocking=True)
            if self.is_recurrent_states_initialized[i] and self.recurrent_states[i].device != self.device:
                self.recurrent_states[i] = self.recurrent_states[i].to(self.device, non_blocking=True)

    def reset(self) -> None:
        """Resets the cache values while preserving the objects"""
        self.cumulative_length_linear.zero_()
        for i in range(self.number_of_states):
            if self.is_conv_states_initialized[i]:
                self.conv_states[i].zero_()
            if self.is_recurrent_states_initialized[i]:
                self.recurrent_states[i].zero_()
            self.has_previous_state[i] = False

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        def select(state):
            return state.index_select(0, beam_idx.to(state.device))

        for i in range(self.number_of_states):
            if self.is_conv_states_initialized[i]:
                self.conv_states[i] = select(self.conv_states[i])
            if self.is_recurrent_states_initialized[i]:
                self.recurrent_states[i] = select(self.recurrent_states[i])
            if self.record_past:
                self.recurrent_states_history[i] = [select(state) for state in self.recurrent_states_history[i]]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        # Hybrid layers also reorder their attention keys and values.
        self.reorder_cache(indices)

    def batch_repeat_interleave(self, repeats: int) -> None:
        for state in (*self.conv_states.values(), *self.recurrent_states.values(), getattr(self, "keys", None)):
            if state is not None and state.ndim > 1:
                rows = torch.arange(state.size(0), device=state.device)
                self.reorder_cache(rows.repeat_interleave(repeats))
                return

    @property
    def is_compileable(self) -> bool:
        """
        All shapes are static by essence in a LinearAttention layer, so it is compilable. The exception is when we record the past to
        be able to `crop` later: the conv states then grow, and they are assigned instead of copied in place, so they lose their
        static address and may alias a cudagraph output.
        """
        # TODO: We should change defaults to non cuda graph and add another flag to indicate cuda graph compatibility
        return not self.record_past

    def activate_past_recording(self, recurrent_states_to_keep: int = 0):
        """
        Calling this function will activate past state recording, meaning that a call to `update_conv_states` will
        wait for a call to `crop` before restricting the size of the `conv_states` to `conv_kernel_size`, to be able
        to retrieve previous full states.
        If `recurrent_states_to_keep` is provided, the recurrent states for the last `recurrent_states_to_keep` steps will be recorded.
        """
        self.record_past = True
        self.recurrent_states_to_keep = recurrent_states_to_keep
        self.recurrent_states_history = {i: [] for i in range(self.number_of_states)}

    def crop(self, tokens_to_remove: int):
        """
        Remove `tokens_to_remove` tokens from the current cache layer. This will also restrict the size of the cached states back to their
        minimal working size, i.e. `conv_kernel_size`. This means that `crop(0)` will not necessarily always be a no-op, as it may
        still remove useless states (i.e. states that are not needed for the next `forward`).
        """
        if not self.record_past:
            raise RuntimeError(
                "`crop` was called, but the current layer does not track past states. Call `activate_past_recording` before "
                "`crop` to be able to rollback the cache."
            )
        if tokens_to_remove > 0:
            raise RuntimeError(
                "Linear attention layers can only be cropped by passing a negative int, to specify how many tokens to remove"
            )
        tokens_to_remove = abs(tokens_to_remove)
        # Update the length
        self.cumulative_length_linear.sub_(tokens_to_remove)
        for i in range(self.number_of_states):
            if self.is_conv_states_initialized[i]:
                # In this case, simply restrict the size of the conv_states back to `conv_kernel_size` without cropping
                if tokens_to_remove == 0:
                    self.conv_states[i] = self.conv_states[i][..., -self.conv_kernel_size[i] :]
                # This both crops the last `tokens_to_remove`, as well as resizes the conv states to `conv_kernel_size` as we never
                # need more for the next forward
                else:
                    self.conv_states[i] = self.conv_states[i][
                        ..., -tokens_to_remove - self.conv_kernel_size[i] : -tokens_to_remove
                    ]

            # Reassign the recurrent states (if they exist, as recurrent state is optional)
            if tokens_to_remove != 0 and self.is_recurrent_states_initialized[i]:
                self.recurrent_states[i] = self.recurrent_states_history[i][-tokens_to_remove]
            # Drop all the history
            if self.is_recurrent_states_initialized[i]:
                self.recurrent_states_history[i] = []

    def get_max_length(self) -> int:
        # LinearAttention layer have no sequence length dimension, so simply return -1 here
        return -1

    def get_seq_length(self) -> int:
        return self.cumulative_length_linear

    def increase_count(self, state_idx: int):
        """
        Since the conv states are sometimes updated in-place without any call to the cache, we need this helper to keep the token
        count correct.
        """
        if state_idx == 0:
            self.cumulative_length_linear.add_(1)


class LinearAttnLayer(LinearAttnCacheLayerMixin):
    def lazy_initialization(
        self,
        conv_states: torch.Tensor | None = None,
        recurrent_states: torch.Tensor | list[torch.Tensor] | None = None,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
    ) -> None:
        if conv_states is not None:
            if self.device is None:
                self.dtype, self.device = conv_states.dtype, conv_states.device
            if state_idx == 0:
                # Move to the same device
                self.cumulative_length_linear = self.cumulative_length_linear.to(self.device)
                if not is_torchdynamo_compiling():
                    torch._dynamo.mark_static_address(self.cumulative_length_linear)
            # Even if prefill is larger/shorter than the conv_size, the tensor is usually either padded or truncated, except if
            # self.record_past is true and conv_kernel_size is provided explicitly
            conv_kernel_size = conv_states.shape[-1] if conv_kernel_size is None else conv_kernel_size
            self.conv_kernel_size[state_idx] = conv_kernel_size
            # The shape is always static, so we init as such
            self.conv_states[state_idx] = torch.zeros(
                (*conv_states.shape[:-1], conv_kernel_size),
                dtype=conv_states.dtype,
                device=conv_states.device,
            )
            # Mark as static address to be able to use cudagraphs
            if not is_torchdynamo_compiling() and not self.record_past:
                torch._dynamo.mark_static_address(self.conv_states[state_idx])
            self.is_conv_states_initialized[state_idx] = True

        if recurrent_states is not None:
            # The shape is always static, so we init as such
            self.recurrent_states[state_idx] = torch.zeros_like(
                recurrent_states if isinstance(recurrent_states, torch.Tensor) else recurrent_states[0]
            )
            # Mark as static address to be able to use cudagraphs
            if not is_torchdynamo_compiling():
                torch._dynamo.mark_static_address(self.recurrent_states[state_idx])
            self.is_recurrent_states_initialized[state_idx] = True

    def update_conv_state(
        self, conv_states: torch.Tensor, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs
    ) -> torch.Tensor:
        """
        Update the linear attention cache in-place, and return the necessary conv states.

        Args:
            conv_states (`torch.Tensor`): The new conv states to cache.

        Returns:
            `torch.Tensor`: The updated conv states.
        """
        # Lazy initialization
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size)

        # Add the current sequence length
        if state_idx == 0:
            self.cumulative_length_linear.add_(conv_states.shape[-1])

        # This is prefill, simply pad the conv_states if necessary
        if not self.has_previous_state[state_idx]:
            full_conv_states = conv_states
            self.has_previous_state[state_idx] = True
            # In this case, need to pad it to fit the conv_kernel_size
            if not self.record_past and full_conv_states.shape[-1] < self.conv_kernel_size[state_idx]:
                padding_length = self.conv_kernel_size[state_idx] - full_conv_states.shape[-1]
                full_conv_states = torch.nn.functional.pad(full_conv_states, (padding_length, 0), value=0)
        # We need to return the concatenation of the current state and the full new one so that the causal conv can see the
        # correct left context - however we usually cache only the last part
        else:
            full_conv_states = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)

        # Usually, keep only the last `conv_kernel_size` tokens
        if not self.record_past:
            # Copy instead of assigning to keep the static address
            self.conv_states[state_idx].copy_(full_conv_states[..., -self.conv_kernel_size[state_idx] :])
        # If we need to record the past, keep the full states for now to be able to rollback later
        else:
            self.conv_states[state_idx] = full_conv_states

        # Return full states no matter what
        return full_conv_states

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor | list[torch.Tensor], state_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        """
        Update the linear attention cache in-place, and return the necessary recurrent states.

        Args:
            recurrent_states (`torch.Tensor` or `list[torch.Tensor]`): If a single Tensor, the last recurrent state to cache.
            If a list of torch.Tensor, corresponds to the last `N = len(recurrent_states)` recurrent states during a `forward`
            with several tokens (usually prefill), to be able to correctly `crop` this layer later on.

        Returns:
            `torch.Tensor`: The updated last recurrent states.
        """
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)

        # It can either be a Tensor or a list, independently of `record_past`
        history, last_state = [], recurrent_states
        if not isinstance(recurrent_states, torch.Tensor):
            history, last_state = recurrent_states[:-1], recurrent_states[-1]

        # In this case, save the history
        if self.record_past:
            # In the history, we keep the current one + the new one, otherwise we cannot roll back all the tokens if needed
            # Note that we need to clone since the recurrent state will be updated in-place
            history = [self.recurrent_states[state_idx].clone()] + history
            # Note that we extend instead of assigning, as some assisted decoding methods may call several `forward` in a row before `crop`
            self.recurrent_states_history[state_idx].extend(history)

        # Note that we copy instead of assigning, to preserve the static address for cudagraphs
        self.recurrent_states[state_idx].copy_(last_state)
        return self.recurrent_states[state_idx]


class LinearAttnAndFullAttnLayer(LinearAttnLayer, DynamicLayer):
    # The dynamic Attention part makes it non-compilable
    is_compileable = False

    def __init__(self, number_of_states: int = 1, **kwargs):
        DynamicLayer.__init__(self)
        LinearAttnLayer.__init__(self, number_of_states=number_of_states)

    def lazy_initialization(self, *args, **kwargs) -> None:
        # When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
        if len(args) == 2 and len(kwargs) == 0:
            DynamicLayer.lazy_initialization(self, *args)
        # Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
        # always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
        if len(args) == 0 and len(kwargs) in (1, 2, 3):
            LinearAttnLayer.lazy_initialization(self, **kwargs)

    def offload(self):
        DynamicLayer.offload(self)
        LinearAttnLayer.offload(self)

    def prefetch(self):
        DynamicLayer.prefetch(self)
        LinearAttnLayer.prefetch(self)

    def reset(self) -> None:
        LinearAttnLayer.reset(self)
        DynamicLayer.reset(self)

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        LinearAttnLayer.reorder_cache(self, beam_idx)
        DynamicLayer.reorder_cache(self, beam_idx)

    def crop(self, tokens_to_remove: int) -> None:
        LinearAttnLayer.crop(self, tokens_to_remove)
        DynamicLayer.crop(self, tokens_to_remove)

    def get_seq_length(self) -> int:
        return DynamicLayer.get_seq_length(self)


class LinearAttnAndSlidingWindowAttnLayer(LinearAttnLayer, DynamicSlidingWindowLayer):
    # The dynamic sliding attention part makes it non-compilable
    is_compileable = False

    def __init__(self, sliding_window: int, number_of_states: int = 1, **kwargs):
        DynamicSlidingWindowLayer.__init__(self, sliding_window=sliding_window)
        LinearAttnLayer.__init__(self, number_of_states=number_of_states)

    def lazy_initialization(self, *args, **kwargs) -> None:
        # When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
        if len(args) == 2 and len(kwargs) == 0:
            DynamicSlidingWindowLayer.lazy_initialization(self, *args)
        # Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
        # always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
        if len(args) == 0 and len(kwargs) in (1, 2, 3):
            LinearAttnLayer.lazy_initialization(self, **kwargs)

    def reset(self) -> None:
        LinearAttnLayer.reset(self)
        DynamicSlidingWindowLayer.reset(self)

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        LinearAttnLayer.reorder_cache(self, beam_idx)
        DynamicSlidingWindowLayer.reorder_cache(self, beam_idx)

    def crop(self, tokens_to_remove: int) -> None:
        LinearAttnLayer.crop(self, tokens_to_remove)
        DynamicSlidingWindowLayer.crop(self, tokens_to_remove)

    def get_seq_length(self) -> int:
        return DynamicSlidingWindowLayer.get_seq_length(self)


class LinearAttnAndStaticFullAttnLayer(LinearAttnLayer, StaticLayer):
    def __init__(self, max_cache_len: int, number_of_states: int = 1, **kwargs):
        StaticLayer.__init__(self, max_cache_len)
        LinearAttnLayer.__init__(self, number_of_states=number_of_states)

    def lazy_initialization(self, *args, **kwargs) -> None:
        # When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
        if len(args) == 2 and len(kwargs) == 0:
            StaticLayer.lazy_initialization(self, *args)
        # Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
        # always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
        if len(args) == 0 and len(kwargs) in (1, 2, 3):
            LinearAttnLayer.lazy_initialization(self, **kwargs)

    def offload(self):
        StaticLayer.offload(self)
        LinearAttnLayer.offload(self)

    def prefetch(self):
        StaticLayer.prefetch(self)
        LinearAttnLayer.prefetch(self)

    def reset(self) -> None:
        LinearAttnLayer.reset(self)
        StaticLayer.reset(self)

    def crop(self, tokens_to_remove: int) -> None:
        LinearAttnLayer.crop(self, tokens_to_remove)
        StaticLayer.crop(self, tokens_to_remove)

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        LinearAttnLayer.reorder_cache(self, beam_idx)
        StaticLayer.reorder_cache(self, beam_idx)

    def get_seq_length(self) -> int:
        return StaticLayer.get_seq_length(self)


class LinearAttnAndStaticSlidingWindowAttnLayer(LinearAttnLayer, StaticSlidingWindowLayer):
    def __init__(self, max_cache_len: int, sliding_window: int, number_of_states: int = 1, **kwargs):
        StaticSlidingWindowLayer.__init__(self, max_cache_len=max_cache_len, sliding_window=sliding_window)
        LinearAttnLayer.__init__(self, number_of_states=number_of_states)

    def lazy_initialization(self, *args, **kwargs) -> None:
        # When the Attention cache is used with `update`, `lazy_initialization` is called with 2 positional args
        if len(args) == 2 and len(kwargs) == 0:
            StaticSlidingWindowLayer.lazy_initialization(self, *args)
        # Otherwise, for the LinearAttention cache, when it's called in `update_conv_state` or `update_recurrent_state`, it's
        # always called with 1, 2 or 3 kwarg(s) (cause it needs to know if it's for the conv or ssm states)
        if len(args) == 0 and len(kwargs) in (1, 2, 3):
            LinearAttnLayer.lazy_initialization(self, **kwargs)

    def reset(self) -> None:
        LinearAttnLayer.reset(self)
        StaticSlidingWindowLayer.reset(self)

    def crop(self, tokens_to_remove: int) -> None:
        LinearAttnLayer.crop(self, tokens_to_remove)
        StaticSlidingWindowLayer.crop(self, tokens_to_remove)

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        LinearAttnLayer.reorder_cache(self, beam_idx)
        StaticSlidingWindowLayer.reorder_cache(self, beam_idx)

    def get_seq_length(self) -> int:
        return StaticSlidingWindowLayer.get_seq_length(self)


class DummyLayer:
    """
    A dummy cache layer that does not store any cache. It is used either for layers that do not need any cache (e.g. layers without any
    attention mechanism but only MoE/mlp), or for shared-cache layers that consume cache producer by other layers.
    This is mostly syntactic sugar to keep a Cache as a container of `num_hidden_layers` CacheLayer instead of setting the dummy layers
    to None, as we otherwise have to perform a `is not None` check everywhere.
    """

    rollback = _DIRECT_CROP

    supports_early_init = False  # added so that DummyLayer are properly skipped during `early_initialization`
    # DunnyLayer does not hold any data, so it's both compileable and croppable
    is_compileable = True
    is_croppable = True

    def __init__(self, **kwargs):
        self.is_initialized = True
        # Setting keys and values to None avoids issues with exporters and multi-GPU gather
        self.keys = None
        self.values = None

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Tolerate updates with None, None so that reconstruction of DynamicCache works well in DDP
        if key_states is None and value_states is None:
            return None, None
        raise NotImplementedError("Dummy layer don't store cache: they cannot be updated.")

    # Dummy methods - just do nothing when called as the layer does not hold any data by design
    def offload(self): ...
    def prefetch(self): ...
    def reset(self): ...
    def crop(self, tokens_to_remove: int): ...
    def reorder_cache(self, beam_idx: torch.LongTensor): ...
    def batch_repeat_interleave(self, repeats: int): ...
    def batch_select_indices(self, indices: torch.Tensor): ...

    def get_max_length(self):
        # DummyLayer does not have a max length, so return -1
        return -1


@dataclass(frozen=True)
class CacheLayerStorageSnapshot:
    """Immutable per-slot byte accounting for one cache layer."""

    index: int
    kind: str
    dense_retained_bytes: int = 0
    dense_logical_bytes: int = 0
    packed_bytes: int = 0

    @property
    def actual_bytes(self) -> int:
        return self.dense_retained_bytes + self.packed_bytes

    @property
    def logical_bytes(self) -> int:
        return self.dense_logical_bytes + self.packed_bytes


@dataclass(frozen=True)
class CacheStorageSnapshot:
    """Immutable per-layer cache storage report without tensor or cache references."""

    slots: tuple[CacheLayerStorageSnapshot, ...]

    @property
    def dense_retained_bytes(self) -> int:
        return sum(slot.dense_retained_bytes for slot in self.slots)

    @property
    def dense_logical_bytes(self) -> int:
        return sum(slot.dense_logical_bytes for slot in self.slots)

    @property
    def packed_bytes(self) -> int:
        return sum(slot.packed_bytes for slot in self.slots)

    @property
    def actual_bytes(self) -> int:
        return sum(slot.actual_bytes for slot in self.slots)

    @property
    def logical_bytes(self) -> int:
        return sum(slot.logical_bytes for slot in self.slots)

    @property
    def per_layer_dense_retained_bytes(self) -> tuple[int, ...]:
        return tuple(slot.dense_retained_bytes for slot in self.slots)

    @property
    def per_layer_dense_logical_bytes(self) -> tuple[int, ...]:
        return tuple(slot.dense_logical_bytes for slot in self.slots)

    @property
    def per_layer_packed_bytes(self) -> tuple[int, ...]:
        return tuple(slot.packed_bytes for slot in self.slots)

    @property
    def per_layer_actual_bytes(self) -> tuple[int, ...]:
        return tuple(slot.actual_bytes for slot in self.slots)

    @property
    def per_layer_logical_bytes(self) -> tuple[int, ...]:
        return tuple(slot.logical_bytes for slot in self.slots)


_DENSE_KV_STORAGE_LAYER_TYPES = frozenset(
    {
        DynamicLayer,
        DynamicSlidingWindowLayer,
        StaticLayer,
        StaticSlidingWindowLayer,
    }
)


def snapshot_cache_storage(cache) -> CacheStorageSnapshot:
    """Return an immutable per-layer storage snapshot for a supported cache."""
    layers = getattr(cache, "layers", None)
    if layers is None or not isinstance(layers, Iterable):
        raise TypeError(
            f"Expected cache with an iterable `.layers` attribute, got {type(cache).__name__}."
        )

    seen_storages: set[tuple[torch.device, int, int]] = set()
    slots: list[CacheLayerStorageSnapshot] = []
    for index, layer in enumerate(layers):
        layer_cls = type(layer)
        if layer_cls is DummyLayer:
            slots.append(CacheLayerStorageSnapshot(index=index, kind="dummy"))
        elif layer_cls in _DENSE_KV_STORAGE_LAYER_TYPES:
            retained = 0
            logical = 0
            for name in ("keys", "values"):
                tensor = getattr(layer, name, None)
                if tensor is None:
                    continue
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"{layer_cls.__name__}.{name} must be a torch.Tensor or None, "
                        f"got {type(tensor).__name__}."
                    )
                logical += int(tensor.numel() * tensor.element_size())
                key = id_tensor_storage(tensor)
                nbytes = int(key[2])
                if nbytes > 0 and key not in seen_storages:
                    seen_storages.add(key)
                    retained += nbytes
            slots.append(
                CacheLayerStorageSnapshot(
                    index=index,
                    kind="dense_kv",
                    dense_retained_bytes=retained,
                    dense_logical_bytes=logical,
                )
            )
        elif layer_cls.__dict__.get("_STORAGE_SNAPSHOT_KIND") == "packed_kv":
            packed = layer.storage_bytes()
            if not isinstance(packed, int) or isinstance(packed, bool) or packed < 0:
                raise ValueError(
                    f"{layer_cls.__name__}.storage_bytes() returned invalid byte count: {packed!r}."
                )
            slots.append(
                CacheLayerStorageSnapshot(
                    index=index,
                    kind="packed_kv",
                    packed_bytes=packed,
                )
            )
        else:
            raise TypeError(
                f"Unsupported cache layer representation for storage snapshot at index "
                f"{index}: {layer_cls.__name__}"
            )
    return CacheStorageSnapshot(slots=tuple(slots))


# Exact package-owned cache layer classes and the mutation kind a rollback
# guard can rely on. Model-specific subclasses are intentionally absent: their
# update semantics are not guaranteed to match a runtime class.
_LAYER_KIND_BY_CLASS = {
    DynamicLayer: "dynamic",
    DynamicSlidingWindowLayer: "dynamic_sliding_window",
    DynamicCompressedLayer: "dynamic_compressed",
    DynamicSlidingWindowCompressedLayer: "dynamic_sliding_window_compressed",
    StaticLayer: "static",
    StaticSlidingWindowLayer: "static_sliding_window",
    StaticCompressedLayer: "static_compressed",
    StaticSlidingWindowCompressedLayer: "static_sliding_window_compressed",
    QuantoQuantizedLayer: "quanto_quantized",
    HQQQuantizedLayer: "hqq_quantized",
    Fp8QuantizedLayer: "fp8_quantized",
    LinearAttnLayer: "linear_attention",
    LinearAttnAndFullAttnLayer: "linear_attention_and_full_attention",
    LinearAttnAndSlidingWindowAttnLayer: "linear_attention_and_sliding_window_attention",
    LinearAttnAndStaticFullAttnLayer: "linear_attention_and_static_full_attention",
    LinearAttnAndStaticSlidingWindowAttnLayer: "linear_attention_and_static_sliding_window_attention",
    DummyLayer: "dummy",
}


def cache_layer_kind(layer_or_type) -> str | None:
    """Classify only exact native layers, including lazy cache factories."""
    candidate = layer_or_type if isinstance(layer_or_type, type) else type(layer_or_type)
    return _LAYER_KIND_BY_CLASS.get(candidate)


def cache_layers_restorable(cache, kinds, *, lazy_kinds=None) -> bool:
    """Check live layer instances and the class used to construct any lazy layers.

    Pass ``lazy_kinds`` when some live layer kinds require constructor arguments.
    """
    factory = cache.layer_class_to_replicate
    if factory is not None:
        if lazy_kinds is None:
            lazy_kinds = kinds
        if not isinstance(factory, type) or cache_layer_kind(factory) not in lazy_kinds:
            return False
    return all(cache_layer_kind(type(layer)) in kinds for layer in cache.layers)


# Mappings from layer_type to layer cache class
DYNAMIC_LAYER_TYPE_MAPPING = {
    "full_attention": DynamicLayer,
    # From a cache point of view, sliding and chunked are the same in how they should behave, only the mask differs
    "sliding_attention": DynamicSlidingWindowLayer,
    "chunked_attention": DynamicSlidingWindowLayer,
    "indexed_attention": DynamicCompressedLayer,
    "compressed_sparse_attention": DynamicSlidingWindowCompressedLayer,
    "heavily_compressed_attention": DynamicSlidingWindowCompressedLayer,
    # Linear-attention-shaped placeholders (no per-token KV; recurrent state only).
    # "conv" reuses the same cache shape as linear attention but stores a conv state buffer rather than recurrent SSM state
    "conv": LinearAttnLayer,
    "linear_attention": LinearAttnLayer,
    # Hybrid layers carry both a linear-attention state and a dynamic-attention state.
    "hybrid": LinearAttnAndFullAttnLayer,
    "hybrid_sliding": LinearAttnAndSlidingWindowAttnLayer,
    # Dummy layer type for shared KV layers, or layers with legacy name such as "moe" or "mlp" without attention
    "dummy": DummyLayer,
}
# Same but for StaticCache
STATIC_LAYER_TYPE_MAPPING = {
    "full_attention": StaticLayer,
    # From a cache point of view, sliding and chunked are the same in how they should behave, only the mask differs
    "sliding_attention": StaticSlidingWindowLayer,
    "chunked_attention": StaticSlidingWindowLayer,
    "indexed_attention": StaticCompressedLayer,
    "compressed_sparse_attention": StaticSlidingWindowCompressedLayer,
    "heavily_compressed_attention": StaticSlidingWindowCompressedLayer,
    # LinearAttention layers are considered both static and dynamic (they are static, but are used as-is for any cache type)
    "conv": LinearAttnLayer,
    "linear_attention": LinearAttnLayer,
    # Hybrid layers carry both a linear-attention state and a dynamic-attention state.
    "hybrid": LinearAttnAndStaticFullAttnLayer,
    "hybrid_sliding": LinearAttnAndStaticSlidingWindowAttnLayer,
    # Dummy layer type for shared KV layers, or layers with legacy name such as "moe" or "mlp" without attention
    "dummy": DummyLayer,
}
# All caches that use some sort of compression or indexing
ALL_COMPRESSED_CACHES = {"indexed_attention", "compressed_sparse_attention", "heavily_compressed_attention"}


class Cache:
    """
    A `Cache` is mostly a list of `CacheLayerMixin` objects, one per model layer. It serves as a container for
    the Cache of each layer.

    Args:
        layers (`Optional`, *optional*):
            A list of pre-created `CacheLayerMixin` or `LinearAttnCacheLayerMixin`. If omitted (`None`), then `layer_class_to_replicate`
            will be used.
        layer_class_to_replicate (`type[CacheLayerMixin | LinearAttnCacheLayerMixin]`, *optional*):
            Only used if `layers` is omitted (`None`), in which case it will be used as the base class for each layer,
            and the layers will be added lazily as soon as `update` is called with a `layer_idx` greater than the current
            list of layers.
        offloading (`bool`, *optional*, defaults to `False`):
            Whether to perform offloading of the layers to `cpu`, to save GPU memory.
        offload_only_non_sliding (`bool`, *optional*, defaults to `True`):
            If `offloading` is `True`, this further decides if only the non-sliding layers will be offloaded (because
            usually the sliding layers are small in size, so there is no need to offload them, and skipping it is faster).
    """
    supports_beam_reorder = True


    auto_compile = True

    def __init__(
        self,
        layers: list[CacheLayerMixin | LinearAttnCacheLayerMixin | DummyLayer] | None = None,
        layer_class_to_replicate: type[CacheLayerMixin | LinearAttnCacheLayerMixin] | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
    ):
        if layers is not None and layer_class_to_replicate is not None:
            raise ValueError(
                "You can construct a Cache either from a list `layers` of all the predefined `CacheLayer`, or from a "
                "`layer_class_to_replicate`, in which case the Cache will append a new layer corresponding to "
                "`layer_class_to_replicate` for each new call to `update` with an idx not already in the Cache."
            )
        if layers is None and layer_class_to_replicate is None:
            raise ValueError(
                "You should provide exactly one of `layers` or `layer_class_to_replicate` to initialize a Cache."
            )
        self.layers = layers if layers is not None else []
        self.multimodal_rope_delta: torch.Tensor | None = None
        self.layer_class_to_replicate = layer_class_to_replicate
        self.offloading = offloading
        if self.offloading:
            self.only_non_sliding = offload_only_non_sliding
            self.prefetch_stream = torch.Stream() if _is_torch_greater_or_equal_than_2_7 else torch.cuda.Stream()

    def __repr__(self):
        return f"{self.__class__.__name__}(layers={self.layers})"

    def __len__(self):
        """
        This value corresponds to the number of layers in the model.
        """
        # Note: for DynamicCache, layers are initialized lazily, so this will not be accurate before the first
        # forward through all the layers
        return len(self.layers)

    def prefetch(self, layer_idx: int, only_non_sliding: bool = True):
        """
        Prefetch the next offloaded layer on its device, starting at `layer_idx` and circling back to the beginning
        if needed. Linear-attention layers are never offloaded and are skipped, as are sliding layers when
        `only_non_sliding`. Note that we use a non-default stream for this, to avoid blocking.
        """
        # Whether each layer is offloaded, hence worth prefetching: linear-attention layers never go through the
        # offloading `update` path, and sliding layers are skipped when `only_non_sliding` (kept resident).
        is_offloaded = [
            not (is_dummy or is_linear or (is_sliding and only_non_sliding))
            for is_linear, is_sliding, is_dummy in zip(self.is_linear, self.is_sliding, self.is_dummy)
        ]
        try:
            # Try to find the next offloaded layer, starting at `layer_idx`
            layer_idx = layer_idx + is_offloaded[layer_idx:].index(True)
        # In this case, we need to circle back to the beginning
        except ValueError:
            layer_idx = is_offloaded.index(True)

        # Prefetch
        with self.prefetch_stream if _is_torch_greater_or_equal_than_2_7 else torch.cuda.stream(self.prefetch_stream):
            self.layers[layer_idx].prefetch()

    def offload(self, layer_idx: int, only_non_sliding: bool = True):
        """
        Offload a given `layer_idx`. If `only_non_sliding` is True, it will offload `layer_idx` only if it is a
        non-sliding layer. Note that we do it on the default stream, so that we ensure all earlier
        computation in the layer's `update` methods are finished.
        """
        if not (only_non_sliding and self.is_sliding[layer_idx]):
            self.layers[layer_idx].offload()

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.

        Return:
            A tuple containing the updated key and value states.
        """
        # In this case, the `layers` were not provided, and we must append as much as `layer_idx`
        if self.layer_class_to_replicate is not None:
            while len(self.layers) <= layer_idx:
                self.layers.append(self.layer_class_to_replicate())

        if self.offloading:
            # Wait for the stream to finish if needed, and start prefetching the next layer
            torch.cuda.default_stream(key_states.device).wait_stream(self.prefetch_stream)
            # The prefetch must also wait for the default stream: the offloading copies to cpu are not finished yet,
            # and the previously prefetched tensors may still be read there before their memory is reused
            self.prefetch_stream.wait_stream(torch.cuda.default_stream(key_states.device))
            self.prefetch(layer_idx + 1, self.only_non_sliding)

        keys, values = self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

        if self.offloading:
            self.offload(layer_idx, self.only_non_sliding)

        return keys, values

    def get_compression_tail(self, layer_idx: int, name: str = "indexer") -> torch.Tensor | None:
        """Returns the compression tail for the given layer and stream, or None if not allocated."""
        layer = self.layers[layer_idx]
        if not isinstance(layer, (DynamicCompressedLayer, StaticCompressedLayer)):
            raise ValueError(f"Cannot get compression tail for non-compressed layer {layer_idx}.")
        return layer.compression_tails.get(name)

    def update_compressed_states(
        self,
        states: torch.Tensor,
        layer_idx: int,
        attention_mask: torch.Tensor,
        query_length: int,
        group_size: int = 1,
        name: str = "indexer",
        tail: torch.Tensor | None = None,
        groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Updates the compressed states and optional tail for the given layer and stream."""
        layer = self.layers[layer_idx]
        if not isinstance(layer, (DynamicCompressedLayer, StaticCompressedLayer)):
            raise ValueError(f"Cannot update compressed states for non-compressed layer {layer_idx}.")
        return layer.update_compressed_states(states, attention_mask, query_length, group_size, name, tail, groups)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        """Returns the conv state `state_idx` for the layer `layer_idx`, or None if the layer is not initialized.
        Raises if the layer is not a linear attention layer."""
        layer = self.layers[layer_idx]
        if not isinstance(layer, LinearAttnCacheLayerMixin):
            raise ValueError(
                f"Cannot get conv state for non linear attention layer {layer_idx} of type {type(layer).__name__}."
            )
        # After __init__ and before the first update, the conv_state is None, so this branch is redundant. But after a
        # reset, the conv_state is still a tensor, only zeroed. To have consistent behavior where returning None means
        # there is no previous state, we need this branch.
        if layer.has_previous_state[state_idx]:
            return layer.conv_states[state_idx]
        return None

    def update_conv_state(
        self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        """
        Updates the cache with the new `conv_states` for the layer `layer_idx`.

        Parameters:
            conv_states (`torch.Tensor`):
                The new conv states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.

        Return:
            `torch.Tensor`: The updated conv states.
        """
        # NOTE: if we slightly break `update` arg order, we could combine this with it, and allow offloading support
        # out of the box
        if not isinstance(self.layers[layer_idx], LinearAttnCacheLayerMixin):
            raise ValueError("Cannot call `update_conv_state` on a non-LinearAttention layer!")
        conv_states = self.layers[layer_idx].update_conv_state(conv_states, state_idx, **kwargs)
        return conv_states

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        """Returns the recurrent state `state_idx` for the layer `layer_idx`, or None if the layer is not initialized.
        Raises an error if the layer is not a linear attention layer."""
        layer = self.layers[layer_idx]
        if not isinstance(layer, LinearAttnCacheLayerMixin):
            raise ValueError(
                f"Cannot get recurrent state for non linear attention layer {layer_idx} of type {type(layer).__name__}."
            )
        # Same as in `get_conv_state`: this is needed so that returning None means there is no previous state.
        if layer.has_previous_state[state_idx]:
            return layer.recurrent_states[state_idx]
        return None

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        """
        Updates the cache with the new `recurrent_states` for the layer `layer_idx`.

        Parameters:
            smm_states (`torch.Tensor`):
                The new ssm states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.

        Return:
            `torch.Tensor`: The updated ssm states.
        """
        # NOTE: if we slightly break `update` arg order, we could combine this with it, and allow offloading support
        # out of the box
        if not isinstance(self.layers[layer_idx], LinearAttnCacheLayerMixin):
            raise ValueError("Cannot call `update_conv_state` on a non-LinearAttention layer!")
        recurrent_states = self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx, **kwargs)
        return recurrent_states

    def early_initialization(
        self,
        batch_size: int,
        kv_heads: int | list[int],
        head_dim: int | list[int],
        dtype: torch.dtype,
        device: torch.device,
    ):
        """
        Initialize all the layers in advance (it's otherwise lazily initialized on the first `update` call).
        This is useful for our `export` recipes, as `export` needs everything in advance.
        """
        # To allow different kv_heads and head_dim depending on layers, we accept lists
        if isinstance(kv_heads, int):
            kv_heads = [kv_heads] * len(self)
        if isinstance(head_dim, int):
            head_dim = [head_dim] * len(self)

        if len(kv_heads) != len(self.layers):
            raise ValueError(
                f"`kv_heads` was provided as a list of length {len(kv_heads)}, but the Cache currently has {len(self.layers)} layers"
            )
        if len(head_dim) != len(self.layers):
            raise ValueError(
                f"`head_dim` was provided as a list of length {len(head_dim)}, but the Cache currently has {len(self.layers)} layers"
            )

        for layer, layer_kv_heads, layer_head_dim in zip(self.layers, kv_heads, head_dim):
            if not layer.supports_early_init or layer.is_initialized:
                continue
            # Note that the initialization needs all dimensions (except -2), as well as device and dtype, so we use
            # this fake tensor approach. It has size 0 on the -2 dimension, so it does not allocate any data (it only
            # creates an empty tensor with correct shape, dtype and device), which is very efficient and practical
            fake_kv_tensor = torch.zeros((batch_size, layer_kv_heads, 0, layer_head_dim), dtype=dtype, device=device)
            # Init the layer
            layer.lazy_initialization(fake_kv_tensor, fake_kv_tensor)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Returns the sequence length of the cache for the given layer."""
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self, layer_idx: int | None = None) -> int:
        """
        Returns the maximum length of the cache. If `layer_idx` is not provided (default), this returns the maximum
        across all layers. Otherwise, return the maximum supported value for the given layer.
        A value of `-1` means no maximum, or undefined maximum, e.g. for dynamic attention layers that can grow indefinitely,
        or linear attention layer that do not have a sequence length dimension.
        """
        # For DynamicCache, where the layers are created at runtime
        if layer_idx is not None and layer_idx >= len(self.layers):
            return -1

        if layer_idx is None:
            return max(layer.get_max_length() for layer in self.layers)
        else:
            return self.layers[layer_idx].get_max_length()

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        """Returns whether the LinearAttention layer at index `layer_idx` has previous state or not."""
        if layer_idx is not None and layer_idx >= len(self.layers):
            return False

        # In this case, use last LinearAttention layer
        if layer_idx is None:
            try:
                layer_idx = next(
                    idx
                    for idx in range(len(self) - 1, -1, -1)
                    if isinstance(self.layers[idx], LinearAttnCacheLayerMixin)
                )
            except StopIteration:
                raise ValueError(
                    "`has_previous_state` can only be called on LinearAttention layers, and the current Cache seem to "
                    "only contain Attention layers."
                )
        elif not isinstance(self.layers[layer_idx], LinearAttnCacheLayerMixin):
            raise ValueError(
                f"You called `has_previous_state` on layer index {layer_idx}, but this layer is an {type(self.layers[layer_idx]).__name__} "
                "layer, which does not support calling it."
            )

        # We may have several conv/recurrent states in the same layers. In this case, if `state_idx` is not provided, check if all
        # of them have previous state
        if state_idx is None:
            return all(self.layers[layer_idx].has_previous_state.values())
        return self.layers[layer_idx].has_previous_state[state_idx]

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        """
        Return a tuple (kv_length, kv_offset) corresponding to the length and offset that will be returned for
        the given layer at `layer_idx`.
        The masks are then prepared according to the given lengths (kv_length, kv_offset) and patterns for each layer.
        """
        # For DynamicCache, where the layers are created at runtime -> if it was not yet created, the size is
        # simply the query_length
        if layer_idx >= len(self.layers):
            return query_length, 0

        # For alternating attention/linear attention caches, `get_mask_sizes` needs to use attention layer idx when called with default layer_idx
        if not isinstance(self.layers[layer_idx], CacheLayerMixin):
            # If this is called with non-default arg, raise
            if layer_idx != 0:
                raise ValueError(
                    f"You called `get_mask_sizes` on layer index {layer_idx}, but this layer is a {type(self.layers[layer_idx]).__name__} "
                    "layer, which does not track sequence length."
                )
            try:
                # Use the first attention layer
                layer_idx = next(idx for idx in range(len(self)) if isinstance(self.layers[idx], CacheLayerMixin))
            except StopIteration:
                raise ValueError(
                    "`get_mask_sizes` can only be called on Attention layers, and the current Cache seem to only contain "
                    "LinearAttention layers."
                )

        return self.layers[layer_idx].get_mask_sizes(query_length)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        """Returns the current offset of the query for the given `layer_idx`. It's always equal to the cache length, i.e.
        `get_seq_length(layer_idx)`, except for MTP layers.
        """
        # It's simply equal to the length of the past states, except in very specific cases, see `MtpCache`
        return self.get_seq_length(layer_idx=layer_idx)

    def reset(self):
        """Recursively reset all layers tensors"""
        for layer_idx in range(len(self.layers)):
            self.layers[layer_idx].reset()
        self.multimodal_rope_delta = None

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorder the cache for beam search"""
        for layer_idx in range(len(self.layers)):
            self.layers[layer_idx].reorder_cache(beam_idx)
        self._select_multimodal_rope_delta(beam_idx)

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current Cache. For layers that do not need to keep all the past states in memory,
        such as sliding window layers or linear attention layers, this will also restrict the size of the cached states back to their
        minimal working size. This means that `crop(0)` will not necessarily always be a no-op, as it may still remove useless states
        (i.e. states that are not needed for the next `forward`) from the Cache.
        """
        for layer_idx in range(len(self.layers)):
            self.layers[layer_idx].crop(tokens_to_remove)

    def batch_repeat_interleave(self, repeats: int):
        """Repeat and interleave the cache"""
        for layer_idx in range(len(self.layers)):
            self.layers[layer_idx].batch_repeat_interleave(repeats)
        if self.multimodal_rope_delta is not None:
            self.multimodal_rope_delta = self.multimodal_rope_delta.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor):
        """Select indices from the cache"""
        for layer_idx in range(len(self.layers)):
            self.layers[layer_idx].batch_select_indices(indices)
        self._select_multimodal_rope_delta(indices)

    def _select_multimodal_rope_delta(self, indices: torch.Tensor):
        delta = self.multimodal_rope_delta
        if delta is not None:
            self.multimodal_rope_delta = delta.index_select(0, indices.to(delta.device))

    @property
    def supports_deferred_rollback(self):
        return self.is_croppable and all(
            (traits := getattr(layer, "rollback", None)) is not None and traits.capture_safe
            for layer in self.layers
        )

    @property
    def supports_assisted_rollback(self):
        return self.is_croppable and all(getattr(layer, "rollback", None) is not None for layer in self.layers)

    @contextmanager
    def assisted_recording(self, budget):
        """Isolate verification history, including when the caller already records state."""
        with ExitStack() as restore:
            for layer in self.layers:
                traits = layer.rollback
                if not traits.record_history:
                    continue
                restore.callback(setattr, layer, "record_past", layer.record_past)
                if traits.recurrent:
                    restore.callback(setattr, layer, "recurrent_states_to_keep", layer.recurrent_states_to_keep)
                    restore.callback(setattr, layer, "recurrent_states_history", layer.recurrent_states_history)
                if traits.compressed:
                    restore.callback(setattr, layer, "compression_history", layer.compression_history)
                    layer.compression_history = defaultdict(list)
                layer.activate_past_recording(recurrent_states_to_keep=budget)
            yield

    @contextmanager
    def deferred_recording(self):
        """Only release recording owned by this generation and preserve prior histories."""
        started = []
        try:
            for layer in self.layers:
                if layer.rollback.record_history and not layer.record_past:
                    started.append(layer)
                    layer.activate_past_recording(recurrent_states_to_keep=1)
            yield
        finally:
            for layer in started:
                layer.record_past = False

    def activate_past_recording(self, **kwargs):
        """
        Calling this function will activate past state recording, meaning that cache with fixed size such as a linear cache will
        wait for a call to `crop` before restricting the size of its cached states, in order to be able to retrieve previous full states.
        """
        for layer in self.layers:
            traits = getattr(layer, "rollback", None)
            if traits is not None and traits.record_history:
                layer.activate_past_recording(**kwargs)

    def is_recording_past(self, layer_idx: int) -> bool:
        """Returns a boolean indicating if the layer at index `layer_idx` is recording past states. If the layer cannot
        record past states and is missing the `record_past` attribute, this returns False."""
        return getattr(self.layers[layer_idx], "record_past", False)

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        """Returns the number of intermediate recurrent states to compute for layer `layer_idx`, if it is a linear layer with recurrent
        states and we are recording the past. If `layer_idx` is `None`, this returns the maximum of all the layers."""
        if layer_idx is not None:
            if not self.is_recording_past(layer_idx):
                return 0
            return getattr(self.layers[layer_idx], "recurrent_states_to_keep", 0)

        # If the layer_idx is None, return the max accross all layers
        return max(
            getattr(self.layers[i], "recurrent_states_to_keep", 0) if self.is_recording_past(i) else 0
            for i in range(len(self.layers))
        )

    def increase_count(self, layer_idx: int, state_idx: int):
        """
        Since the conv states are sometimes updated in-place without any call to the cache, we need this helper to keep the token
        count correct.
        """
        self.layers[layer_idx].increase_count(state_idx)

    @property
    def batch_size(self) -> int:
        """Return the batch size of the cache, or ``-1`` if no layer has been initialized yet
        (e.g. an all-linear-attention cache queried before the first forward)."""
        # ``LinearAttnLayer`` sets ``batch_size`` lazily — skip layers that haven't been
        # initialized yet (``generate`` queries this on a fresh cache during cache-reuse checks).
        values = [layer.batch_size for layer in self.layers if hasattr(layer, "batch_size")]
        if not values:
            return -1
        if len(set(values)) > 1:
            raise ValueError(f"The batch size is not consistent across layers: {values}")
        return values[0]

    @property
    def is_compileable(self) -> bool:
        """Return whether the cache is compilable"""
        # For DynamicCache dispatching the layers lazily (otherwise, all([]) is True)
        if len(self.layers) == 0:
            return False
        return all(layer.is_compileable for layer in self.layers)

    @property
    def is_initialized(self) -> bool:
        """Return whether the cache data is initialized"""
        layers = [layer for layer in self.layers if layer.supports_early_init]
        return len(layers) > 0 and all(layer.is_initialized for layer in layers)

    @property
    def is_croppable(self) -> bool:
        """Whether `crop` can put the whole cache back as it was, so a rollback leaves no trace."""
        return all(layer.is_croppable for layer in self.layers)

    @property
    def is_sliding(self) -> list[bool]:
        """Return whether the layers of the cache are sliding window"""
        return [getattr(layer, "is_sliding", False) for layer in self.layers]

    @property
    def is_linear(self) -> list[bool]:
        """Return whether the layers of the cache are linear attention (Mamba/SSM) layers. Note that layers containing
        both linear and full attention states will return False by this function"""
        return [
            isinstance(layer, LinearAttnCacheLayerMixin) and not isinstance(layer, CacheLayerMixin)
            for layer in self.layers
        ]

    @property
    def is_dummy(self) -> list[bool]:
        """Return whether the layers of the cache are dummy layers."""
        return [isinstance(layer, DummyLayer) for layer in self.layers]


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerCacheTraits:
    """Physical cache registration, independent of the block's compute or FFN type."""

    storage: str
    window: int | None = None
    state_count: int | None = None
    reuse_from: int | None = None

    def __post_init__(self):
        if self.window is not None and self.window <= 0:
            raise ValueError("Cache window must be positive")
        if self.state_count is not None and self.state_count <= 0:
            raise ValueError("Cache state_count must be positive")
        if self.storage in {"sliding_attention", "hybrid_sliding", "chunked_attention",
                            "reference_sliding_attention", "compressed_sparse_attention",
                            "heavily_compressed_attention"} and self.window is None:
            raise ValueError("Windowed cache requires a window")
        if self.storage in {"full_attention", "dummy"} and (self.window or self.state_count):
            raise ValueError("Full or empty cache does not accept window or recurrent state")

    def build(self, registry, **kwargs):
        kind = "dummy" if self.reuse_from is not None else self.storage
        if kind not in registry:
            raise ValueError(f"Unsupported cache storage {kind!r}")
        if self.reuse_from is None:
            if self.window is not None:
                kwargs["sliding_window"] = self.window
            if self.state_count is not None:
                kwargs["number_of_states"] = self.state_count
        return registry[kind](**kwargs)


def resolve_layer_cache_traits(config: ConfigBase) -> tuple[LayerCacheTraits, ...]:
    """Validate explicit per-layer declarations, or translate a checkpoint's cache metadata."""
    declared = getattr(config, "layer_cache_traits", None)
    if declared is not None:
        plan = tuple(declared)
        if len(plan) != config.num_hidden_layers:
            raise ValueError("Expected one cache declaration per hidden layer")
        for i, layer in enumerate(plan):
            if not isinstance(layer, LayerCacheTraits):
                raise TypeError("Expected LayerCacheTraits")
            source = layer.reuse_from
            if source is not None:
                if not 0 <= source < i or layer.storage == "dummy":
                    raise ValueError("Shared cache requires an earlier producer")
                producer = plan[source]
                if (producer.reuse_from is not None or producer.storage != layer.storage
                        or producer.window != layer.window or layer.state_count or producer.state_count):
                    raise ValueError("Shared cache requires a compatible KV producer")
        return plan

    configs = getattr(config, "per_layer_config", None)
    if configs is None:
        configs = (config,) * config.num_hidden_layers
    kinds = getattr(config, "layer_types", None)
    if kinds is None:
        kinds = [
            "sliding_attention" if getattr(layer, "sliding_window", None) is not None else
            "chunked_attention" if getattr(layer, "attention_chunk_size", None) is not None else
            "full_attention"
            for layer in configs
        ]
    modes = getattr(config, "kv_sharing_modes", None)
    if modes is None:
        modes = [None] * len(kinds)
    plan = []
    for kind, layer, mode in zip(kinds, configs, modes, strict=True):
        # Released shared-KV heads route directly to their own producer (possibly an external target).
        if mode == "reuse" or kind in ("moe", "mlp"):
            kind = "dummy"
        window = None
        if kind in ("sliding_attention", "hybrid_sliding", "reference_sliding_attention",
                    "compressed_sparse_attention", "heavily_compressed_attention"):
            window = layer.sliding_window
        elif kind == "chunked_attention":
            window = layer.attention_chunk_size
        states = None
        if kind in ("conv", "linear_attention", "hybrid", "hybrid_sliding"):
            states = getattr(layer, "number_of_conv_states", 1)
        plan.append(LayerCacheTraits(storage=kind, window=window, state_count=states))
    return tuple(plan)


def cache_geometry(config):
    """Resolve dense K/V geometry. Unequal or non-KV state needs lazy allocation."""
    plan = resolve_layer_cache_traits(config)
    if any(t.storage not in {"full_attention", "sliding_attention", "chunked_attention"}
           or t.reuse_from is not None or t.state_count is not None for t in plan):
        return None
    layers = getattr(config, "per_layer_config", None) or (config,) * config.num_hidden_layers
    heads, widths = [], []
    for layer in layers:
        width = getattr(layer, "qk_head_dim", None) or getattr(layer, "head_dim", None)
        if width is None:
            width = layer.hidden_size // layer.num_attention_heads
        if width != (getattr(layer, "v_head_dim", None) or width):
            return None
        heads.append(getattr(layer, "num_key_value_heads", None) or layer.num_attention_heads)
        widths.append(width)
    return tuple(values[0] if len(set(values)) == 1 else values for values in (heads, widths))


class DynamicCache(Cache):
    """
    A cache that grows dynamically as more tokens are generated. This is the default for generative models.
    It stores the key and value states as a list of `CacheLayer`, one for each layer. The expected shape for each tensor
    in the `CacheLayer`s is `[batch_size, kv_heads, seq_len, head_dim]`.
    If a config is passed, it will additionally check for sliding or hybrid cache structure, greatly reducing the
    memory requirement of the cached tensors to `[batch_size, kv_heads, min(seq_len, sliding_window), head_dim]`.

    See `Cache` for details on common methods that are implemented by all cache classes.

    Args:
        ddp_cache_data (`Iterable[tuple[torch.Tensor, torch.Tensor]]`, *optional*):
            It was originally added for compatibility with `torch.distributed` (DDP). In a nutshell, it is
            `map(gather_map, zip(*caches))`, i.e. each item in the iterable contains the key and value states
            for a layer gathered across replicas by torch.distributed (shape=[global batch size, kv_heads, seq_len, head_dim]).
            Note: it needs to be the 1st arg as well to work correctly
        config (`ConfigBase`, *optional*):
            The config of the model for which this Cache will be used. If passed, it will be used to check for sliding
            or hybrid layer structure, greatly reducing the memory requirement of the cached tensors to
            `[batch_size, kv_heads, min(seq_len, sliding_window), head_dim]`.
        offloading (`bool`, *optional*, defaults to `False`):
            Whether to perform offloading of the layers to `cpu`, to save GPU memory.
        offload_only_non_sliding (`bool`, *optional*, defaults to `False`):
            If `offloading` is `True`, this further decides if only the non-sliding layers will be offloaded (because
            usually the sliding layers are small in size, so there is no need to offload them, and skipping it is faster).

    Example:

    ```python
    >>> from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

    >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
    >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

    >>> inputs = tokenizer(text="My name is Qwen2", return_tensors="pt")

    >>> # Prepare a cache class and pass it to model's forward
    >>> cache = DynamicCache(config=model.config)
    >>> outputs = model(**inputs, cache=cache, use_cache=True)
    >>> outputs.cache # access cache filled with key/values from generation
    ```
    """

    auto_compile = False

    def __init__(
        self,
        ddp_cache_data: Iterable[tuple[torch.Tensor | None, ...]] | None = None,
        config: ConfigBase | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = False,
    ):
        layers = []
        # If a config is passed, use it to infer the layer types and initialize accordingly
        if config is not None:
            decoder_config = config.get_text_config(decoder=True)
            layers = [
                layer.build(DYNAMIC_LAYER_TYPE_MAPPING) for layer in resolve_layer_cache_traits(decoder_config)
            ]

        # In this case, use the passed data to already fill in the Cache
        if ddp_cache_data is not None:
            # Init all the layers with the data
            for layer_idx, kv_and_optional_sliding in enumerate(ddp_cache_data):
                # kv_and_optional_sliding contains at least two elements: the key and value states. It can also
                # contain a third element, which is an optional sliding window tensor.
                key_states, value_states = kv_and_optional_sliding[:2]
                sliding_window_tensor = kv_and_optional_sliding[2] if len(kv_and_optional_sliding) == 3 else None
                # If the config was not passed above, initialize a new cache layer for each entry of the ddp_data
                if config is None:
                    # If there is a sliding window tensor, use it to initialize the layer
                    if sliding_window_tensor is not None:
                        layers.append(DynamicSlidingWindowLayer(sliding_window=sliding_window_tensor.item()))
                    else:
                        layers.append(DynamicLayer())
                # Update the layer with the data if any. Without a config, layers without data (uninitialized layers
                # or KV-sharing consumers) are kept as empty `DynamicLayer`
                if key_states is not None and value_states is not None:
                    _, _ = layers[layer_idx].update(key_states, value_states)

        # If neither of config nor ddp_data was passed, then simply lazy init a full cache of DynamicLayer
        if len(layers) == 0:
            super().__init__(
                layer_class_to_replicate=DynamicLayer,
                offloading=offloading,
                offload_only_non_sliding=offload_only_non_sliding,
            )
        else:
            super().__init__(layers=layers, offloading=offloading, offload_only_non_sliding=offload_only_non_sliding)

    def __iter__(self):
        for layer in self.layers:
            yield layer.keys, layer.values, getattr(layer, "_sliding_window_tensor", None)


class StaticCache(Cache):
    """
    Static Cache class to be used with `torch.compile(model)` and `torch.export()`. It will check the `config`
    for potential hybrid cache structure, and initialize each layer accordingly.

    See `Cache` for details on common methods that are implemented by all cache classes.

    Args:
        config (`ConfigBase`):
            The config of the model for which this Cache will be used. It will be used to check for sliding
            or hybrid layer structure, and initialize each layer accordingly.
        max_cache_len (`int`):
            The maximum number of tokens that this Cache should hold.
        offloading (`bool`, *optional*, defaults to `False`):
            Whether to perform offloading of the layers to `cpu`, to save GPU memory.
        offload_only_non_sliding (`bool`, *optional*, defaults to `True`):
            If `offloading` is `True`, this further decides if only the non-sliding layers will be offloaded (because
            usually the sliding layers are small in size, so there is no need to offload them, and skipping it is faster).

    Example:

    ```python
    >>> from transformers import AutoTokenizer, AutoModelForCausalLM, StaticCache

    >>> model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
    >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")

    >>> inputs = tokenizer(text="My name is Llama", return_tensors="pt")

    >>> # Prepare a cache class and pass it to model's forward
    >>> # Leave empty space for 10 new tokens, which can be used when calling forward iteratively 10 times to generate
    >>> max_generated_length = inputs.input_ids.shape[1] + 10
    >>> cache = StaticCache(config=model.config, max_cache_len=max_generated_length)
    >>> outputs = model(**inputs, cache=cache, use_cache=True)
    >>> outputs.cache # access cache filled with key/values from generation
    StaticCache()
    ```
    """

    # Pass-in kwargs as well to avoid crashing for BC (it used more arguments before)
    def __init__(
        self,
        config: ConfigBase,
        max_cache_len: int,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        **kwargs,
    ):
        layers = [
            layer.build(STATIC_LAYER_TYPE_MAPPING, max_cache_len=max_cache_len)
            for layer in resolve_layer_cache_traits(config.get_text_config(decoder=True))
        ]
        super().__init__(layers=layers, offloading=offloading, offload_only_non_sliding=offload_only_non_sliding)


class QuantizedCache(Cache):
    """
    A quantizer cache similar to what is described in the
    [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache paper](https://huggingface.co/papers/2402.02750).
    It allows the model to generate longer sequence length without allocating too much memory for keys and values
    by applying quantization.
    The cache has two types of storage, one for original precision and one for the
    quantized cache. A `residual length` is set as a maximum capacity for the original precision cache. When the
    length goes beyond maximum capacity, the original precision cache is discarded and moved into the quantized cache.
    The quantization is done per-channel with a set `q_group_size` for both keys and values, in contrast to what was
    described in the paper.

    See `Cache` for details on common methods that are implemented by all cache classes.

    Args:
        backend (`str`):
            The quantization backend to use. One of `("quanto", "hqq", "fp8")`.
        config (`ConfigBase`):
            The config of the model for which this Cache will be used.
        nbits (`int`, *optional*, defaults to 4):
            The number of bits for quantization.
        axis_key (`int`, *optional*, defaults to 0):
            The axis on which to quantize the keys.
        axis_value (`int`, *optional*, defaults to 0):
            The axis on which to quantize the values.
        q_group_size (`int`, *optional*, defaults to 64):
            Quantization is done per-channel according to a set `q_group_size` for both keys and values.
        residual_length (`int`, *optional*, defaults to 128):
            Maximum capacity for the original precision cache.

    The last five arguments configure the group-wise integer backends. The `fp8` backend quantizes per-tensor and
    rejects them.
    """

    def __init__(
        self,
        backend: str,
        config: ConfigBase,
        nbits: int | None = None,
        axis_key: int | None = None,
        axis_value: int | None = None,
        q_group_size: int | None = None,
        residual_length: int | None = None,
    ):
        group_wise_kwargs = {
            "nbits": nbits,
            "axis_key": axis_key,
            "axis_value": axis_value,
            "q_group_size": q_group_size,
            "residual_length": residual_length,
        }
        if backend == "quanto":
            layer_class = QuantoQuantizedLayer
        elif backend == "hqq":
            layer_class = HQQQuantizedLayer
        elif backend == "fp8":
            layer_class = Fp8QuantizedLayer
        else:
            raise ValueError(f"Unknown quantization backend `{backend}`")

        # A backend either takes all of the group-wise options or none of them. A future group-wise fp8 variant
        # would need this to be per-backend instead.
        if backend == "fp8":
            unsupported = [name for name, value in group_wise_kwargs.items() if value is not None]
            if len(unsupported) > 0:
                raise ValueError(
                    f"The `fp8` backend quantizes per-tensor and does not support {unsupported}. Use the `quanto` or "
                    "`hqq` backend to quantize group-wise."
                )
            layer_kwargs = {}
        else:
            # The unset ones are left out, so that the layer's own defaults apply
            layer_kwargs = {name: value for name, value in group_wise_kwargs.items() if value is not None}

        config = config.get_text_config(decoder=True)
        layer_types = ["dummy" if layer.reuse_from is not None else layer.storage
                       for layer in resolve_layer_cache_traits(config)]
        invalid_layer_types = set(layer_types) - {"full_attention"}
        if len(invalid_layer_types) > 0:
            raise ValueError(
                "`QuantizedCache` is only supported for models with only full attention layers. We found the following invalid layer "
                f"types: {invalid_layer_types}"
            )
        layers = [layer_class(**layer_kwargs) for _ in range(config.num_hidden_layers)]
        super().__init__(layers=layers)


def cross_attn_is_cached(cache, layer_count):
    """All decoder layers must have populated cross-attention keys and values."""
    return isinstance(cache, EncoderDecoderCache) and all(cache.is_updated.get(i, False) for i in range(layer_count))


class EncoderDecoderCache(Cache):
    """
    Base, abstract class for all encoder-decoder caches. Can be used to hold combinations of self-attention and
    cross-attention caches.

    See `Cache` for details on common methods that are implemented by all cache classes.

    Args:
        caches (`Iterable`):
            Usually an iterable of length 2, containing 2 `Cache` objects, the first one for self-attention, the
            second one for cross-attention. Can optionally also be an iterable of length 1, containing a
            `tuple[tuple[torch.Tensor]]` (usually used for compatibility with torch dp and ddp).

    Example:

    ```python
    >>> from transformers import AutoProcessor, AutoModelForCausalLM, DynamicCache, EncoderDecoderCache

    >>> model = AutoModelForCausalLM.from_pretrained("openai/whisper-small")
    >>> processor = AutoProcessor.from_pretrained("openai/whisper-small")

    >>> inputs = processor(audio=YOUR-AUDIO, return_tensors="pt")

    >>> # Prepare cache classes for encoder and decoder and pass it to model's forward
    >>> self_attention_cache = DynamicCache(config=self.config)
    >>> cross_attention_cache = DynamicCache(config=self.config)
    >>> cache = EncoderDecoderCache(self_attention_cache, cross_attention_cache)
    >>> outputs = model(**inputs, cache=cache, use_cache=True)
    >>> outputs.cache # access cache filled with key/values from generation
    EncoderDecoderCache()
    ```
    """

    @property
    def auto_compile(self):
        return self.self_attention_cache.auto_compile

    def __init__(self, *caches) -> None:
        # For dp and ddp support, if only one argument is passed, it should be an iterable of DynamicCache ddp data
        if len(caches) == 1:
            self_attention_cache_data, cross_attention_cache_data = [], []
            for combined_cache_data in caches[0]:
                if len(combined_cache_data) == 6:  # two tuple of style (self_attn_k, self_attn_v, self_attn_sliding)
                    self_attention_cache_data.append(combined_cache_data[:3])
                    cross_attention_cache_data.append(combined_cache_data[3:])
                # To support old DDP-style init, we handle the case where the tuple has no sliding window tensor
                elif len(combined_cache_data) == 4:  # two tuple of style (self_attn_k, self_attn_v)
                    self_attention_cache_data.append(combined_cache_data[:2])
                    cross_attention_cache_data.append(combined_cache_data[2:])
                else:
                    raise ValueError(f"Expected {len(combined_cache_data) = } to be 4 or 6.\n{combined_cache_data = }")
            self.self_attention_cache = DynamicCache(self_attention_cache_data)
            self.cross_attention_cache = DynamicCache(cross_attention_cache_data)
        # Otherwise, we should get two arguments, a self-attention cache and a cross-attention cache
        elif len(caches) == 2:
            if not isinstance(caches[0], Cache) or not isinstance(caches[1], Cache):
                raise TypeError(f"One of the two arguments is not a Cache: {type(caches[0]) = }, {type(caches[1]) = }")
            self.self_attention_cache = caches[0]
            self.cross_attention_cache = caches[1]
        # Error case
        else:
            raise ValueError(f"Expected 1 or 2 arguments, got {len(caches)}")

        self.is_updated = {}
        for layer_idx in range(len(self.cross_attention_cache)):
            self.is_updated[layer_idx] = bool(self.cross_attention_cache.get_seq_length(layer_idx) > 0)

    def __iter__(self):
        """Returns tuples of style (self_attn_k, self_attn_v, self_attn_sliding, cross_attn_k, cross_attn_v, cross_attn_sliding)"""
        for self_attention_layer, cross_attention_layer in zip(self.self_attention_cache, self.cross_attention_cache):
            yield self_attention_layer + cross_attention_layer

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(self_attention_cache={self.self_attention_cache}, cross_attention_cache="
            f"{self.cross_attention_cache})"
        )

    def __len__(self):
        """
        Support for backwards-compatible `cache` length, e.g. `len(cache)`. This value corresponds
        to the number of layers in the model.
        """
        return len(self.self_attention_cache)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        return self.self_attention_cache.get_seq_length(layer_idx)

    def get_max_length(self, layer_idx: int | None = None) -> int:
        """Returns the maximum sequence length (i.e. max capacity) of the cache object"""
        return self.self_attention_cache.get_max_length(layer_idx)

    def reset(self):
        self.self_attention_cache.reset()
        self.cross_attention_cache.reset()
        for layer_idx in self.is_updated:
            self.is_updated[layer_idx] = False

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        self.self_attention_cache.reorder_cache(beam_idx)
        self.cross_attention_cache.reorder_cache(beam_idx)

    def check_dynamic_cache(self, method: str):
        if not (
            isinstance(self.self_attention_cache, DynamicCache)
            and isinstance(self.cross_attention_cache, DynamicCache)
        ):
            raise TypeError(
                f"`{method}` is only defined for dynamic cache, got {self.self_attention_cache.__str__()} for the self "
                f"attention cache and {self.cross_attention_cache.__str__()} for the cross attention cache."
            )

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        self.self_attention_cache.crop(tokens_to_remove)

    def batch_repeat_interleave(self, repeats: int):
        """Repeat the cache `repeats` times in the batch dimension. Used in contrastive search (on the Hub)."""
        self.check_dynamic_cache(self.batch_repeat_interleave.__name__)
        self.self_attention_cache.batch_repeat_interleave(repeats)
        self.cross_attention_cache.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices: torch.Tensor):
        """Only keep the `indices` in the batch dimension of the cache. Used in contrastive search (on the Hub)."""
        self.check_dynamic_cache(self.batch_select_indices.__name__)
        self.self_attention_cache.batch_select_indices(indices)
        self.cross_attention_cache.batch_select_indices(indices)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.self_attention_cache.get_mask_sizes(query_length, layer_idx)

    @property
    def is_sliding(self):
        return self.self_attention_cache.is_sliding

    @property
    def is_linear(self):
        return self.self_attention_cache.is_linear

    @property
    def is_dummy(self):
        return self.self_attention_cache.is_dummy

    @property
    def is_compileable(self) -> bool:
        return self.self_attention_cache.is_compileable

    @property
    def is_croppable(self) -> bool:
        return self.self_attention_cache.is_croppable

    @property
    def supports_deferred_rollback(self):
        return self.self_attention_cache.supports_deferred_rollback

    @property
    def supports_assisted_rollback(self):
        return self.self_attention_cache.supports_assisted_rollback

    def assisted_recording(self, budget):
        return self.self_attention_cache.assisted_recording(budget)

    def deferred_recording(self):
        return self.self_attention_cache.deferred_recording()

    def activate_past_recording(self, **kwargs):
        self.self_attention_cache.activate_past_recording(**kwargs)

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return self.self_attention_cache.get_recurrent_states_to_keep(layer_idx)



class MtpCache(DynamicCache):
    def get_query_offset(self, layer_idx: int = 0):
        # Queries of MTP depth k run k+1 tokens ahead of the main_model, i.e. they have an offset of k+1
        mtp_offset = layer_idx + 1
        return super().get_query_offset(layer_idx) + mtp_offset

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        mtp_offset = layer_idx + 1
        kv_length, kv_offset = super().get_mask_sizes(query_length, layer_idx)
        return kv_length, kv_offset + mtp_offset


class DFlashCache(DynamicCache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._previous_number_of_accepted_tokens = 0

    def set_previous_accepted_tokens(self, number_of_accepted_tokens: int):
        self._previous_number_of_accepted_tokens = number_of_accepted_tokens

    def get_query_offset(self, layer_idx: int = 0):
        # During one forward, the hidden states that will create queries do NOT have the same length as those that will create k/v, so
        # all the kv length is shifted by the previous number of accepted tokens, that will be added to k/v inside the Attention
        return super().get_query_offset(layer_idx) + self._previous_number_of_accepted_tokens

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        # During one forward, the hidden states that will create queries do NOT have the same length as those that will create k/v, so
        # all the kv length is shifted by the previous number of accepted tokens, that will be added to k/v inside the Attention
        kv_length, kv_offset = super().get_mask_sizes(query_length, layer_idx)
        return kv_length + self._previous_number_of_accepted_tokens, kv_offset


class KVSharingDict(UserDict[str, tuple[torch.Tensor, ...]]):
    """
    A lightweight dict-like container used to share the KV cache between layers. Maps key -> tuple of cache tensors.
    Inherits from UserDict so it won't trip isinstance(..., dict) and thus it won't be altered by torch's FSDP2 helpers,
    which would be an issue. It also has a .to() method so that accelerate's `send_to_device` can move it from device to
    device. Because the device map usually maps contiguous layers to the same device, the .to() method is in-place: this
    means that once we enter a new layer group on a new device, the shared KV states don't need to be moved again.
    """

    def to(self, device: torch.device, non_blocking: bool = False) -> "KVSharingDict":
        keys = list(self.keys())
        for key in keys:
            self[key] = tuple(v.to(device, non_blocking=non_blocking) for v in self[key])
        return self


__all__ = [
    "ALL_COMPRESSED_CACHES",
    "Cache",
    "CacheLayerMixin",
    "CacheLayerStorageSnapshot",
    "CacheStorageSnapshot",
    "DummyLayer",
    "DynamicCache",
    "DynamicCompressedLayer",
    "DynamicLayer",
    "DynamicSlidingWindowLayer",
    "EncoderDecoderCache",
    "KVSharingDict",
    "LinearAttnAndFullAttnLayer",
    "LinearAttnCacheLayerMixin",
    "LinearAttnLayer",
    "MtpCache",
    "QuantizedCache",
    "StaticCache",
    "StaticLayer",
    "StaticSlidingWindowLayer",
    "snapshot_cache_storage",
]
