# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV reference cache for arXiv:2612.02036."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import groupby
from typing import Literal

import torch

from gptqmodel_torch.kv_codec import (
    _CPTC_TAPS,
    KVBitsConfig,
    _codec_tables,
    _unrotate,
    replay_rows,
    seal_rows,
)
from gptqmodel_torch.kv_codec import _encode as _encode

from .turboquant import (
    TurboQuantDynamicCache,
    TurboQuantLayer,
    _TurboQuantState,
)


_ValueScaleFit = Literal["per-token", "four-token"]
_TwoDirectionFit = bool | _ValueScaleFit


@dataclass(frozen=True, kw_only=True)
class SealKVConfig:
    """Shared cache settings and optional per-attention-module feature overrides."""

    bits: KVBitsConfig = field(default_factory=KVBitsConfig)
    seed: int = 0
    codebook: str = "cptc"
    balance: bool = False
    two_direction_fit: _TwoDirectionFit = False
    dynamic: dict[str, dict[str, _TwoDirectionFit]] | None = None

    def for_module(self, name):
        if self.dynamic is None:
            return self
        from ..quantization.config import dynamic_get

        features = dynamic_get(self.dynamic, name)
        if features is False:
            features = {"balance": False, "two_direction_fit": False}
        return replace(self, dynamic=None, **(features or {}))

    @classmethod
    def qk_balanced_rate2(cls, *, seed=0):
        """Qubitium's experimental Qwen3 MLX preset for RoPE-pair balancing."""
        return cls(bits=KVBitsConfig(2, 2), seed=seed, codebook="cptc-rate2", balance=True)

    @classmethod
    def qk_balanced_rate3(cls, *, seed=0):
        """Experimental K3V3 with the rate-3 CPTC table and QK balancing."""
        return cls(bits=KVBitsConfig(3, 3), seed=seed, codebook="cptc-rate3", balance=True)

    @classmethod
    def qk_balanced_rate4(cls, *, seed=0):
        """Experimental K4V4 with the stock rate-4 CPTC table and QK balancing."""
        return cls(bits=KVBitsConfig(4, 4), seed=seed, codebook="cptc", balance=True)

    @classmethod
    def value_contrast_rate2(cls, *, seed=0, value_scales: _ValueScaleFit | None = None):
        """Qubitium's MLX K2V2 fit, optionally with per-token or four-token value scales."""
        if value_scales is not None and value_scales not in ("per-token", "four-token"):
            raise ValueError('value_scales must be "per-token", "four-token", or None')
        fit = True if value_scales is None else value_scales
        return cls(bits=KVBitsConfig(2, 2), seed=seed, codebook="cptc-rate2", two_direction_fit=fit)

    def __post_init__(self):
        if not isinstance(self.bits, KVBitsConfig):
            raise TypeError("bits must be a KVBitsConfig")
        if type(self.balance) is not bool:
            raise TypeError("balance must be boolean")
        fit = self.two_direction_fit
        if not isinstance(fit, bool) and (not isinstance(fit, str) or fit not in ("per-token", "four-token")):
            raise ValueError('two_direction_fit must be boolean, "per-token", or "four-token"')
        if self.dynamic is not None:
            if not isinstance(self.dynamic, dict) or not all(isinstance(key, str) for key in self.dynamic):
                raise TypeError("dynamic must map module patterns to feature overrides")
            for overrides in self.dynamic.values():
                if not isinstance(overrides, dict) or overrides.keys() - {"balance", "two_direction_fit"}:
                    raise ValueError("SealKV dynamic rules accept balance and two_direction_fit")
                replace(self, dynamic=None, **overrides)
        if self.two_direction_fit and (self.bits.key, self.bits.value, self.codebook) != (2, 2, "cptc-rate2"):
            raise ValueError("SealKV value contrast requires shared cptc-rate2 K2V2")
        if self.codebook not in (*_CPTC_TAPS, "1mad"):
            raise ValueError("SealKV codebook must be cptc, cptc-rate2, cptc-rate3 or 1mad")
        if self.balance and (
            self.bits.key != self.bits.value or self.codebook != {2: "cptc-rate2", 3: "cptc-rate3", 4: "cptc"}[self.bits.key]
        ):
            raise ValueError("QK balancing requires matching K/V widths and the corresponding CPTC table")
        if type(self.seed) is not int:
            raise TypeError("SealKV seed must be an integer")


class _DenseTail(dict):
    """Logical tail views over a bounded GPU allocation."""

    __slots__ = ("storage", "length")

    def __init__(self, storage, length):
        super().__init__()
        self.storage = storage
        self.length = length

    def _view(self, tensor):
        return tensor[..., : self.length, :]

    def __getitem__(self, name):
        if self.storage is None:
            return dict.__getitem__(self, name)
        return self._view(self.storage[name])

    def get(self, name, default=None):
        if self.storage is None:
            return dict.get(self, name, default)
        tensor = self.storage.get(name)
        return default if tensor is None else self._view(tensor)

    def __iter__(self):
        if self.storage is None:
            return dict.__iter__(self)
        return iter(self.storage)

    def __len__(self):
        if self.storage is None:
            return dict.__len__(self)
        return len(self.storage)

    def __contains__(self, name):
        if self.storage is None:
            return dict.__contains__(self, name)
        return name in self.storage

    def keys(self):
        if self.storage is None:
            return dict.keys(self)
        return self.storage.keys()

    def values(self):
        if self.storage is None:
            return dict.values(self)
        return [self._view(tensor) for tensor in self.storage.values()]

    def items(self):
        if self.storage is not None:
            return [(name, self._view(tensor)) for name, tensor in self.storage.items()]
        return dict.items(self)

    def copy(self):
        return dict(self.items())

    def __setitem__(self, name, tensor):
        # Reorder/repeat replace the records and their original backing storage.
        if self.storage is not None:
            storage = self.storage
            self.storage = None
            for key, value in storage.items():
                dict.__setitem__(self, key, self._view(value))
        dict.__setitem__(self, name, tensor)

    def __eq__(self, other):
        # Equality follows the visible records regardless of reserved capacity.
        if isinstance(other, _DenseTail):
            if self.storage is not None and other.storage is not None:
                return self.storage is other.storage and self.length == other.length
            self = dict(self.items())
            other = dict(other.items())
        elif self.storage is not None:
            self = dict(self.items())
        return dict.__eq__(self, other)


class _PackedBlock(dict):
    """A block view with a reference to the contiguous batch that owns it."""

    __slots__ = ("group", "index")

    def __init__(self, fields, group, index):
        super().__init__(fields)
        self.group = group
        self.index = index

    def __setitem__(self, key, value):
        # Beam reorder and batch repeat replace the block's original views.
        super().__setitem__(key, value)
        self.group = None


def _packed_blocks(packed):
    return (
        _PackedBlock(zip(packed, fields), packed, index)
        for index, fields in enumerate(zip(*(tensor.unbind(0) for tensor in packed.values())))
    )


class _ArenaBlock(Mapping):
    """Resolve packed field views only when a consumer reads this block."""

    __slots__ = ("arena", "index")

    def __init__(self, arena, index):
        self.arena = arena
        self.index = index

    def __getitem__(self, field):
        return self.arena[field][self.index]

    def __iter__(self):
        return iter(self.arena)

    def __len__(self):
        return len(self.arena)

    def __contains__(self, field):
        return field in self.arena


def _packed_group_view(group, fields):
    first = group[0]
    if isinstance(first, _PackedBlock) and first.group is not None and all(
        isinstance(block, _PackedBlock)
        and block.group is first.group
        and block.index == first.index + i
        for i, block in enumerate(group)
    ):
        end = first.index + len(group)
        if first.index == 0 and end == first.group[fields[0]].shape[0]:
            return first.group
        return {key: first.group[key][first.index:end] for key in fields}
    return None


def _decode_append(key, value, new_tail, in_place, shift, out_stride):
    if key.is_contiguous() and value.is_contiguous():
        if in_place and shift == 0:
            # The kernel already holds the tail storage as its TK/TV operands,
            # so an in-place append only needs the incoming token.
            return key, value
        return key, value, new_tail["k"], new_tail["v"], in_place, shift, out_stride
    return (
        key, value, new_tail["k"], new_tail["v"],
        in_place, shift, out_stride,
        key.stride(0), key.stride(1), key.stride(3),
        value.stride(0), value.stride(1), value.stride(3),
    )


class _SealKVState(_TurboQuantState):
    """Immutable codec tensors and attention workspace owned by one cache."""

    def __init__(self, config):
        if config.dynamic:
            raise ValueError("SealKV dynamic feature selection requires MLX generation")
        if config.two_direction_fit is True or config.two_direction_fit == "four-token":
            raise ValueError(
                "SealKV key two-direction and four-token value fits require an MLX cache; "
                "CUDA supports two_direction_fit='per-token' value scales"
            )
        if config.balance:
            raise ValueError("SealKV QK-Balanced Rate requires Qwen3 MLX generation")
        super().__init__(config)
        self._tables: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._lookups: dict[tuple[int, torch.device], torch.Tensor] = {}
        self.attn_workspace = []

    def codec_tables(self, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (width, device)
        tables = self._tables.get(key)
        if tables is None:
            signs, book = _codec_tables(width, self.config.seed, self.config.codebook)
            tables = signs.to(device), book.to(device)
            self._tables[key] = tables
        return tables

    def codec_lookup(self, width: int, device: torch.device) -> torch.Tensor:
        # The codebook is built on the BF16 grid, so a BF16 table is exact.
        # Attention reads it per decoded element; half the bytes is half the
        # lookup traffic in the packed tile.
        key = (width, device)
        table = self._lookups.get(key)
        if table is None:
            _, book = self.codec_tables(width, device)
            table = book.to(torch.bfloat16)
            self._lookups[key] = table
        return table


class SealKVLayer(TurboQuantLayer):
    _STORAGE_SNAPSHOT_KIND = "packed_kv"
    sink_size = 128
    window = 256
    block_size = 16

    def __init__(self, state):
        super().__init__(state)
        self._arena = None
        self._arena_used = 0
        self._attn_workspace = state.attn_workspace
        self._attn_ptrs = [None, None, None]
        self._encode_ptrs = [None, None, None, None, None]
        self._grouped_query_key = None
        self._grouped_query = False
        self._attn_plan_key = None
        self._attn_plan = None
        self._seal_chunk_limit = None
        self.mlx_backend = None

    def _prepare(self):
        self.signs, self.book = self.state.codec_tables(self.head_dim, self.device)
        self.book_lookup = self.state.codec_lookup(self.head_dim, self.device)
        self._key_bits = self.state.config.bits.key
        self._value_bits = self.state.config.bits.value
        self._attn_codec = (self.book_lookup, self.signs, self._key_bits, self._value_bits)
        self.cuda_backend = None
        self.mlx_backend = None
        if self.device.type == "cuda":
            from . import sealkv_cuda

            if sealkv_cuda.supported(self.signs):
                self.cuda_backend = sealkv_cuda
        elif self.device.type == "mps":
            from . import sealkv_mlx

            self.mlx_backend = sealkv_mlx
        self.value_scale_fit = self.cuda_backend is not None and self.state.config.two_direction_fit == "per-token"
        if self.state.config.two_direction_fit == "per-token" and not self.value_scale_fit:
            raise ValueError(
                "SealKV per-token value scales require a CUDA cache or the MLX value-contrast preset"
            )

    def _seal(self, block, out=None):
        if out is None and self.cuda_backend is not None:
            keys = block["k"]
            if keys.ndim == 5 and keys.shape[0] > 1:
                limit = self._seal_chunk_limit
                if limit is None:
                    rows_per_block = self.batch_size * self.num_heads * self.block_size
                    # Bound the FP32 rotation staging to 8 MiB while keeping
                    # the block group large enough to amortize launches.
                    row_budget = max(
                        rows_per_block, (8 << 20) // (2 * self.head_dim * 4),
                    )
                    limit = max(1, row_budget // rows_per_block)
                    self._seal_chunk_limit = limit
                if keys.shape[0] > limit and keys.numel():
                    parts = [
                        self._seal_block(
                            {name: tensor[start:start + limit] for name, tensor in block.items()},
                        )
                        for start in range(0, keys.shape[0], limit)
                    ]
                    return {
                        field: torch.cat([part[field] for part in parts], dim=0)
                        for field in parts[0]
                    }
        return self._seal_block(block, out)

    def _seal_block(self, block, out=None):
        record = {}
        key_bits, value_bits = self._key_bits, self._value_bits
        keys, values = block["k"], block["v"]
        internal_aligned = out is None
        if out is not None and (
            self.cuda_backend is None or not keys.numel() or keys.shape[-2] != self.block_size
        ):
            raise ValueError("SealKV sealed output buffers require a CUDA block seal")
        pair_rows = keys.numel() // self.head_dim if keys.numel() else 0
        can_pair = (
            self.cuda_backend is not None and key_bits == value_bits
            and keys.numel() and keys.shape == values.shape
            and keys.dtype == values.dtype and keys.device == values.device
            and keys.stride() == values.stride()
            and keys.shape[-2] == self.block_size and pair_rows <= 512
        )
        if can_pair:
            stacked = self.cuda_backend.rotate_pair_for_sealing_stacked(
                keys, values, self.signs, pointer_cache=self._encode_ptrs,
            )
            rotated = {"k": stacked[0], "v": stacked[1]}
            # One reduction covers both operands; each slice reduces exactly
            # like the separate call it replaces.
            combined = stacked.mean(-2, keepdim=True)
            means = {"k": combined[0], "v": combined[1]}
            pair_out = None
            if out is not None:
                pair_out = tuple(
                    tuple(out[name + suffix] for suffix in ("_codes", "_mean", "_step", "_scale"))
                    for name in ("k", "v")
                )
            encoded = self.cuda_backend.center_encode_pair(
                rotated["k"], rotated["v"], means["k"], means["v"],
                key_bits, value_bits, self.book, out=pair_out, fit_scale=self.value_scale_fit,
                internal_aligned=internal_aligned, pointer_cache=self._encode_ptrs,
            )
            for index, name in enumerate(("k", "v")):
                codes, packed_mean, step, scale = encoded[index]
                record[name + "_codes"] = codes
                record[name + "_scale"] = scale
                record[name + "_mean"] = packed_mean
                record[name + "_step"] = step
            return record
        for name, bits in (("k", key_bits), ("v", value_bits)):
            rows = block[name]
            rotated = (
                self.cuda_backend.rotate_for_sealing(rows, self.signs)
                if self.cuda_backend and rows.numel()
                else _unrotate(rows.float(), self.signs)
            )
            mean = rotated.mean(-2, keepdim=True)
            if self.cuda_backend and rows.numel() and rows.shape[-2] == self.block_size:
                single_out = None
                if out is not None:
                    single_out = tuple(
                        out[name + suffix] for suffix in ("_codes", "_mean", "_step", "_scale")
                    )
                codes, packed_mean, step, scale = self.cuda_backend.center_encode(
                    rotated, mean, bits, self.book, out=single_out,
                    fit_scale=self.value_scale_fit and name == "v",
                    internal_aligned=internal_aligned, pointer_cache=self._encode_ptrs,
                )
            else:
                codes, packed_mean, step, scale = seal_rows(
                    rotated, mean, bits, self.book, self.mlx_backend,
                )
            del rotated
            record[name + "_codes"] = codes
            record[name + "_scale"] = scale
            record[name + "_mean"] = packed_mean
            record[name + "_step"] = step
        return record

    def _seal_arena_prefix(self, tail, arena, slot):
        """Seal the first block of a full tail directly into an arena slot."""
        if isinstance(tail, _DenseTail) and tail.storage is not None:
            keys, values = tail.storage["k"], tail.storage["v"]
        else:
            keys, values = tail["k"], tail["v"]
        if (
            self.cuda_backend is None
            or keys.shape != values.shape
            or keys.dtype != values.dtype
            or keys.device != values.device
            or keys.stride() != values.stride()
            or keys.shape[-2] < self.block_size
        ):
            return False
        rows = keys.shape[0] * keys.shape[1] * self.block_size
        stacked = self.cuda_backend.rotate_pair_for_sealing_stacked(
            keys, values, self.signs, tokens=self.block_size, internal_aligned=True,
            pointer_cache=self._encode_ptrs,
        )
        combined = stacked.mean(-2, keepdim=True)
        if self._key_bits == self._value_bits and rows <= 512:
            self.cuda_backend.center_encode_pair(
                stacked[0], stacked[1], combined[0], combined[1],
                self._key_bits, self._value_bits, self.book,
                arena=arena, slot=slot, fit_scale=self.value_scale_fit,
                internal_aligned=True, pointer_cache=self._encode_ptrs,
            )
        else:
            for index, (name, bits) in enumerate((("k", self._key_bits), ("v", self._value_bits))):
                self.cuda_backend.center_encode(
                    stacked[index], combined[index], bits, self.book,
                    arena=arena, slot=slot, name=name,
                    fit_scale=self.value_scale_fit and name == "v",
                    internal_aligned=True, pointer_cache=self._encode_ptrs,
                )
        return True

    def _read(self, chunk, name, bits):
        if name in chunk:
            return chunk[name]
        if self.cuda_backend and chunk[name + "_codes"].numel():
            return self.cuda_backend.replay(chunk, name, bits, self.book, self.signs, self.dtype)
        if self.mlx_backend and chunk[name + "_codes"].numel():
            return self.mlx_backend.replay_torch(
                chunk, name, bits, self.book, self.signs, self.dtype,
            )
        return replay_rows(
            chunk[name + "_codes"], chunk[name + "_mean"], chunk[name + "_step"], chunk[name + "_scale"],
            bits, self.book, self.signs, self.dtype,
        )

    def _materialize_cuda(self, chunks):
        middle = chunks[1:-1]
        prefix, tail = chunks[0], chunks[-1]
        start = prefix["k"].shape[-2]
        end = start + len(middle) * self.block_size
        shape = (self.batch_size, self.num_heads, end + tail["k"].shape[-2], self.head_dim)
        group_size = self._cuda_block_group_limit()
        # Staging preserves the packed prefix already backed by the arena.
        # Newly sealed blocks may still be in separate allocations.
        cached = self._arena_used if self._arena is not None else 0
        suffixes = ("_codes", "_mean", "_scale", "_step")
        widths = (self._key_bits, self._value_bits)
        output = []
        for name, bits in zip(("k", "v"), widths):
            dense = prefix[name].new_empty(shape)
            dense[..., :start, :].copy_(prefix[name])
            dense[..., end:, :].copy_(tail[name])
            if cached:
                packed = {name + suffix: self._arena[name + suffix][:cached] for suffix in suffixes}
                self.cuda_backend.replay(
                    packed, name, bits, self.book, self.signs, self.dtype,
                    out=dense, token_offset=start,
                )
            output.append(dense)
        output = tuple(output)
        if cached < len(middle):
            # Longer contexts benefit from fewer launches despite the extra packed pointers.
            max_replay_groups = 16 if shape[-2] >= 32768 else 8
            fields = tuple(name + suffix for name in ("k", "v") for suffix in suffixes)
            i = cached
            while i < len(middle):
                records = middle[i:i + group_size]
                packed = _packed_group_view(records, fields)
                if packed is None:
                    packed = {key: torch.stack([block[key] for block in records]) for key in fields}
                    groups = (packed,)
                else:
                    groups = (packed,)
                    # Keep launch variants to powers of two and reuse only intact groups.
                    remaining_groups = (len(middle) - i) // group_size
                    if remaining_groups >= 2:
                        group_count = min(max_replay_groups, 1 << (remaining_groups.bit_length() - 1))
                        views = [packed]
                        for offset in range(i + group_size, i + group_count * group_size, group_size):
                            view = _packed_group_view(middle[offset:offset + group_size], fields)
                            if view is None:
                                break
                            views.append(view)
                        groups = tuple(views[:1 << (len(views).bit_length() - 1)])
                self.cuda_backend.replay_pairs(
                    groups, *widths, self.book, self.signs, self.dtype,
                    out=output, token_offset=start + i * self.block_size,
                )
                i += len(groups) * group_size
        return output

    def _materialize(self, chunks):
        if self.cuda_backend and self.batch_size and self.num_heads and len(chunks) > 3:
            return self._materialize_cuda(chunks)
        return self._materialize_direct(chunks)

    def _materialize_direct(self, chunks):
        # Fill one bounded dense destination instead of collecting every
        # decoded chunk before torch.cat, which kept two dense planes live.
        outputs = []
        for name, bits in (("k", self._key_bits), ("v", self._value_bits)):
            lengths = [
                chunk[name].shape[-2] if name in chunk else chunk[name + "_codes"].shape[-2]
                for chunk in chunks
            ]
            dense = torch.empty(
                (self.batch_size, self.num_heads, sum(lengths), self.head_dim),
                dtype=self.dtype, device=self.device,
            )
            offset = 0
            for chunk, length in zip(chunks, lengths):
                dense[..., offset:offset + length, :].copy_(self._read(chunk, name, bits))
                offset += length
            outputs.append(dense)
        return tuple(outputs)

    def materialize(self):
        if not self.is_initialized:
            raise RuntimeError("SealKV cache has not been initialized")
        return self._materialize(self._chunks) if self._chunks else self._empty()

    def _cuda_block_group_limit(self):
        rows_per_block = self.batch_size * self.num_heads * self.block_size
        return max(8, min(64, 8192 // max(1, rows_per_block)))

    def _extend_dense_tail(self, tail, incoming):
        old_length = tail["k"].shape[-2]
        length = old_length + incoming["k"].shape[-2]
        if isinstance(tail, _DenseTail) and tail.storage is not None:
            storage = tail.storage
        else:
            storage = {
                name: tensor.new_empty((*tensor.shape[:-2], self.window, tensor.shape[-1]))
                for name, tensor in tail.items()
            }
            for name, tensor in storage.items():
                tensor[..., :old_length, :].copy_(tail[name])
        # Only write past the published prefix. A failed attention call leaves
        # every value in the old logical tail intact.
        for name, tensor in storage.items():
            tensor[..., old_length:length, :].copy_(incoming[name])
        return _DenseTail(storage, length)

    def _stage_seal_split(self, chunks, tail, incoming):
        """Seal complete blocks from a dense tail and incoming rows.

        The combined token sequence is read from the tail and incoming tensors
        directly. Only a block that straddles the tail boundary is assembled in
        a scratch tensor, so the update never concatenates every incoming row
        into one full-length copy.
        """
        block = self.block_size
        tail_len = tail["k"].shape[-2]
        tokens = incoming["k"].shape[-2]
        length = tail_len + tokens
        sealed = max(0, length - self.window + block - 1) // block * block
        blocks = sealed // block
        group_limit = self._cuda_block_group_limit()

        def append_group(tensors, count):
            if count == 1:
                chunks.append(self._seal(tensors))
                return
            grouped = {
                name: tensor.unflatten(-2, (count, block)).movedim(-3, 0)
                for name, tensor in tensors.items()
            }
            chunks.extend(_packed_blocks(self._seal(grouped)))

        # Complete blocks that lie entirely inside the dense tail.
        tail_blocks = min(blocks, tail_len // block)
        for start in range(0, tail_blocks, group_limit):
            count = min(group_limit, tail_blocks - start)
            first = start * block
            tensors = {
                name: tensor[..., first:first + count * block, :]
                for name, tensor in tail.items()
            }
            append_group(tensors, count)

        next_block = tail_blocks
        if next_block < blocks and tail_len % block:
            # One block crosses from the dense tail into the incoming rows.
            left = tail_len - next_block * block
            right = block - left
            tensors = {}
            for name, tensor in tail.items():
                incoming_rows = incoming[name]
                assembled = tensor.new_empty((*tensor.shape[:-2], block, tensor.shape[-1]))
                assembled[..., :left, :].copy_(tensor[..., next_block * block:, :])
                assembled[..., left:, :].copy_(incoming_rows[..., :right, :])
                tensors[name] = assembled
            append_group(tensors, 1)
            next_block += 1

        # Remaining blocks lie entirely inside the incoming rows.
        start = next_block
        while start < blocks:
            count = min(group_limit, blocks - start)
            first = start * block - tail_len
            tensors = {
                name: tensor[..., first:first + count * block, :]
                for name, tensor in incoming.items()
            }
            append_group(tensors, count)
            start += count

        remaining = length - sealed
        if remaining <= tokens:
            chunks.append({
                name: tensor[..., tokens - remaining:, :].clone(
                    memory_format=torch.contiguous_format,
                )
                for name, tensor in incoming.items()
            })
        else:
            prefix = remaining - tokens
            chunks.append({
                name: torch.cat((tensor[..., tail_len - prefix:, :], incoming[name]), -2)
                for name, tensor in tail.items()
            })
        return chunks

    def _stage(self, key_states, value_states):
        try:
            return self._stage_impl(key_states, value_states)
        finally:
            # Grouped prefill passes short-lived contiguous rotation copies.
            # Keep the last group's pointers hot within this call only.
            self._encode_ptrs[4] = None

    def _stage_impl(self, key_states, value_states):
        self.lazy_initialization(key_states, value_states)
        self._validate_update(key_states, value_states)
        chunks = self._chunks.copy()
        incoming = {"k": key_states, "v": value_states}
        # The first and last records are dense. Copy slices so a short tail
        # cannot keep the entire prefill allocation alive.
        if self._seq_len < self.sink_size:
            count = min(self.sink_size - self._seq_len, key_states.shape[-2])
            sink = {n: x[..., :count, :].clone(memory_format=torch.contiguous_format) for n, x in incoming.items()}
            if chunks:
                sink = {n: torch.cat((chunks[0][n], x), -2) for n, x in sink.items()}
            chunks = [sink]
            incoming = {n: x[..., count:, :] for n, x in incoming.items()}
        elif len(chunks) > 1 and "k" in chunks[-1]:
            tail = chunks.pop()
            if self.cuda_backend:
                tokens = key_states.shape[-2]
                remaining = self.window - tail["k"].shape[-2]
                if self.batch_size > 1 and 0 < tokens <= remaining:
                    chunks.append(self._extend_dense_tail(tail, incoming))
                    return chunks
                if remaining == 0 and tokens == 1:
                    # Seal directly from the old tail and copy only the retained rows.
                    chunks.append(self._seal({n: x[..., :self.block_size, :] for n, x in tail.items()}))
                    chunks.append({n: torch.cat((tail[n][..., self.block_size:, :], x), -2) for n, x in incoming.items()})
                    return chunks
                if tail["k"].shape[-2] + tokens > self.window:
                    return self._stage_seal_split(chunks, tail, incoming)
            incoming = {n: torch.cat((tail[n], x), -2) for n, x in incoming.items()}
            if incoming["k"].shape[-2] <= self.window:
                chunks.append(incoming)
                return chunks
        length = incoming["k"].shape[-2]
        sealed = max(0, length - self.window + self.block_size - 1) // self.block_size * self.block_size
        blocks = sealed // self.block_size
        group_limit = self._cuda_block_group_limit() if self.cuda_backend else 1
        for start in range(0, blocks, group_limit):
            count = min(group_limit, blocks - start)
            tensors = {
                name: value[..., start * self.block_size:(start + count) * self.block_size, :]
                for name, value in incoming.items()
            }
            if count == 1:
                chunks.append(self._seal(tensors))
            else:
                grouped = {
                    name: value.unflatten(-2, (count, self.block_size)).movedim(-3, 0)
                    for name, value in tensors.items()
                }
                packed = self._seal(grouped)
                chunks.extend(_packed_blocks(packed))
        if length > sealed:
            chunks.append(
                {n: x[..., sealed:, :].clone(memory_format=torch.contiguous_format) for n, x in incoming.items()}
            )
        return chunks

    @torch.no_grad()
    def update(self, key_states, value_states, *args, **kwargs):
        was_initialized = self.is_initialized
        try:
            chunks = self._stage(key_states, value_states)
            output = self._materialize(chunks) if self._seq_len else (key_states, value_states)
        except BaseException:
            if not was_initialized:
                # Ordinary update has not used the shared packed-attention
                # workspace. Roll back only this layer's initialization.
                super().reset()
            raise
        self._chunks = chunks
        self._seq_len += key_states.shape[-2]
        return output

    def _stage_arena(self, chunks):
        # [block, batch, kv_head, ...] keeps token payloads and mean records
        # directly addressable by the attention kernel. Only newly sealed
        # blocks need a copy. Chunk views keep ordinary cache iteration valid.
        count = len(chunks) - 2
        arena = self._arena
        used = self._arena_used
        if count == used:
            return arena
        if arena is None or arena["k_codes"].shape[0] < count:
            # Limit reserved KV memory at long context. Grow geometrically
            # while leaving at most about one eighth of a large arena free.
            capacity = max(count, used + max(1, used // 8))
            if capacity >= 16:
                capacity = (capacity + 15) // 16 * 16
            first = chunks[1]
            if arena is None and capacity == count and isinstance(first, _PackedBlock):
                packed = first.group
                if (
                    packed is not None and packed["k_codes"].shape[0] == count
                    and _packed_group_view(chunks[1:-1], tuple(packed)) is packed
                ):
                    # The entire prefill group already has the arena layout.
                    chunks[1:-1] = [_ArenaBlock(packed, index) for index in range(count)]
                    self._attn_ptrs = [None, None, None]
                    self._encode_ptrs = [None, None, None, None, None]
                    return packed
            if arena is None:
                grown = {n: t.new_empty((capacity, *t.shape)) for n, t in chunks[1].items()}
            else:
                # Grow each field in place. ``resize_`` copies only that field's
                # prefix before releasing its old storage, so the replacement
                # arena never overlaps the complete old arena.
                grown = {}
                for name in chunks[1]:
                    tensor = arena[name]
                    tensor.resize_(capacity, *tensor.shape[1:])
                    grown[name] = tensor
            arena = grown
            self._attn_ptrs = [None, None, None]
            self._encode_ptrs = [None, None, None, None, None]
            start = 0
        else:
            start = used
        new_chunks = chunks[1 + used : 1 + count]
        if count == used + 1:
            for name, tensor in arena.items():
                tensor[used].copy_(new_chunks[0][name])
        else:
            fields = tuple(arena)
            spans = []
            for _, blocks in groupby(new_chunks, key=lambda block: id(getattr(block, "group", None))):
                records = list(blocks)
                packed = _packed_group_view(records, fields)
                spans.append((packed, records))
            direct = any(packed is not None for packed, _ in spans)
            for name, tensor in arena.items():
                destination = tensor[used:count]
                if direct:
                    sources = []
                    for packed, records in spans:
                        if packed is None:
                            sources.extend(record[name].reshape(-1) for record in records)
                        else:
                            sources.append(packed[name].view(-1))
                    # Concatenate contiguous flat buffers so CUDA can batch the copies.
                    torch.cat(sources, out=destination.view(-1))
                else:
                    torch.stack([block[name] for block in new_chunks], out=destination)
        chunks[1 + start:1 + count] = [_ArenaBlock(arena, index) for index in range(start, count)]
        return arena

    def reset(self):
        self._arena = None
        self._arena_used = 0
        self._attn_workspace.clear()
        self._attn_ptrs = [None, None, None]
        self._encode_ptrs = [None, None, None, None, None]
        super().reset()

    def _transform_packed_batch(self, transform, batch_size):
        used = self._arena_used
        arena = None
        chunks = [{name: transform(tensor, 0) for name, tensor in self._chunks[0].items()}]
        if self._arena is not None:
            arena = {name: transform(tensor[:used], 1) for name, tensor in self._arena.items()}
            chunks.extend(_ArenaBlock(arena, i) for i in range(used))
        groups = []
        for _, records in groupby(self._chunks[1 + used:], key=lambda block: id(getattr(block, "group", None))):
            records = list(records)
            groups.append((records, _packed_group_view(records, tuple(records[0]))))
        i = 0
        while i < len(groups):
            records, packed = groups[i]
            if packed is None:
                chunks.extend({name: transform(tensor, 0) for name, tensor in record.items()} for record in records)
                i += 1
                continue
            # A prefill can contain many independently sealed packed groups.
            # Merge up to 128 before transforming so each field uses one CUDA
            # launch instead of one launch per group while bounding scratch.
            batch = [packed]
            fields = tuple(packed)
            signature = {name: (tensor.shape[1:], tensor.dtype, tensor.device) for name, tensor in packed.items()}
            i += 1
            while i < len(groups) and len(batch) < 128:
                _, candidate = groups[i]
                if candidate is None or tuple(candidate) != fields:
                    break
                if any(
                    (candidate[name].shape[1:], candidate[name].dtype, candidate[name].device) != signature[name]
                    for name in fields
                ):
                    break
                batch.append(candidate)
                i += 1
            if len(batch) == 1:
                merged = packed
            else:
                merged = {name: torch.cat([item[name] for item in batch], dim=0) for name in fields}
            chunks.extend(_packed_blocks({name: transform(tensor, 1) for name, tensor in merged.items()}))
        if self._mu_k is not None:
            self._mu_k = transform(self._mu_k, 0)
        self._arena = arena
        self._attn_ptrs = [None, None, None]
        self._encode_ptrs = [None, None, None, None, None]
        self._chunks = chunks
        self.batch_size = batch_size

    def _index_transform_packed_batch(self, indices, batch_size):
        """Reorder packed cache state without a merged staging copy."""
        used = self._arena_used
        chunks = [
            {
                name: torch.index_select(tensor, 0, indices)
                for name, tensor in self._chunks[0].items()
            }
        ]
        arena = None
        if self._arena is not None:
            arena = {
                name: torch.index_select(tensor[:used], 1, indices)
                for name, tensor in self._arena.items()
            }
            chunks.extend(_ArenaBlock(arena, i) for i in range(used))
        groups = []
        for _, records in groupby(self._chunks[1 + used:], key=lambda block: id(getattr(block, "group", None))):
            records = list(records)
            groups.append((records, _packed_group_view(records, tuple(records[0]))))
        i = 0
        width = indices.numel()
        while i < len(groups):
            records, packed = groups[i]
            if packed is None:
                chunks.extend(
                    {
                        name: torch.index_select(tensor, 0, indices)
                        for name, tensor in record.items()
                    }
                    for record in records
                )
                i += 1
                continue
            batch = [packed]
            fields = tuple(packed)
            signature = {
                name: (tensor.shape[1:], tensor.dtype, tensor.device)
                for name, tensor in packed.items()
            }
            i += 1
            while i < len(groups) and len(batch) < 128:
                _, candidate = groups[i]
                if candidate is None or tuple(candidate) != fields:
                    break
                if any(
                    (candidate[name].shape[1:], candidate[name].dtype, candidate[name].device)
                    != signature[name]
                    for name in fields
                ):
                    break
                batch.append(candidate)
                i += 1
            transformed = {}
            for name in fields:
                first = batch[0][name]
                count = sum(item[name].shape[0] for item in batch)
                destination = first.new_empty((count, width, *first.shape[2:]))
                offset = 0
                for item in batch:
                    source = item[name]
                    stop = offset + source.shape[0]
                    torch.index_select(
                        source, 1, indices, out=destination[offset:stop],
                    )
                    offset = stop
                transformed[name] = destination
            chunks.extend(_packed_blocks(transformed))
        if self._mu_k is not None:
            self._mu_k = torch.index_select(self._mu_k, 0, indices)
        self._arena = arena
        self._attn_ptrs = [None, None, None]
        self._encode_ptrs = [None, None, None, None, None]
        self._chunks = chunks
        self.batch_size = batch_size

    def reorder_cache(self, beam_idx):
        if not self.cuda_backend or not self._chunks:
            return super().reorder_cache(beam_idx)
        indices = beam_idx.to(device=self.device, dtype=torch.int64).contiguous()
        self._index_transform_packed_batch(indices, indices.numel())

    def batch_repeat_interleave(self, repeats):
        if not self.cuda_backend or not self._chunks:
            return super().batch_repeat_interleave(repeats)
        indices = torch.arange(
            self.batch_size, device=self.device, dtype=torch.int64,
        ).repeat_interleave(repeats)
        self._index_transform_packed_batch(
            indices, self.batch_size * repeats,
        )

    def storage_bytes(self):
        if self._arena is None:
            size = super().storage_bytes()
        else:
            # Count the allocation once, including its reserved capacity.
            size = sum(t.numel() * t.element_size() for t in self._arena.values())
            other = self._chunks[:1] + self._chunks[1 + self._arena_used:]
            size += sum(t.numel() * t.element_size() for block in other for t in block.values())
            if self._mu_k is not None:
                size += self._mu_k.numel() * self._mu_k.element_size()
        tail = self._chunks[-1] if self._chunks else None
        if isinstance(tail, _DenseTail) and tail.storage is not None:
            size += sum(
                (tensor.numel() - tail[name].numel()) * tensor.element_size()
                for name, tensor in tail.storage.items()
            )
        return size

    def _grouped_tiles(self, query, shape=None):
        if shape is None:
            shape = query.shape
        key = (shape[1], query.dtype, shape[-1])
        if key != self._grouped_query_key:
            self._grouped_query_key = key
            self._grouped_query = self.cuda_backend.uses_grouped_tiles(query, self.num_heads)
        return self._grouped_query

    def _decode_attn(self, query, key, value, mask, scale):
        if torch.is_grad_enabled():
            with torch.no_grad():
                return self._decode_attn_impl(query, key, value, mask, scale)
        return self._decode_attn_impl(query, key, value, mask, scale)

    def _decode_attn_impl(self, query, key, value, mask, scale):
        chunks = self._chunks
        tail = chunks[-1]
        chunk_count = len(chunks)
        arena = self._arena
        used = self._arena_used
        append = ()
        reserved = tail.storage if isinstance(tail, _DenseTail) else None
        if reserved is not None:
            tail_k = reserved.get("k")
            tail_length = tail.length
        else:
            tail_k = tail.get("k")
            tail_length = tail_k.shape[-2] if tail_k is not None else 0
        tail_storage = reserved
        tail_rows = tail_length
        tail_shape = tail_k.shape if tail_k is not None else None
        query_shape = query.shape
        key_len = key.shape[-2]
        window = self.window
        if (
            (query_shape[0] == 1 or reserved is not None)
            and query_shape[1] >= 16 and self.head_dim == 128
            and arena is not None and used == chunk_count - 2
            and key_len == 1
            and tail_shape is not None and tail_length < window
            and self._grouped_tiles(query, query_shape)
        ):
            self._validate_update(key, value)
            batch, heads, _, dim = tail_shape
            if reserved is None:
                # Reserve window-sized storage once so later appends write in
                # place instead of allocating and copying the tail each step.
                reserved = {
                    "k": key.new_empty((batch, heads, window, dim)),
                    "v": value.new_empty((batch, heads, window, dim)),
                }
                in_place = False
            else:
                in_place = True
            new_tail = _DenseTail(reserved, tail_length + 1)
            out_stride = window * dim
            append = _decode_append(
                key, value, reserved, in_place, 0, out_stride,
            )
        elif (
            query_shape[-2] == 1
            and self.cuda_backend is not None
            and arena is not None
            and used == chunk_count - 2
            and arena["k_codes"].shape[0] > used
            and tail_shape is not None and tail_length == window
            and key_len == 1
        ):
            # A full tail seals its first block. Write that block directly
            # into the free arena slot instead of copying it afterwards.
            self._validate_update(key, value)
            if not self._seal_arena_prefix(tail, arena, used):
                slot = {
                    name + suffix: arena[name + suffix][used]
                    for name in ("k", "v")
                    for suffix in ("_codes", "_mean", "_step", "_scale")
                }
                block = {
                    "k": tail_k[..., :self.block_size, :],
                    "v": tail["v"][..., :self.block_size, :],
                }
                self._seal(block, out=slot)
            batch, heads, _, dim = tail_shape
            length = window - self.block_size + 1
            scratch = key.new_empty((2, batch, heads, window, dim))
            next_key, next_value = scratch.unbind()
            storage = {"k": next_key, "v": next_value}
            new_tail = _DenseTail(storage, length)
            out_stride = window * dim
            append = _decode_append(
                key, value, storage, False, self.block_size, out_stride,
            )
            chunks = chunks[:-1] + [_ArenaBlock(arena, used), tail]
            chunk_count += 1
        else:
            chunks = self._stage(key, value)
            chunk_count = len(chunks)
            arena = self._stage_arena(chunks)
            tail = chunks[-1]
            tail_storage = tail.storage if isinstance(tail, _DenseTail) else None
            tail_rows = tail.length if tail_storage is not None else tail["k"].shape[-2]
        book_lookup, signs, key_bits, value_bits = self._attn_codec
        blocks = chunk_count - 2
        plan = None
        if mask is None:
            plan_key = (blocks, query_shape[0], query_shape[1], query_shape[-1], query.dtype, self.num_heads)
            if self._attn_plan_key == plan_key:
                plan = self._attn_plan
            else:
                plan = self.cuda_backend._attn_plan(query, chunks[0], blocks, key_bits, value_bits)
                self._attn_plan_key = plan_key
                self._attn_plan = plan
        output = self.cuda_backend._packed_attn(
            query,
            chunks[0],
            tail,
            arena,
            blocks,
            book_lookup,
            signs,
            key_bits,
            value_bits,
            mask,
            scale,
            workspace=self._attn_workspace,
            append=append,
            internal_aligned=True,
            tail_storage=tail_storage,
            tail_length=tail_rows,
            plan=plan,
            pointer_cache=self._attn_ptrs,
        )
        if append:
            # Publish only after attention has successfully dispatched.
            chunks[-1] = new_tail
        self._arena = arena
        self._arena_used = chunk_count - 2
        self._chunks = chunks
        self._seq_len += 1
        return output


class SealKVDynamicCache(TurboQuantDynamicCache):
    layer_class = SealKVLayer
    _state_class = _SealKVState

    def sealkv_decode(self, module, query, key, value, mask, options):
        layer = self.layers[module.layer_idx]
        q_shape = query.shape
        k_shape = key.shape
        seq_len = layer.get_seq_length()
        if (
            module.training
            or torch.is_grad_enabled()
            or q_shape[-2] != 1
            or not layer.is_initialized
            or layer.cuda_backend is None
            or seq_len < layer.sink_size + layer.window
            # The merge reduces at most 65536 splits. At long context a
            # packed split spans 256 tokens plus six dense splits per head.
            or seq_len >= (65536 - 6) * 256
            or q_shape[0] * q_shape[1] > 65535
            or module.config._attn_implementation not in ("eager", "sdpa")
            or options.get("output_attentions")
            or getattr(module.config, "output_attentions", False)
            or module._forward_hooks
            or getattr(module, "sliding_window", None)
            or query.dtype != key.dtype
            or query.device != key.device
            or k_shape[-2] != 1
            or q_shape[0] != k_shape[0]
            or q_shape[-1] != k_shape[-1]
            or not k_shape[1]
            or q_shape[1] % k_shape[1]
            or not query.numel()
        ):
            return None
        if mask is not None and (
            not torch.is_tensor(mask)
            or mask.device != query.device
            or mask.ndim != 4
            or mask.dtype not in (torch.bool, torch.float32, query.dtype)
            or mask.shape[0] not in (1, q_shape[0])
            or mask.shape[1] not in (1, q_shape[1])
            or mask.shape[2] != 1
            or mask.shape[-1] != seq_len + 1
        ):
            return None
        # Gradients are disabled above, so skip the wrapper's second check.
        return layer._decode_attn_impl(query, key, value, mask, module.scaling)
