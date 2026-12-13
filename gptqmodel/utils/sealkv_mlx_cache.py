# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV KV cache for ``mlx_lm`` generation.

The cache keeps the same layout as the Torch :class:`SealKVLayer`: a dense sink
of 128 tokens, packed 16-token blocks once the window is full, and a dense
trailing window. Encoding and replay run on Metal through
:mod:`gptqmodel.utils.sealkv_mlx`; ``update_and_fetch`` materialises the
requested keys and values directly into the tensors used by ``mlx_lm`` attention.
"""

from __future__ import annotations

import mlx.core as mx

from ..quantization.mlx_llvq import llvq_rotate_mlx
from .sealkv import SealKVConfig, _codec_tables
from .sealkv_mlx import _REPLAY_SPANS, encode, replay, replay_cache
from .turboquant_mlx import _pack_codes


class SealKVMlxCache:
    """Packed SealKV cache compatible with ``mlx_lm``'s ``KVCache`` API."""

    sink_size = 128
    window = 256
    block_size = 16

    def __init__(self, config: SealKVConfig, head_dim: int, dtype=mx.float16):
        if not isinstance(config, SealKVConfig):
            raise TypeError("SealKVMlxCache requires a SealKVConfig")
        self.config = config
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.offset = 0
        self._chunks = []
        signs, book = _codec_tables(self.head_dim, config.seed, config.codebook)
        self.signs = mx.array(signs.detach().float().numpy())
        self.book = mx.array(book.detach().float().numpy())

    # -- codec ---------------------------------------------------------
    def _unrotate(self, values):
        shape = values.shape
        hadamard = llvq_rotate_mlx(
            values.astype(mx.float32).reshape(-1, self.head_dim),
            mx.ones_like(self.signs),
            width=self.head_dim,
            blocks=1,
        )
        return hadamard.reshape(shape) * self.signs

    def _seal(self, block):
        record = {}
        for name, bits in (
            ("k", self.config.key_bits), ("v", self.config.value_bits),
        ):
            rotated = self._unrotate(block[name])
            mean = rotated.mean(axis=-2, keepdims=True)
            step = (mx.abs(mean).max(axis=-1, keepdims=True) / 7.0).astype(mx.bfloat16)
            step_f32 = step.astype(mx.float32)
            levels = mx.clip(
                mx.round(mean / mx.maximum(step_f32, 1e-30)), -8, 7,
            ).astype(mx.int32)
            residual = rotated - levels.astype(mx.float32) * step_f32
            rho = mx.maximum(
                mx.std(residual, axis=-1, keepdims=True), 1e-12,
            )
            scale = (rho / 2.0).astype(mx.bfloat16)
            record[name + "_codes"] = encode(
                (2.0 * residual / rho).astype(mx.float32), bits, self.book,
            )
            record[name + "_scale"] = scale
            record[name + "_mean"] = _pack_codes(levels + 8, 4)
            record[name + "_step"] = step
        return record

    def _read(self, chunk, name, bits):
        if name in chunk:
            return chunk[name]
        decoded = replay(
            chunk[name + "_codes"],
            chunk[name + "_mean"],
            chunk[name + "_scale"],
            chunk[name + "_step"],
            self.book,
            self.signs,
            bits=bits,
            dtype=self.dtype,
        )
        if decoded.ndim == 5:
            decoded = decoded.reshape(*decoded.shape[:-3], -1, decoded.shape[-1])
        return decoded

    def _materialize(self, chunks):
        if len(chunks) <= _REPLAY_SPANS + 2 and self._can_replay_spans(chunks):
            return replay_cache(
                chunks, self.book, self.signs, self.config.key_bits, self.config.value_bits,
            )
        return tuple(
            mx.concatenate(
                [self._read(chunk, name, bits) for chunk in chunks], axis=-2,
            )
            for name, bits in (
                ("k", self.config.key_bits), ("v", self.config.value_bits),
            )
        )

    def _can_replay_spans(self, chunks):
        return (
            len(chunks) >= 3
            and self.head_dim in (32, 64, 128, 256)
            and mx.default_device() == mx.gpu
            and all(name in chunk and chunk[name].dtype == self.dtype
                    for chunk in (chunks[0], chunks[-1]) for name in ("k", "v"))
        )

    def _compact_for_decode(self, chunks):
        """Bound replay spans while retaining large immutable packed prefixes."""
        if len(chunks) == _REPLAY_SPANS + 3:
            start = min(
                range(1, len(chunks) - 2),
                key=lambda i: chunks[i]["k_codes"].shape[-3] + chunks[i + 1]["k_codes"].shape[-3],
            )
            stop = start + 2
        else:
            # At the first decode after a chunked prefill, coalesce its prefix once.
            start, stop = 1, len(chunks) - 1
        merged = {
            field: mx.concatenate([chunk[field] for chunk in chunks[start:stop]], axis=-3)
            for field in chunks[start]
        }
        return [*chunks[:start], merged, *chunks[stop:]]

    def _stage(self, key_states, value_states):
        chunks = list(self._chunks)
        incoming = {"k": key_states, "v": value_states}
        if self.offset < self.sink_size:
            count = min(self.sink_size - self.offset, key_states.shape[-2])
            sink = {
                name: value[..., :count, :]
                for name, value in incoming.items()
            }
            if chunks:
                sink = {
                    name: mx.concatenate((chunks[0][name], value), axis=-2)
                    for name, value in sink.items()
                }
            chunks = [sink]
            incoming = {
                name: value[..., count:, :]
                for name, value in incoming.items()
            }
        elif len(chunks) > 1 and "k" in chunks[-1]:
            tail = chunks.pop()
            incoming = {
                name: mx.concatenate((tail[name], value), axis=-2)
                for name, value in incoming.items()
            }
            if incoming["k"].shape[-2] <= self.window:
                chunks.append(incoming)
                return chunks
        length = incoming["k"].shape[-2]
        sealed = (
            max(0, length - self.window + self.block_size - 1)
            // self.block_size
            * self.block_size
        )
        if sealed:
            blocks = {
                name: value[..., :sealed, :].reshape(
                    *value.shape[:-2], sealed // self.block_size,
                    self.block_size, value.shape[-1],
                )
                for name, value in incoming.items()
            }
            chunks.append(self._seal(blocks))
        if length > sealed:
            chunks.append({
                name: value[..., sealed:, :]
                for name, value in incoming.items()
            })
        return chunks

    # -- mlx_lm KVCache API --------------------------------------------
    def update_and_fetch(self, keys, values):
        chunks = self._stage(keys, values)
        if (
            keys.shape[-2] == 1
            and len(chunks) > _REPLAY_SPANS + 2
            and self._can_replay_spans(chunks)
        ):
            chunks = self._compact_for_decode(chunks)
        output = self._materialize(chunks) if self.offset else (keys, values)
        self._chunks = chunks
        self.offset += keys.shape[-2]
        return output

    def keys_and_values(self):
        if not self._chunks:
            return None, None
        return self._materialize(self._chunks)

    @property
    def state(self):
        arrays = []
        for chunk in self._chunks:
            arrays.extend(chunk.values())
        arrays.append(mx.array(self.offset, dtype=mx.int32))
        return arrays

    @state.setter
    def state(self, value):
        if value:
            raise ValueError("SealKVMlxCache does not accept a restored state")

    def is_trimmable(self):
        # Packed blocks cannot be rewound without re-encoding the tail.
        return False

    def trim(self, n):
        return 0

    def make_mask(self, *args, **kwargs):
        from mlx_lm.models.cache import create_attention_mask

        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self):
        return not self._chunks

    def size(self):
        return self.offset

    @property
    def nbytes(self):
        return sum(
            value.nbytes for chunk in self._chunks for value in chunk.values()
        )

    def to_quantized(self, group_size=64, bits=4):
        return self


def _model_dtype(model):
    from mlx.utils import tree_flatten

    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return mx.float16
    for _, value in tree_flatten(parameters()):
        if isinstance(value, mx.array) and value.dtype in (
            mx.float16, mx.bfloat16, mx.float32,
        ):
            return value.dtype
    return mx.float16


def make_sealkv_mlx_cache(model, config: SealKVConfig, dtype=None):
    """Build one :class:`SealKVMlxCache` per decoder layer."""

    if not isinstance(config, SealKVConfig):
        raise TypeError("SealKV MLX generation requires a SealKVConfig")
    layers = getattr(model, "layers", None)
    args = getattr(model, "args", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None)
        args = getattr(inner, "args", None) or args
    if not layers:
        raise ValueError("SealKV MLX generation requires a decoder model with layers")
    if getattr(args, "sliding_window", None) is not None:
        raise ValueError("SealKV MLX generation does not support sliding-window models")
    for layer in layers:
        if getattr(layer, "use_sliding", False):
            raise ValueError("SealKV MLX generation does not support sliding-window models")
    head_dim = getattr(args, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(args, "hidden_size", None)
        num_heads = getattr(args, "num_attention_heads", None)
        if hidden_size is None or not num_heads:
            raise ValueError("SealKV MLX generation cannot resolve the head dimension")
        head_dim = hidden_size // num_heads
    dtype = dtype or _model_dtype(model)
    return [SealKVMlxCache(config, int(head_dim), dtype) for _ in layers]


__all__ = ["SealKVMlxCache", "make_sealkv_mlx_cache"]
