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

from functools import lru_cache, partial

import mlx.core as mx

from .sealkv import KVBitsConfig, SealKVConfig, _codec_tables
from .sealkv_mlx import _REPLAY_SPANS, center, encode, replay, replay_cache, unrotate
from .sealkv_mlx_attention import packed_attention
from .sealkv_mlx_fit import adjusted_scale, fit_value_scales, top_two, unpack_rate2


def _value_contrast_scale(residual, packed, scale, values, book, fit=True):
    codes = unpack_rate2(packed, book)
    values = values.astype(mx.float32)
    centered = values - values.mean(axis=-2, keepdims=True)

    def transpose(x):
        return mx.swapaxes(x, -1, -2)

    gram = centered @ transpose(centered)
    if mx.default_device() == mx.gpu:
        basis = top_two(gram)
    else:
        _, vectors = mx.linalg.eigh(gram, stream=mx.cpu)
        basis = vectors[..., -2:]
    identity = mx.eye(16)
    strength = 4 if fit is True else 8
    damping = 0.25 if fit == "per-token" else 1
    metric = identity + strength * (basis @ transpose(basis))
    # Solve for a damped adjustment to each of the 16 existing row scales.
    code_gram = codes @ transpose(codes)
    energy = mx.maximum(mx.diagonal(code_gram, axis1=-2, axis2=-1)[..., None], 1e-12)
    system = metric * code_gram + damping * identity * energy
    error = residual - codes * scale.astype(mx.float32)
    rhs = mx.sum((metric @ error) * codes, axis=-1, keepdims=True)
    if mx.default_device() == mx.gpu:
        return adjusted_scale(system, rhs, scale)
    delta = mx.linalg.solve(system, rhs, stream=mx.cpu)
    return mx.maximum(scale + delta, 0).astype(mx.bfloat16)


def _encode_rows(rows, signs, book, bits):
    residual, mean, step = center(unrotate(rows, signs))
    rho = mx.maximum(mx.std(residual, axis=-1, keepdims=True), 1e-12)
    scale = (rho / 2.0).astype(mx.bfloat16)
    return encode(residual, bits, book, rho=rho), scale, mean, step, residual


def _seal_block(block, signs, book, bits, fit):
    if fit and block["k"].shape[-3] == 1 and mx.default_device() == mx.gpu:
        # Share the rate-2 trellis launch on incremental seals.
        encoded = _encode_rows(mx.stack([block["k"], block["v"]]), signs, book, 2)
        key = tuple(field[0] for field in encoded)
        value = tuple(field[1] for field in encoded)
    else:
        key = _encode_rows(block["k"], signs, book, bits.key)
        value = _encode_rows(block["v"], signs, book, bits.value)
    key_codes, key_scale, key_mean, key_step, key_residual = key
    value_codes, value_scale, value_mean, value_step, value_residual = value
    if fit:
        key_scale = _value_contrast_scale(key_residual, key_codes, key_scale, block["v"], book, fit)
        if fit is not True:
            value_scale = fit_value_scales(value_residual, value_codes, book, grouped=fit == "four-token")
    return {
        "k_codes": key_codes, "k_scale": key_scale, "k_mean": key_mean, "k_step": key_step,
        "v_codes": value_codes, "v_scale": value_scale, "v_mean": value_mean, "v_step": value_step,
    }


@lru_cache(maxsize=3)
def _compiled_contrast_seal(fit):
    return mx.compile(partial(_seal_block, bits=KVBitsConfig(2, 2), fit=fit))


class SealKVMlxCache:
    """Packed SealKV cache compatible with ``mlx_lm``'s ``KVCache`` API."""

    sink_size = 128
    window = 256
    block_size = 16

    def __init__(self, config: SealKVConfig, head_dim: int, dtype=mx.float16):
        if not isinstance(config, SealKVConfig):
            raise TypeError("SealKVMlxCache requires a SealKVConfig")
        if config.dynamic:
            raise ValueError("Resolve SealKV dynamic rules for a module before constructing a layer cache")
        if config.balance:
            raise ValueError("SealKV QK-Balanced Rate requires the Qwen3 MLX generation view")
        self.config = config
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.offset = 0
        self._chunks = []
        signs, book = _codec_tables(self.head_dim, config.seed, config.codebook)
        self.signs = mx.array(signs.detach().float().numpy())
        self.book = mx.array(book.detach().float().numpy())

    # -- codec ---------------------------------------------------------
    def _seal(self, block):
        fit = self.config.two_direction_fit
        if fit and mx.default_device() == mx.gpu:
            return _compiled_contrast_seal(fit)(block, self.signs, self.book)
        return _seal_block(block, self.signs, self.book, self.config.bits, fit)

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
                chunks, self.book, self.signs, self.config.bits.key, self.config.bits.value,
            )
        return tuple(
            mx.concatenate(
                [self._read(chunk, name, bits) for chunk in chunks], axis=-2,
            )
            for name, bits in (
                ("k", self.config.bits.key), ("v", self.config.bits.value),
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

    def _stage_update(self, keys, values):
        chunks = self._stage(keys, values)
        if (
            keys.shape[-2] == 1
            and len(chunks) > _REPLAY_SPANS + 2
            and self._can_replay_spans(chunks)
        ):
            chunks = self._compact_for_decode(chunks)
        return chunks

    def can_attend_packed(self, attention_heads, key_value_heads, dtype):
        return (
            self.head_dim == 128
            and self.config.bits.key in (2, 3)
            and self.config.bits.value == 2
            and self.offset + 1 >= 4096
            and dtype == self.dtype
            and dtype in (mx.bfloat16, mx.float16)
            and key_value_heads > 0
            and attention_heads % key_value_heads == 0
            and attention_heads // key_value_heads in (1, 2, 4)
            and self._can_replay_spans(self._chunks)
        )

    def attend_packed(self, query, key, value, scale):
        if (
            query.ndim != 4
            or key.ndim != 4
            or query.shape[-2:] != (1, 128)
            or key.shape[-2:] != (1, 128)
            or key.shape != value.shape
            or query.shape[0] != key.shape[0]
            or not query.size
            or not query.dtype == key.dtype == value.dtype
            or not self.can_attend_packed(query.shape[1], key.shape[1], query.dtype)
            or key.shape[:2] != self._chunks[0]["k"].shape[:2]
        ):
            raise ValueError("Unsupported geometry or cache state for packed Metal attention")
        chunks = self._stage_update(key, value)
        output = packed_attention(query, chunks, self.book, self.signs, self.config.bits.key, scale)
        # MLX is lazy. Materialize before publishing the appended token so a
        # compilation, allocation, or launch failure leaves the cache unchanged.
        mx.eval(output)
        self._chunks = chunks
        self.offset += 1
        return output

    # -- mlx_lm KVCache API --------------------------------------------
    def update_and_fetch(self, keys, values):
        chunks = self._stage_update(keys, values)
        output = self._materialize(chunks) if self.offset else (keys, values)
        # MLX is lazy. Materialize before publishing the appended chunk so a
        # compilation, allocation, or launch failure leaves the cache unchanged.
        mx.eval(*output)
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


def make_sealkv_mlx_cache(model, config: SealKVConfig, dtype=None, *, balance_applied=False):
    """Build one :class:`SealKVMlxCache` per decoder layer."""

    if not isinstance(config, SealKVConfig):
        raise TypeError("SealKV MLX generation requires a SealKVConfig")
    def layer_cache(path, width):
        from dataclasses import replace

        policy = config.for_module(path)
        if policy.balance and balance_applied:
            policy = replace(policy, balance=False)
        return SealKVMlxCache(policy, int(width), dtype)

    if config.two_direction_fit or config.dynamic:
        from mlx_lm.models.qwen3_5_moe import Model as Qwen35Moe

        if type(model) is Qwen35Moe:
            language = model.language_model
            dtype = dtype or _model_dtype(model)
            return [
                original if layer.is_linear else layer_cache(
                    f"language_model.model.layers.{i}.self_attn", language.args.head_dim,
                )
                for i, (layer, original) in enumerate(zip(language.layers, language.make_cache(), strict=True))
            ]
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
    return [layer_cache(f"model.layers.{i}.self_attn", head_dim) for i in range(len(layers))]


__all__ = ["SealKVMlxCache", "make_sealkv_mlx_cache"]
