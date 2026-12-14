# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TurboQuant KV cache for ``mlx_lm`` generation.

The cache uses the same codebooks, rotation signs and packed layout as the
Torch :class:`TurboQuantLayer`. Codebooks and signs are solved once on the CPU
and moved to MLX; quantization, packing and readout run on Metal.
"""

from __future__ import annotations

import math

import mlx.core as mx

from ..quantization.mlx_llvq import llvq_rotate_mlx
from .turboquant import (
    _QJL_REPLAY,
    TurboQuantConfig,
    _lloyd_max_centroids,
    _sign_values,
)


def _pack_codes(codes, bits: int):
    """Pack ``bits``-wide codes along the last dimension into ``uint8`` words."""

    groups = codes.shape[-1]
    if groups == 0:
        return mx.zeros((*codes.shape[:-1], 0), dtype=mx.uint8)
    pad = (-groups) % 8
    if pad:
        codes = mx.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, pad)])
    num_groups = (groups + pad) // 8
    grouped = codes.reshape(*codes.shape[:-1], num_groups, 8).astype(mx.int64)
    shifts = mx.arange(8, dtype=mx.int64) * bits
    packed = (grouped << shifts).sum(axis=-1)
    byte_shifts = mx.arange(bits, dtype=mx.int64) * 8
    bytes_out = (packed[..., None] >> byte_shifts) & 0xFF
    return bytes_out.reshape(
        *codes.shape[:-1], num_groups * bits,
    ).astype(mx.uint8)


def _unpack_codes(packed, bits: int, width: int):
    """Unpack ``bits``-wide codes and trim the padding to ``width``."""

    if packed.shape[-1] == 0 or width == 0:
        return mx.zeros((*packed.shape[:-1], width), dtype=mx.int32)
    num_groups = packed.shape[-1] // bits
    grouped = packed.reshape(*packed.shape[:-1], num_groups, bits).astype(mx.int64)
    byte_shifts = mx.arange(bits, dtype=mx.int64) * 8
    packed_words = (grouped << byte_shifts).sum(axis=-1)
    shifts = mx.arange(8, dtype=mx.int64) * bits
    codes = (packed_words[..., None] >> shifts) & ((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], num_groups * 8)[..., :width].astype(mx.int32)


def _rotate(x, signs):
    shape = x.shape
    rotated = llvq_rotate_mlx(
        x.reshape(-1, shape[-1]), signs, width=shape[-1], blocks=1,
    )
    return rotated.reshape(shape)


def _unrotate(x, signs):
    shape = x.shape
    ones = mx.ones_like(signs)
    rotated = llvq_rotate_mlx(
        x.reshape(-1, shape[-1]), ones, width=shape[-1], blocks=1,
    )
    return rotated.reshape(shape) * signs


def _qjl_project(x, signs):
    return _rotate(x, signs) * math.sqrt(x.shape[-1])


def _qjl_inverse(x, signs):
    return _unrotate(x, signs) * math.sqrt(x.shape[-1])


def _quantize_mse(x, bounds, signs):
    xf = x.astype(mx.float32)
    maximum = mx.abs(xf).max(axis=-1, keepdims=True)
    scaled = xf / mx.where(maximum == 0.0, 1.0, maximum)
    scaled_norm = mx.sqrt((scaled * scaled).sum(axis=-1, keepdims=True))
    unit = scaled / mx.maximum(scaled_norm, 1.0)
    rms = (scaled_norm.squeeze(-1) / math.sqrt(x.shape[-1])) * maximum.squeeze(-1)
    rotated = _rotate(unit, signs)
    indices = (rotated[..., None] > bounds).sum(axis=-1).astype(mx.int32)
    return indices, rms, unit


def _quantize_prod(x, centroids, bounds, signs, qjl_signs):
    indices, rms, unit = _quantize_mse(x, bounds, signs)
    residual = unit - _unrotate(mx.take(centroids, indices, axis=0), signs)
    residual_norm = mx.sqrt((residual * residual).sum(axis=-1))
    residual_norm = mx.where(rms == 0.0, 0.0, residual_norm)
    qjl_bits = (_qjl_project(residual, qjl_signs) > 0.0).astype(mx.uint8)
    return indices, rms, residual_norm, qjl_bits


def _restore_scale(reconstruction, rms):
    return (
        reconstruction * math.sqrt(reconstruction.shape[-1])
    ) * rms[..., None]


def _dequantize_mse(indices, rms, centroids, signs):
    return _restore_scale(
        _unrotate(mx.take(centroids, indices, axis=0), signs), rms,
    )


def _dequantize_prod(
    indices, rms, residual_norm, qjl_bits, centroids, signs, qjl_signs,
):
    mse = _unrotate(mx.take(centroids, indices, axis=0), signs)
    qjl = qjl_bits.astype(mx.float32) * 2.0 - 1.0
    residual = _qjl_inverse(qjl, qjl_signs)
    residual = residual * (_QJL_REPLAY / indices.shape[-1]) * residual_norm[..., None]
    return _restore_scale(mse + residual, rms)


def _codebook(dim, bits, codebook):
    centroids, bounds = _lloyd_max_centroids(dim, bits, codebook)
    return (
        mx.array(centroids, dtype=mx.float32),
        mx.array(bounds, dtype=mx.float32),
    )


def _signs(dim, seed):
    return mx.array(_sign_values(dim, seed), dtype=mx.float32)


class TurboQuantMlxCache:
    """Packed TurboQuant cache compatible with ``mlx_lm``'s ``KVCache`` API."""

    def __init__(self, config: TurboQuantConfig, head_dim: int, dtype=mx.float16):
        if not isinstance(config, TurboQuantConfig):
            raise TypeError("TurboQuantMlxCache requires a TurboQuantConfig")
        self.config = config
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.key_mse_bits = config.key_bits - 1 if config.use_qjl else config.key_bits
        self.key_centroids, self.key_bounds = _codebook(
            self.head_dim, self.key_mse_bits, config.codebook,
        )
        self.value_centroids, self.value_bounds = _codebook(
            self.head_dim, config.value_bits, config.codebook,
        )
        self.mse_signs = _signs(self.head_dim, config.seed)
        self.qjl_signs = _signs(self.head_dim, config.seed + 1)
        self.offset = 0
        self._chunks = []
        self._mu_k = None
        self._center_applied = None

    def _stage_append(self, key_states, value_states):
        length = key_states.shape[-2]
        if length == 0:
            return None, self._mu_k, self._center_applied
        mu_k = self._mu_k
        center_applied = self._center_applied
        if center_applied is None:
            if self.config.center_keys and length >= self.config.center_min_tokens:
                mu_k = key_states.astype(mx.float32).mean(axis=-2)
                center_applied = True
            else:
                center_applied = False
        keys = key_states.astype(mx.float32)
        if center_applied:
            keys = keys - mu_k[:, :, None, :]
        if self.config.use_qjl:
            key_indices, key_rms, residual_norm, qjl = _quantize_prod(
                keys, self.key_centroids, self.key_bounds,
                self.mse_signs, self.qjl_signs,
            )
            chunk = {
                "k_residual_norm": residual_norm.astype(mx.float16),
                "k_qjl": _pack_codes(qjl, 1),
            }
        else:
            key_indices, key_rms, _ = _quantize_mse(
                keys, self.key_bounds, self.mse_signs,
            )
            chunk = {}
        value_indices, value_rms, _ = _quantize_mse(
            value_states.astype(mx.float32), self.value_bounds, self.mse_signs,
        )
        chunk.update(
            k_indices=_pack_codes(key_indices, self.key_mse_bits),
            k_rms=key_rms,
            v_indices=_pack_codes(value_indices, self.config.value_bits),
            v_rms=value_rms,
        )
        return chunk, mu_k, center_applied

    def _empty(self):
        shape = (1, 1, 0, self.head_dim)
        return (
            mx.zeros(shape, dtype=self.dtype),
            mx.zeros(shape, dtype=self.dtype),
        )

    def _materialize(self, chunks, mu_k):
        if not chunks:
            return self._empty()
        key_indices = _unpack_codes(
            mx.concatenate([chunk["k_indices"] for chunk in chunks], axis=-2),
            self.key_mse_bits,
            self.head_dim,
        )
        key_rms = mx.concatenate([chunk["k_rms"] for chunk in chunks], axis=-1)
        value_indices = _unpack_codes(
            mx.concatenate([chunk["v_indices"] for chunk in chunks], axis=-2),
            self.config.value_bits,
            self.head_dim,
        )
        value_rms = mx.concatenate([chunk["v_rms"] for chunk in chunks], axis=-1)
        if self.config.use_qjl:
            residual_norm = mx.concatenate(
                [chunk["k_residual_norm"] for chunk in chunks], axis=-1,
            ).astype(mx.float32)
            qjl = _unpack_codes(
                mx.concatenate([chunk["k_qjl"] for chunk in chunks], axis=-2),
                1,
                self.head_dim,
            )
            keys = _dequantize_prod(
                key_indices, key_rms, residual_norm, qjl,
                self.key_centroids, self.mse_signs, self.qjl_signs,
            )
        else:
            keys = _dequantize_mse(
                key_indices, key_rms, self.key_centroids, self.mse_signs,
            )
        values = _dequantize_mse(
            value_indices, value_rms, self.value_centroids, self.mse_signs,
        )
        if mu_k is not None:
            keys = keys + mu_k[:, :, None, :]
        limit = mx.finfo(self.dtype).max
        return (
            mx.clip(keys, -limit, limit).astype(self.dtype),
            mx.clip(values, -limit, limit).astype(self.dtype),
        )

    # -- mlx_lm KVCache API --------------------------------------------
    def update_and_fetch(self, keys, values):
        chunk, mu_k, center_applied = self._stage_append(keys, values)
        if chunk is None:
            return self._materialize(self._chunks, self._mu_k)
        chunks = [*self._chunks, chunk]
        output = self._materialize(chunks, mu_k)
        # MLX is lazy. Materialize before publishing the appended chunk so a
        # compilation, allocation, or launch failure leaves the cache unchanged.
        mx.eval(*output)
        self._chunks = chunks
        self.offset += keys.shape[-2]
        self._mu_k = mu_k
        self._center_applied = center_applied
        return output

    def keys_and_values(self):
        if not self._chunks:
            return None, None
        return self._materialize(self._chunks, self._mu_k)

    @property
    def state(self):
        arrays = []
        for chunk in self._chunks:
            arrays.extend(chunk.values())
        if self._mu_k is not None:
            arrays.append(self._mu_k)
        arrays.append(mx.array(self.offset, dtype=mx.int32))
        return arrays

    @state.setter
    def state(self, value):
        if value:
            raise ValueError("TurboQuantMlxCache does not accept a restored state")

    def is_trimmable(self):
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


def make_turboquant_mlx_cache(model, config: TurboQuantConfig, dtype=None):
    """Build one :class:`TurboQuantMlxCache` per decoder layer."""

    if not isinstance(config, TurboQuantConfig):
        raise TypeError("TurboQuant MLX generation requires a TurboQuantConfig")
    layers = getattr(model, "layers", None)
    args = getattr(model, "args", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None)
        args = getattr(inner, "args", None) or args
    if not layers:
        raise ValueError("TurboQuant MLX generation requires a decoder model with layers")
    if getattr(args, "sliding_window", None) is not None:
        raise ValueError(
            "TurboQuant MLX generation does not support sliding-window models"
        )
    for layer in layers:
        if getattr(layer, "use_sliding", False):
            raise ValueError(
                "TurboQuant MLX generation does not support sliding-window models"
            )
    head_dim = getattr(args, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(args, "hidden_size", None)
        num_heads = getattr(args, "num_attention_heads", None)
        if hidden_size is None or not num_heads:
            raise ValueError(
                "TurboQuant MLX generation cannot resolve the head dimension"
            )
        head_dim = hidden_size // num_heads
    if head_dim < 8 or head_dim & (head_dim - 1):
        raise ValueError(
            "TurboQuant KV cache requires a power-of-two head_dim of at least 8, "
            f"got {head_dim}"
        )
    dtype = dtype or _model_dtype(model)
    return [
        TurboQuantMlxCache(config, int(head_dim), dtype) for _ in layers
    ]


__all__ = ["TurboQuantMlxCache", "make_turboquant_mlx_cache"]
