# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TurboQuant runtime quantization for softmax-attention KV caches.

This is a clean-room implementation of the online vector quantizer in
*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*
(Zandieh, Daliri, Hadian, Mirrokni; arXiv:2504.19874).  It is a runtime cache
feature, not a weight format: model weights, checkpoints and ``quant_method``
are unchanged.

The implementation follows the paper's two stages:

* keys use ``TurboQuant-prod``: a ``b - 1`` bit MSE quantizer on a randomly
  rotated unit vector, followed by a one-bit QJL sketch of the residual.  The
  residual norm is stored, and the sketch is replayed at readout;
* values use ``TurboQuant-mse``: the same rotated Lloyd-Max quantizer with the
  full bit budget.

The paper rotates with a dense Gaussian/QR orthogonal matrix.  For accelerator
work this implementation uses a randomized Walsh-Hadamard transform instead:
the unnormalized butterfly is scaled by ``1 / sqrt(d)`` to form an orthogonal
transform, and the butterfly is cheap on every supported device.  The QJL
sketch uses the unnormalized Hadamard rows, which are Rademacher-like, so the
paper's ``sqrt(pi / 2) / d`` replay coefficient applies directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.cache_utils import (
    CacheLayerMixin,
    DummyLayer,
    DynamicCache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    LinearAttentionAndFullAttentionLayer,
    LinearAttentionLayer,
)


_SUPPORTED_BITS = (2, 3, 4)
_SUPPORTED_CODEBOOKS = ("beta", "gaussian")
_QJL_REPLAY = math.sqrt(math.pi / 2.0)
_FLOAT_TINY = torch.finfo(torch.float32).tiny


def _check_bits(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"TurboQuantConfig.{name} must be an int, got {type(value).__name__}")
    if value not in _SUPPORTED_BITS:
        raise ValueError(f"TurboQuantConfig.{name} must be one of {_SUPPORTED_BITS}, got {value}")
    return value


@dataclass(frozen=True)
class TurboQuantConfig:
    """Runtime TurboQuant KV-cache policy.

    ``key_bits`` is the total key budget.  With ``use_qjl`` the MSE stage gets
    ``key_bits - 1`` bits and the residual sketch gets one bit.  ``value_bits``
    is the value MSE budget.  The policy is runtime-only and is never written
    into a checkpoint.
    """

    key_bits: int = 4
    value_bits: int = 4
    use_qjl: bool = True
    seed: int = 0
    codebook: str = "beta"

    def __post_init__(self) -> None:
        object.__setattr__(self, "key_bits", _check_bits("key_bits", self.key_bits))
        object.__setattr__(self, "value_bits", _check_bits("value_bits", self.value_bits))
        if not isinstance(self.use_qjl, bool):
            raise TypeError("TurboQuantConfig.use_qjl must be bool")
        if self.use_qjl and self.key_bits < 2:
            raise ValueError("TurboQuantConfig: QJL keys need at least 2 total key bits")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("TurboQuantConfig.seed must be an integer")
        codebook = str(self.codebook).strip().lower()
        if codebook not in _SUPPORTED_CODEBOOKS:
            raise ValueError(
                f"TurboQuantConfig.codebook must be one of {_SUPPORTED_CODEBOOKS}, got {self.codebook!r}"
            )
        object.__setattr__(self, "codebook", codebook)


def _beta_pdf(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Coordinate density of a random point on the unit sphere in R^dim."""

    log_coef = (
        math.lgamma(dim / 2.0)
        - 0.5 * math.log(math.pi)
        - math.lgamma((dim - 1) / 2.0)
    )
    one_minus = (1.0 - x.square()).clamp_min(0.0)
    exponent = (dim - 3) / 2.0
    log_pdf = log_coef + exponent * torch.log(one_minus.clamp_min(torch.finfo(x.dtype).tiny))
    return torch.exp(log_pdf)


def _gaussian_pdf(x: torch.Tensor, dim: int) -> torch.Tensor:
    sigma = 1.0 / math.sqrt(dim)
    return torch.exp(-0.5 * (x / sigma).square()) / (math.sqrt(2.0 * math.pi) * sigma)


def _interp(query: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation with endpoint clamping."""

    query = torch.as_tensor(query, dtype=x.dtype, device=x.device)
    index = torch.searchsorted(x, query, right=False).clamp(1, x.numel() - 1)
    x0 = x[index - 1]
    x1 = x[index]
    y0 = y[index - 1]
    y1 = y[index]
    fraction = (query - x0) / (x1 - x0)
    return y0 + fraction * (y1 - y0)


@lru_cache(maxsize=128)
def _lloyd_max_centroids(dim: int, bits: int, codebook: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Solve the one-dimensional Lloyd-Max problem for the rotated coordinate.

    The paper's coordinate density is the Beta distribution of a uniformly
    random point on the unit sphere; ``gaussian`` is kept as an ablation.  The
    solver is a standard continuous k-means (Voronoi boundaries + conditional
    means) on a fine FP64 grid.  The result is symmetric by construction.
    """

    if dim < 8:
        raise ValueError(f"TurboQuant needs head_dim >= 8, got {dim}")
    levels = 1 << bits
    if codebook == "beta":
        x = torch.linspace(-1.0, 1.0, 32769, dtype=torch.float64)
        pdf = _beta_pdf(x, dim)
    elif codebook == "gaussian":
        limit = 8.0 / math.sqrt(dim)
        x = torch.linspace(-limit, limit, 32769, dtype=torch.float64)
        pdf = _gaussian_pdf(x, dim)
    else:  # pragma: no cover - guarded by TurboQuantConfig
        raise ValueError(f"unknown TurboQuant codebook: {codebook!r}")

    total = torch.trapezoid(pdf, x)
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise ValueError("TurboQuant codebook solver received a degenerate density")
    zero = torch.zeros(1, dtype=x.dtype, device=x.device)
    cdf = torch.cat((zero, torch.cumulative_trapezoid(pdf, x))) / total
    first_moment = torch.cat((zero, torch.cumulative_trapezoid(x * pdf, x))) / total

    quantiles = (torch.arange(levels, dtype=torch.float64) + 0.5) / levels
    centroids = _interp(quantiles, cdf, x)
    centroids = (centroids - centroids.flip(0)) / 2.0
    if not torch.isfinite(centroids).all():
        raise ValueError("TurboQuant codebook solver produced non-finite initial centroids")

    for _ in range(200):
        bounds = (centroids[:-1] + centroids[1:]) / 2.0
        edges = torch.cat((x[:1], bounds, x[-1:]))
        cdf_edges = _interp(edges, x, cdf)
        moment_edges = _interp(edges, x, first_moment)
        mass = (cdf_edges[1:] - cdf_edges[:-1]).clamp_min(0.0)
        means = (moment_edges[1:] - moment_edges[:-1]) / mass.clamp_min(_FLOAT_TINY)
        updated = torch.where(mass > 1e-14, means, centroids)
        updated = (updated - updated.flip(0)) / 2.0
        if not torch.isfinite(updated).all():
            break
        delta = float((updated - centroids).abs().max())
        centroids = updated
        if delta < 1e-12:
            break

    bounds = (centroids[:-1] + centroids[1:]) / 2.0
    return tuple(float(value) for value in centroids.tolist()), tuple(float(value) for value in bounds.tolist())


@lru_cache(maxsize=64)
def _sign_values(dim: int, seed: int) -> tuple[int, ...]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) % (2**31))
    values = torch.randint(0, 2, (dim,), generator=generator, dtype=torch.int8)
    return tuple(int(value) for value in (values * 2 - 1).tolist())


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized Walsh-Hadamard transform over the last dimension."""

    dim = x.shape[-1]
    if dim <= 0 or dim & (dim - 1):
        raise ValueError(f"TurboQuant Hadamard transform needs a power-of-two width, got {dim}")
    shape = x.shape
    result = x.to(torch.float32)
    stride = 1
    while stride < dim:
        result = result.reshape(*shape[:-1], -1, 2, stride)
        left = result[..., 0, :]
        right = result[..., 1, :]
        result = torch.cat((left + right, left - right), dim=-1).reshape(shape)
        stride *= 2
    return result


def _rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``H D / sqrt(d)``, the normalized random rotation."""

    return _hadamard(x * signs) / math.sqrt(x.shape[-1])


def _unrotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``D H / sqrt(d)``, the inverse of :func:`_rotate`."""

    return _hadamard(x) * signs / math.sqrt(x.shape[-1])


def _qjl_project(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply the unnormalized Hadamard QJL sketch ``H D``."""

    return _hadamard(x * signs)


def _qjl_inverse(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``D H``, the transpose of :func:`_qjl_project`."""

    return _hadamard(x) * signs


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``bits``-wide codes along the last dimension into ``uint8`` words."""
    if codes.shape[-1] == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    groups = codes.shape[-1]
    pad = (-groups) % 8
    if pad:
        codes = F.pad(codes, (0, pad), value=0)
    grouped = codes.reshape(*codes.shape[:-1], -1, 8).to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64, device=codes.device) * bits
    packed = torch.bitwise_left_shift(grouped, shifts).sum(dim=-1)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=codes.device) * 8
    return torch.stack(
        [torch.bitwise_right_shift(packed, shift) & 0xFF for shift in byte_shifts],
        dim=-1,
    ).reshape(*codes.shape[:-1], -1).to(torch.uint8)


def _unpack_codes(packed: torch.Tensor, bits: int, width: int) -> torch.Tensor:
    """Unpack ``bits``-wide codes and trim the padding to ``width``."""
    if packed.shape[-1] == 0 or width == 0:
        return torch.empty((*packed.shape[:-1], width), dtype=torch.int64, device=packed.device)
    grouped = packed.reshape(*packed.shape[:-1], -1, bits).to(torch.int64)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=packed.device) * 8
    packed_words = torch.bitwise_left_shift(grouped, byte_shifts).sum(dim=-1)
    shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * bits
    codes = torch.bitwise_right_shift(packed_words.unsqueeze(-1), shifts) & ((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], -1)[..., :width]


def _quantize_mse(
    x: torch.Tensor,
    bits: int,
    centroids: torch.Tensor,
    bounds: torch.Tensor,
    signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize vectors with the rotated Lloyd-Max codebook."""

    xf = x.to(torch.float32)
    norm = torch.sqrt(torch.sum(xf.square(), dim=-1))
    safe = norm.clamp_min(_FLOAT_TINY)
    unit = xf / safe.unsqueeze(-1)
    rotated = _rotate(unit, signs)
    indices = torch.bucketize(rotated, bounds)
    reconstruction = _unrotate(centroids[indices], signs)
    return indices, norm, reconstruction


def _quantize_prod(
    x: torch.Tensor,
    key_bits: int,
    centroids: torch.Tensor,
    bounds: torch.Tensor,
    signs: torch.Tensor,
    qjl_signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize vectors with the MSE stage plus a one-bit QJL residual."""

    mse_bits = key_bits - 1
    indices, norm, mse_reconstruction = _quantize_mse(x, mse_bits, centroids, bounds, signs)
    xf = x.to(torch.float32)
    safe = norm.clamp_min(_FLOAT_TINY)
    unit = xf / safe.unsqueeze(-1)
    residual = unit - mse_reconstruction
    residual_norm = torch.sqrt(torch.sum(residual.square(), dim=-1))
    residual_norm = torch.where(norm > 0.0, residual_norm, torch.zeros_like(residual_norm))
    qjl_bits = (_qjl_project(residual, qjl_signs) > 0.0).to(torch.uint8)
    return indices, norm, residual_norm, qjl_bits


def _dequantize_mse(
    indices: torch.Tensor,
    norm: torch.Tensor,
    centroids: torch.Tensor,
    signs: torch.Tensor,
) -> torch.Tensor:
    reconstruction = _unrotate(centroids[indices], signs)
    return reconstruction * norm.unsqueeze(-1)


def _dequantize_prod(
    indices: torch.Tensor,
    norm: torch.Tensor,
    residual_norm: torch.Tensor,
    qjl_bits: torch.Tensor,
    centroids: torch.Tensor,
    signs: torch.Tensor,
    qjl_signs: torch.Tensor,
) -> torch.Tensor:
    mse_reconstruction = _unrotate(centroids[indices], signs)
    qjl = qjl_bits.to(torch.float32) * 2.0 - 1.0
    residual = _qjl_inverse(qjl, qjl_signs)
    residual = residual * (_QJL_REPLAY / indices.shape[-1]) * residual_norm.unsqueeze(-1)
    return (mse_reconstruction + residual) * norm.unsqueeze(-1)


class _TurboQuantState:
    """Codebooks and rotation signs shared by one cache's layers."""

    def __init__(self, config: TurboQuantConfig):
        self.config = config
        self._codebooks: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._signs: dict[tuple[int, int], torch.Tensor] = {}

    def codebook(self, dim: int, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dim, bits, self.config.codebook)
        entry = self._codebooks.get(key)
        if entry is None or entry[0].device != device:
            centroids, bounds = _lloyd_max_centroids(dim, bits, self.config.codebook)
            entry = (
                torch.tensor(centroids, dtype=torch.float32, device=device),
                torch.tensor(bounds, dtype=torch.float32, device=device),
            )
            self._codebooks[key] = entry
        return entry

    def signs(self, dim: int, offset: int, device: torch.device) -> torch.Tensor:
        key = (dim, self.config.seed + offset)
        entry = self._signs.get(key)
        if entry is None or entry.device != device:
            values = _sign_values(dim, self.config.seed + offset)
            entry = torch.tensor(values, dtype=torch.float32, device=device)
            self._signs[key] = entry
        return entry


class TurboQuantLayer(CacheLayerMixin):
    """One layer's packed TurboQuant KV cache."""

    is_compileable = False
    is_croppable = False
    is_sliding = False
    supports_early_init = True

    def __init__(self, state: _TurboQuantState):
        super().__init__()
        self.state = state
        self._chunks: list[dict[str, torch.Tensor | int]] = []
        self._seq_len = 0
        self._prepared = False
        self.dtype: Optional[torch.dtype] = None
        self.device: Optional[torch.device] = None
        self.batch_size: Optional[int] = None
        self.num_heads: Optional[int] = None
        self.head_dim: Optional[int] = None

    def _prepare(self) -> None:
        config = self.state.config
        self._use_qjl = config.use_qjl
        self._key_bits = config.key_bits
        self._value_bits = config.value_bits
        self._key_mse_bits = config.key_bits - 1 if config.use_qjl else config.key_bits
        self._key_centroids, self._key_bounds = self.state.codebook(
            self.head_dim, self._key_mse_bits, self.device
        )
        self._value_centroids, self._value_bounds = self.state.codebook(
            self.head_dim, self._value_bits, self.device
        )
        self._mse_signs = self.state.signs(self.head_dim, 0, self.device)
        self._qjl_signs = (
            self.state.signs(self.head_dim, 1, self.device) if self._use_qjl else None
        )
        self._prepared = True

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.is_initialized:
            return
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                "TurboQuant KV cache expects [batch, kv_heads, seq_len, head_dim] states, got "
                f"{tuple(key_states.shape)} and {tuple(value_states.shape)}"
            )
        if key_states.shape != value_states.shape:
            raise ValueError(
                "TurboQuant KV cache requires matching key/value shapes, got "
                f"{tuple(key_states.shape)} and {tuple(value_states.shape)}"
            )
        head_dim = int(key_states.shape[-1])
        if head_dim < 8 or head_dim & (head_dim - 1):
            raise ValueError(
                "TurboQuant KV cache requires a power-of-two head_dim of at least 8, got "
                f"{head_dim}"
            )
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.batch_size = int(key_states.shape[0])
        self.num_heads = int(key_states.shape[1])
        self.head_dim = head_dim
        self._prepare()
        self.is_initialized = True

    def _validate_update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape != value_states.shape:
            raise ValueError("TurboQuant KV cache requires matching key/value shapes")
        if key_states.shape[-1] != self.head_dim:
            raise ValueError(
                f"TurboQuant KV cache head_dim is fixed at {self.head_dim}, got {key_states.shape[-1]}"
            )
        if key_states.dtype != self.dtype:
            raise ValueError(
                "TurboQuant KV cache dtype is fixed by the first forward: "
                f"expected {self.dtype}, got {key_states.dtype}"
            )
        if key_states.device != self.device:
            raise ValueError(
                f"TurboQuant KV cache device is fixed at {self.device}, got {key_states.device}"
            )
        if int(key_states.shape[0]) != self.batch_size or int(key_states.shape[1]) != self.num_heads:
            raise ValueError(
                "TurboQuant KV cache batch/head shape changed; use the cache batch operations"
            )

    def _append(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        length = int(key_states.shape[-2])
        if length == 0:
            return
        key = key_states.to(torch.float32)
        value = value_states.to(torch.float32)
        if self._use_qjl:
            key_indices, key_norm, key_residual_norm, key_qjl = _quantize_prod(
                key,
                self._key_bits,
                self._key_centroids,
                self._key_bounds,
                self._mse_signs,
                self._qjl_signs,
            )
        else:
            key_indices, key_norm, _ = _quantize_mse(
                key,
                self._key_bits,
                self._key_centroids,
                self._key_bounds,
                self._mse_signs,
            )
            key_residual_norm = torch.zeros_like(key_norm)
            key_qjl = torch.zeros(
                (*key.shape[:-1], (self.head_dim + 7) // 8),
                dtype=torch.uint8,
                device=key.device,
            )
        value_indices, value_norm, _ = _quantize_mse(
            value,
            self._value_bits,
            self._value_centroids,
            self._value_bounds,
            self._mse_signs,
        )
        chunk: dict[str, torch.Tensor | int] = {
            "k_indices": _pack_codes(key_indices, self._key_mse_bits),
            "k_norm": key_norm.to(torch.float16),
            "k_residual_norm": key_residual_norm.to(torch.float16),
            "k_qjl": _pack_codes(key_qjl, 1),
            "v_indices": _pack_codes(value_indices, self._value_bits),
            "v_norm": value_norm.to(torch.float16),
        }
        self._chunks.append(chunk)
        self._seq_len += length

    def _empty(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.batch_size, self.num_heads, 0, self.head_dim)
        return (
            torch.empty(shape, dtype=self.dtype, device=self.device),
            torch.empty(shape, dtype=self.dtype, device=self.device),
        )

    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense key/value cache for the current attention call."""

        if not self.is_initialized:
            raise RuntimeError("TurboQuant KV cache has not been initialized")
        if not self._chunks:
            return self._empty()
        key_indices = _unpack_codes(
            torch.cat([chunk["k_indices"] for chunk in self._chunks], dim=-2),
            self._key_mse_bits,
            self.head_dim,
        )
        key_norm = torch.cat([chunk["k_norm"] for chunk in self._chunks], dim=-1).to(torch.float32)
        value_indices = _unpack_codes(
            torch.cat([chunk["v_indices"] for chunk in self._chunks], dim=-2),
            self._value_bits,
            self.head_dim,
        )
        value_norm = torch.cat([chunk["v_norm"] for chunk in self._chunks], dim=-1).to(torch.float32)
        if self._use_qjl:
            key_residual_norm = torch.cat(
                [chunk["k_residual_norm"] for chunk in self._chunks], dim=-1
            ).to(torch.float32)
            key_qjl = _unpack_codes(
                torch.cat([chunk["k_qjl"] for chunk in self._chunks], dim=-2),
                1,
                self.head_dim,
            )
            keys = _dequantize_prod(
                key_indices,
                key_norm,
                key_residual_norm,
                key_qjl,
                self._key_centroids,
                self._mse_signs,
                self._qjl_signs,
            )
        else:
            keys = _dequantize_mse(
                key_indices,
                key_norm,
                self._key_centroids,
                self._mse_signs,
            )
        values = _dequantize_mse(
            value_indices,
            value_norm,
            self._value_centroids,
            self._mse_signs,
        )
        return keys.to(self.dtype), values.to(self.dtype)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self._validate_update(key_states, value_states)
        self._append(key_states, value_states)
        return self.materialize()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._seq_len + query_length, 0

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self._chunks.clear()
        self._seq_len = 0
        self._prepared = False
        self.is_initialized = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not self._chunks:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                if isinstance(value, torch.Tensor):
                    chunk[name] = value.index_select(0, beam_idx.to(value.device))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self._chunks:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                if isinstance(value, torch.Tensor):
                    chunk[name] = value.repeat_interleave(repeats, dim=0)
        self.batch_size = (self.batch_size or 0) * repeats

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if not self._chunks:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                if isinstance(value, torch.Tensor):
                    chunk[name] = value.index_select(0, indices.to(value.device))
        self.batch_size = int(indices.numel())

    def crop(self, tokens_to_remove: int) -> None:
        raise ValueError(
            "TurboQuant KV cache does not support crop/rollback; use greedy or sampling generation"
        )

    def offload(self) -> None:
        if not self._chunks:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                if isinstance(value, torch.Tensor):
                    chunk[name] = value.to("cpu", non_blocking=True)

    def prefetch(self) -> None:
        if not self._chunks or self.device is None:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                if isinstance(value, torch.Tensor) and value.device != self.device:
                    chunk[name] = value.to(self.device, non_blocking=True)

    def storage_bytes(self) -> int:
        total = 0
        for chunk in self._chunks:
            for value in chunk.values():
                if isinstance(value, torch.Tensor):
                    total += value.numel() * value.element_size()
        return total


class TurboQuantDynamicCache(DynamicCache):
    """DynamicCache whose full-attention layers store packed TurboQuant K/V."""

    def __init__(
        self,
        config=None,
        turbo_config: Optional[TurboQuantConfig] = None,
        **kwargs,
    ):
        if config is None:
            raise ValueError("TurboQuantDynamicCache requires a model config")
        if turbo_config is None:
            raise ValueError("TurboQuantDynamicCache requires a TurboQuantConfig")
        if kwargs.get("offloading", False):
            raise ValueError("TurboQuant KV cache does not support offloading in this version")
        try:
            super().__init__(config=config, **kwargs)
        except KeyError as exc:
            raise ValueError(
                f"TurboQuant KV cache does not support cache layer type {exc}"
            ) from exc
        self.turbo_config = turbo_config
        self._state = _TurboQuantState(turbo_config)
        self._install()

    def _install(self) -> None:
        installed = 0
        for index, layer in enumerate(self.layers):
            if type(layer) is DynamicLayer:
                self.layers[index] = TurboQuantLayer(self._state)
                installed += 1
            elif isinstance(layer, DynamicSlidingWindowLayer):
                raise ValueError(
                    "TurboQuant KV cache does not support sliding-window attention yet"
                )
            elif isinstance(layer, LinearAttentionAndFullAttentionLayer):
                raise ValueError(
                    "TurboQuant KV cache does not support combined linear/full-attention layers"
                )
            elif isinstance(layer, (LinearAttentionLayer, DummyLayer)):
                continue
            else:
                raise ValueError(
                    "TurboQuant KV cache does not support cache layer "
                    f"{type(layer).__name__}"
                )
        if installed == 0:
            raise ValueError("TurboQuant KV cache requires at least one full-attention layer")

    def __iter__(self):
        for layer in self.layers:
            if isinstance(layer, TurboQuantLayer):
                if layer.is_initialized:
                    keys, values = layer.materialize()
                    yield keys, values, None
                else:
                    # Match ``DynamicLayer``: an untouched layer has no cache
                    # yet, so consumers must see the same ``None`` placeholder.
                    yield None, None, None
            else:
                yield layer.keys, layer.values, getattr(layer, "_sliding_window_tensor", None)

    def storage_bytes(self) -> int:
        """Bytes held by packed K/V chunks, excluding shared codebooks."""

        return sum(
            layer.storage_bytes() for layer in self.layers if isinstance(layer, TurboQuantLayer)
        )


def make_turboquant_cache(config, turbo_config: Optional[TurboQuantConfig] = None):
    """Build the cache class selected by a runtime TurboQuant policy."""

    if turbo_config is None:
        return DynamicCache(config=config)
    return TurboQuantDynamicCache(config=config, turbo_config=turbo_config)


__all__ = [
    "TurboQuantConfig",
    "TurboQuantDynamicCache",
    "TurboQuantLayer",
    "make_turboquant_cache",
]
