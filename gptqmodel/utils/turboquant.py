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
sketch uses unnormalized Hadamard rows with the paper's Gaussian replay
coefficient. This approximation has a direction-dependent bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F

from ..models.ports.runtime import (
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
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_QJL_REPLAY = math.sqrt(math.pi / 2.0)
_FLOAT_TINY = torch.finfo(torch.float32).tiny
_FLOAT32_MAX = torch.finfo(torch.float32).max


def _check_head_dim(dim: int) -> None:
    if dim < 8 or dim & (dim - 1):
        raise ValueError(f"TurboQuant KV cache requires a power-of-two head_dim of at least 8, got {dim}")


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

    ``center_keys`` removes a frozen per-channel key mean before packing and
    adds it back at readout.  The mean is estimated once from the first
    prefill chunk and then frozen.  Centering is a shift that softmax attention
    ignores in exact arithmetic, so it is safe for every model; it matters for
    models whose key projection has an attention bias, where the bias is a
    large per-channel constant that breaks the rotated codebook's distribution
    assumption.  ``center_min_tokens`` is the shortest first chunk that may
    supply the estimate; a shorter chunk disables centering for that cache.
    """

    key_bits: int = 4
    value_bits: int = 4
    use_qjl: bool = True
    seed: int = 0
    codebook: str = "beta"
    center_keys: bool = True
    center_min_tokens: int = 16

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
        if not isinstance(self.center_keys, bool):
            raise TypeError("TurboQuantConfig.center_keys must be bool")
        if isinstance(self.center_min_tokens, bool) or not isinstance(
            self.center_min_tokens, int
        ):
            raise TypeError("TurboQuantConfig.center_min_tokens must be an int")
        if self.center_min_tokens < 1:
            raise ValueError("TurboQuantConfig.center_min_tokens must be at least 1")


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
        x = torch.linspace(-1.0, 1.0, 32769, dtype=torch.float64, device="cpu")
        pdf = _beta_pdf(x, dim)
    elif codebook == "gaussian":
        limit = 8.0 / math.sqrt(dim)
        x = torch.linspace(-limit, limit, 32769, dtype=torch.float64, device="cpu")
        pdf = _gaussian_pdf(x, dim)
    else:  # pragma: no cover - guarded by TurboQuantConfig
        raise ValueError(f"unknown TurboQuant codebook: {codebook!r}")

    total = torch.trapezoid(pdf, x)
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise ValueError("TurboQuant codebook solver received a degenerate density")
    zero = torch.zeros(1, dtype=x.dtype, device=x.device)
    cdf = torch.cat((zero, torch.cumulative_trapezoid(pdf, x))) / total
    first_moment = torch.cat((zero, torch.cumulative_trapezoid(x * pdf, x))) / total

    quantiles = (torch.arange(levels, dtype=x.dtype, device=x.device) + 0.5) / levels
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
    values = torch.randint(0, 2, (dim,), generator=generator, dtype=torch.int8, device="cpu")
    return tuple(int(value) for value in (values * 2 - 1).tolist())


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized Walsh-Hadamard transform over the last dimension."""

    dim = x.shape[-1]
    if dim <= 0 or dim & (dim - 1):
        raise ValueError(f"TurboQuant Hadamard transform needs a power-of-two width, got {dim}")
    shape = x.shape
    result = x.to(torch.float32)
    if torch.is_grad_enabled() and x.requires_grad:
        # Autograd cannot record an out= kernel; keep the differentiable path.
        stride = 1
        while stride < dim:
            result = result.reshape(*shape[:-1], dim // (2 * stride), 2, stride)
            left = result[..., 0, :]
            right = result[..., 1, :]
            result = torch.cat((left + right, left - right), dim=-1).reshape(shape)
            stride *= 2
        return result
    if not result.is_contiguous():
        result = result.contiguous()
    elif result.data_ptr() == x.data_ptr():
        # ``to(float32)`` returns the input for an FP32 tensor. Copy it once so
        # the ping-pong buffers below never write through to the caller's input.
        result = result.clone()
    # Reuse two full-size buffers across all butterfly stages instead of
    # allocating the sum, difference and concatenation temporaries at every
    # stage. Both operations keep the same FP32 arithmetic and order.
    scratch = torch.empty_like(result)
    stride = 1
    while stride < dim:
        pair_shape = (*shape[:-1], dim // (2 * stride), 2, stride)
        src = result.view(pair_shape)
        dst = scratch.view(pair_shape)
        torch.add(src[..., 0, :], src[..., 1, :], out=dst[..., 0, :])
        torch.sub(src[..., 0, :], src[..., 1, :], out=dst[..., 1, :])
        result, scratch = scratch, result
        stride *= 2
    return result


def _rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``H D / sqrt(d)``, the normalized random rotation."""

    return _hadamard(x * signs) / math.sqrt(x.shape[-1])


def _unrotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``D H / sqrt(d)``, the inverse of :func:`_rotate`."""

    result = _hadamard(x)
    if torch.is_grad_enabled() and result.requires_grad:
        return result * signs / math.sqrt(x.shape[-1])
    return result.mul_(signs).div_(math.sqrt(x.shape[-1]))


def _qjl_project(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply the unnormalized Hadamard QJL sketch ``H D``."""

    return _hadamard(x * signs)


def _qjl_inverse(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``D H``, the transpose of :func:`_qjl_project`."""

    result = _hadamard(x)
    if torch.is_grad_enabled() and result.requires_grad:
        return result * signs
    return result.mul_(signs)


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``bits``-wide codes along the last dimension into ``uint8`` words."""
    if codes.shape[-1] == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    groups = codes.shape[-1]
    pad = (-groups) % 8
    if pad:
        codes = F.pad(codes, (0, pad), value=0)
    num_groups = (groups + pad) // 8
    grouped = codes.reshape(*codes.shape[:-1], num_groups, 8).to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64, device=codes.device) * bits
    packed = torch.bitwise_left_shift(grouped, shifts).sum(dim=-1)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=codes.device) * 8
    return torch.stack(
        [torch.bitwise_right_shift(packed, shift) & 0xFF for shift in byte_shifts],
        dim=-1,
    ).reshape(*codes.shape[:-1], num_groups * bits).to(torch.uint8)


def _unpack_codes(packed: torch.Tensor, bits: int, width: int) -> torch.Tensor:
    """Unpack ``bits``-wide codes and trim the padding to ``width``."""
    if packed.shape[-1] == 0 or width == 0:
        return torch.empty((*packed.shape[:-1], width), dtype=torch.int64, device=packed.device)
    num_groups = packed.shape[-1] // bits
    grouped = packed.reshape(*packed.shape[:-1], num_groups, bits).to(torch.int64)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=packed.device) * 8
    packed_words = torch.bitwise_left_shift(grouped, byte_shifts).sum(dim=-1)
    shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * bits
    # Write the shifted codes directly into their final int64 buffer and mask
    # in place, instead of materializing a second full-size int64 tensor.
    codes = torch.empty((*packed.shape[:-1], num_groups, 8), dtype=torch.int64, device=packed.device)
    torch.bitwise_right_shift(packed_words.unsqueeze(-1), shifts, out=codes)
    codes.bitwise_and_((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], num_groups * 8)[..., :width]


def _channel_mean(x: torch.Tensor) -> torch.Tensor:
    """Mean over tokens for every ``(batch, head, channel)``, without overflow.

    Scale channels that could overflow the FP32 sum by a power of two based
    on the token count. This keeps small contributions representable when
    much larger values cancel. Only finite channels are saturated to the FP32
    range; non-finite inputs propagate instead of becoming finite values.
    """

    values = x.float()
    length = values.shape[-2]
    maximum = values.abs().amax(dim=-2, keepdim=True)
    scale = torch.ones_like(maximum).masked_fill_(
        maximum > _FLOAT32_MAX / (2 * length),
        math.ldexp(0.5, -length.bit_length()),
    )
    mean = (values * scale).mean(dim=-2).div_(scale.squeeze(-2))
    clamped = mean.clamp(-_FLOAT32_MAX, _FLOAT32_MAX)
    # ``amax`` propagates NaN and Inf, so a finite maximum means every token
    # in the channel is finite. Preserve non-finite means for callers.
    return torch.where(torch.isfinite(maximum).squeeze(-2), clamped, mean)


def _quantize_mse(
    x: torch.Tensor,
    bounds: torch.Tensor,
    signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the rotated indices, FP32 vector RMS, and normalized input."""

    xf = x.to(torch.float32)
    maximum = xf.abs().amax(dim=-1, keepdim=True)
    scaled = xf / maximum.masked_fill(maximum == 0.0, 1.0)
    scaled_norm = scaled.square().sum(dim=-1, keepdim=True).sqrt()
    unit = scaled / scaled_norm.clamp_min(1.0)
    # RMS stays within the input's range even when the L2 norm overflows.
    rms = (scaled_norm.squeeze(-1) / math.sqrt(x.shape[-1])) * maximum.squeeze(-1)
    indices = torch.bucketize(_rotate(unit, signs), bounds)
    return indices, rms, unit


def _quantize_prod(
    x: torch.Tensor,
    centroids: torch.Tensor,
    bounds: torch.Tensor,
    signs: torch.Tensor,
    qjl_signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize vectors with the MSE stage plus a one-bit QJL residual."""

    indices, rms, unit = _quantize_mse(x, bounds, signs)
    residual = unit - _unrotate(centroids[indices], signs)
    residual_norm = residual.square().sum(dim=-1).sqrt()
    residual_norm = residual_norm.masked_fill(rms == 0.0, 0.0)
    qjl_bits = (_qjl_project(residual, qjl_signs) > 0.0).to(torch.uint8)
    return indices, rms, residual_norm, qjl_bits


def _restore_scale(reconstruction: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and (reconstruction.requires_grad or rms.requires_grad):
        return (reconstruction * math.sqrt(reconstruction.shape[-1])) * rms.unsqueeze(-1)
    return reconstruction.mul_(math.sqrt(reconstruction.shape[-1])).mul_(rms.unsqueeze(-1))


def _dequantize_mse(
    indices: torch.Tensor,
    rms: torch.Tensor,
    centroids: torch.Tensor,
    signs: torch.Tensor,
) -> torch.Tensor:
    return _restore_scale(_unrotate(centroids[indices], signs), rms)


def _dequantize_prod(
    indices: torch.Tensor,
    rms: torch.Tensor,
    residual_norm: torch.Tensor,
    qjl_bits: torch.Tensor,
    centroids: torch.Tensor,
    signs: torch.Tensor,
    qjl_signs: torch.Tensor,
) -> torch.Tensor:
    mse_reconstruction = _unrotate(centroids[indices], signs)
    qjl = qjl_bits.to(torch.float32)
    if torch.is_grad_enabled() and qjl.requires_grad:
        qjl = qjl * 2.0 - 1.0
    else:
        qjl = qjl.mul_(2.0).sub_(1.0)
    residual = _qjl_inverse(qjl, qjl_signs)
    if torch.is_grad_enabled() and (
        mse_reconstruction.requires_grad or residual.requires_grad or residual_norm.requires_grad
    ):
        residual = residual * (_QJL_REPLAY / indices.shape[-1]) * residual_norm.unsqueeze(-1)
        reconstruction = mse_reconstruction + residual
    else:
        residual.mul_(_QJL_REPLAY / indices.shape[-1]).mul_(residual_norm.unsqueeze(-1))
        reconstruction = mse_reconstruction.add_(residual)
    return _restore_scale(reconstruction, rms)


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

    _STORAGE_SNAPSHOT_KIND = "packed_kv"
    is_compileable = False
    is_croppable = False
    is_sliding = False
    supports_early_init = True

    def __init__(self, state: _TurboQuantState):
        super().__init__()
        self.state = state
        self._chunks: list[dict[str, torch.Tensor]] = []
        self._seq_len = 0
        # Frozen per-(batch, kv_head) key mean.  ``None`` means centering is
        # disabled or has not been decided yet; ``_center_applied`` records the
        # decision so a short first chunk permanently falls back to no centering.
        self._mu_k: Optional[torch.Tensor] = None
        self._center_applied: Optional[bool] = None
        self.dtype: Optional[torch.dtype] = None
        self.device: Optional[torch.device] = None
        self.batch_size: int
        self.num_heads: Optional[int] = None
        self.head_dim: Optional[int] = None

    def _prepare(self) -> None:
        config = self.state.config
        self._use_qjl = config.use_qjl
        self._center_keys = config.center_keys
        self._center_min_tokens = config.center_min_tokens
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

    @staticmethod
    def _validate_states(key_states: torch.Tensor, value_states: torch.Tensor) -> None:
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
        if key_states.dtype != value_states.dtype:
            raise ValueError("TurboQuant KV cache requires matching key/value dtypes")
        if key_states.device != value_states.device:
            raise ValueError("TurboQuant KV cache requires matching key/value devices")

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.is_initialized:
            return
        self._validate_states(key_states, value_states)
        if key_states.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"TurboQuant KV cache does not support dtype {key_states.dtype}")
        head_dim = int(key_states.shape[-1])
        _check_head_dim(head_dim)
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.num_heads = int(key_states.shape[1])
        self.head_dim = head_dim
        self._prepare()
        self.batch_size = int(key_states.shape[0])
        self.is_initialized = True

    def _validate_update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        shape = key_states.shape
        if (
            len(shape) == 4
            and shape == value_states.shape
            and shape[-1] == self.head_dim
            and shape[0] == self.batch_size
            and shape[1] == self.num_heads
            and key_states.dtype is self.dtype
            and value_states.dtype is self.dtype
            and key_states.device == self.device
            and value_states.device == self.device
        ):
            return
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                "TurboQuant KV cache expects [batch, kv_heads, seq_len, head_dim] states, got "
                f"{tuple(shape)} and {tuple(value_states.shape)}"
            )
        if shape != value_states.shape:
            raise ValueError(
                f"TurboQuant KV cache requires matching key/value shapes, got "
                f"{tuple(shape)} and {tuple(value_states.shape)}"
            )
        dtype = key_states.dtype
        if dtype != value_states.dtype:
            raise ValueError("TurboQuant KV cache requires matching key/value dtypes")
        device = key_states.device
        if device != value_states.device:
            raise ValueError("TurboQuant KV cache requires matching key/value devices")
        if shape[-1] != self.head_dim:
            raise ValueError(
                f"TurboQuant KV cache head_dim is fixed at {self.head_dim}, got {shape[-1]}"
            )
        if dtype != self.dtype:
            raise ValueError(
                "TurboQuant KV cache dtype is fixed by the first forward: "
                f"expected {self.dtype}, got {dtype}"
            )
        if device != self.device:
            raise ValueError(
                f"TurboQuant KV cache device is fixed at {self.device}, got {device}"
            )
        if int(shape[0]) != self.batch_size or int(shape[1]) != self.num_heads:
            raise ValueError(
                "TurboQuant KV cache batch/head shape changed; use the cache batch operations"
            )

    def _append(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        length = int(key_states.shape[-2])
        if length == 0:
            return
        if self._center_applied is None:
            # Freeze the key mean from the first non-empty chunk.  A chunk below
            # the minimum length disables centering for the lifetime of the cache.
            if self._center_keys and length >= self._center_min_tokens:
                # Keep the mean in FP32: the input range can exceed FP16, and a
                # mean is bounded by the input maximum.
                self._mu_k = _channel_mean(key_states)
                self._center_applied = True
            else:
                self._center_applied = False
        half_scale = None
        if self._center_applied:
            mean = self._mu_k.unsqueeze(-2)
            if self.dtype == torch.float16:
                key_states = key_states.float() - mean
            else:
                # Centroids bounded by 3 and the QJL correction bound the
                # reconstruction gain by 8 * head_dim.
                maximum = (key_states - mean).abs_().amax(dim=-1, keepdim=True)
                half_scale = maximum > _FLOAT32_MAX / (8 * self.head_dim)
                scale = torch.ones_like(maximum).masked_fill_(half_scale, 0.5)
                key_states = (key_states * scale).addcmul_(mean, scale, value=-1.0)
        if self._use_qjl:
            key_indices, key_rms, key_residual_norm, key_qjl = _quantize_prod(
                key_states,
                self._key_centroids,
                self._key_bounds,
                self._mse_signs,
                self._qjl_signs,
            )
            chunk = {
                "k_residual_norm": key_residual_norm.to(torch.float16),
                "k_qjl": _pack_codes(key_qjl, 1),
            }
        else:
            key_indices, key_rms, _ = _quantize_mse(
                key_states, self._key_bounds, self._mse_signs
            )
            chunk = {}
        if half_scale is not None:
            # The RMS sign carries the scale in the same FP32 field.
            key_rms = torch.where(half_scale.squeeze(-1), -key_rms, key_rms)
        value_indices, value_rms, _ = _quantize_mse(
            value_states, self._value_bounds, self._mse_signs
        )
        chunk.update(
            k_indices=_pack_codes(key_indices, self._key_mse_bits),
            k_rms=key_rms,
            v_indices=_pack_codes(value_indices, self._value_bits),
            v_rms=value_rms,
        )
        # Coalesce suffix records no larger than the incoming logical block.
        # Each merged token moves only when its block can grow geometrically.
        # Publish a new list so failed readout can restore the previous cache.
        start = len(self._chunks)
        combined_length = length
        while start:
            previous_length = self._chunks[start - 1]["k_rms"].shape[-1]
            if previous_length > combined_length:
                break
            combined_length += previous_length
            start -= 1
        if start != len(self._chunks):
            suffix = (*self._chunks[start:], chunk)
            chunk = {name: torch.cat([record[name] for record in suffix], dim=2) for name in chunk}
        self._chunks = [*self._chunks[:start], chunk]
        self._seq_len += length

    def _empty(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.batch_size, self.num_heads, 0, self.head_dim)
        return (
            torch.empty(shape, dtype=self.dtype, device=self.device),
            torch.empty(shape, dtype=self.dtype, device=self.device),
        )

    def _packed_field(self, name: str) -> torch.Tensor:
        if len(self._chunks) == 1:
            return self._chunks[0][name]
        return torch.cat([chunk[name] for chunk in self._chunks], dim=2)

    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense key/value cache for the current attention call."""

        if not self.is_initialized:
            raise RuntimeError("TurboQuant KV cache has not been initialized")
        if not self._chunks:
            return self._empty()
        # Materialize keys before unpacking values so the packed-code buffers
        # for the two halves never overlap with each other's dense scratch.
        key_indices = _unpack_codes(
            self._packed_field("k_indices"),
            self._key_mse_bits,
            self.head_dim,
        )
        key_rms = self._packed_field("k_rms")
        scale = None
        if self._mu_k is not None and self.dtype != torch.float16:
            scale = torch.ones_like(key_rms).masked_fill_(key_rms < 0, 0.5).unsqueeze(-1)
            key_rms = key_rms.abs()
        if self._use_qjl:
            key_residual_norm = self._packed_field("k_residual_norm").to(torch.float32)
            key_qjl = _unpack_codes(
                self._packed_field("k_qjl"),
                1,
                self.head_dim,
            )
            keys = _dequantize_prod(
                key_indices,
                key_rms,
                key_residual_norm,
                key_qjl,
                self._key_centroids,
                self._mse_signs,
                self._qjl_signs,
            )
            del key_residual_norm, key_qjl
        else:
            keys = _dequantize_mse(
                key_indices,
                key_rms,
                self._key_centroids,
                self._mse_signs,
            )
        del key_indices, key_rms
        value_indices = _unpack_codes(
            self._packed_field("v_indices"),
            self._value_bits,
            self.head_dim,
        )
        value_rms = self._packed_field("v_rms")
        values = _dequantize_mse(
            value_indices,
            value_rms,
            self._value_centroids,
            self._mse_signs,
        )
        del value_indices, value_rms
        if self._mu_k is not None:
            mean = self._mu_k.unsqueeze(-2)
            if scale is None:
                keys.add_(mean)
            else:
                # Restore the mean in the residual's units before scaling up.
                keys.addcmul_(mean, scale).mul_(scale.reciprocal())
        limit = torch.finfo(self.dtype).max
        return keys.clamp_(-limit, limit).to(self.dtype), values.clamp_(-limit, limit).to(self.dtype)

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        was_initialized = self.is_initialized
        if was_initialized:
            self._validate_update(key_states, value_states)
        else:
            self.lazy_initialization(key_states, value_states)
        chunks, seq_len = self._chunks, self._seq_len
        mu_k, center_applied = self._mu_k, self._center_applied
        try:
            self._append(key_states, value_states)
            return self.materialize()
        except BaseException:
            # A readout can fail after packing, for example when dense scratch
            # does not fit. Leave the cache at the last successful update.
            if was_initialized:
                self._chunks = chunks
                self._seq_len = seq_len
                self._mu_k = mu_k
                self._center_applied = center_applied
            else:
                self.reset()
            raise

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._seq_len + query_length, 0

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self._chunks.clear()
        self._seq_len = 0
        self._mu_k = None
        self._center_applied = None
        if self.is_initialized:
            del self.batch_size
        self.is_initialized = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not self.is_initialized:
            return
        indices = beam_idx.to(self.device)
        for chunk in self._chunks:
            for name, value in chunk.items():
                chunk[name] = value.index_select(0, indices)
        if self._mu_k is not None:
            self._mu_k = self._mu_k.index_select(0, indices)
        self.batch_size = indices.numel()

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self.is_initialized:
            return
        for chunk in self._chunks:
            for name, value in chunk.items():
                chunk[name] = value.repeat_interleave(repeats, dim=0)
        if self._mu_k is not None:
            self._mu_k = self._mu_k.repeat_interleave(repeats, dim=0)
        self.batch_size *= repeats

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)

    def crop(self, tokens_to_remove: int) -> None:
        raise ValueError(
            "TurboQuant KV cache does not support crop/rollback; use greedy or sampling generation"
        )

    def offload(self) -> None:
        raise ValueError("TurboQuant KV cache does not support offloading in this version")

    def prefetch(self) -> None:
        raise ValueError("TurboQuant KV cache does not support offloading in this version")

    def storage_bytes(self) -> int:
        packed = sum(
            value.numel() * value.element_size()
            for chunk in self._chunks
            for value in chunk.values()
        )
        if self._mu_k is not None:
            packed += self._mu_k.numel() * self._mu_k.element_size()
        return packed


class TurboQuantDynamicCache(DynamicCache):
    """DynamicCache whose full-attention layers store packed TurboQuant K/V."""

    layer_class = TurboQuantLayer
    _state_class = _TurboQuantState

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
        if kwargs.get("ddp_cache_data") is not None:
            raise ValueError("TurboQuant KV cache does not support prepopulated dense cache data")
        try:
            super().__init__(config=config, **kwargs)
        except KeyError as exc:
            raise ValueError(
                f"TurboQuant KV cache does not support cache layer type {exc}"
            ) from exc
        self.turbo_config = turbo_config
        self._state = self._state_class(turbo_config)
        self._install(config.get_text_config(decoder=True))

    def _install(self, config) -> None:
        installed = 0
        for index, (layer, layer_config) in enumerate(zip(self.layers, config.per_layer_config)):
            if type(layer) is DynamicLayer:
                if getattr(layer_config, "kv_lora_rank", None):
                    raise ValueError("TurboQuant KV cache does not support MLA")
                head_dim = getattr(layer_config, "head_dim", None)
                if head_dim is None:
                    hidden_size = getattr(layer_config, "hidden_size", None)
                    num_heads = getattr(layer_config, "num_attention_heads", None)
                    if hidden_size and num_heads:
                        head_dim = hidden_size // num_heads
                if head_dim is not None:
                    _check_head_dim(head_dim)
                self.layers[index] = self.layer_class(self._state)
                installed += 1
            elif isinstance(layer, DynamicSlidingWindowLayer):
                raise ValueError(
                    "TurboQuant KV cache does not support sliding-window attention yet"
                )
            elif isinstance(layer, LinearAttentionAndFullAttentionLayer):
                raise ValueError(
                    "TurboQuant KV cache does not support combined linear/full-attention layers"
                )
            elif isinstance(layer, LinearAttentionLayer):
                raise ValueError("TurboQuant KV cache does not support linear-attention cache layers")
            elif isinstance(layer, DummyLayer):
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

        from ..models.ports.runtime import snapshot_cache_storage

        return snapshot_cache_storage(self).packed_bytes


def make_kv_quant_cache(config, turbo_config=None):
    """Build the cache class selected by the runtime KV quantization policy."""

    if turbo_config is None:
        return DynamicCache(config=config)
    from .sealkv import SealKVConfig, SealKVDynamicCache

    if isinstance(turbo_config, SealKVConfig):
        return SealKVDynamicCache(config=config, turbo_config=turbo_config)
    return TurboQuantDynamicCache(config=config, turbo_config=turbo_config)


# Preserve the public factory used by existing TurboQuant callers.
make_turboquant_cache = make_kv_quant_cache


__all__ = [
    "make_kv_quant_cache",
    "TurboQuantConfig",
    "TurboQuantDynamicCache",
    "TurboQuantLayer",
    "make_turboquant_cache",
]
