# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime-only policy for generation and native continuous dispatch."""

from dataclasses import dataclass, field, replace
from typing import Literal

import torch

from .kv_codec import _CPTC_TAPS, KVBitsConfig


_SUPPORTED_BITS = (4, 6, 8)
_SUPPORTED_BUFFER_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class LeapQuantConfig:
    """Configuration for runtime recurrent-state quantization."""

    bits: int = 8
    window: int = 16
    rank: int = 4
    smooth: bool = True
    use_cuda: bool = True
    buffer_dtype: torch.dtype = torch.bfloat16
    lowrank_iters: int = 2
    lowrank_oversample: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or self.bits not in _SUPPORTED_BITS:
            raise ValueError(f"LeapQuantConfig.bits must be one of {_SUPPORTED_BITS}, got {self.bits!r}")
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 1:
            raise ValueError(f"LeapQuantConfig.window must be a positive integer, got {self.window!r}")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 0:
            raise ValueError(f"LeapQuantConfig.rank must be a non-negative integer, got {self.rank!r}")
        if not isinstance(self.smooth, bool):
            raise TypeError(f"LeapQuantConfig.smooth must be bool, got {type(self.smooth).__name__}")
        if not isinstance(self.use_cuda, bool):
            raise TypeError(f"LeapQuantConfig.use_cuda must be bool, got {type(self.use_cuda).__name__}")
        if self.buffer_dtype not in _SUPPORTED_BUFFER_DTYPES:
            raise ValueError(
                "LeapQuantConfig.buffer_dtype must be float16, bfloat16, or float32, "
                f"got {self.buffer_dtype!r}"
            )
        if (
            isinstance(self.lowrank_iters, bool)
            or not isinstance(self.lowrank_iters, int)
            or self.lowrank_iters < 0
        ):
            raise ValueError("LeapQuantConfig.lowrank_iters must be a non-negative integer")
        if (
            isinstance(self.lowrank_oversample, bool)
            or not isinstance(self.lowrank_oversample, int)
            or self.lowrank_oversample < 0
        ):
            raise ValueError("LeapQuantConfig.lowrank_oversample must be a non-negative integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("LeapQuantConfig.seed must be an integer")

    @property
    def qmax(self) -> float:
        return float(2 ** (self.bits - 1) - 1)


_SUPPORTED_CODEBOOKS = ("beta", "gaussian")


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


@dataclass(frozen=True, kw_only=True)
class TurboQuantConfig:
    """Runtime TurboQuant KV-cache policy.

    ``bits.key`` is the total key budget.  With ``use_qjl`` the MSE stage gets
    ``bits.key - 1`` bits and the residual sketch gets one bit.  ``bits.value``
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

    bits: KVBitsConfig = KVBitsConfig()
    use_qjl: bool = True
    seed: int = 0
    codebook: str = "beta"
    center_keys: bool = True
    center_min_tokens: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.bits, KVBitsConfig):
            raise TypeError("TurboQuantConfig.bits requires KVBitsConfig")
        if not isinstance(self.use_qjl, bool):
            raise TypeError("TurboQuantConfig.use_qjl must be bool")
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


@dataclass(frozen=True, kw_only=True)
class RadixConfig:
    """Bounds for cross-request prefix reuse within one dispatcher."""

    max_pages: int = 256
    max_state_bytes: int = 1 << 30
    partial_prefix: bool = True

    def __post_init__(self):
        for limit in (self.max_pages, self.max_state_bytes):
            if type(limit) is not int or limit < 0:
                raise ValueError("Radix limits must be nonnegative integers")
        if type(self.partial_prefix) is not bool:
            raise TypeError("partial_prefix must be boolean")


@dataclass(frozen=True, kw_only=True)
class KVCacheConfig:
    """A complete cache policy. None for quantization or radix disables that feature."""

    backend: Literal["dynamic", "static", "paged"] = "dynamic"
    tokens_per_page: int | None = None
    radix: RadixConfig | None = None
    quantization: SealKVConfig | TurboQuantConfig | None = None
    state: LeapQuantConfig | None = None
    max_cache_len: int | None = None
    attn: Literal["native", "gather"] = "native"

    def __post_init__(self):
        if self.max_cache_len is not None:
            if self.backend != "static" or type(self.max_cache_len) is not int or self.max_cache_len < 1:
                raise ValueError("max_cache_len requires a static cache and a positive integer")
        if self.state is not None:
            if not isinstance(self.state, LeapQuantConfig):
                raise TypeError("state requires LeapQuantConfig")
            if self.quantization is not None or self.backend != "dynamic":
                raise ValueError("LeapQuant and KV quantization or non-dynamic caches cannot be combined")
        if self.backend not in ("dynamic", "static", "paged"):
            raise ValueError("KV backend must be dynamic, static or paged")
        if self.quantization is not None and not isinstance(self.quantization, (SealKVConfig, TurboQuantConfig)):
            raise TypeError("quantization requires SealKVConfig, TurboQuantConfig or None")
        if self.radix is not None and not isinstance(self.radix, RadixConfig):
            raise TypeError("radix requires RadixConfig or None")
        if self.backend != "paged":
            if self.radix is not None or self.tokens_per_page is not None or self.attn != "native":
                raise ValueError("radix, tokens_per_page and paged attention require the paged backend")
            if self.backend == "static" and self.quantization is not None:
                raise ValueError("Static KV quantization is unsupported")
            return
        if self.tokens_per_page is None:
            object.__setattr__(self, "tokens_per_page", 16)
        if type(self.tokens_per_page) is not int or self.tokens_per_page < 1:
            raise ValueError("tokens_per_page must be a positive integer")
        if self.attn not in ("native", "gather"):
            raise ValueError("attn must be native or gather")
        quant = self.quantization
        if quant is not None and (
            not isinstance(quant, SealKVConfig) or quant.balance or quant.dynamic or quant.two_direction_fit
        ):
            raise ValueError("Paged KV requires plain SealKV without MLX or value-fit options")


@dataclass(frozen=True, kw_only=True)
class BatchingConfig:
    """Request and token budgets. The runtime scheduler can infer both from its workload."""

    max_batch_size: int | None = 8
    max_batch_tokens: int | None = None

    def __post_init__(self):
        for name in ("max_batch_size", "max_batch_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")


def dispatch_batch_size(batching: BatchingConfig | None) -> int:
    """Native dispatch has a fixed request cap and cannot budget prompt tokens."""
    if batching is None:
        batching = BatchingConfig()
    if not isinstance(batching, BatchingConfig):
        raise TypeError("batching must be a BatchingConfig")
    if batching.max_batch_tokens is not None or batching.max_batch_size is None:
        raise ValueError("Native dispatch requires max_batch_size and does not support max_batch_tokens")
    return batching.max_batch_size
