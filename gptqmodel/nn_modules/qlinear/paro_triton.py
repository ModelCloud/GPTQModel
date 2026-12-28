# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro Triton runtime implementation adapted from the Paro paper and
# public project:
# https://arxiv.org/html/2511.10645v2
# https://github.com/z-lab/paroquant

"""Paro Triton-backed quantized linear layer."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import torch

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT
from ...utils import has_gil_disabled
from ...utils.backend import BACKEND
from ...utils.kernel import resolve_kernel_config
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ._compile_support import COMPILE_LEVEL
from ._numerics import _wants_fp32_reduce, matmul_fp32_reduce
from .paro import ParoLinear


# Triton is optional. Without it the kernel class must still import so the
# registry (and the docs compile matrix generated from it) describes every
# shipped kernel on every host; ``validate_once`` then reports it unavailable.
try:
    from ...quantization.paro.modules.triton.gemm import (
        paro_dequantize_triton,
        paro_gemm_triton_decode,
        paro_gemm_triton_prefill,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - exercised without Triton
    if (exc.name or "").partition(".")[0] != "triton":
        raise
    paro_dequantize_triton = None
    paro_gemm_triton_decode = None
    paro_gemm_triton_prefill = None


class ParoTritonLinear(ParoLinear):
    """Use Triton fused kernels for Paro prefill/decode execution."""

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager, dynamo, aot_eager,
    # inductor and reduce-overhead pass, and an explicit torch.cuda.graph
    # capture succeeds with output matching eager.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.CUDAGRAPH
    SUPPORTS_GRAPH_CAPTURE = True
    # A single-layer trace is clean, but under a static-cache `generate()` the
    # Paro Triton decode recompiles per step (24-115 graph breaks) and runs
    # 1.3-8x slower than eager on RTX 4090/5090, so the #4669 policy stays off
    # (#4984). Re-measure the model-level decode before opting in.
    SUPPORTS_COMPILE = False
    SUPPORTS_COMPILE_EAGER_REASON = (
        "single-layer trace is clean, but static-cache generate recompiles per "
        "step and is 1.3-8x slower than eager (#4984)"
    )

    SUPPORTS_BACKENDS = [BACKEND.PARO_TRITON]
    SUPPORTS_METHODS = ParoLinear.SUPPORTS_METHODS
    # A positive priority makes this kernel AUTO-eligible. On CUDA the native
    # ``PARO_CUDA`` AWQ GEMM in ``ParoLinear`` keeps the higher declared rank
    # (55), so the measured CUDA order is unchanged. On ROCm that extension
    # cannot run and ``ParoLinear`` falls back to a per-forward dense
    # dequantize, so ``auto_select_priority`` promotes this kernel above it
    # (#4914).
    SUPPORTS_FORMATS = {FORMAT.PARO: 10}
    SUPPORTS_BITS = ParoLinear.SUPPORTS_BITS
    SUPPORTS_GROUP_SIZE = ParoLinear.SUPPORTS_GROUP_SIZE
    SUPPORTS_DESC_ACT = ParoLinear.SUPPORTS_DESC_ACT
    SUPPORTS_SYM = ParoLinear.SUPPORTS_SYM
    SUPPORTS_SHARDS = ParoLinear.SUPPORTS_SHARDS
    SUPPORTS_TRAINING = ParoLinear.SUPPORTS_TRAINING
    SUPPORTS_AUTO_PADDING = ParoLinear.SUPPORTS_AUTO_PADDING
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = ParoLinear.SUPPORTS_IN_FEATURES_DIVISIBLE_BY
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = ParoLinear.SUPPORTS_OUT_FEATURES_DIVISIBLE_BY
    # The Triton kernels in ``quantization/paro/modules/triton/gemm.py``
    # use only portable language features: ``tl.load/store``, integer shifts,
    # ``tl.interleave`` (a ``tl.join`` + ``tl.reshape`` composition) and
    # ``tl.dot``.  There is no CUDA-only intrinsic, inline PTX/asm or
    # ``libdevice`` use, and the launch helper wraps a ``torch.cuda`` device
    # context that HIP also provides.  The sibling STE kernels already select
    # ``triton.language.extra.hip.libdevice`` on HIP, so ROCm is a supported
    # device family here too.
    #
    # AUTO ordering is device-aware: on ROCm this is the native path and
    # outranks ``ParoLinear``'s dense fallback; on CUDA ``ParoLinear`` keeps
    # its higher rank and an explicit ``BACKEND.PARO_TRITON`` request still
    # reaches this kernel.
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.LINUX, PLATFORM.WIN32]
    SUPPORTS_PACK_DTYPES = ParoLinear.SUPPORTS_PACK_DTYPES
    SUPPORTS_ADAPTERS = ParoLinear.SUPPORTS_ADAPTERS
    SUPPORTS_DTYPES = ParoLinear.SUPPORTS_DTYPES
    QUANT_TYPE = "awq_paro_triton"
    PARO_TRITON_AUTOTUNE = True
    PARO_TRITON_AUTOTUNE_WARMUP = 2
    PARO_TRITON_AUTOTUNE_ITERS = 4
    PARO_TRITON_AUTOTUNE_MARGIN = 0.05
    PARO_TRITON_DECODE_MAX_ROWS = 8

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        """AUTO rank: the native ROCm path, a lower-ranked fallback on CUDA.

        On ROCm ``ParoLinear`` cannot reach its CUDA-only AWQ GEMM and
        dequantizes the whole weight on every forward, so this kernel must win
        AUTO selection (#4914). On CUDA ``ParoLinear`` keeps its measured
        rank and this kernel only stays behind it as a fallback.
        """

        priority = cls.SUPPORTS_FORMATS.get(fmt, 0)
        if IS_ROCM:
            return priority
        return 0

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        """Validate the Triton and GPU runtime prerequisites once per process."""
        if paro_gemm_triton_decode is None:
            return False, ImportError("Paro Triton requires the `triton` package.")

        from packaging import version
        from triton import __version__ as triton_version

        triton_v = version.parse(triton_version)

        if triton_v < version.parse("2.0.0"):
            return False, ImportError(
                f"triton version must be >= 2.0.0: actual = {triton_version}"
            )

        if has_gil_disabled() and triton_v < version.parse("3.4.0"):
            return False, Exception(
                "GIL is disabled and not compatible with current Triton. Please upgrade to Triton >= 3.4.0"
            )

        # HIP exposes the ROCm GPU through the ``cuda`` torch device namespace,
        # so this check covers NVIDIA CUDA and AMD ROCm alike.
        if not torch.cuda.is_available():
            return False, RuntimeError("Paro Triton requires a CUDA or ROCm GPU.")

        return True, None

    def __init__(self, *args, **kwargs):
        """Initialize Triton autotune settings and the per-shape plan cache."""
        kwargs.setdefault("backend", BACKEND.PARO_TRITON)
        super().__init__(*args, **kwargs)
        kernel = resolve_kernel_config(self)
        self.paro_triton_autotune_enabled = kernel.paro_triton_autotune
        self.paro_triton_autotune_warmup = kernel.paro_triton_autotune_warmup
        self.paro_triton_autotune_iters = kernel.paro_triton_autotune_iters
        self.paro_triton_autotune_margin = kernel.paro_triton_autotune_margin
        self.paro_triton_decode_max_rows = kernel.paro_triton_decode_max_rows
        self._plan_cache: dict[tuple[str, bool], str] = {}

    def post_init(self):
        """Defer to the shared Paro setup without forcing compute dtype."""
        super().post_init()

    def clear_autotune(self):
        """Drop cached plan decisions after major module state changes."""
        super().clear_autotune()
        self._plan_cache = {}

    @staticmethod
    def _sync_benchmark_device(device: torch.device) -> None:
        """Synchronize CUDA timing measurements used by autotune."""
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)

    def _classify_forward_kind(self, x: torch.Tensor, x_flat: torch.Tensor) -> str:
        """Classify the workload as decode or prefill for plan selection."""
        if x.dim() >= 3 and x.shape[-2] == 1 and x_flat.shape[0] <= self.paro_triton_decode_max_rows:
            return "decode"
        if x_flat.shape[0] <= self.paro_triton_decode_max_rows:
            return "decode"
        return "prefill"

    def _forward_triton_dense(self, rotated: torch.Tensor) -> torch.Tensor:
        """Dense fallback used when fused Triton plans are unavailable or slower."""
        # A wider stored scale (FP32) can write the activation dtype directly:
        # the kernel casts its register accumulator once at the store.  This
        # avoids materializing a full FP32 weight only to cast it again.  For
        # other mismatches keep the historical path so double-rounding order is
        # unchanged.
        if self.scales.dtype == torch.float32 and rotated.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            weight = paro_dequantize_triton(
                self.qweight,
                self.scales,
                self.qzeros,
                dtype=rotated.dtype,
            )
        else:
            weight = paro_dequantize_triton(self.qweight, self.scales, self.qzeros)
        if weight.dtype != rotated.dtype or weight.device != rotated.device:
            weight = weight.to(device=rotated.device, dtype=rotated.dtype)

        bias = self.bias
        if bias is not None:
            bias_dtype = bias.dtype if _wants_fp32_reduce(rotated) else rotated.dtype
            bias = bias.to(device=rotated.device, dtype=bias_dtype)
        return matmul_fp32_reduce(rotated, weight, bias)

    def _forward_triton_decode(self, rotated: torch.Tensor) -> torch.Tensor:
        """Run the fused Triton kernel optimized for small-row decode workloads."""
        return paro_gemm_triton_decode(
            rotated,
            self.qweight,
            self.scales,
            self.qzeros,
            self.bias,
            fp32_accum=self.fp32_accum,
        )

    def _forward_triton_prefill(self, rotated: torch.Tensor) -> torch.Tensor:
        """Run the fused Triton kernel optimized for larger prefill batches."""
        return paro_gemm_triton_prefill(
            rotated,
            self.qweight,
            self.scales,
            self.qzeros,
            self.bias,
            fp32_accum=self.fp32_accum,
        )

    def _needs_dense_autograd(self, rotated: torch.Tensor) -> bool:
        return torch.is_grad_enabled() and (
            rotated.requires_grad or (self.bias is not None and self.bias.requires_grad)
        )

    def _run_plan(self, plan: str, rotated: torch.Tensor) -> torch.Tensor:
        """Dispatch one named execution plan."""
        if plan in {"decode_fused", "prefill_fused"} and self._needs_dense_autograd(rotated):
            return self._forward_triton_dense(rotated)
        if plan == "dense":
            return self._forward_triton_dense(rotated)
        if plan == "decode_fused":
            return self._forward_triton_decode(rotated)
        if plan == "prefill_fused":
            return self._forward_triton_prefill(rotated)
        raise ValueError(f"Unknown Paro Triton plan: {plan}")

    def _candidate_plans(self, kind: str) -> list[str]:
        """Return the execution plans worth benchmarking for a workload class."""
        if kind == "decode":
            return ["decode_fused", "dense", "prefill_fused"]
        return ["prefill_fused", "dense", "decode_fused"]

    def _benchmark_plan(self, plan: str, rotated: torch.Tensor) -> float:
        """Measure mean latency for one candidate plan."""
        with torch.inference_mode():
            for _ in range(self.paro_triton_autotune_warmup):
                self._run_plan(plan, rotated)
            self._sync_benchmark_device(rotated.device)

            start = time.perf_counter()
            for _ in range(self.paro_triton_autotune_iters):
                self._run_plan(plan, rotated)
            self._sync_benchmark_device(rotated.device)

        return (time.perf_counter() - start) / self.paro_triton_autotune_iters

    def _select_plan(self, kind: str, rotated: torch.Tensor) -> str:
        """Pick the best plan, bounded by a bias toward the default fused path."""
        if self._needs_dense_autograd(rotated):
            return "dense"
        default_plan = "decode_fused" if kind == "decode" else "prefill_fused"
        if self.training or not self.paro_triton_autotune_enabled:
            return default_plan

        # Fused and dense prefill have different throughput crossovers.
        cache_key = (kind, kind == "prefill" and rotated.shape[0] > 64)
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached

        if dynamo_is_compiling():
            # Benchmarking launches kernels and times them on the host, which a
            # traced graph cannot contain. A warm eager forward has already
            # measured this workload class; otherwise keep the default plan.
            return default_plan

        try:
            timings = {plan: self._benchmark_plan(plan, rotated) for plan in self._candidate_plans(kind)}
            best_plan = min(timings, key=timings.get)
            best_time = timings[best_plan]
            default_time = timings[default_plan]

            if best_plan != default_plan and best_time > default_time * (1.0 - self.paro_triton_autotune_margin):
                best_plan = default_plan
        except Exception:
            best_plan = default_plan

        self._plan_cache[cache_key] = best_plan
        return best_plan

    def forward(self, x: torch.Tensor):
        """Rotate inputs, pick a Triton plan, and preserve adapter semantics."""
        original_shape = x.shape[:-1] + (self.out_features,)
        if self.input_rows(x) == 0:
            # Do not autotune or launch Triton plans for a zero-row matrix.
            # The Triton dequantizer does not differentiate ``scales``, matching
            # the non-empty path; keep the remaining trainable operands alive.
            return self.empty_linear_output(
                x,
                operands=(self.bias, self.theta, self.channel_scales),
            )
        adapter_input = x.reshape(-1, x.shape[-1])
        # ``generate()`` decode feeds ``hidden_states[:, -1:, :]``, which is a
        # strided view. The fused rotation op rejects non-contiguous inputs
        # (#4072), so pack the flat activation before rotating it.
        x_flat = adapter_input.contiguous()
        rotated = self._rotate_inputs(x_flat)

        plan = self._select_plan(self._classify_forward_kind(x, x_flat), rotated)
        out = self._run_plan(plan, rotated)

        if self.adapter:
            out = self.adapter.apply(x=adapter_input, out=out)

        return out.reshape(original_shape)


__all__ = ["ParoTritonLinear"]
