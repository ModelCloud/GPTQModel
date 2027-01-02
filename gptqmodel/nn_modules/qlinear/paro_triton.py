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

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT
from ...quantization.paro.modules.dequant import paro_dequantize
from ...utils import has_gil_disabled
from ...utils.backend import BACKEND
from ...utils.kernel import resolve_kernel_config
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    _wants_fp32_reduce,
    autocast_active,
    fp32_bias_operand,
    matmul_fp32_reduce,
)
from .paro import (
    PARO_DENSE_TILE_STREAM_CAST_BYTES,
    PARO_DENSE_TILE_THRESHOLD_BYTES,
    ParoLinear,
    paro_dense_tile_columns,
    paro_reconstructed_weight_bytes,
    paro_triton_dense_tile_columns,
    paro_triton_dense_tile_policy,
)


# Row-chunked wide reduction for large prefill batches: the FP32 product is
# produced in bounded row chunks and copied (casting) into one preallocated
# activation-dtype output.  Four chunks keep cuBLAS efficient, and the byte
# budget bounds one FP32 product on very wide layers.
PARO_TRITON_WIDE_CHUNK_BYTES = 64 * 1024 * 1024
PARO_TRITON_WIDE_CHUNK_MIN_ROWS = 64
PARO_TRITON_WIDE_CHUNK_MIN_TOTAL_ROWS = 2048
PARO_TRITON_WIDE_CHUNK_MIN_OUTPUT_BYTES = 64 * 1024 * 1024


def paro_triton_wide_chunk_rows(
    rows: int,
    out_features: int,
    *,
    budget_bytes: int = PARO_TRITON_WIDE_CHUNK_BYTES,
    min_rows: int = PARO_TRITON_WIDE_CHUNK_MIN_ROWS,
) -> int:
    """Rows per row-chunked wide matmul for an FP32 output plane."""

    if rows <= 0 or out_features <= 0:
        return max(0, rows)
    target = budget_bytes // max(out_features * 4, 1)
    chunk = min(max(1, rows // 4), max(min_rows, target))
    return max(1, min(rows, chunk))


# Triton is optional. Without it the kernel class must still import so the
# registry (and the docs compile matrix generated from it) describes every
# shipped kernel on every host; ``validate_once`` then reports it unavailable.
try:
    from ...quantization.paro.modules.triton.gemm import (
        paro_gemm_triton_decode,
        paro_gemm_triton_prefill,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - exercised without Triton
    if (exc.name or "").partition(".")[0] != "triton":
        raise
    paro_gemm_triton_decode = None
    paro_gemm_triton_prefill = None


class ParoTritonLinear(ParoLinear):
    """Use Triton fused kernels for Paro prefill/decode execution."""

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager, dynamo, aot_eager,
    # inductor and reduce-overhead pass, and an explicit torch.cuda.graph
    # capture succeeds with output matching eager.
    # A single-layer trace is clean, but under a static-cache `generate()` the
    # Paro Triton decode recompiles per step (24-115 graph breaks) and runs
    # 1.3-8x slower than eager on RTX 4090/5090, so the #4669 policy stays off
    # (#4984). Re-measure the model-level decode before opting in.

    # A positive priority makes this kernel AUTO-eligible. On CUDA the native
    # ``PARO_CUDA`` AWQ GEMM in ``ParoLinear`` keeps the higher declared rank
    # (55), so the measured CUDA order is unchanged. On ROCm that extension
    # cannot run and ``ParoLinear`` falls back to a per-forward dense
    # dequantize, so ``auto_select_priority`` promotes this kernel above it
    # (#4914).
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
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_eager_reason="single-layer trace is clean, but static-cache generate recompiles per "
            "step and is 1.3-8x slower than eager (#4984)",
        backends=(BACKEND.PARO_TRITON,),
        methods=ParoLinear.CONSTRAINTS.methods,
        formats={FORMAT.PARO: 10},
        bits=ParoLinear.CONSTRAINTS.bits,
        group_sizes=ParoLinear.CONSTRAINTS.group_sizes,
        desc_act=ParoLinear.CONSTRAINTS.desc_act,
        sym=ParoLinear.CONSTRAINTS.sym,
        in_features_divisible_by=ParoLinear.CONSTRAINTS.in_features_divisible_by,
        out_features_divisible_by=ParoLinear.CONSTRAINTS.out_features_divisible_by,
        devices=(DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=ParoLinear.CONSTRAINTS.pack_dtypes,
        adapters=ParoLinear.CONSTRAINTS.adapters,
        dtypes=ParoLinear.CONSTRAINTS.dtypes,
    )
    QUANT_TYPE = "awq_paro_triton"
    PARO_TRITON_AUTOTUNE = True
    PARO_TRITON_AUTOTUNE_WARMUP = 2
    PARO_TRITON_AUTOTUNE_ITERS = 4
    PARO_TRITON_AUTOTUNE_MARGIN = 0.05
    PARO_TRITON_DECODE_MAX_ROWS = 8
    PARO_TRITON_DENSE_RELEASE_MIN_ROWS = 512

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        """AUTO rank: the native ROCm path, a lower-ranked fallback on CUDA.

        On ROCm ``ParoLinear`` cannot reach its CUDA-only AWQ GEMM and
        dequantizes the whole weight on every forward, so this kernel must win
        AUTO selection (#4914). On CUDA ``ParoLinear`` keeps its measured
        rank and this kernel only stays behind it as a fallback.
        """

        priority = cls.CONSTRAINTS.formats.get(fmt, 0)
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

    def _direct_dequant_dtype(self, rotated: torch.Tensor) -> bool:
        """Whether ``paro_dequantize`` can write ``rotated.dtype`` exactly.

        Both the native kernel and the shared Triton fallback reproduce Paro's
        scale-dependent rounding when the scale is FP32 or matches the output
        dtype, and when an FP16 scale is promoted to BF16 (the product is
        rounded in half first).  A BF16 scale promoted to FP16 would skip the
        BF16 rounding of the intermediate product, so that pair keeps the
        source-dtype decode and cast.
        """

        out_dtype = rotated.dtype
        if out_dtype not in (torch.float16, torch.bfloat16):
            return False
        scale_dtype = self.scales.dtype
        if scale_dtype == torch.float32 or scale_dtype == out_dtype:
            return True
        return scale_dtype == torch.float16 and out_dtype == torch.bfloat16

    def _forward_triton_dense(self, rotated: torch.Tensor) -> torch.Tensor:
        """Dense fallback used when fused Triton plans are unavailable or slower."""
        direct_dtype = self._direct_dequant_dtype(rotated)
        rows = rotated.numel() // self.in_features
        full_weight_bytes = paro_reconstructed_weight_bytes(self.in_features, self.out_features, rotated.dtype)
        if full_weight_bytes <= PARO_DENSE_TILE_THRESHOLD_BYTES:
            # Keep the pre-tiling fast path for layers whose full weight is
            # already small enough that splitting would only add launches.
            if direct_dtype:
                weight = paro_dequantize(self.qweight, self.scales, self.qzeros, dtype=rotated.dtype)
            else:
                weight = paro_dequantize(self.qweight, self.scales, self.qzeros)
            if weight.dtype != rotated.dtype or weight.device != rotated.device:
                weight = weight.to(device=rotated.device, dtype=rotated.dtype)
            bias = self.bias
            if bias is not None:
                bias_dtype = bias.dtype if _wants_fp32_reduce(rotated) else rotated.dtype
                bias = bias.to(device=rotated.device, dtype=bias_dtype)
        else:
            bias_shape_ok = self.bias is None or self.bias.dim() == 1
            same_device = (
                self.qweight.device == rotated.device
                and self.scales.device == rotated.device
                and self.qzeros.device == rotated.device
            )
            tile_policy = paro_triton_dense_tile_policy(rows)
            tile_columns = (
                paro_triton_dense_tile_columns(
                    self.in_features,
                    self.out_features,
                    rotated.dtype,
                    rows=rows,
                    target_bytes=tile_policy[0],
                    max_columns=tile_policy[1],
                    max_tiles=tile_policy[2],
                )
                if tile_policy is not None
                and (
                    not self._needs_dense_autograd(rotated)
                    and self.bits == 4
                    and bias_shape_ok
                )
                else self.out_features
            )
            if tile_columns < self.out_features:
                return self._forward_triton_dense_tiled(rotated, tile_columns, direct_dtype)
            if same_device and self.bits == 4 and not direct_dtype and self.scales.dtype != rotated.dtype:
                weight = self._dequantize_triton_cast_streamed(rotated)
            elif direct_dtype:
                weight = paro_dequantize(self.qweight, self.scales, self.qzeros, dtype=rotated.dtype)
            else:
                weight = paro_dequantize(self.qweight, self.scales, self.qzeros)
            if weight.dtype != rotated.dtype or weight.device != rotated.device:
                weight = weight.to(device=rotated.device, dtype=rotated.dtype)
            bias = self._prepare_triton_bias(rotated)

        if rows >= self.PARO_TRITON_DENSE_RELEASE_MIN_ROWS and self._can_release_weight_before_cast(rotated, bias):
            shape = rotated.shape[:-1] + (self.out_features,)
            chunk_rows = self._wide_row_chunk_rows(rotated, weight)
            if chunk_rows < rows:
                flat_x = rotated.reshape(-1, rotated.shape[-1])
                out = torch.empty(
                    (rows, self.out_features),
                    dtype=rotated.dtype,
                    device=rotated.device,
                )
                for start in range(0, rows, chunk_rows):
                    stop = min(start + chunk_rows, rows)
                    wide = self._wide_matmul(flat_x[start:stop], weight, bias)
                    out[start:stop].copy_(wide)
                    del wide
                del weight
                return out if out.shape == shape else out.reshape(shape)
            wide = self._wide_matmul(rotated, weight, bias)
            del weight
            out = wide.to(dtype=rotated.dtype)
            return out if out.shape == shape else out.reshape(shape)
        return matmul_fp32_reduce(rotated, weight, bias)

    def _wide_row_chunk_rows(
        self,
        rotated: torch.Tensor,
        weight: torch.Tensor,
    ) -> int:
        """Row chunk for the wide epilogue, or ``rows`` when not beneficial.

        Chunking trades one bounded FP32 product chunk and an activation-dtype
        output for the full FP32 product.  It is used only for large prefill
        batches whose full FP32 product would otherwise exceed 64 MiB and
        where the chunked peak is strictly lower.
        """

        rows = rotated.numel() // rotated.shape[-1]
        out_features = weight.shape[1]
        full_wide_bytes = rows * out_features * 4
        if rows < PARO_TRITON_WIDE_CHUNK_MIN_TOTAL_ROWS or full_wide_bytes < PARO_TRITON_WIDE_CHUNK_MIN_OUTPUT_BYTES:
            return rows
        chunk_rows = paro_triton_wide_chunk_rows(rows, out_features)
        out_bytes = rows * out_features * rotated.element_size()
        chunk_bytes = chunk_rows * out_features * 4
        if full_wide_bytes <= out_bytes + chunk_bytes:
            return rows
        return chunk_rows

    def _can_release_weight_before_cast(
        self,
        rotated: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> bool:
        """Whether ``matmul_fp32_reduce`` can be split around a weight release.

        The CUDA wide-reduction branch computes an FP32 product and only then
        casts to the activation dtype.  Releasing the reconstructed weight
        before that cast keeps the two full buffers from overlapping, while the
        same matmul/bias operations and rounding order are preserved.
        """
        return (
            _wants_fp32_reduce(rotated)
            and not autocast_active(rotated.device.type)
            and not self._needs_dense_autograd(rotated)
            and (
                bias is None
                or (
                    bias.dim() == 1
                    and bias.dtype
                    in (torch.float16, torch.bfloat16, torch.float32)
                )
            )
        )

    @staticmethod
    def _wide_matmul(
        rotated: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The CUDA FP32-output product used by ``matmul_fp32_reduce``."""
        flat_x = rotated.reshape(-1, rotated.shape[-1])
        if bias is None:
            return torch.mm(flat_x, weight, out_dtype=torch.float32)
        if bias.dtype in (torch.float32, rotated.dtype):
            addmm_bias = bias
        else:
            addmm_bias = bias.float()
        if dynamo_is_compiling():
            # Inductor cannot lower ``addmm(..., out_dtype=float32)``.
            return torch.mm(
                flat_x, weight, out_dtype=torch.float32
            ) + fp32_bias_operand(addmm_bias)
        return torch.addmm(addmm_bias, flat_x, weight, out_dtype=torch.float32)

    def _prepare_triton_bias(self, rotated: torch.Tensor) -> Optional[torch.Tensor]:
        bias = self.bias
        if bias is not None:
            bias_dtype = bias.dtype if _wants_fp32_reduce(rotated) else rotated.dtype
            bias = bias.to(device=rotated.device, dtype=bias_dtype)
        return bias

    def _triton_dequantize_columns(
        self,
        rotated: torch.Tensor,
        start: int,
        stop: int,
        direct_dtype: bool,
    ) -> torch.Tensor:
        if direct_dtype:
            return paro_dequantize(
                self.qweight,
                self.scales,
                self.qzeros,
                dtype=rotated.dtype,
                col_start=start,
                col_stop=stop,
            )
        return paro_dequantize(
            self.qweight,
            self.scales,
            self.qzeros,
            col_start=start,
            col_stop=stop,
        )

    def _dequantize_triton_cast_streamed(
        self, rotated: torch.Tensor
    ) -> torch.Tensor:
        """Decode source-dtype tiles into one target-dtype weight buffer."""
        columns = paro_dense_tile_columns(
            self.in_features,
            self.out_features,
            rotated.dtype,
            threshold_bytes=0,
            target_bytes=PARO_DENSE_TILE_STREAM_CAST_BYTES,
            max_tiles=16,
        )
        weight = torch.empty(
            (self.in_features, self.out_features),
            dtype=rotated.dtype,
            device=rotated.device,
        )
        for start in range(0, self.out_features, columns):
            stop = min(start + columns, self.out_features)
            tile = paro_dequantize(
                self.qweight,
                self.scales,
                self.qzeros,
                col_start=start,
                col_stop=stop,
            )
            weight[:, start:stop].copy_(tile)
            del tile
        return weight

    def _forward_triton_dense_tiled(
        self,
        rotated: torch.Tensor,
        tile_columns: int,
        direct_dtype: bool,
    ) -> torch.Tensor:
        """Dense fallback that dequantizes and multiplies one tile at a time."""
        bias = self._prepare_triton_bias(rotated)
        shape = rotated.shape[:-1] + (self.out_features,)
        out = torch.empty(
            shape,
            dtype=rotated.dtype,
            device=rotated.device,
        )
        flat_x = rotated.reshape(-1, rotated.shape[-1])
        flat_out = out.reshape(-1, self.out_features)
        rows = flat_x.shape[0]
        release_weight = (
            rows >= self.PARO_TRITON_DENSE_RELEASE_MIN_ROWS
            and self._can_release_weight_before_cast(rotated, bias)
        )
        for start in range(0, self.out_features, tile_columns):
            stop = min(start + tile_columns, self.out_features)
            weight = self._triton_dequantize_columns(
                rotated, start, stop, direct_dtype
            )
            if weight.dtype != rotated.dtype or weight.device != rotated.device:
                weight = weight.to(device=rotated.device, dtype=rotated.dtype)
            bias_tile = None if bias is None else bias[start:stop]
            if release_weight:
                chunk_rows = self._wide_row_chunk_rows(rotated, weight)
                if chunk_rows < rows:
                    for row_start in range(0, rows, chunk_rows):
                        row_stop = min(row_start + chunk_rows, rows)
                        wide = self._wide_matmul(
                            flat_x[row_start:row_stop], weight, bias_tile
                        )
                        flat_out[row_start:row_stop, start:stop].copy_(wide)
                        del wide
                else:
                    wide = self._wide_matmul(rotated, weight, bias_tile)
                    del weight
                    flat_out[:, start:stop].copy_(wide)
                    del wide
                    weight = None
                del weight
            else:
                tile = matmul_fp32_reduce(rotated, weight, bias_tile)
                del weight
                tile_shape = rotated.shape[:-1] + (stop - start,)
                if tile.shape != tile_shape:
                    tile = tile.reshape(tile_shape)
                out[..., start:stop].copy_(tile)
                del tile
        return out if out.shape == shape else out.reshape(shape)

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
            # The packed dequantizer does not differentiate ``scales``, matching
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

        return finish_adapter(adapter_input, out, self.adapter).reshape(original_shape)


__all__ = ["ParoTritonLinear"]
