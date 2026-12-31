# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import math
import platform
import sys
import time
from functools import lru_cache

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d

from ..looper.named_module import NamedModule
from ..models._const import DEVICE, normalize_device
from ..utils.mlx_runtime import to_mx as _to_mx
from .config import FORMAT, Fallback, FallbackStrategy, RTNConfig, SmoothMSE, SmoothRowCol
from .fallback_smooth import (
    element_saliency_weights,
    mse_optimal_quant,
    smooth_applies,
    smooth_block,
)
from .gsq_scalar import gsq_enabled_for, refine_affine_scalar
from .quantizer import HF_OPTIMUM, SCALE_STORAGE_FLOOR, FitLimits, Quantizer, narrowing_loses_codes


def _finite_value_limit(weight_dtype: torch.dtype) -> float | None:
    """Largest magnitude the normalized grid may reconstruct in ``weight_dtype``.

    RTN bounds FP32 by its own finite maximum (``bound_fp32=True``); the rule
    itself lives in :class:`~gptqmodel.quantization.quantizer.FitLimits` (#6020).
    """

    return FitLimits.for_dtype(weight_dtype, bound_fp32=True).max_abs_value


_MLX_RTN_MIN_ELEMENTS = 256 * 1024
_RTN_GROUP_BATCH_MAX = 8
# Cap the gathered FP32 input of one batch at 16 MiB. The fitter's
# temporary reconstructions and elementwise buffers scale with this tile.
_RTN_GROUP_BATCH_ELEMENTS = 4 * 1024 * 1024
# CPU fits have less memory bandwidth and cache per gathered element. A 512 Ki
# element tile (2 MiB at FP32) avoids regressions on wide groups and tall rows
# while still amortizing the per-call overhead across complete groups.
_RTN_GROUP_CPU_BATCH_ELEMENTS = 512 * 1024
# Cap the FP32 working tile of one streamed row chunk. RTN rows are
# independent, so a chunked fit bounds the transient copy without changing any
# per-row arithmetic. The accelerator tile matches the gathered group-batch
# budget; the CPU tile is smaller to keep the working set near the host cache.
_RTN_ROW_CHUNK_ELEMENTS = 16 * 1024 * 1024
_RTN_ROW_CPU_CHUNK_ELEMENTS = 1024 * 1024


@lru_cache(maxsize=1)
def _mlx_rtn_quantization_available() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _mlx_array_to_torch(value, device: torch.device) -> torch.Tensor:
    from gptqmodel_torch.linalg._bridge import move_to_torch

    return move_to_torch(value, device=device).contiguous()


def _quantize_rtn_weight_mlx_to_torch(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
    value_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    from .mlx_rtn import quantize_rtn_weight_mlx

    if weight.device.type == "mps":
        torch.mps.synchronize()
    # Keep the converted operand alive until the results have been copied
    # back: an MLX view over an MPS tensor must outlive its GPU work.
    weight_mx = _to_mx(weight)
    result = quantize_rtn_weight_mlx(
        weight_mx,
        bits=bits,
        group_size=group_size,
        sym=sym,
        value_limit=value_limit,
    )
    return tuple(_mlx_array_to_torch(value, weight.device) for value in result[:3])


def _should_use_mlx_rtn_quantization(weight: torch.Tensor, qcfg: RTNConfig) -> bool:
    return (
        _mlx_rtn_quantization_available()
        and weight.device.type in {"cpu", "mps"}
        and weight.ndim == 2
        and weight.numel() >= _MLX_RTN_MIN_ELEMENTS
        and qcfg.smooth is None
        and isinstance(qcfg.bits, int)
        and 2 <= qcfg.bits <= 8
        and (qcfg.group_size == -1 or qcfg.group_size > 0)
    )


def get_number_of_rows_and_cols(layer: nn.Module) -> tuple[int, int]:
    if isinstance(layer, NamedModule):
        layer = layer.module

    if is_transformers_conv1d(layer):
        return layer.weight.shape[1], layer.weight.shape[0]

    if getattr(layer, "_packed_source_linear", False):
        return layer.out_features, layer.in_features

    return layer.weight.shape[0], math.prod(layer.weight.shape[1:])


class RTN:
    """Native weight-only RTN quantizer with optional smoothing.

    This path never enters GPTQ's activation/Hessian lifecycle. It quantizes the
    module weights directly, then returns tensors that can be packed into GPTQ,
    AWQ, or future export layouts by the existing packing stage.
    """

    def __init__(self, module: nn.Module, qcfg: RTNConfig):
        self.rows, self.columns = get_number_of_rows_and_cols(module)
        if isinstance(module, NamedModule):
            self.module = module.module
            self.name = module.name
            self._named_module = module
        else:
            self.module = module
            self.name = HF_OPTIMUM
            self._named_module = None

        self.validate_module(self.module)
        self.qcfg = qcfg
        self.quantizer = Quantizer(qcfg=qcfg, name=self.name)
        self.quantizer.configure(perchannel=True)
        self.nsamples = 0
        self._primary = Fallback(
            strategy=FallbackStrategy.RTN,
            threshold=True,
            smooth=qcfg.smooth,
        )

        self._original_columns = self.columns
        if self._named_module is not None:
            pad_info = self._named_module.state.get("tp_pad_info")
        else:
            pad_info = getattr(self.module, "_tp_pad_info", None)

        if isinstance(pad_info, dict):
            pad_cols = int(pad_info.get("pad_cols", 0) or 0)
            pad_cols = max(pad_cols, 0)
        else:
            pad_cols = 0

        self._tp_pad_cols = pad_cols
        if self._tp_pad_cols:
            self.columns += self._tp_pad_cols

    @staticmethod
    def validate_module(module: nn.Module) -> None:
        supported = isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)) or is_transformers_conv1d(module)
        assert supported, f"Unsupported quantization layer: {module}"

    def validate_source_weight(self, weights: torch.Tensor) -> None:
        """Reject a source weight that already contains NaN or infinity.

        Every fit below assumes finite inputs.  Without this check a damaged
        checkpoint silently produces NaN/Inf scales and zero points, and the
        failure only surfaces later in packing, far from the source layer.
        """

        if weights.numel() == 0:
            return
        rows = weights.shape[0] if weights.dim() > 0 else 1
        per_row = max(1, weights.numel() // rows)
        step = max(1, _RTN_GROUP_BATCH_ELEMENTS // per_row)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            block = weights[start:stop] if weights.dim() > 0 else weights
            if not bool(torch.isfinite(block).all()):
                raise ValueError(
                    f"{type(self).__name__}: source weight contains non-finite values"
                )

    def clone_module(self, device: torch.device | None = None) -> torch.Tensor:
        if device is None:
            device = self.module.weight.data.device

        clone = self.module.weight.data.to(device=device, dtype=torch.float32, copy=True)
        if isinstance(self.module, _ConvNd):
            clone = clone.flatten(1)
        if is_transformers_conv1d(self.module):
            clone = clone.t()
        if self._tp_pad_cols:
            pad = torch.zeros(
                (clone.shape[0], self._tp_pad_cols),
                dtype=clone.dtype,
                device=clone.device,
            )
            clone = torch.cat((clone, pad), dim=1)
        return clone

    @staticmethod
    def truncate_last_dim(tensor: torch.Tensor, length: int) -> torch.Tensor:
        if tensor.dim() == 0:
            return tensor

        trim = min(length, tensor.shape[-1])
        if trim == tensor.shape[-1]:
            return tensor

        return tensor.narrow(tensor.dim() - 1, 0, trim).contiguous()

    @staticmethod
    def _collapse_group_param(param: torch.Tensor) -> torch.Tensor:
        collapsed = param if param.dim() > 1 else param.unsqueeze(1)
        if collapsed.shape[1] > 1:
            collapsed = collapsed.mean(dim=1, keepdim=True)
        return collapsed

    def _weight_row_chunk(
        self,
        start: int,
        stop: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return one logical ``[rows, columns]`` FP32 slice of the source weight."""

        weight = self.module.weight.data
        if isinstance(self.module, _ConvNd):
            source = weight.flatten(1)[start:stop]
        elif is_transformers_conv1d(self.module):
            source = weight.t()[start:stop]
        else:
            source = weight[start:stop]
        chunk = source.to(device=device, dtype=torch.float32, copy=True).contiguous()
        if self._tp_pad_cols:
            padded = torch.zeros(
                (chunk.shape[0], self.columns),
                dtype=torch.float32,
                device=device,
            )
            padded[:, : self._original_columns] = chunk
            return padded
        return chunk

    def _quantize_grouped_blocks(
        self,
        weights: torch.Tensor,
        limits: FitLimits,
        effective_group_size: int,
        maxq: int,
        search_mse: bool,
        mse_steps: int,
        mse_maxshrink: float,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit one group at a time and collect the per-row grid parameters."""

        quantized = torch.empty_like(weights) if out is None else out
        scale_chunks = []
        zero_chunks = []

        for start in range(0, self.columns, effective_group_size):
            end = min(start + effective_group_size, self.columns)
            block = weights[:, start:end]

            if search_mse:
                dequant, scale, zero = mse_optimal_quant(
                    block,
                    self.qcfg,
                    maxq,
                    steps=mse_steps,
                    maxshrink=mse_maxshrink,
                    eps=SCALE_STORAGE_FLOOR,
                    # Calibration-free saliency: a large weight dominates
                    # its row's dot product, so do not let the search clip
                    # it just because the bulk gets a smaller step.
                    weights=element_saliency_weights(block),
                    # The replay weight is narrowed to the source dtype,
                    # so score the codes that stay finite there.
                    value_limit=limits.max_abs_value,
                )
            else:
                block_mod, scale_factor = smooth_block(
                    block,
                    self._primary,
                    group_size=effective_group_size,
                    maxq=maxq,
                )
                # Row/column smoothing restores ``scale_factor`` after
                # quantization: the fit runs on the normalized block, so the
                # storage floor and the finite bound both carry that factor
                # into the working domain once, inside FitLimits.
                grid = self.quantizer.fit_weight(
                    block_mod,
                    FitLimits.for_module(
                        self.module, restore_factor=scale_factor, bound_fp32=True
                    ),
                )
                dequant = self.quantizer.quantize(block_mod)
                # Use the grid the fit returned: scale, zero and the code
                # range belong to the same fit.
                scale = grid.scale
                zero = grid.zero

                if scale_factor is not None:
                    scale = scale * scale_factor
                    dequant = dequant * scale_factor

            quantized[:, start:end] = dequant
            scale_chunks.append(self._collapse_group_param(scale))
            zero_chunks.append(self._collapse_group_param(zero))

        scale = torch.cat(scale_chunks, dim=1)
        zero = torch.cat(zero_chunks, dim=1)
        return quantized, scale, zero

    def _can_stream_rows(self, smooth_method, use_gsq: bool, use_mlx: bool) -> bool:
        """Whether the row-independent quantization can be chunked by rows."""

        if use_gsq or use_mlx:
            return False
        if isinstance(smooth_method, SmoothRowCol) and (smooth_method.axis or "row").lower() == "col":
            # Column smoothing reads every output row before normalizing one.
            return False
        return True

    def _quantize_streamed(
        self,
        *,
        limits: FitLimits,
        effective_group_size: int,
        maxq: int,
        search_mse: bool,
        mse_steps: int,
        mse_maxshrink: float,
        smooth_method,
        device_family: DEVICE,
        batch_elements: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, str, int]:
        """Quantize independent rows in bounded FP32 chunks.

        The legacy path materialized one full FP32 source copy and one full
        FP32 result before narrowing. Both planes scale with the whole
        projection. Here each row chunk is widened, fitted and narrowed in
        turn, so only the module weight, the final output and one bounded
        tile are resident. Row-wise fits never read another row, so the
        per-row arithmetic and the returned values are unchanged.
        """

        start_time = time.time()
        target_device = self.module.weight.device
        rows, columns = self.rows, self.columns
        valid_cols = self._original_columns if self._tp_pad_cols else columns
        weight_dtype = self.module.weight.dtype
        full_groups, tail = divmod(columns, effective_group_size)
        group_count = full_groups + (1 if tail else 0)
        grid_dtype = torch.promote_types(torch.float32, torch.get_default_dtype())
        scale = torch.empty((rows, group_count), dtype=grid_dtype, device=target_device)
        zero = torch.empty_like(scale)
        pack_required = narrowing_loses_codes(weight_dtype, self.qcfg.bits, self.qcfg.sym)
        quantized_fp32 = (
            torch.empty((rows, columns), dtype=torch.float32, device=target_device)
            if pack_required
            else None
        )
        quantized = (
            None
            if pack_required
            else torch.empty((rows, columns), dtype=weight_dtype, device=target_device)
        )

        plain_eligible = (
            smooth_method is None
            and self.quantizer._mse_strength() == 0.0
        )
        budget = (
            _RTN_ROW_CPU_CHUNK_ELEMENTS
            if device_family == DEVICE.CPU
            else _RTN_ROW_CHUNK_ELEMENTS
        )
        chunk_rows = max(1, min(rows, budget // max(1, columns)))
        chunk = None

        for row_start in range(0, rows, chunk_rows):
            row_stop = min(row_start + chunk_rows, rows)
            chunk = self._weight_row_chunk(row_start, row_stop, target_device)
            self.validate_source_weight(chunk)

            if plain_eligible:
                chunk_batch_groups = min(
                    _RTN_GROUP_BATCH_MAX,
                    batch_elements // max(1, (row_stop - row_start) * effective_group_size),
                    columns // effective_group_size,
                )
                if chunk_batch_groups > 1:
                    out_chunk, s_chunk, z_chunk = self._quantize_plain_group_batches(
                        chunk,
                        limits,
                        effective_group_size,
                        chunk_batch_groups,
                        chunk,
                    )
                else:
                    out_chunk, s_chunk, z_chunk = self._quantize_grouped_blocks(
                        chunk,
                        limits,
                        effective_group_size,
                        maxq,
                        search_mse=False,
                        mse_steps=mse_steps,
                        mse_maxshrink=mse_maxshrink,
                        out=chunk,
                    )
            else:
                out_chunk, s_chunk, z_chunk = self._quantize_grouped_blocks(
                    chunk,
                    limits,
                    effective_group_size,
                    maxq,
                    search_mse=search_mse,
                    mse_steps=mse_steps,
                    mse_maxshrink=mse_maxshrink,
                    out=chunk,
                )
            del out_chunk

            if pack_required:
                quantized_fp32[row_start:row_stop] = chunk
            elif weight_dtype == torch.float32:
                quantized[row_start:row_stop] = chunk
            else:
                # Narrow in bounded strips so the FP16/BF16 cast does not
                # duplicate the whole FP32 row tile.
                narrow_rows = max(1, _RTN_GROUP_BATCH_ELEMENTS // max(1, columns))
                for sub_start in range(row_start, row_stop, narrow_rows):
                    sub_stop = min(sub_start + narrow_rows, row_stop)
                    quantized[sub_start:sub_stop] = chunk[
                        sub_start - row_start : sub_stop - row_start
                    ].to(dtype=weight_dtype)
            scale[row_start:row_stop] = s_chunk
            zero[row_start:row_stop] = z_chunk
            # Release this row tile before the next iteration allocates the
            # following chunk; otherwise two FP32 tiles overlap.
            del chunk

        if self._tp_pad_cols:
            if pack_required:
                quantized_fp32 = quantized_fp32[:, :valid_cols]
            else:
                quantized = quantized[:, :valid_cols]
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)

        if is_transformers_conv1d(self.module):
            if pack_required:
                quantized_fp32 = quantized_fp32.t()
            else:
                quantized = quantized.t()

        if pack_required:
            if quantized_fp32.shape != self.module.weight.shape:
                quantized_fp32 = quantized_fp32.reshape(self.module.weight.shape)
            # The packers recover integer codes from ``linear.weight``; BF16
            # is too narrow for 8-bit asymmetric codes to round-trip. Keep the
            # FP32 reconstruction for packing and narrow only the replay copy.
            self.pack_weight = quantized_fp32.detach()
            quantized = quantized_fp32.to(weight_dtype)
        elif quantized.shape != self.module.weight.shape:
            quantized = quantized.reshape(self.module.weight.shape)

        g_idx = (
            torch.arange(valid_cols, device=quantized.device, dtype=torch.int32)
            // effective_group_size
        )
        mean_abs_err = self._mean_abs_error(quantized)
        duration = time.time() - start_time
        avg_loss = f"rtn: {mean_abs_err:.7f}"
        return quantized, scale, zero, g_idx, duration, avg_loss, self.nsamples

    def _mean_abs_error(self, quantized: torch.Tensor) -> float:
        """Mean absolute replay error, reduced in bounded row chunks."""

        weight = self.module.weight.data
        total = weight.numel()
        rows = weight.shape[0] if weight.dim() > 0 else 0
        if total == 0 or rows == 0:
            return float("nan")
        per_row = total // rows
        # Bound the difference and absolute-value temporaries too: the
        # streaming row tile is sized for the FP32 fitter, not for these
        # narrowed diagnostic tensors.
        chunk = max(1, _RTN_GROUP_BATCH_ELEMENTS // max(1, per_row))
        abs_sum = torch.zeros((), dtype=torch.float32, device=quantized.device)
        for start in range(0, rows, chunk):
            stop = min(start + chunk, rows)
            abs_sum += (
                (quantized[start:stop] - weight[start:stop])
                .abs()
                .sum(dtype=torch.float32)
            )
        return float(abs_sum.item()) / float(total)

    def _quantize_plain_group_batches(
        self,
        weights: torch.Tensor,
        limits: FitLimits,
        group_size: int,
        batch_groups: int,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit independent output rows across several equal-width input groups."""

        rows, columns = weights.shape
        full_groups, tail = divmod(columns, group_size)
        shape = (rows, full_groups + bool(tail))
        grid_dtype = torch.promote_types(weights.dtype, torch.get_default_dtype())
        quantized = torch.empty_like(weights) if out is None else out
        scales = weights.new_empty(shape, dtype=grid_dtype)
        zeros = torch.empty_like(scales)

        for start in range(0, full_groups, batch_groups):
            stop = min(start + batch_groups, full_groups)
            columns_in_batch = slice(start * group_size, stop * group_size)
            # The fitter treats each row independently. Fold the group axis
            # into it and restore the output-major layout after the fit.
            block = weights[:, columns_in_batch].reshape(-1, group_size)
            grid = self.quantizer.fit_weight(block, limits)
            quantized[:, columns_in_batch] = self.quantizer.quantize(block).reshape(rows, -1)
            scales[:, start:stop] = grid.scale.reshape(rows, -1)
            zeros[:, start:stop] = grid.zero.reshape(rows, -1)

        if tail:
            block = weights[:, -tail:]
            grid = self.quantizer.fit_weight(block, limits)
            quantized[:, -tail:] = self.quantizer.quantize(block)
            scales[:, -1:] = grid.scale
            zeros[:, -1:] = grid.zero
        return quantized, scales, zeros

    @torch.inference_mode()
    def quantize(self):
        maxq = 2**self.qcfg.bits - 1
        effective_group_size = (
            self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns
        )
        smooth_method = self.qcfg.smooth
        search_mse = isinstance(smooth_method, SmoothMSE) and smooth_applies(
            smooth_method, effective_group_size
        )
        mse_steps = 32
        mse_maxshrink = 0.8
        if isinstance(smooth_method, SmoothMSE):
            mse_steps = smooth_method.steps
            mse_maxshrink = smooth_method.maxshrink

        start_time = time.time()
        target_device = self.module.weight.device
        # The grid is fitted on an FP32 copy and narrowed to this dtype for
        # replay, so every fit below is bounded by it (#6020). RTN scores codes
        # directly and has always bounded FP32 by its finite maximum.
        limits = FitLimits.for_module(self.module, bound_fp32=True)
        device_family = normalize_device(target_device)
        module_name = self._named_module.full_name if self._named_module is not None else self.name
        use_gsq = gsq_enabled_for(self.qcfg.gsq, module_name)
        use_mlx = _should_use_mlx_rtn_quantization(self.module.weight, self.qcfg)
        batch_elements = (
            _RTN_GROUP_CPU_BATCH_ELEMENTS
            if device_family == DEVICE.CPU
            else _RTN_GROUP_BATCH_ELEMENTS
        )
        if (
            device_family in (DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM)
            and self._can_stream_rows(smooth_method, use_gsq, use_mlx)
        ):
            quantized, scale, zero, g_idx, duration, avg_loss, samples = self._quantize_streamed(
                limits=limits,
                effective_group_size=effective_group_size,
                maxq=maxq,
                search_mse=search_mse,
                mse_steps=mse_steps,
                mse_maxshrink=mse_maxshrink,
                smooth_method=smooth_method,
                device_family=device_family,
                batch_elements=batch_elements,
            )
            return quantized, scale, zero, g_idx, duration, avg_loss, 0.0, samples

        weights = self.clone_module(device=target_device)
        self.validate_source_weight(weights)
        batch_groups = min(
            _RTN_GROUP_BATCH_MAX,
            batch_elements // max(1, weights.shape[0] * effective_group_size),
            self.columns // effective_group_size,
        )
        if _should_use_mlx_rtn_quantization(weights, self.qcfg):
            quantized, scale, zero = _quantize_rtn_weight_mlx_to_torch(
                weights,
                bits=self.qcfg.bits,
                group_size=self.qcfg.group_size,
                sym=self.qcfg.sym,
                value_limit=limits.max_abs_value,
            )
        elif (
            batch_groups > 1
            and device_family in (DEVICE.CPU, DEVICE.CUDA)
            and smooth_method is None
            and not use_gsq
            and self.quantizer._mse_strength() == 0.0
        ):
            quantized, scale, zero = self._quantize_plain_group_batches(
                weights, limits, effective_group_size, batch_groups
            )
        else:
            quantized, scale, zero = self._quantize_grouped_blocks(
                weights,
                limits,
                effective_group_size,
                maxq,
                search_mse,
                mse_steps,
                mse_maxshrink,
            )

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            quantized = quantized[:, :valid_cols]
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)
        else:
            valid_cols = self.columns

        g_idx = (
            torch.arange(valid_cols, device=quantized.device, dtype=torch.int32)
            // effective_group_size
        )

        if use_gsq:
            packing = {FORMAT.GEMM: "awq_gemm", FORMAT.GEMV: "awq_gemv",
                       FORMAT.GEMV_FAST: "awq_gemv_fast", FORMAT.LLM_AWQ: "awq_gemv_fast"}.get(
                           self.qcfg.format, "gptq")
            fitted = refine_affine_scalar(
                quantized.to(self.module.weight.dtype), scale, zero, g_idx,
                target=weights[:, :valid_cols], bits=self.qcfg.bits, config=self.qcfg.gsq,
                packing=packing,
                scale_dtype=(scale.dtype if packing == "awq_gemm" and
                             scale.dtype in (torch.float16, torch.bfloat16) else torch.float16),
            )
            quantized, scale, zero, g_idx = fitted.weight, fitted.scales, fitted.zeros, fitted.g_idx
            self.gsq_diagnostics = {
                "objective": "weight_mse", "before": fitted.before,
                "after": fitted.after, "learn_scales": self.qcfg.gsq.learn_scales,
                "skipped": fitted.skipped,
            }

        if is_transformers_conv1d(self.module):
            quantized = quantized.t()

        if quantized.shape != self.module.weight.shape:
            quantized = quantized.reshape(self.module.weight.shape)

        # The packers recover integer codes from ``linear.weight``; BF16 is
        # too narrow for 8-bit asymmetric codes to round-trip. Keep the FP32
        # reconstruction for packing and narrow only the replay copy (#5721).
        if narrowing_loses_codes(self.module.weight.dtype, self.qcfg.bits, self.qcfg.sym):
            self.pack_weight = quantized.detach()

        quantized = quantized.to(self.module.weight.dtype)

        quantized = quantized.to(
            device=self.module.weight.data.device, non_blocking=False
        )
        mean_abs_err = self._mean_abs_error(quantized)
        duration = time.time() - start_time
        avg_loss = f"rtn: {mean_abs_err:.7f}"
        damp = 0.0

        return quantized, scale, zero, g_idx, duration, avg_loss, damp, self.nsamples


__all__ = ["RTN", "get_number_of_rows_and_cols"]
