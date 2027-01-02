# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


import math
import warnings
import weakref
from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.projection_traits import PackedShardTraits

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, HAS_CUDA, PLATFORM
from ...nn_modules.qlinear import (
    PackableQuantLinear,
    _device_family,
    require_no_forward,
)
from ...quantization import FORMAT, METHOD
from ...utils.arch import arch_cache_generation as _arch_cache_generation
from ...utils.arch import cuda_arch as _arch_cuda_arch
from ...utils.arch import gemm_fused_dtypes as _arch_gemm_fused_dtypes
from ...utils.arch import gemm_fused_max_out_features as _arch_gemm_max_out_features
from ...utils.arch import is_cuda_fused as _arch_is_cuda_fused
from ...utils.arch import is_rocm_fused_arch, rocm_arch
from ...utils.backend import BACKEND
from ...utils.kernel import resolve_kernel_config
from ...utils.logger import setup_logger
from ...utils.planar_packing import planar_decode_rows
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling, model_execution_device_scope, model_global_state_lock, torch_compile
from ...utils.workspace import scratch, tile_width
from ._adapter_output import adapter_base_dtype, apply_adapter_output, lora_prefill_tile
from ._checkpoint_layout import gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._decode_dtype import (
    _HALF_DTYPES,
    decode_dtype_for_extremes,
    decode_dtype_for_scales,
    extremes_fit_dtype,
    scale_magnitude_extremes,
    scales_fit_dtype,
)
from ._dequantize_model import dequantize_quantized_model
from ._fusion_layout import FusionKernelSpec
from ._g_idx import canonical_g_idx, validate_g_idx_bounds
from ._numerics import (
    _wants_fp32_reduce,
    autocast_active,
    fp32_bias_operand,
    fp32_epilogue_context,
    linear_needs_wide_bias,
    linear_wide_bias,
    matmul_fp32_reduce,
    rocm_wide_prefill_input,
)
from ._runtime_cache import carry_decode_ranges, tensor_cache_key


try:
    from ..triton_utils.dequant import dequant as triton_dequant

    _TRITON_DEQUANT_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    triton_dequant = None
    _TRITON_DEQUANT_AVAILABLE = False


try:
    from ..triton_utils.gptq_gemm import MAX_IN_FEATURES as _ROCM_GEMM_MAX_IN_FEATURES
    from ..triton_utils.gptq_gemm import SMALL_M_MAX as _ROCM_GEMM_SMALL_M_MAX
    from ..triton_utils.gptq_gemm import gate_limits as _ROCM_GEMM_GATE_LIMITS
except Exception:  # pragma: no cover - optional dependency
    _ROCM_GEMM_SMALL_M_MAX = 0
    _ROCM_GEMM_MAX_IN_FEATURES = 0
    _ROCM_GEMM_GATE_LIMITS = None




# Only these gfx1201 GPTQ projections were qualified across M=17..32.
_RDNA4_EXTENDED_GEMM_SHAPES = frozenset({(4096, 11008), (5120, 12288), (11008, 4096)})


_UNSET = object()

# Scratch budget for one row chunk of the non-contiguous 2/4/8-bit decode.
# The decoded weight is the unavoidable output allocation; this bounds the
# unpack, affine-gather and promotion planes alive beside it.
_DECODE_GATHER_SCRATCH_BYTES = 32 * 1024 * 1024


class _CompiledDequantizeWeight:
    """Run the compiled 2/4/8-bit decoder without pinning the module's operands.

    ``torch.compile(self.dequantize_weight)`` stores the bound method inside the
    compiled wrapper, so the module ends up referencing itself through the
    instance attribute.  A GPU model then keeps its VRAM allocated after the last
    user reference is dropped, until a full cyclic ``gc.collect()`` (#4847).
    The wrapper resolves the instance through a weak reference and keeps the
    compiled fast path cycle-free.

    The compiled entry is :func:`_decode_248_weight`, which takes the packed
    operands as arguments.  Tracing ``dequantize_weight`` itself lifted
    ``module.qweight``/``qzeros``/``scales`` into the compiled graph, so a
    fusion pass that replaced those buffers with views of the fused allocation
    left the originals reachable from the cached graph until a full dynamo
    reset (#5797).
    """

    __slots__ = ("_compiled", "_module_ref")

    def __init__(self, compiled, module):
        self._compiled = compiled
        self._module_ref = weakref.ref(module)

    def __call__(self, *args, **kwargs):
        module = self._module_ref()
        if module is None:
            raise RuntimeError("compiled `dequantize_weight` called after its module was released")
        if len(args) > 2:
            raise TypeError(
                "dequantize_weight() takes from 0 to 2 positional arguments "
                f"but {len(args)} were given"
            )
        num_itr = kwargs.pop("num_itr", _UNSET)
        dtype = kwargs.pop("dtype", _UNSET)
        if args:
            if num_itr is not _UNSET:
                raise TypeError("dequantize_weight() got multiple values for argument 'num_itr'")
            num_itr = args[0]
        if len(args) > 1:
            if dtype is not _UNSET:
                raise TypeError("dequantize_weight() got multiple values for argument 'dtype'")
            dtype = args[1]
        if kwargs:
            name = next(iter(kwargs))
            raise TypeError(f"dequantize_weight() got an unexpected keyword argument '{name}'")
        if num_itr is _UNSET:
            num_itr = 1
        if dtype is _UNSET:
            dtype = None
        # The compiled kernel is reachable outside the model-forward proxy
        # (e.g. a direct kernel call). Enter the module's device so inductor's
        # device-less lazy patterns cannot resolve to the current, excluded
        # GPU (#5101); the caller's device is restored on exit.
        with model_execution_device_scope(module, module.qweight):
            if module.training or module.bits not in (2, 4, 8):
                # The compiled entry covers the eval 2/4/8-bit decode only.
                return type(module).dequantize_weight(module, num_itr=num_itr, dtype=dtype)
            if (
                num_itr == 1
                and module._triton_dequant_enabled
                and module._can_use_triton_dequant()
            ):
                return type(module).dequantize_weight(module, num_itr=num_itr, dtype=dtype)
            # Without Triton the wrapper goes directly to the compiled Torch
            # fallback. Give native packed decode the same priority as eager.
            if module.qweight.is_cuda:
                decoded = module._try_packed_cuda(num_itr, dtype)
                if decoded is not None:
                    return decoded
            qweight, zeros, g_idx_long, scales, decode_dtype = module._prepare_248_decode(dtype)
            return self._compiled(
                qweight,
                zeros,
                g_idx_long,
                scales,
                pack_factor=module.pack_factor,
                wf_unsqueeze_neg_one=module.wf_unsqueeze_neg_one,
                dequant_dtype=module.dequant_dtype,
                maxq=module.maxq,
                in_features=module.in_features,
                decode_dtype=decode_dtype,
                num_itr=num_itr,
                contiguous_group_size=(
                    module._decode_248_contiguous_group_stride()
                    if num_itr == 1
                    else None
                ),
            )

    def __repr__(self):
        return f"<compiled dequantize_weight {self._compiled!r}>"


log = setup_logger()


# ``gptqmodel.utils.arch`` owns the cached ``gcnArchName`` lookup. The alias is
# kept so existing imports of ``_rocm_arch_name`` inside this module (and by
# downstream users) keep working. It returns ``""`` rather than ``None`` because
# the historical signature always returned a string.
def _rocm_arch_name(device: torch.device) -> str:
    """Normalized ROCm architecture (``gfx950``) or ``""`` when unavailable."""
    return rocm_arch(device) or ""


def _fused_arch_key(device: torch.device) -> str:
    """Architecture token for the fused-kernel tables (``gfx950``/``sm_89``).

    The shared tables are keyed by the :func:`gptqmodel.utils.arch.tuning_family`
    vocabulary, so CUDA devices must be probed through the compute capability
    rather than ``gcnArchName`` (which is empty off ROCm).  ROCm behavior is
    unchanged: the ``gfx*`` string is returned when present.
    """

    arch = _rocm_arch_name(device)
    if arch:
        return arch
    return _arch_cuda_arch(device) or ""


# One-shot diagnostics for fallbacks: the forward path is hot, so each reason is
# logged at debug level at most once per process instead of every forward.
_LOGGED_FALLBACKS: set[str] = set()


def _log_fallback_once(reason: str, message: str) -> None:
    if reason in _LOGGED_FALLBACKS:
        return
    _LOGGED_FALLBACKS.add(reason)
    log.debug(message)


def _cuda_stream_capturing() -> bool:
    """Return whether the current CUDA stream is capturing, safely off CUDA."""

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def fused_scale_pair_supported(
    scale_dtype: torch.dtype, activation_dtype: torch.dtype
) -> bool:
    """Whether the fused GPTQ kernels may read ``scale_dtype`` for this activation.

    ``gptq_gemv``/``gptq_gemm`` load every scale, widen it to FP32, form the
    decoded weight and round that product once to the activation dtype.  The
    stored scale operand therefore does not have to be the activation dtype: it
    only has to be one of the half dtypes the kernels were measured with.

    GPTQ checkpoints store FP16 scales (``_scales_for_storage``) while a BF16
    model runs BF16 activations, so that mixed pair is the one this admits
    (#5740); before it, every BF16 model missed the fused kernels and paid the
    dense dequantize + matmul fallback.  An equal pair keeps its previous
    behaviour, and any other pair (for example FP32 scales with BF16
    activations) keeps the dense path because the fused kernels are not
    measured for it.  Range safety is a separate check
    (``TorchLinear._decoded_weight_fits``), not part of this pair rule.
    """

    if scale_dtype == activation_dtype:
        return True
    return scale_dtype in _HALF_DTYPES and activation_dtype in _HALF_DTYPES


def _right_shift_unpack(values: torch.Tensor, shifts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if values.device.type == "xla":
        raise RuntimeError(
            "Torch/XLA does not provide an exact GPTQ word unpack for this operation. "
            "Use the Tenstorrent native unpack path."
        )
    if values.device.type != "npu":
        return torch.bitwise_right_shift(values, shifts).to(dtype)

    # CANN does not implement bitwise_right_shift. Use int64 arithmetic shift
    # equivalents on NPU so GPTQ unpacking avoids torch-npu's CPU fallback path.
    values_i64 = values.to(torch.int64)
    shifts_i64 = shifts.to(device=values.device, dtype=torch.int64)
    divisors = torch.pow(torch.full_like(shifts_i64, 2), shifts_i64)
    return torch.floor_divide(values_i64, divisors).to(dtype)


def _decode_248_work_dtype(scale_dtype: torch.dtype, decode_dtype: torch.dtype) -> torch.dtype:
    # A different half dtype can round the scale before multiplication.
    # Widen the arithmetic and round the decoded weight once.
    if decode_dtype != scale_dtype and decode_dtype in _HALF_DTYPES:
        return torch.float32
    return decode_dtype


def _decode_248_gather_chunks(
    qweight: torch.Tensor,
    zeros: torch.Tensor,
    g_idx_long: torch.Tensor,
    scales: torch.Tensor,
    *,
    pack_factor: int,
    wf_unsqueeze_neg_one: torch.Tensor,
    dequant_dtype: torch.dtype,
    maxq: int,
    in_features: int,
    decode_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode a non-contiguous ``g_idx`` in bounded input-row chunks.

    The gather path used to materialize full ``[in_features, out_features]``
    code, zero-point and scale planes next to the decoded weight. Each chunk
    now unpacks and applies its affine metadata into either the visible output
    or one bounded chunk, so transient storage grows with the chunk budget
    instead of the whole layer. The arithmetic and output dtype are unchanged.
    """

    out_features = int(qweight.shape[1])
    if in_features == 0 or out_features == 0:
        return qweight.new_empty((in_features, out_features), dtype=decode_dtype)

    wide = decode_dtype != scales.dtype
    work_dtype = _decode_248_work_dtype(scales.dtype, decode_dtype)
    zeros_work = zeros.to(work_dtype) if wide else zeros
    scales_work = scales.to(work_dtype)

    dequant_itemsize = torch.iinfo(dequant_dtype).bits // 8
    work_itemsize = torch.finfo(work_dtype).bits // 8
    # A chunk holds the unpacked codes plus one work-dtype accumulator and one
    # gathered affine plane. The unpack's temporary integer plane is no wider
    # than that accumulator for the supported 2/4/8-bit layouts.
    scratch_per_element = dequant_itemsize + 2 * work_itemsize
    rows = max(
        1,
        _DECODE_GATHER_SCRATCH_BYTES
        // max(1, out_features * scratch_per_element),
    )
    rows = max(pack_factor, (rows // pack_factor) * pack_factor)

    # In-place accumulation is safe when no input participates in autograd; a
    # differentiable decode keeps out-of-place chunk products for ``cat``.
    requires_grad = (
        scales.requires_grad or zeros.requires_grad or qweight.requires_grad
    )
    out = None
    pieces = None
    if requires_grad:
        pieces = []
    else:
        out = torch.empty(
            (in_features, out_features), dtype=decode_dtype, device=qweight.device
        )

    for start in range(0, in_features, rows):
        end = min(start + rows, in_features)
        first_word = start // pack_factor
        last_word = (end + pack_factor - 1) // pack_factor
        codes = torch.bitwise_and(
            _right_shift_unpack(
                qweight[first_word:last_word].unsqueeze(1).expand(
                    -1, pack_factor, -1
                ),
                wf_unsqueeze_neg_one,
                dequant_dtype,
            ),
            maxq,
        ).reshape(-1, out_features)[: end - start]
        group = g_idx_long[start:end]

        if wide:
            value = codes.to(work_dtype)
            if requires_grad:
                value = value - zeros_work.index_select(0, group)
                value = value * scales_work.index_select(0, group)
                pieces.append(value.to(decode_dtype))
            else:
                value.sub_(zeros_work.index_select(0, group))
                value.mul_(scales_work.index_select(0, group))
                out[start:end].copy_(value)
            del value
        else:
            diff = codes - zeros_work.index_select(0, group)
            if requires_grad:
                pieces.append(scales_work.index_select(0, group) * diff)
            else:
                torch.mul(
                    scales_work.index_select(0, group),
                    diff,
                    out=out[start:end],
                )
            del diff
        del codes

    if requires_grad:
        return torch.cat(pieces, dim=0)
    return out


def _decode_248_weight(
    qweight: torch.Tensor,
    zeros: torch.Tensor,
    g_idx_long: torch.Tensor,
    scales: torch.Tensor,
    *,
    pack_factor: int,
    wf_unsqueeze_neg_one: torch.Tensor,
    dequant_dtype: torch.dtype,
    maxq: int,
    in_features: int,
    decode_dtype: torch.dtype,
    num_itr: int,
    contiguous_group_size: int | None = None,
) -> torch.Tensor:
    """Reconstruct a packed 2/4/8-bit weight from explicit operands.

    Every packed operand and every layout constant is a parameter, so a
    compiled decode guards on the tensors it is handed instead of reading
    module attributes. A graph that read ``module.qweight`` kept the pre-fusion
    tensor alive after ``_FusionGroup._share_operands`` replaced the buffers
    with views of the fused allocation (#5797).

    Decode in a dtype that holds every stored weight. A half-precision scale
    overflows on the multiply here, before the caller widens the result, so the
    eval fast path used to return ``inf``/``NaN`` (#5606). The scale dtype is
    kept whenever it is safe, so a finite fast path is bitwise unchanged.

    ``contiguous_group_size`` is set only when the caller verified that
    ``g_idx_long`` is the canonical contiguous layout
    ``arange(in_features) // group_size``. In that case a single-iteration
    decode reshapes the codes to ``[groups, group_size, out_features]`` and
    broadcasts the group scales/zero points instead of gathering them per row;
    arbitrary permutations keep the gather path.
    """

    if num_itr == 1:
        if contiguous_group_size is not None and contiguous_group_size > 0:
            num_groups = (in_features + contiguous_group_size - 1) // contiguous_group_size
            if scales.shape[0] >= num_groups and zeros.shape[0] >= num_groups:
                wide = decode_dtype != scales.dtype
                work_dtype = _decode_248_work_dtype(scales.dtype, decode_dtype)
                if wide:
                    zeros = zeros.to(work_dtype)
                requires_grad = (
                    scales.requires_grad or zeros.requires_grad or qweight.requires_grad
                )
                if not requires_grad and in_features > 0:
                    # Unpack one group-aligned input-row tile at a time. The
                    # unpack's int32 shift plane and the decoded output are the
                    # only full-width operands; every intermediate stays
                    # bounded by _DECODE_GATHER_SCRATCH_BYTES.
                    out_features = int(qweight.shape[1])
                    dequant_itemsize = torch.iinfo(dequant_dtype).bits // 8
                    work_itemsize = torch.finfo(work_dtype).bits // 8
                    decode_itemsize = torch.finfo(decode_dtype).bits // 8
                    scratch_per_element = max(
                        4 + dequant_itemsize,
                        dequant_itemsize + work_itemsize,
                    )
                    full_unpack_bytes = (
                        in_features * out_features * (4 + dequant_itemsize)
                    )
                    out_bytes = in_features * out_features * decode_itemsize
                    # The old full-plane path peaked at either the unpack plane
                    # or output + full-size decode temporaries. Keep the chunk
                    # budget below that ceiling so tiling never regresses peak
                    # memory on small layers.
                    budget = min(
                        _DECODE_GATHER_SCRATCH_BYTES,
                        max(4 * 1024 * 1024, full_unpack_bytes - out_bytes),
                    )
                    rows = max(
                        1,
                        budget // max(1, out_features * scratch_per_element),
                    )
                    rows = max(
                        contiguous_group_size,
                        (rows // contiguous_group_size) * contiguous_group_size,
                    )
                    rows = min(in_features, rows)
                    if rows < in_features:
                        out = torch.empty(
                            (in_features, out_features),
                            dtype=decode_dtype,
                            device=qweight.device,
                        )
                        for start in range(0, in_features, rows):
                            stop = min(start + rows, in_features)
                            first_word = start // pack_factor
                            last_word = (stop + pack_factor - 1) // pack_factor
                            weight = torch.bitwise_and(
                                _right_shift_unpack(
                                    qweight[first_word:last_word].unsqueeze(1).expand(
                                        -1, pack_factor, -1
                                    ),
                                    wf_unsqueeze_neg_one,
                                    dequant_dtype,
                                ),
                                maxq,
                            )
                            weight = weight.reshape(
                                weight.shape[0] * weight.shape[1], out_features
                            )[: stop - start]
                            group_start = start // contiguous_group_size
                            _decode_248_contiguous_weight(
                                weight,
                                zeros[group_start:],
                                scales[group_start:],
                                in_features=stop - start,
                                group_size=contiguous_group_size,
                                wide=wide,
                                work_dtype=work_dtype,
                                decode_dtype=decode_dtype,
                                out=out[start:stop],
                            )
                            del weight
                        return out
                weight = torch.bitwise_and(
                    _right_shift_unpack(
                        qweight.unsqueeze(1).expand(-1, pack_factor, -1),
                        wf_unsqueeze_neg_one,
                        dequant_dtype,
                    ),
                    maxq,
                )
                weight = weight.reshape(
                    weight.shape[0] * weight.shape[1], weight.shape[2]
                )
                return _decode_248_contiguous_weight(
                    weight,
                    zeros,
                    scales,
                    in_features=in_features,
                    group_size=contiguous_group_size,
                    wide=wide,
                    work_dtype=work_dtype,
                    decode_dtype=decode_dtype,
                )
        return _decode_248_gather_chunks(
            qweight,
            zeros,
            g_idx_long,
            scales,
            pack_factor=pack_factor,
            wf_unsqueeze_neg_one=wf_unsqueeze_neg_one,
            dequant_dtype=dequant_dtype,
            maxq=maxq,
            in_features=in_features,
            decode_dtype=decode_dtype,
        )

    wide = decode_dtype != scales.dtype
    work_dtype = _decode_248_work_dtype(scales.dtype, decode_dtype)
    if wide:
        zeros = zeros.to(work_dtype)
    weight = torch.bitwise_and(
        _right_shift_unpack(
            qweight.unsqueeze(1).expand(-1, pack_factor, -1),
            wf_unsqueeze_neg_one,
            dequant_dtype,
        ),
        maxq,
    )
    weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])

    num_dim = g_idx_long.shape[0] // num_itr
    out_dim = weight.shape[1] // num_itr
    wide_scales = scales.to(work_dtype) if wide else scales
    weights = []
    for i in range(num_itr):
        row_start = i * num_dim
        row_end = (i + 1) * num_dim
        col_start = i * out_dim
        col_end = (i + 1) * out_dim if i < (num_itr - 1) else weight.shape[1]

        scale_i = wide_scales[:, col_start:col_end]
        weight_i = weight[row_start:row_end, col_start:col_end]
        zeros_i = zeros[:, col_start:col_end]
        g_idx_i = g_idx_long[row_start:row_end]
        if wide:
            diff_i = weight_i - zeros_i[g_idx_i]
            weights.append(
                (scale_i[g_idx_i] * diff_i.to(work_dtype)).to(decode_dtype)
            )
        else:
            weights.append(scale_i[g_idx_i] * (weight_i - zeros_i[g_idx_i]))

    return torch.cat(weights, dim=1)


def _decode_248_contiguous_weight(
    weight: torch.Tensor,
    zeros: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: int,
    group_size: int,
    wide: bool,
    work_dtype: torch.dtype,
    decode_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode canonical contiguous groups by broadcasting group metadata.

    The caller has verified ``g_idx == arange(in_features) // group_size``.
    Every row of a full group therefore reads the same scale and zero point,
    so reshaping the unpacked codes to ``[groups, group_size, out_features]``
    and broadcasting is elementwise identical to the per-row gather. A
    trailing partial group (``in_features % group_size``) uses group
    ``in_features // group_size`` for its remaining rows.
    """
    out_features = weight.shape[1]
    if in_features == 0:
        return weight.new_empty((0, out_features), dtype=decode_dtype)

    full_groups = in_features // group_size
    tail = in_features - full_groups * group_size
    segments = []
    if full_groups:
        segments.append((0, full_groups * group_size, full_groups, group_size))
    if tail:
        segments.append((full_groups * group_size, in_features, 1, tail))

    requires_grad = scales.requires_grad or zeros.requires_grad or weight.requires_grad
    if requires_grad:
        # ``out=`` rejects differentiable inputs; keep autograd working with
        # out-of-place products on this rare decode path.
        pieces = []
        for row_start, row_end, groups, rows_per_group in segments:
            group_start = row_start // group_size
            rows = weight[row_start:row_end].reshape(groups, rows_per_group, out_features)
            zeros_seg = zeros[group_start : group_start + groups].unsqueeze(1)
            scales_seg = scales[group_start : group_start + groups]
            if wide:
                scales_seg = scales_seg.to(work_dtype)
            value = scales_seg.unsqueeze(1) * (rows - zeros_seg)
            if wide:
                value = value.to(decode_dtype)
            pieces.append(value.reshape(row_end - row_start, out_features))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    if out is None:
        out = torch.empty((in_features, out_features), dtype=decode_dtype, device=weight.device)
    for row_start, row_end, groups, rows_per_group in segments:
        group_start = row_start // group_size
        rows = weight[row_start:row_end].reshape(groups, rows_per_group, out_features)
        zeros_seg = zeros[group_start : group_start + groups].unsqueeze(1)
        scales_seg = scales[group_start : group_start + groups]
        if wide:
            scales_seg = scales_seg.to(work_dtype)
        out_seg = out[row_start:row_end].reshape(groups, rows_per_group, out_features)
        # ``out=`` promotes to the input dtype (``work_dtype`` for wide
        # decodes) and casts once to ``decode_dtype``, matching the gather
        # path's multiply followed by a cast without a full-size temporary.
        torch.mul(scales_seg.unsqueeze(1), rows - zeros_seg, out=out_seg)
    return out


class _LinearWeightMetadata:
    """Tensor-like metadata shim for integrations that only inspect `weight` attrs."""

    def __init__(self, module: "TorchLinear", transposed: bool = False):
        # A strong back-reference here closes a module -> metadata -> module
        # cycle, so every quantized linear pins its buffers (and, on a GPU, its
        # VRAM) until a full cyclic GC (#4847).
        self._module_ref = weakref.ref(module)
        self._transposed = transposed

    @property
    def _module(self) -> "TorchLinear":
        module = self._module_ref()
        if module is None:
            raise RuntimeError("weight metadata accessed after its module was released")
        return module

    def _shape(self) -> torch.Size:
        shape = (self._module.out_features, self._module.in_features)
        if self._transposed:
            shape = (shape[1], shape[0])
        return torch.Size(shape)

    def _first_tensor(self) -> torch.Tensor | None:
        for name in ("qweight", "scales", "bias", "qzeros", "g_idx"):
            tensor = getattr(self._module, name, None)
            if tensor is not None:
                return tensor
        return None

    @property
    def device(self) -> torch.device:
        tensor = self._first_tensor()
        return tensor.device if tensor is not None else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        for name in ("bias", "scales", "qweight"):
            tensor = getattr(self._module, name, None)
            if tensor is not None:
                return tensor.dtype
        return torch.float16

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> torch.Size:
        return self._shape()

    @property
    def requires_grad(self) -> bool:
        return False

    @property
    def T(self) -> "_LinearWeightMetadata":
        return _LinearWeightMetadata(self._module, transposed=not self._transposed)

    def size(self, dim: int | None = None):
        shape = self._shape()
        return shape if dim is None else shape[dim]

    def __repr__(self) -> str:
        return (
            f"_LinearWeightMetadata(device={self.device}, dtype={self.dtype}, "
            f"shape={tuple(self.shape)})"
        )


class TorchLinear(PackableQuantLinear):
    tp_layout = PackedShardTraits(input_tile=8, output_tile=8)

    FUSION_LAYOUT = FusionKernelSpec(
        "packed", packed_axis=0, shared_input_index="g_idx", compiled_projection_bits=frozenset({4}),
        rebuild_from_buffers=True, projection_lora=True,
    )
    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "in_out"

    # 2/4/8-bit continuous layouts accept any width; 3-bit and planar
    # (5/6/7-bit) layers additionally require 32-aligned axes
    # (`GPTQQuantLinear.packed_dimension_error`).

    # `post_init` only builds derived non-persistent decode tables; the
    # persistent packed tensors stay exactly as loaded, so the offload hook may keep
    # them in an offload map while the layer is materialized for `post_init`.



    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0,
    # dynamo/aot_eager/inductor all reach it, so the CPU forward is
    # ``INDUCTOR``. The weight-cache key (`is_inference`/`_version`/
    # `data_ptr`) and the `ret_idx` verdict used to break dynamo; both now have
    # a traced fast path that reads the eager-built state instead of re-keying
    # it (see `_stream_decode_qzeros`, `_stream_g_idx_long` and
    # `PackableQuantLinear._ret_idx_is_identity`).
    #
    # CUDA stays ``EAGER``: the streaming decode path (`_should_use_streaming`
    # -> `_stream_get_dequant_stream`) creates a `torch.cuda.Stream` and
    # enqueues copies on it, which dynamo cannot trace, and it is the default
    # for 2/4/8-bit CUDA layers. Explicit CUDA-graph capture of the eager
    # forward succeeds and matches eager.
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
        KERNEL_FEATURE.SIGNED_SCALES,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 20, FORMAT.GPTQ_V2: 20, FORMAT.GPTQ_P: 20},
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 16, 32, 64, 128, 256, 512, 1024),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for the portable Torch decode in this change; the INDUCTOR level is "
            "opt-in via optimize() (#4984 policy unchanged).",
    )

    # for transformers/optimum tests compat
    QUANT_TYPE = "torch"

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return gptq_tensor_rules(module_config)

    def _build_fused_linear(self, kwargs, buffers):
        fused = type(self)(**kwargs, format=self.format)
        for name, tensor in buffers.items():
            fused.register_buffer(name, tensor)
        index_name = self.FUSION_LAYOUT.shared_input_index
        fused.register_buffer(index_name, getattr(self, index_name))
        fused._qzeros_format = self._qzeros_format
        fused._init_wf_unsqueeze_buffers()
        # The constructor creates the shifts used for large-M decoding on CPU.
        return fused.to(device=self.qweight.device)

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        format: Optional[FORMAT] = None,
        **kwargs,
    ):
        # Storage and dispatch contract in docs/iterative-gptq.md.
        self._gptq_signed_scales = kwargs.pop("gptq_signed_scales", False)
        if not isinstance(self._gptq_signed_scales, bool):
            raise TypeError("gptq_signed_scales must be a boolean.")
        if self._gptq_signed_scales and (
            KERNEL_FEATURE.SIGNED_SCALES not in self.SUPPORTS or format != FORMAT.GPTQ_V2 or not sym or desc_act
            or bits not in (3, 4) or group_size != 128 or in_features % 128 or pack_dtype != torch.int32
        ):
            raise ValueError("Invalid signed GPTQ grid. Use symmetric W3/W4 G128 GPTQ_V2 with int32 words.")
        # Optional per-module opt-out from torch.compile. Validate here so a typo
        # cannot silently leave compilation enabled.
        compile_flag = kwargs.pop("compile", True)
        if not isinstance(compile_flag, bool):
            raise TypeError(f"`compile` must be bool, got {type(compile_flag).__name__}")
        self._compile_enabled = compile_flag and not self.gptq_signed_scales
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_TORCH),
            adapter=adapter,
            register_buffers=register_buffers,
            enable_wf_unsqueeze=kwargs.pop("enable_wf_unsqueeze", True),
            format=format,
            **kwargs)

        self._init_runtime_state(self)

    @classmethod
    def _init_runtime_state(cls, module) -> None:
        """Install the per-instance state ``__init__`` normally builds.

        ``_switch_quant_linear_class`` assigns ``__class__`` without running
        ``__init__``, so a module reinterpreted from another packed layout
        (Marlin) must install every attribute its decode path reads. Keeping
        this in one hook means a new attribute here is also installed by the
        swap instead of raising ``AttributeError`` later (#4940).
        """

        module._compile_enabled = getattr(module, "_compile_enabled", True)
        # Marlin does not inherit ``PackableQuantLinear``, so the swap target
        # supplies the packed-word decode default here.
        module.enable_wf_unsqueeze = getattr(module, "enable_wf_unsqueeze", True)
        module.dequant_dtype = torch.int16 if module.bits == 8 else torch.int8
        kernel = resolve_kernel_config(module)
        module._streaming_enabled = kernel.torch_streaming
        module._stream_tile_cols = kernel.torch_stream_tile
        module._stream_double_buffers = 2
        module._g_idx_long_cache = None
        module._g_idx_long_cache_state = None
        module._decode_g_idx_key = None
        module._decode_g_idx_group_size = None
        module._zeros_cache = None
        module._zeros_cache_state = None
        module._embedding_zeros = None
        module._embedding_zeros_key = None
        module._embedding_row_state = None
        module._stream_dequant_streams = {}
        module._cache_enabled = False
        # Range-safe decode dtypes, refreshed eagerly by ``clear_weight_cache``
        # so a traced graph can read them as constants (#5606).
        module._decode_dtype_cache = None
        module._decode_fit_cache = None
        module._decode_dtype_cache_key = None
        triton_flag = kernel.torch_triton_dequant
        if triton_flag is None:
            module._triton_dequant_enabled = _TRITON_DEQUANT_AVAILABLE
        else:
            module._triton_dequant_enabled = triton_flag and _TRITON_DEQUANT_AVAILABLE
        module._lookahead_enabled = False
        module._rocm_gemv_enabled = kernel.torch_rocm_gemv
        module._rocm_gemm_enabled = kernel.torch_rocm_gemm
        # Dispatch verdicts are keyed by the activation signature and the live
        # module state. No tensor values are retained by these caches.
        module._fused_dispatch_cache = None
        module._gemm_dispatch_cache = None
        module._gemm_profile_cache = None
        module._triton_dispatch_cache = None
        # Keyed by g_idx identity and version so a checkpoint load, move,
        # deepcopy, or in-place write cannot leave a stale dispatch choice.
        module._gptq_gemm_uniform_value = False
        module._gptq_gemm_uniform_id = None
        module._gptq_gemm_uniform_version = None
        module._lookahead_next = None
        module._weight_metadata = _LinearWeightMetadata(module)
        if kernel.torch_cache_weights:
            module.enable_weight_cache(True)
        if kernel.torch_lookahead:
            module.enable_lookahead(True)

    @classmethod
    def _validate(cls, **args) -> tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        bits = args.get("bits")
        pack_dtype = args.get("pack_dtype")
        if bits == 3 and pack_dtype not in (None, torch.int32):
            return False, NotImplementedError(
                "3-bit GPTQ packing requires torch.int32 words: "
                f"got pack_dtype={pack_dtype}"
            )
        return True, None

    @classmethod
    def validate_device(cls, device):
        super().validate_device(device)
        if _device_family(device) == DEVICE.XLA:
            # TT's Torch-XLA lowering converts int32 shifts through f32. The
            # portable wf-unpack path is therefore not numerically exact; use
            # the dedicated Tenstorrent kernel instead of silently wrong codes.
            raise NotImplementedError(
                "TorchLinear's packed-word unpack is not exact on Torch/XLA; "
                "a Tenstorrent-native GPTQ kernel is required."
            )

    @property
    def gptq_signed_scales(self):
        return getattr(self, "_gptq_signed_scales", False)

    def post_init(self):
        # if self.padded_infeatures != self.in_features:
        #     self.qweight.resize_(self.padded_infeatures // self.pack_dtype_bits * self.bits, self.out_features)
        #     self.qzeros.resize_(
        #         math.ceil(self.padded_infeatures / self.group_size),
        #         self.out_features // self.pack_dtype_bits * self.bits
        #     )
        #     self.scales.resize_((math.ceil(self.padded_infeatures / self.group_size), self.out_features), )
        #     self.g_idx = torch.tensor([i // self.group_size for i in range(self.padded_infeatures)], dtype=torch.int32,
        #                               device=self.g_idx.device)

        # A post-init payload may replace the packed operands; never reuse a
        # dispatch verdict computed before the hook (even if it raises).
        self._clear_dispatch_caches()
        super().post_init()
        if self.gptq_signed_scales:
            from ._signed_scales import validate_signed_grid

            if _device_family(self.scales.device) not in (DEVICE.CPU, DEVICE.CUDA) or self.scales.dtype != torch.float16:
                raise ValueError(f"{self.name}: signed GPTQ requires FP16 scales on CPU or NVIDIA CUDA.")
            validate_signed_grid(
                self.scales, self.unpack_zero_points(), self.g_idx, midpoint=1 << (self.bits - 1), name=self.name,
            )

        # Packing often runs under InferenceMode, whose tensors have no version
        # counter. Keep this tiny metadata tensor normal so the dispatch cache
        # can cheaply detect in-place g_idx writes.
        if self.g_idx.is_inference():
            with torch.inference_mode(False):
                self.g_idx = self.g_idx.clone()

        validate_g_idx_bounds(
            self.g_idx,
            self.scales,
            layer_name=type(self).__name__,
        )

        self._gptq_gemm_uniform_group_for_current_g_idx()

        # torch benefits the most from torch.compile, enable it by default
        self.optimize()
        # The checkpoint payload is in place now, so the deferred scale ranges
        # are reduced once instead of once per construction-time `to()`.
        self._decode_range_pending = False
        self.clear_weight_cache()

    @property
    def weight(self):
        metadata = getattr(self, "_weight_metadata", None)
        if metadata is None:
            # Rebuilt after unpickling: the weak back-reference is not serializable.
            metadata = self._weight_metadata = _LinearWeightMetadata(self)
        return metadata

    def model_frame_weight_dtype(self) -> Optional[torch.dtype]:
        scales = getattr(self, "scales", None)
        bits = getattr(self, "bits", None)
        if scales is not None and bits is not None:
            return decode_dtype_for_scales(scales, bits)
        return None

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Return the dense weight including any online input rotation."""
        if not (self.online_full_had or self.online_partial_had):
            return self.dequantize_weight(num_itr=num_itr, dtype=dtype)

        from ...quantization.rotation.hadamard_utils import fold_online_hadamard_weight

        target_dtype = self._resolve_decode_dtype(dtype)
        decode_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
        weight = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
        return fold_online_hadamard_weight(
            weight,
            online_full_had=self.online_full_had,
            online_partial_had=self.online_partial_had,
            had_K=self.had_K,
            K=self.K,
            had_dim=self.had_dim,
        ).to(target_dtype)

    def _try_packed_cuda(self, num_itr, dtype):
        if (self.bits in (2, 3, 4, 8) and num_itr == 1 and not self.training and not self.planar
                and not torch.compiler.is_compiling() and self.pack_dtype == torch.int32
                and all(t is not None for t in (self.qweight, self.qzeros, self.scales, self.g_idx))
                and self.qweight.is_cuda
                and not (torch.is_grad_enabled() and self.scales.requires_grad)):
            from ._packed_cuda import decode

            output_dtype = self._resolve_decode_dtype(dtype)
            # Wide INT3 FP32 stores were bandwidth-bound on GB10.
            if (self.bits != 3 or output_dtype != torch.float32 or self.g_idx.numel() * self.scales.shape[-1] <= 4096**2
                    or not self._triton_dequant_enabled):
                return decode(output_dtype, self.qweight, self.scales, self.qzeros, self.g_idx, self.bits)
        return None

    def dequantize_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the packed weight, preferably in ``dtype``.

        ``dtype`` is the caller's requested decode dtype (the base class takes
        the same argument).  It is honoured only when every decoded weight fits
        it; otherwise the range-safe decode keeps the reduction wide (#5606).
        """
        if self.gptq_signed_scales:
            if _device_family(self.scales.device) not in (DEVICE.CPU, DEVICE.CUDA):
                raise ValueError("Signed GPTQ decoding requires CPU or NVIDIA CUDA.")
            # The packed CUDA decoder also computes (q - z) * s in FP32
            # before narrowing. Keep eager Torch for unsupported shapes.
            if self.qweight.is_cuda:
                decoded = self._try_packed_cuda(num_itr, dtype)
                if decoded is not None:
                    return decoded
            if not self.training and self.bits == 4:
                return self._dequantize_weight_cached_248(num_itr=num_itr, dtype=dtype)
            return super().dequantize_weight(num_itr=num_itr, dtype=self._resolve_decode_dtype(dtype))
        decoded = self._try_packed_cuda(num_itr, dtype)
        if decoded is not None:
            return decoded

        # Triton dequant currently handles the common single-iteration layout.
        # Multi-iteration requests (num_itr > 1) are routed to the torch path below.
        if (
            num_itr == 1
            and self._triton_dequant_enabled
            and self._can_use_triton_dequant()
        ):
            decode_dtype = self._resolve_decode_dtype(dtype)
            if decode_dtype != torch.float64:
                return self._dequantize_weight_triton(decode_dtype)

        # Eval-time fast path for 2/4/8-bit torch dequant.
        # This is also the fallback when Triton is enabled but not eligible.
        if not self.training and self.bits in (2, 4, 8):
            return self._dequantize_weight_cached_248(num_itr=num_itr, dtype=dtype)

        return super().dequantize_weight(num_itr=num_itr, dtype=self._resolve_decode_dtype(dtype))

    def optimize(self, backend: str = None, mode: str = None, fullgraph: bool = False):
        if self.optimized:
            return

        device_type = self.list_buffers()[0].device.type
        if device_type == "npu":
            # torch.compile/inductor is not reliable on torch-npu in supported
            # deployments; the eager Torch path is the portable NPU backend.
            self.optimized = True
            log.info.once("Optimize: `TorchLinear` torch.compile skipped on NPU.")
            return

        if device_type == "xla":
            # TT-XLA already compiles StableHLO graphs through PJRT. Nesting
            # torch.compile's inductor backend here is unsupported.
            self.optimized = True
            log.info.once("Optimize: `TorchLinear` torch.compile skipped on XLA.")
            return

        if not self._compile_enabled:
            self.optimized = True
            log.info.once("Optimize: `TorchLinear` torch.compile disabled by `compile=False`.")
            return

        if backend is None:
            # MPS doesn't support inductor.
            backend = "inductor" if device_type != "mps" else "aot_eager"

        # Compile the operand-taking decoder, not the bound method: the bound
        # method would store a strong reference to this module inside the
        # compiled wrapper (#4847), and tracing ``dequantize_weight`` itself
        # would lift the packed buffers into the graph and pin the pre-fusion
        # tensors (#5797). Construction imports dynamo and changes its
        # process-global config, so take the global-state writer while
        # installing (#5127, #5268).
        with model_global_state_lock():
            compiled = torch_compile(_decode_248_weight, backend=backend, mode=mode, fullgraph=fullgraph)
            self.dequantize_weight = _CompiledDequantizeWeight(compiled, self)

            if self.adapter:
                self.adapter.optimize(backend=backend, mode=mode, fullgraph=fullgraph)

            super().optimize()

    def __getstate__(self):
        """Drop the compiled ``dequantize_weight`` so the module stays picklable.

        ``optimize()`` replaces the bound method with a ``torch.compile``
        wrapper, which pickle cannot serialize. The class method is the eager
        fallback, so omitting the instance override restores it on unpickle and
        the module keeps running (uncompiled).
        """

        state = super().__getstate__()
        state.pop("dequantize_weight", None)
        state.pop("_weight_metadata", None)
        state.pop("_fused_dispatch_cache", None)
        state.pop("_gemm_dispatch_cache", None)
        state.pop("_gemm_profile_cache", None)
        state.pop("_triton_dispatch_cache", None)
        return state

    def train(self, mode: bool = True):
        old_train = self.training
        if mode == old_train:
            return self

        from ...utils.model import convert_gptq_v1_to_v2_format_module

        # IPEX kernel will use Torch for training only and switches back to IPEX for eval/inference
        # If the kernel inherits Torch kernel only for training and can do its own inference in v1 (IPEX, Marlin) then
        # we can support training for all these v1 kernels by enabling this flag. We need to switch qzero states
        # by overriding module train() and swapping qzero back between v1 and v2 (Torch kernel requires v2)
        if KERNEL_FEATURE.TRAINING_USE_TORCH_KERNEL in self.SUPPORTS:
            # training starts
            if mode:
                # one time clone v1 qzeros and save both v1 and v2 qzeros in memory
                if self.qzero_format() == 1:
                    if not hasattr(self, "qzeros_data_v1"):
                        self.qzeros_data_v1 = self.qzeros.data.clone()
                        convert_gptq_v1_to_v2_format_module(self)
                        self.qzeros_data_v2 = self.qzeros.data
                        self._stream_reset_cache()
                    else:
                        self.qzeros.data = self.qzeros_data_v2
                        self.qzero_format(format=2)
                        self._stream_reset_cache()

            # training switching to inference/eval
            else:
                if hasattr(self, "qzeros_data_v1"):
                    # switch qzero back to v1 for inference/eval
                    self.qzeros.data = self.qzeros_data_v1
                    self.qzero_format(format=1)
                    self._stream_reset_cache()

        # A training transition rewrites qzeros, never the scales: keep the
        # range answers of the unchanged scale tensor (#6605).
        with carry_decode_ranges(self, self._decode_range_snapshot()):
            self.clear_weight_cache()
        return super().train(mode=mode)

    def _apply(self, fn, recurse=True):
        # A move or same-dtype ``to()`` copies the scale values exactly, so the
        # range answers carry over instead of re-reducing the scales on every
        # ``Module.to`` (an offloaded layer moves twice per forward) (#6605).
        with carry_decode_ranges(self, self._decode_range_snapshot()):
            return super()._apply(fn, recurse=recurse)

    def forward(self, x: torch.Tensor):
        # An empty batch has no values to compute, so the shared helper skips
        # decoding the dense weight (#7834), validates the feature width before
        # any decode, and keeps trainable operands and the adapter connected
        # (#10267, #7886). Nonempty inputs return None and take normal dispatch.
        out = self.empty_linear_output(
            x, operands=(getattr(self, "scales", None), self.bias)
        )
        if out is not None:
            return out

        out_shape = x.shape[:-1] + (self.out_features,)
        x = x.reshape(-1, x.shape[-1])
        out = self._forward(x, out_shape)
        return out

    def _forward(self, x, out_shape):
        x = self._apply_rotation_to_input(x)
        return self._forward_dispatch(x, out_shape)

    def _input_channel_scale(self) -> Optional[torch.Tensor]:
        """Optional per-input-channel factor folded into the reduction.

        SINQ stores a Sinkhorn input-column scale beside the GPTQ-shaped
        tensors. Returning it here lets the fused GEMV/GEMM kernels, the
        streaming decoder and the dense fallback apply the factor exactly
        once, instead of reconstructing a dense weight in the forward.
        """
        return None

    def _try_forward_fused(self, x: torch.Tensor, out_shape, input_scale, *, streaming_workspace=None):
        """Return a fused projection result when the launch operands are eligible."""
        if self._can_use_rocm_gemv(x):
            from ..triton_utils.gptq_gemv import gptq_gemv

            out_dtype = self._fused_bias_out_dtype(x)
            if streaming_workspace is not None and not self._fused_workspace_fits(
                x, out_dtype, streaming_workspace
            ):
                return None
            out = gptq_gemv(
                x, self.qweight, self.scales, self.qzeros, self.g_idx,
                out_dtype=out_dtype, bits=self.bits, input_scale=input_scale,
            )
            out = self._apply_fused_bias(
                out, x, wide=out_dtype is not None, round_to_x=self.adapter is None
            ).reshape(out_shape)
            return self._apply_adapter(x, out)

        if self._can_use_rocm_gemm(x):
            from ..triton_utils.gptq_gemm import gptq_gemm, launch_config, split_k_for

            out_dtype = self._fused_bias_out_dtype(x)
            split_k = None
            if streaming_workspace is not None:
                split_k = split_k_for(x.shape[0], self.in_features) if launch_config(x.device).auto_split else 1
                if not self._fused_workspace_fits(x, out_dtype, streaming_workspace, split_k=split_k):
                    return None
            out = gptq_gemm(
                x, self.qweight, self.scales, self.qzeros, self.g_idx,
                out_dtype=out_dtype, bits=self.bits,
                uniform_group=self._gptq_gemm_uniform_group_for_current_g_idx(),
                split_k=split_k, input_scale=input_scale,
            )
            out = self._apply_fused_bias(
                out, x, wide=out_dtype is not None, round_to_x=self.adapter is None
            ).reshape(out_shape)
            return self._apply_adapter(x, out)

        return None

    def _fused_workspace_fits(self, x, out_dtype, streaming_workspace, *, split_k=1):
        # Compare temporary output-sized buffers with the streamed weight
        # tiles. Both paths need the visible output, so exclude it here.
        output_dtype = out_dtype or x.dtype
        output_elements = x.shape[0] * self.out_features
        scratch_per_element = (split_k + 1) * torch.float32.itemsize if split_k > 1 else 0
        if self.bias is not None:
            bias_dtype = torch.promote_types(output_dtype, self.bias.dtype)
            scratch_per_element = max(
                scratch_per_element, output_dtype.itemsize + bias_dtype.itemsize
            )
        return output_elements * scratch_per_element <= streaming_workspace

    def _forward_dispatch(self, x: torch.Tensor, out_shape):
        if self.gptq_signed_scales:
            if _device_family(x.device) not in (DEVICE.CPU, DEVICE.CUDA):
                raise ValueError("Signed GPTQ inference requires CPU or NVIDIA CUDA.")
            return self._forward_dequantized(x, out_shape, self._input_channel_scale())
        streaming = self._should_use_streaming(x)
        streaming_workspace = None
        if streaming:
            streaming_workspace = (
                self._stream_double_buffers * self.in_features * self._stream_tile_width(x.element_size()) * x.element_size()
            )
        input_scale = self._input_channel_scale()
        out = self._try_forward_fused(x, out_shape, input_scale, streaming_workspace=streaming_workspace)
        if out is not None:
            return out
        if type(self) is TorchLinear and self.adapter is not None and input_scale is None:
            tile = self._lora_prefill_tile(x, streaming)
            if tile:
                return self._forward_lora_tiles(x, tile).reshape(out_shape)
        if streaming:
            return self._forward_streaming(x, out_shape)
        return self._forward_dequantized(x, out_shape, input_scale)

    def _forward_dequantized(self, x: torch.Tensor, out_shape, input_scale):
        num_itr = self.g_idx.shape[0] // x.shape[-1]
        out_dtype = self._adapter_base_dtype(x)
        if input_scale is not None:
            # Fold the column factor before narrowing. Either factor can be
            # outside the activation dtype's range while their product fits.
            decode_dtype = (
                torch.float64
                if x.dtype == torch.float64 or not self._decoded_weight_fits(torch.float32)
                else torch.float32
            )
            weights = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
            if weights.device != x.device:
                weights = weights.to(device=x.device)
            weights.mul_(
                input_scale.to(device=x.device, dtype=weights.dtype).unsqueeze(-1)
            )
            if self._decoded_weight_fits(x.dtype):
                weights = weights.to(x.dtype)
        else:
            # Stage weights in the activation dtype when they fit. The 2/4/8-bit
            # decoder widens mixed half arithmetic before staging (#5740).
            weights = self.dequantize_weight(
                num_itr=num_itr, dtype=self._forward_decode_dtype(x.dtype)
            )
        bias = self.bias
        if weights.dtype != x.dtype and not self._decoded_weight_fits(x.dtype):
            # The reconstructed weight is outside the activation dtype's finite
            # range, so narrowing it would turn it into `inf` (and `0 * inf`
            # into `NaN`). Promote the activation for this call, reduce wide,
            # and round once at the output (#5606). This is the same epilogue
            # the sibling dense fallbacks use.
            if weights.device != x.device:
                weights = weights.to(device=x.device)
            if out_dtype != x.dtype:
                out_dtype = torch.promote_types(out_dtype, weights.dtype)
            out = linear_wide_bias(
                x, weights.t(), bias, out_dtype=out_dtype
            ).reshape(out_shape)
        elif (
            out_dtype == x.dtype
            and x.device.type == "cpu"
            and x.dtype in (torch.float16, torch.bfloat16)
            and bias is not None
        ):
            weights = weights.to(device=x.device)
            bias = bias.to(device=x.device)
            # CPU matmul rounds the product before a separate bias addition.
            # addmm keeps the reduction and bias in one epilogue. If checkpoint
            # metadata has a wider dtype, preserve its range through FP32.
            with torch.autocast(device_type="cpu", enabled=False):
                if weights.dtype == x.dtype and bias.dtype == x.dtype:
                    out = torch.addmm(bias, x, weights)
                else:
                    compute_dtype = torch.promote_types(
                        torch.promote_types(torch.float32, bias.dtype),
                        torch.promote_types(x.dtype, weights.dtype),
                    )
                    out = torch.addmm(
                        bias.to(compute_dtype),
                        x.to(compute_dtype),
                        weights.to(compute_dtype),
                    ).to(x.dtype)
            out = out.reshape(out_shape)
        else:
            if weights.device != x.device or weights.dtype != x.dtype:
                # Quantized modules can be staged on a different accelerator than the
                # caller tensor during multi-device kernel validation; matmul still
                # needs both operands on the same device and dtype.
                weights = weights.to(device=x.device, dtype=x.dtype)
            # Never narrow a stored wide bias here: rounding ``-65535`` to FP16
            # turns it into ``-inf``, and a low-precision reduction can round
            # away the partial sum the bias is supposed to cancel. The device
            # move is safe; ``matmul_fp32_reduce`` keeps a wide bias out of the
            # low-precision epilogue and both values meet in FP32.
            if bias is not None and bias.device != x.device:
                bias = bias.to(device=x.device)
            if bias is not None and not linear_needs_wide_bias(x, bias):
                bias = bias.to(dtype=x.dtype)
            if x.device.type == "cpu":
                # Ambient autocast can narrow a fixed-precision activation
                # or change the output dtype even without a bias epilogue.
                with fp32_epilogue_context(x.device.type):
                    out = matmul_fp32_reduce(
                        x, weights, bias=bias, out_dtype=out_dtype
                    )
            else:
                matmul_input = x
                if out_dtype == torch.float32 and x.dtype == torch.float16:
                    matmul_input = rocm_wide_prefill_input(x, weights)
                out = matmul_fp32_reduce(
                    matmul_input,
                    weights,
                    bias=bias,
                    out_dtype=out_dtype,
                )
            out = out.reshape(out_shape)
        del weights

        return self._apply_adapter(x, out)

    def _fused_bias_out_dtype(self, x: torch.Tensor):
        """Request a wide fused-kernel output when a bias or adapter follows.

        ``gptq_gemv``/``gptq_gemm`` store into the output tensor's dtype, so a
        bias that cancels a large partial sum has to be applied to an FP32
        output: adding it after the FP16/BF16 store rounds (and can overflow)
        the partial sum first. CUDA autocast leaves the raw Triton launch
        operands alone, so the wide output applies in that context too. A LoRA
        delta can cancel the same partial sum, so the adapter keeps the base
        wide too.
        """
        if x.dtype not in (torch.float16, torch.bfloat16):
            return None
        if self.bias is None and self.adapter is None:
            return None
        return torch.float32

    def _apply_fused_bias(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        *,
        wide: bool,
        round_to_x: bool = True,
    ) -> torch.Tensor:
        """Add the bias to a fused-kernel output, keeping a wide partial sum."""
        bias = self.bias
        if bias is None:
            return out
        if bias.device != x.device:
            bias = bias.to(device=x.device)
        if not wide:
            # Preserve the previous in-place `out.add_(bias)` dtype even when
            # the stored bias has a wider dtype than the activations.
            return (out + bias).to(out.dtype)
        # ``out`` is FP32 for a wide epilogue; an FP16/BF16/FP32 bias widens
        # in-register instead of copying a full FP32 bias every forward.
        result = out + fp32_bias_operand(bias)
        return result.to(x.dtype) if round_to_x else result

    def _apply_adapter(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.adapter is None:
            return out
        return apply_adapter_output(
            x, out, self.adapter, arch_key=_fused_arch_key if type(self) is TorchLinear else None,
        )

    def _adapter_base_dtype(self, x: torch.Tensor) -> torch.dtype:
        return adapter_base_dtype(x, self.bias, self.adapter)

    def _can_use_rocm_gemv(self, x: torch.Tensor) -> bool:
        if not self._rocm_gemv_enabled:
            return False
        if x.shape != (1, self.in_features):
            return False
        return self._can_use_rocm_fused(x)

    def _rocm_gemm_gate(self, x: torch.Tensor) -> tuple[int, int]:
        """Return ``(small_m_max, max_in_features)`` for this device's arch.

        Unregistered architectures yield ``(0, 0)`` so the fused GEMM stays off,
        matching the pre-RDNA4 behaviour.
        """
        if _ROCM_GEMM_GATE_LIMITS is None:
            return _ROCM_GEMM_SMALL_M_MAX, _ROCM_GEMM_MAX_IN_FEATURES
        arch = _fused_arch_key(x.device)
        small_m_max, max_in_features = _ROCM_GEMM_GATE_LIMITS(arch)
        if (
            arch == "gfx1201"
            and METHOD.GPTQ in self.CONSTRAINTS.methods
            and self.bits == 4
            and self.group_size == 128
            and not self.desc_act
            and (self.in_features, self.out_features) in _RDNA4_EXTENDED_GEMM_SHAPES
        ):
            small_m_max = 32
        return small_m_max, max_in_features

    def _rocm_gemm_dtype_supported(self, x: torch.Tensor) -> bool:
        """Return whether the fused GEMM is a measured win for this activation dtype.

        RDNA4's fused small-M GEMM is a measured win in FP16 (1.11x-2.53x on
        gfx1201) but not in BF16 (0.43x-1.42x, median 0.85x), so BF16 stays on
        the split path there.  CDNA keeps both dtypes (its historical values are
        unchanged).  Unregistered architectures have an empty set.
        """
        return str(x.dtype).removeprefix("torch.") in _arch_gemm_fused_dtypes(_fused_arch_key(x.device))

    def _rocm_gemm_out_features_supported(self, x: torch.Tensor) -> bool:
        """Return whether this output width is inside the measured fused win.

        ``cdna4``/``rdna4`` measured uniform wins out to their widest tested
        projection, so their cap is ``0`` (disabled) and this is a no-op.  Ada's
        fused tile only beats the split path while the grid stays narrow, so the
        cap is what excludes the wide-N regressions.
        """

        cap = _arch_gemm_max_out_features(_fused_arch_key(x.device))
        return cap <= 0 or self.out_features <= cap

    def _rocm_gemm_gate_profile(self, x: torch.Tensor):
        """Cache the arch/shape/dtype part of the fused GEMM gate.

        A non-eligible batch size (for example a prefill ``M=128``) must not
        pay the full module-state signature on every forward. This profile
        depends only on the device architecture, the activation dtype and the
        projection geometry, so it is invalidated by an arch cache clear or a
        configuration change rather than by packed-weight state.
        """

        key = (
            x.device,
            x.dtype,
            self.in_features,
            self.out_features,
            self.bits,
            self.group_size,
            self.desc_act,
            IS_ROCM,
            _arch_cache_generation(),
            _fused_arch_key,
            _rocm_arch_name,
            _arch_cuda_arch,
            _arch_gemm_fused_dtypes,
            _arch_gemm_max_out_features,
            _ROCM_GEMM_GATE_LIMITS,
            _ROCM_GEMM_SMALL_M_MAX,
            _ROCM_GEMM_MAX_IN_FEATURES,
        )
        cached = getattr(self, "_gemm_profile_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        small_m_max, max_in_features = self._rocm_gemm_gate(x)
        profile = (
            small_m_max,
            max_in_features <= 0 or self.in_features <= max_in_features,
            self._rocm_gemm_out_features_supported(x),
            self._rocm_gemm_dtype_supported(x),
        )
        self._gemm_profile_cache = (key, profile)
        return profile

    def _can_use_rocm_gemm(self, x: torch.Tensor) -> bool:
        if not self._rocm_gemm_enabled:
            return False
        if x.shape[0] < 2 or x.shape[1] != self.in_features:
            return False
        if not IS_ROCM and x.device.type != "cuda":
            return False
        if dynamo_is_compiling():
            small_m_max, max_in_features = self._rocm_gemm_gate(x)
            return (
                2 <= x.shape[0] <= small_m_max
                and (max_in_features <= 0 or self.in_features <= max_in_features)
                and self._rocm_gemm_out_features_supported(x)
                and self._rocm_gemm_dtype_supported(x)
                and self._can_use_rocm_fused(x, for_gemm=True)
            )
        small_m_max, in_features_ok, out_features_ok, dtype_ok = (
            self._rocm_gemm_gate_profile(x)
        )
        if (
            x.shape[0] > small_m_max
            or not in_features_ok
            or not out_features_ok
            or not dtype_ok
        ):
            return False
        key = (
            x.shape,
            x.dtype,
            x.device,
            x.is_contiguous(),
            x.requires_grad,
            self._fused_dispatch_state(),
        )
        cached = getattr(self, "_gemm_dispatch_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        result = self._can_use_rocm_fused(x, for_gemm=True)
        if not _cuda_stream_capturing():
            self._gemm_dispatch_cache = (key, result)
        return result

    def _scale_operands_requires_grad(self) -> bool:
        """Whether a scale folded into the kernel needs autograd."""
        scales = self.scales
        return scales is not None and scales.requires_grad

    def _can_use_rocm_fused(
        self, x: torch.Tensor, *, for_gemm: bool = False
    ) -> bool:
        if not IS_ROCM and x.device.type != "cuda":
            return False
        if dynamo_is_compiling():
            return self._can_use_rocm_fused_uncached(x, for_gemm=for_gemm)
        key = (
            for_gemm,
            x.shape,
            x.dtype,
            x.device,
            x.is_contiguous(),
            x.requires_grad,
            self._fused_dispatch_state(),
        )
        cached = getattr(self, "_fused_dispatch_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        result = self._can_use_rocm_fused_uncached(x, for_gemm=for_gemm)
        if not _cuda_stream_capturing():
            self._fused_dispatch_cache = (key, result)
        return result

    def _can_use_rocm_fused_uncached(
        self, x: torch.Tensor, *, for_gemm: bool = False
    ) -> bool:
        """Preconditions shared by the fused GPTQ GEMV / small-M GEMM kernels.

        Enabled on ROCm for the registered ``gfx*`` families and on Ada
        (RTX 4090 / SM 8.9), whose launch entries and gates are measured in the
        `gptq_gemv`/`gptq_gemm` tables.  Every other CUDA family keeps the
        portable dequantize + matmul path.

        The scale dtype does not have to equal the activation dtype: the
        kernels widen every scale to FP32 before the product, so
        :func:`fused_scale_pair_supported` admits the FP16-scale/BF16-activation
        pair a GPTQ checkpoint produces for a BF16 model (#5740).  The range
        guard below still keeps a decode that would overflow the activation
        dtype on the dense path.
        """
        return (
            (IS_ROCM or _arch_is_cuda_fused(x.device))
            and self._triton_dequant_enabled
            and self._can_use_triton_dequant()
            and self.bits in (2, 4, 8)
            and self.pack_dtype == torch.int32
            and self.qzero_format() == 2
            and self.in_features >= 32
            and self.in_features % 32 == 0
            and self.out_features >= 32
            and self.out_features % 32 == 0
            and self.g_idx.numel() == self.in_features
            and x.is_contiguous()
            and not x.requires_grad
            and not (torch.is_grad_enabled() and self._scale_operands_requires_grad())
            and fused_scale_pair_supported(self.scales.dtype, x.dtype)
            and self._fused_weight_fits(x.dtype, for_gemm=for_gemm)
            and self.qweight.device == x.device
            and self._rocm_arch_is_fused(x)
        )

    def _fused_weight_fits(self, activation_dtype: torch.dtype, *, for_gemm: bool) -> bool:
        """Whether the decoded weight fits the fused kernel's operand dtype."""

        return self._decoded_weight_fits(activation_dtype)

    def _rocm_arch_is_fused(self, x: torch.Tensor) -> bool:
        """Architecture gate for the fused kernels, with a one-shot debug reason.

        Only architecture rejection is logged: the other preconditions (bits,
        packing, shape, training mode) are ordinary fallbacks that fire on every
        model and would be noise. Unregistered architectures keep the previous
        behaviour and silently use dequantize + matmul.
        """
        if not IS_ROCM:
            if _arch_is_cuda_fused(x.device):
                # The Ada/Blackwell entries live in the same tables; the shared precondition
                # list above already covers it.
                return True
            _log_fallback_once(
                "cuda-not-fused",
                "CUDA fused GPTQ kernel skipped: not an Ada/Blackwell CUDA host.",
            )
            return False
        arch = _rocm_arch_name(x.device)
        if not arch:
            _log_fallback_once(
                "rocm-arch-unknown",
                "ROCm fused GPTQ kernel skipped: device architecture is unknown.",
            )
            return False
        if not is_rocm_fused_arch(arch):
            _log_fallback_once(
                f"rocm-arch-{arch}",
                f"ROCm fused GPTQ kernel skipped: {arch} is not a registered fused architecture.",
            )
            return False
        return True

    def _stream_tile_width(self, itemsize=8):
        width = max(64, min(self._stream_tile_cols, self.out_features))
        return tile_width(width, self.in_features, self._stream_double_buffers, itemsize,
                          getattr(self, "stream_workspace_bytes", None))

    def _lora_prefill_tile(self, x, streaming):
        return lora_prefill_tile(self, x, streaming, _fused_arch_key)

    def _forward_lora_tiles(self, x, tile):
        """Reduce and finish one output tile at a time on the caller's stream."""
        from ._packed_cuda import decode
        from .lora_cuda import lora16_into

        adapter = self.adapter
        adapter._align_forward_dtype(x)
        with fp32_epilogue_context(x.device.type):
            projection = torch.mm(x, adapter.lora_A, out_dtype=torch.float32)
            out = None
            for start in range(0, self.out_features, tile):
                end = min(start + tile, self.out_features)
                columns = None if tile == self.out_features else (start, end)
                weights = decode(x.dtype, self.qweight, self.scales, self.qzeros, self.g_idx, self.bits, columns=columns)
                if weights is None:
                    weights = triton_dequant(
                        x.dtype, self.qweight, self.scales, self.qzeros, self.g_idx,
                        self.bits, self.pack_dtype_bits, self.maxq, columns=columns,
                    )
                base = torch.mm(x, weights, out_dtype=torch.float32)
                del weights
                if out is None:
                    out = x.new_empty((x.shape[0], self.out_features))
                lora16_into(base, projection, adapter.lora_B[:, start:end], out[:, start:end])
                del base
        return out

    def _forward_streaming(self, x: torch.Tensor, out_shape):
        tile = self._stream_tile_width(x.element_size())
        total_tiles = math.ceil(self.out_features / tile)
        device = x.device
        input_scale = self._input_channel_scale()
        work_dtype = (
            torch.float32
            if input_scale is not None
            else _decode_248_work_dtype(self.scales.dtype, self._forward_decode_dtype(x.dtype))
        )

        out_dtype = self._adapter_base_dtype(x)
        out = torch.empty((x.shape[0], self.out_features), dtype=out_dtype, device=device)
        buffers = self._stream_get_workspace(device=device, dtype=x.dtype, tile=tile)
        widths = [0 for _ in range(self._stream_double_buffers)]

        compute_stream = torch.cuda.current_stream(device=device)
        bias = self.bias
        # Keep a wider stored bias in the wide reduction, as in eager.
        wide_bias = linear_needs_wide_bias(x, bias)
        wide_epilogue = _wants_fp32_reduce(x) or wide_bias or out_dtype != x.dtype
        if (
            not wide_epilogue
            and bias is not None
            and x.dtype in (torch.float16, torch.bfloat16)
            and total_tiles > 1
            and autocast_active(device.type)
        ):
            # Keep the shared epilogue for split outputs under ROCm autocast.
            # A single tile can write directly to the full output.
            wide_epilogue = True
        if bias is not None and bias.device != device:
            bias = bias.to(device=device)
        # A bias that must stay wide keeps its stored dtype so the per-tile
        # FP32 epilogue can add it; every other bias keeps the old cast.
        if bias is not None and not wide_bias:
            bias = bias.to(dtype=x.dtype)
        stream_dequant = self._stream_get_dequant_stream(device)
        zeros = self._stream_decode_qzeros()
        g_idx = self._stream_g_idx_long()
        stream_dequant.wait_stream(compute_stream)
        stream_tensors = (
            *buffers, zeros, g_idx, self.qweight, self.scales,
            self.wf_unsqueeze_neg_one,
        )
        if input_scale is not None:
            stream_tensors = (*stream_tensors, input_scale)
        for tensor in stream_tensors:
            tensor.record_stream(stream_dequant)
        consumed = [None for _ in buffers]

        def schedule(tile_idx: int, buffer_idx: int):
            start = tile_idx * tile
            end = min(start + tile, self.out_features)
            with torch.cuda.stream(stream_dequant):
                if consumed[buffer_idx] is not None:
                    stream_dequant.wait_event(consumed[buffer_idx])
                widths[buffer_idx] = self._stream_dequantize_tile(
                    buffer=buffers[buffer_idx],
                    zeros=zeros,
                    g_idx=g_idx,
                    start=start,
                    end=end,
                    dtype=x.dtype,
                    input_scale=input_scale,
                    work_dtype=work_dtype,
                )

        schedule(0, 0)

        for tile_idx in range(total_tiles):
            buffer_idx = tile_idx % self._stream_double_buffers
            compute_stream.wait_stream(stream_dequant)
            width = widths[buffer_idx]
            start = tile_idx * tile

            out_slice = out.narrow(1, start, width)
            weight_tile = buffers[buffer_idx].narrow(1, 0, width)
            tile_bias = bias.narrow(0, start, width) if bias is not None else None
            if wide_epilogue:
                out_slice.copy_(
                    matmul_fp32_reduce(
                        x, weight_tile, bias=tile_bias, out_dtype=out_dtype
                    )
                )
            elif tile_bias is not None:
                # addmm(out=...) bypasses autocast and adds the bias before rounding.
                torch.addmm(tile_bias, x, weight_tile, beta=1.0, alpha=1.0, out=out_slice)
            else:
                out_slice.zero_()
                torch.addmm(out_slice, x, weight_tile, beta=0.0, alpha=1.0, out=out_slice)
            consumed[buffer_idx] = torch.cuda.Event()
            consumed[buffer_idx].record(compute_stream)

            next_tile = tile_idx + 1
            if next_tile < total_tiles:
                next_buffer_idx = next_tile % self._stream_double_buffers
                schedule(next_tile, next_buffer_idx)

        buffers.clear()
        out = out.reshape(out_shape)

        return self._apply_adapter(x, out)

    def _stream_dequantize_tile(
        self,
        buffer: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        start: int,
        end: int,
        dtype: torch.dtype,
        input_scale: torch.Tensor | None = None,
        work_dtype: torch.dtype | None = None,
    ) -> int:
        """Decode one output tile; contract: docs/torch-streaming-decode-dtype.md."""
        width = end - start
        qweight_tile = self.qweight.narrow(1, start, width)
        weight = _right_shift_unpack(
            qweight_tile.unsqueeze(1).expand(-1, self.pack_factor, -1),
            self.wf_unsqueeze_neg_one,
            self.dequant_dtype,
        )
        weight = torch.bitwise_and(weight, self.maxq)
        weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
        weight = weight[:self.in_features]

        zeros_tile = zeros.narrow(1, start, width)
        scales_tile = self.scales.narrow(1, start, width)

        if work_dtype is None:
            work_dtype = (
                torch.float32
                if input_scale is not None
                else _decode_248_work_dtype(self.scales.dtype, self._forward_decode_dtype(dtype))
            )
        if work_dtype != self.scales.dtype:
            scales_tile = scales_tile.to(work_dtype)
            zeros_tile = zeros_tile.to(work_dtype)
        dequant = scales_tile[g_idx] * (weight - zeros_tile[g_idx])
        if input_scale is not None:
            # Fold the column factor into the wide product before staging it.
            column_scale = input_scale.to(device=dequant.device, dtype=dequant.dtype)
            dequant.mul_(column_scale.unsqueeze(1))
        buffer.narrow(1, 0, width).copy_(dequant)
        return width

    def _decode_qzeros(self):
        zeros = _right_shift_unpack(
            self.qzeros.unsqueeze(2).expand(-1, -1, self.pack_factor),
            self.wf_unsqueeze_zero,
            self.dequant_dtype,
        )
        zeros = torch.bitwise_and(zeros, self.maxq).reshape(self.qzeros.shape[0], -1)
        return zeros[:, :self.scales.shape[1]]

    def _stream_decode_qzeros(self):
        if dynamo_is_compiling():
            # `tensor_cache_key` reads `is_inference()`/`_version`/`data_ptr()`,
            # all hard dynamo graph breaks, and publishing a fresh key is an
            # attribute write a graph must not perform. The decoded zero-points
            # are runtime metadata derived from a constant buffer, so a traced
            # graph reads the already-built cache and only decodes directly
            # when the cache is empty (e.g. compile before any eager call).
            cached = self._zeros_cache
            if cached is not None:
                return cached
            return self._decode_qzeros()

        cache_state = (tensor_cache_key(self.qzeros), self.scales.shape)
        if self._zeros_cache is not None and self._zeros_cache_state == cache_state:
            return self._zeros_cache

        zeros = self._decode_qzeros()
        self._zeros_cache = zeros
        self._zeros_cache_state = cache_state
        return zeros

    def _stream_g_idx_long(self, target_device: torch.device = None):
        if target_device is None:
            if self.qweight is not None:
                target_device = self.qweight.device
            else:
                target_device = self.g_idx.device

        if dynamo_is_compiling():
            # Same reason as `_stream_decode_qzeros`: the cache key is
            # untraceable and the cache publication is a state write. A traced
            # graph reads the eager-built cache, or converts `g_idx` inline.
            cached = self._g_idx_long_cache
            if cached is not None and cached.device == target_device:
                return cached
            if self.g_idx.device == target_device:
                return self.g_idx.long()
            return self.g_idx.to(device=target_device, dtype=torch.long)

        cache_state = (tensor_cache_key(self.g_idx), target_device)
        if self._g_idx_long_cache is not None and self._g_idx_long_cache_state == cache_state:
            return self._g_idx_long_cache

        if self.g_idx.device == target_device:
            self._g_idx_long_cache = self.g_idx.long()
        else:
            non_blocking = self.g_idx.device.type == "cpu" and target_device.type in {"cuda", "xpu", "npu"}
            self._g_idx_long_cache = self.g_idx.to(
                device=target_device,
                dtype=torch.long,
                non_blocking=non_blocking,
            )

        self._g_idx_long_cache_state = cache_state
        return self._g_idx_long_cache

    def _stream_reset_cache(self):
        self._zeros_cache = None
        self._zeros_cache_state = None
        self._g_idx_long_cache = None
        self._g_idx_long_cache_state = None
        self._decode_g_idx_key = None
        self._decode_g_idx_group_size = None
        self._embedding_zeros = None
        self._embedding_zeros_key = None
        self._embedding_row_state = None

    def _maybe_offload_g_idx_to_cpu(self):
        if self.training or self.g_idx is None or getattr(self, "_trace_group_indices", False):
            return
        if self.g_idx.device.type not in {"cuda", "xpu", "npu"}:
            return
        # Keep original device g_idx when Triton dequant is active/usable.
        if self._triton_dequant_enabled and self._can_use_triton_dequant():
            return
        self.g_idx = self.g_idx.to(device="cpu")
        if self._g_idx_long_cache is not None:
            self._g_idx_long_cache_state = (tensor_cache_key(self.g_idx), self._g_idx_long_cache.device)

    def _device_cache_key(self, device: torch.device) -> int:
        if device.index is not None:
            return device.index
        return torch.cuda.current_device()

    def _stream_get_dequant_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = self._device_cache_key(device)
        stream = self._stream_dequant_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._stream_dequant_streams[key] = stream
        return stream

    def _stream_get_workspace(
        self,
        device: torch.device,
        dtype: torch.dtype,
        tile: int,
    ) -> list[torch.Tensor]:
        return [
            scratch((self.in_features, tile), dtype=dtype, device=device)
            for _ in range(self._stream_double_buffers)
        ]

    def _should_use_streaming(self, x: torch.Tensor) -> bool:
        if not self._streaming_enabled:
            return False
        # Streaming decode assumes the 2/4/8-bit wf shift-buffer layout; 3-bit
        # and planar 5/6/7-bit widths use the eager dequant path instead.
        if self.bits not in (2, 4, 8):
            return False
        if x.device.type != "cuda":
            return False
        if not HAS_CUDA:
            return False
        if any(tensor.device != x.device for tensor in (self.qweight, self.qzeros, self.scales)):
            return False
        # Torch kernels with num_itr > 1 already tiled differently.
        if self.g_idx.shape[0] // x.shape[-1] != 1:
            return False
        if torch.is_grad_enabled() and (
            x.requires_grad
            or self._scale_operands_requires_grad()
            or (self.bias is not None and self.bias.requires_grad)
        ):
            return False
        if not self._decoded_weight_fits(x.dtype):
            # A decoded weight outside the activation dtype cannot be staged in
            # the x.dtype tile buffer; the eager path keeps the reduction wide.
            return False
        return True

    def enable_streaming(self, enabled: bool = True, tile_cols: int = None):
        self._streaming_enabled = enabled
        if tile_cols is not None:
            self._stream_tile_cols = tile_cols
        self._stream_reset_cache()
        return self

    def enable_weight_cache(self, enabled: bool = True):
        """Compatibility shim: dense inference weight caching is no longer supported."""
        self._cache_enabled = False
        self.clear_weight_cache()
        if enabled:
            warnings.warn(
                "Dense weight caching is no longer supported; weights remain quantized between forwards.",
                FutureWarning,
                stacklevel=2,
            )
        return self

    def clear_weight_cache(self):
        """Invalidate permitted zero-point and group-index metadata caches."""
        self._clear_dispatch_caches()
        self._gptq_gemm_uniform_value = False
        self._gptq_gemm_uniform_id = None
        self._gptq_gemm_uniform_version = None
        self._stream_reset_cache()
        self._refresh_decode_dtypes()

    def _clear_dispatch_caches(self) -> None:
        self._fused_dispatch_cache = None
        self._gemm_dispatch_cache = None
        self._gemm_profile_cache = None
        self._triton_dispatch_cache = None

    def _dispatch_tensors(self):
        """Return ``(qweight, qzeros, g_idx, scales)`` without ``Module.__getattr__``.

        Packed operands are normally registered buffers, but kernels and tests
        also bind them as parameters or plain attributes. Reading the fast
        ``_buffers`` mapping first keeps the dispatch key cheap while the
        fallback preserves those layouts.
        """

        buffers = self._buffers
        qweight = buffers.get("qweight")
        qzeros = buffers.get("qzeros")
        g_idx = buffers.get("g_idx")
        scales = buffers.get("scales")
        if qweight is None or qzeros is None or g_idx is None or scales is None:
            parameters = self._parameters
            attrs = self.__dict__
            if qweight is None:
                qweight = parameters.get("qweight")
                if qweight is None:
                    qweight = attrs.get("qweight")
            if qzeros is None:
                qzeros = parameters.get("qzeros")
                if qzeros is None:
                    qzeros = attrs.get("qzeros")
            if g_idx is None:
                g_idx = parameters.get("g_idx")
                if g_idx is None:
                    g_idx = attrs.get("g_idx")
            if scales is None:
                scales = parameters.get("scales")
                if scales is None:
                    scales = attrs.get("scales")
        return qweight, qzeros, g_idx, scales

    def _extra_dispatch_state(self):
        """Subclass hook for module state that changes dispatch eligibility."""

        return ()

    def _fused_dispatch_state(self):
        """Cheap state signature for the fused GPTQ/Triton dispatch gates.

        The signature covers every module attribute the cached gate reads:
        training/packing flags, the architecture generation, and the shape /
        device / contiguity / identity of the packed buffers. The GEMV/GEMM
        enable flags are checked before the cache lookup. ``scales`` uses
        :func:`tensor_cache_key` so an in-place value write (version bump) or a
        replacement buffer invalidates the range-fit answer.
        """

        qweight, qzeros, g_idx, scales = self._dispatch_tensors()
        return (
            torch.is_grad_enabled(),
            self.training,
            self.bits,
            self.maxq,
            self.pack_dtype,
            self.pack_factor,
            self.planar,
            self.in_features,
            self.out_features,
            getattr(self, "_qzeros_format", 1),
            self._triton_dequant_enabled,
            _TRITON_DEQUANT_AVAILABLE,
            IS_ROCM,
            _arch_cache_generation(),
            _arch_is_cuda_fused,
            _rocm_arch_name,
            is_rocm_fused_arch,
            _arch_gemm_fused_dtypes,
            _arch_gemm_max_out_features,
            _ROCM_GEMM_GATE_LIMITS,
            None if qweight is None else (qweight.device, qweight.is_contiguous()),
            None if qzeros is None else qzeros.is_contiguous(),
            None if g_idx is None else (g_idx.device, g_idx.shape),
            None
            if scales is None
            else (tensor_cache_key(scales), scales.requires_grad, scales.is_contiguous()),
            self._extra_dispatch_state(),
        )

    def _triton_dispatch_state(self):
        """Cheap state signature for ``_can_use_triton_dequant``."""

        qweight, qzeros, g_idx, scales = self._dispatch_tensors()
        return (
            torch.is_grad_enabled(),
            _TRITON_DEQUANT_AVAILABLE,
            self.training,
            self.bits,
            self.pack_dtype,
            self.pack_factor,
            self.planar,
            self.out_features,
            None if qweight is None else (qweight.device, qweight.is_contiguous()),
            None if qzeros is None else qzeros.is_contiguous(),
            None if scales is None else (scales.is_contiguous(), scales.requires_grad),
            None if g_idx is None else g_idx.device,
        )

    @property
    def _gptq_gemm_uniform_group(self) -> bool:
        return self._gptq_gemm_uniform_group_for_current_g_idx()

    @_gptq_gemm_uniform_group.setter
    def _gptq_gemm_uniform_group(self, value: bool) -> None:
        self._gptq_gemm_uniform_value = bool(value)

    def _gptq_gemm_uniform_group_for_current_g_idx(self) -> bool:
        """Return the fused-GEMM layout flag for the current ``g_idx``.

        The comparison itself is cheap, but it is still skipped on repeated
        forwards. Identity notices replacement, move, and deepcopy; ``_version``
        notices in-place writes.
        """
        g_idx = self.g_idx
        try:
            version = g_idx._version
        except RuntimeError:
            version = None
        if (
            id(g_idx) == self._gptq_gemm_uniform_id
            and version == self._gptq_gemm_uniform_version
        ):
            return self._gptq_gemm_uniform_value

        expected_g_idx = (
            torch.arange(
                self.in_features,
                device=g_idx.device,
                dtype=g_idx.dtype,
            )
            // self.group_size
        )
        self._gptq_gemm_uniform_value = bool(
            torch.equal(g_idx, expected_g_idx)
            and self.in_features % self.group_size == 0
        )
        self._gptq_gemm_uniform_id = id(g_idx)
        self._gptq_gemm_uniform_version = version
        return self._gptq_gemm_uniform_value

    def enable_lookahead(self, enabled: bool = True):
        """Compatibility shim: speculative dense-weight prefetching is disabled."""
        self._lookahead_enabled = False
        if enabled:
            warnings.warn(
                "Dense weight lookahead is no longer supported; dequantization is local to each forward.",
                FutureWarning,
                stacklevel=2,
            )
        return self

    def set_lookahead_next(self, module: "TorchLinear"):
        """Accept legacy lookahead configuration without retaining target modules."""
        if module is None or isinstance(module, TorchLinear):
            return self

        if isinstance(module, Iterable):
            targets = tuple(m for m in module if m is not None)
            for target in targets:
                if not isinstance(target, TorchLinear):
                    raise TypeError("lookahead targets must be TorchLinear modules or None")
            return self

        raise TypeError("lookahead target must be TorchLinear, iterable of TorchLinear, or None")

    # clear gptq only weights: useful in de-quantization
    def _empty_gptq_only_weights(self):
        self.qzeros = None
        self.qweight = None
        self.g_idx = None
        self.scales = None

    def _can_use_triton_dequant(self) -> bool:
        if dynamo_is_compiling():
            return self._can_use_triton_dequant_uncached()
        key = self._triton_dispatch_state()
        cached = getattr(self, "_triton_dispatch_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        result = self._can_use_triton_dequant_uncached()
        self._triton_dispatch_cache = (key, result)
        return result

    def _can_use_triton_dequant_uncached(self) -> bool:
        if not _TRITON_DEQUANT_AVAILABLE:
            return False
        if self.training:
            return False
        if self.qweight is None or self.qzeros is None or self.scales is None or self.g_idx is None:
            return False
        if torch.is_grad_enabled() and self.scales.requires_grad:
            return False
        if self.qweight.device.type != "cuda":
            return False
        if self.bits not in (2, 3, 4, 8):
            return False
        if self.bits == 3 and self.pack_dtype != torch.int32:
            return False
        # Planar 3-bit words do not match the continuous Triton decode layout.
        if self.planar:
            return False
        # Triton assumes complete zero-point words when computing group strides.
        if self.bits in (2, 4, 8) and self.out_features % self.pack_factor:
            return False
        if not (self.qweight.is_contiguous() and self.qzeros.is_contiguous() and self.scales.is_contiguous()):
            return False
        # g_idx is stored as int32 tensor; ensure it resides on the same device.
        if self.g_idx.device != self.qweight.device:
            return False
        return True

    def _dequantize_weight_triton(self, dtype: torch.dtype) -> torch.Tensor:
        # The Triton helper computes in FP32 and stores in the resolved dtype.
        weights = triton_dequant(
            dtype,
            self.qweight,
            self.scales,
            self.qzeros,
            self.g_idx,
            self.bits,
            self.pack_dtype_bits,
            self.maxq,
        )
        return weights

    #: Activation dtypes whose range answer is precomputed for a traced graph.
    _DECODE_FIT_ACTIVATIONS = (torch.float16, torch.bfloat16, torch.float32)

    def _refresh_decode_dtypes(self) -> None:
        """Precompute the range-safe decode dtypes for the live scales.

        The range check reduces the whole scale tensor on its device, which a
        traced graph cannot execute, so the answers are computed here and read
        back as plain Python constants (dynamo guards on them).
        ``clear_weight_cache()`` refreshes them on every checkpoint load,
        device/dtype move and training transition. ``None`` is the decoder's
        own dtype; the fit entries say whether the decoded weights are
        representable in an activation dtype.

        The answers depend only on the scale values, dtype and ``bits``. A
        device move or training transition carries them over
        (:func:`carry_decode_ranges`); anything else reduces the scales once
        (:func:`scale_magnitude_extremes`) and answers every dtype from that.
        """
        if self.__dict__.get("_decode_range_pending"):
            # The scale buffer is still the zero placeholder allocated at
            # construction. Reducing it now would only be discarded when the
            # checkpoint payload arrives, so leave the caches empty; the first
            # refresh after `post_init` (or a state-dict load) fills them.
            self._decode_dtype_cache = None
            self._decode_dtype_cache_key = None
            self._decode_fit_cache = {}
            return
        scales = getattr(self, "scales", None)
        carried = self.__dict__.get("_decode_range_carry")
        if (
            carried is not None
            and isinstance(scales, torch.Tensor)
            and scales.device.type != "meta"
            and carried[0] == (scales.dtype, tuple(scales.shape))
        ):
            self._decode_dtype_cache, decode_fit = carried[1]
            self._decode_fit_cache = dict(decode_fit)
        elif (
            isinstance(scales, torch.Tensor)
            and scales.device.type != "meta"
            and not dynamo_is_compiling()
        ):
            extremes = scale_magnitude_extremes(scales)
            self._decode_dtype_cache = decode_dtype_for_extremes(extremes, scales.dtype, self.bits)
            self._decode_fit_cache = {
                dtype: extremes_fit_dtype(extremes, self.bits, dtype)
                for dtype in self._DECODE_FIT_ACTIVATIONS
            }
        else:
            self._decode_dtype_cache = decode_dtype_for_scales(scales, self.bits)
            self._decode_fit_cache = {
                dtype: scales_fit_dtype(scales, self.bits, dtype)
                for dtype in self._DECODE_FIT_ACTIVATIONS
            }
        self._decode_dtype_cache_key = tensor_cache_key(scales)

    def _decode_range_snapshot(self):
        """The range answers, if they describe the live scales; else ``None``."""

        scales = getattr(self, "scales", None)
        cached = getattr(self, "_decode_dtype_cache", None)
        if (
            cached is None
            or not isinstance(scales, torch.Tensor)
            or scales.device.type == "meta"
            or self._decode_dtype_cache_key != tensor_cache_key(scales)
        ):
            return None
        return (scales.dtype, tuple(scales.shape)), (cached, dict(self._decode_fit_cache))

    def _ensure_decode_caches(self) -> None:
        """Refresh the eager-built range answers after a scales change."""
        if dynamo_is_compiling():
            return
        cached = self._decode_dtype_cache
        scales = self._buffers.get("scales")
        if scales is None:
            scales = self._parameters.get("scales")
            if scales is None:
                scales = self.__dict__.get("scales")
        if cached is not None and self._decode_dtype_cache_key == tensor_cache_key(scales):
            return
        # The range check is a host reduction, so it must not run inside a
        # traced graph or a CUDA-graph capture; both read the precomputed
        # answer instead (the eager warm-up built it).
        if (
            isinstance(scales, torch.Tensor)
            and scales.device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Warm up TorchLinear after loading or changing scales before CUDA graph capture")
        # Direct packers may enter eager decode without post_init. A real
        # decode needs the live range even if construction deferred it.
        self.__dict__.pop("_decode_range_pending", None)
        self._refresh_decode_dtypes()

    def _decode_dtype(self) -> torch.dtype:
        """Return a dtype that decodes every stored weight without range loss.

        The stored scale dtype is kept while it holds every decoded weight;
        otherwise the decode runs in FP32 (or FP64 for a pathological BF16
        scale), exactly like the base decoder (#5606).
        """
        self._ensure_decode_caches()
        cached = self._decode_dtype_cache
        if cached is not None:
            return cached
        return decode_dtype_for_scales(self.scales, self.bits)

    def _resolve_decode_dtype(self, dtype: torch.dtype | None) -> torch.dtype:
        """Pick the decode dtype for a caller-requested ``dtype``.

        A caller may ask for a dtype narrower than the range-safe decode; the
        dense forward asks for its activation dtype.  Honour the request only
        when every decoded weight fits it, and keep the range-safe decode
        (#5606) otherwise.
        """
        safe = self._decode_dtype()
        if dtype is None or dtype == safe:
            return safe
        # This decode reconstructs affine weights before a format can fold
        # its input-channel scale. Only the affine range constrains it.
        if not TorchLinear._decoded_weight_fits(self, dtype):
            return safe
        return dtype

    def _forward_decode_dtype(self, activation_dtype: torch.dtype) -> torch.dtype:
        """Decode dtype for the dense fallback of one forward.

        The fallback narrows the reconstructed weight to ``activation_dtype``
        anyway.  Decoding in a different half dtype first rounds every weight
        twice and then copies the whole matrix: a GPTQ checkpoint stores FP16
        scales, so a BF16 model decoded FP16 and narrowed to BF16, one bf16 ulp
        away from the single rounding the fused kernels perform (#5740).  Ask
        for the activation dtype when every decoded weight fits it; a decode
        that does not fit keeps the range-safe dtype.

        A wide activation (FP32/FP64) takes the same rule: the fused kernels
        form each weight in FP32 and round once to the activation dtype, so
        decoding in the stored FP16 scale dtype would add a rounding the
        fused path never performs.  It also keeps this fallback bitwise
        aligned with the shared int4pack decode, which decodes a wide
        activation in its own dtype (``decode_dtype_for_scales``).
        """
        if self.scales.dtype != activation_dtype and self._decoded_weight_fits(
            activation_dtype
        ):
            return activation_dtype
        return self._decode_dtype()

    def _decoded_weight_fits(self, activation_dtype: torch.dtype) -> bool:
        """Whether every decoded weight is representable in ``activation_dtype``.

        This gates narrowing a reconstructed weight to the forward's operand
        dtype: an overflowing decode must keep the reduction wide instead
        (#5606).
        """
        self._ensure_decode_caches()
        cached = self._decode_fit_cache
        if cached is not None:
            resolved = cached.get(activation_dtype)
            if resolved is not None:
                return resolved
        return scales_fit_dtype(self.scales, self.bits, activation_dtype)

    def _prepare_248_decode(self, dtype: torch.dtype | None = None):
        """Eagerly stage the operands one 2/4/8-bit decode reads.

        The staging is deliberately outside the compiled graph: it resolves the
        cached zero-point/g_idx tables and the range-safe decode dtype, and it
        returns the packed operands themselves so the compiled decode can take
        them as arguments (#5797).
        """

        self._init_wf_unsqueeze_buffers()
        zeros = self._stream_decode_qzeros()
        g_idx_long = self._stream_g_idx_long(target_device=self.qweight.device)
        self._maybe_offload_g_idx_to_cpu()
        return self.qweight, zeros, g_idx_long, self.scales, self._resolve_decode_dtype(dtype)

    def _decode_248_contiguous_group_stride(self) -> int | None:
        """Return ``group_size`` when ``g_idx`` is the canonical contiguous layout.

        ``arange(in_features) // group_size`` lets the decoder broadcast group
        scales and zero points instead of gathering them per row. Any
        permutation, including ``desc_act`` orderings, keeps the per-row
        gather. The verdict is cached under the live ``g_idx`` identity/version
        so repeated forwards avoid a device comparison; replacement, moves and
        in-place writes invalidate the key. ``_prepare_248_decode`` has already
        offloaded ``g_idx`` to CPU on non-Triton accelerators, so the first
        comparison does not synchronize the compute device.
        """
        if dynamo_is_compiling():
            # A traced forward must not reuse a stale fast-path verdict after
            # the caller rewrites ``g_idx``. ``optimize()`` computes this
            # eagerly outside the compiled decoder, so that path stays fast.
            return None
        g_idx = self.g_idx
        if g_idx is None or g_idx.is_meta:
            return None
        if g_idx.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # ``torch.equal`` performs a host synchronization; keep graph
            # capture free of it when the cache has not been warmed.
            return None

        key = (
            tensor_cache_key(g_idx),
            self.in_features,
            self.group_size,
        )
        if getattr(self, "_decode_g_idx_key", None) == key:
            return self._decode_g_idx_group_size

        group_size = self.group_size
        in_features = self.in_features
        g_idx_long = g_idx if g_idx.dtype == torch.int64 else g_idx.to(torch.int64)
        contiguous = (
            group_size > 0
            and in_features > 0
            and g_idx_long.numel() == in_features
            and bool(
                torch.equal(
                    g_idx_long,
                    canonical_g_idx(
                        in_features,
                        group_size,
                        device=g_idx_long.device,
                        dtype=g_idx_long.dtype,
                    ),
                )
            )
        )
        value = group_size if contiguous else None
        self._decode_g_idx_key = key
        self._decode_g_idx_group_size = value
        return value

    def _dequantize_weight_cached_248(
        self, num_itr: int = 1, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        qweight, zeros, g_idx_long, scales, decode_dtype = self._prepare_248_decode(dtype)
        return _decode_248_weight(
            qweight,
            zeros,
            g_idx_long,
            scales,
            pack_factor=self.pack_factor,
            wf_unsqueeze_neg_one=self.wf_unsqueeze_neg_one,
            dequant_dtype=self.dequant_dtype,
            maxq=self.maxq,
            in_features=self.in_features,
            decode_dtype=decode_dtype,
            num_itr=num_itr,
            contiguous_group_size=(
                self._decode_248_contiguous_group_stride()
                if num_itr == 1
                else None
            ),
        )

def dequantize_model(model: nn.Module, dtype: Optional[torch.dtype] = None):
    return dequantize_quantized_model(
        model,
        dtype,
        quantized_type=TorchLinear,
        unsupported_backend_message=(
            "Only models loaded using TorchLinear are supported for dequantization. "
            "Please load model using backend=BACKEND.GPTQ_TORCH."
        ),
        decode_weight=lambda module, dtype: module.effective_weight(dtype=dtype),
    )


class TorchQuantEmbeddings(TorchLinear):
    """Quantized embedding layer backed by the Torch GPTQ dequant path."""

    # Embeddings are selected by module role in create_quant_module(), and must
    # not be discovered as a general backend: their forward contract accepts
    # integer token IDs, not hidden states.
    tp_layout = None

    MODEL_FRAME_WEIGHT_SUPPORTED = False
    MODEL_FRAME_WEIGHT_LAYOUT = None
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass for both paths: the whole-table
    # `F.embedding(dequantize_weight())` decode and the row-decode gather once
    # the eager warmup has built `_embedding_row_decode_state()`. A traced
    # forward reads that cached metadata instead of re-keying it with
    # `tensor_cache_key`, whose `is_inference()` is a hard graph break.
    #
    # CUDA keeps ``EAGER``: not re-measured on this CPU-only host.



    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 20, FORMAT.GPTQ_V2: 20, FORMAT.GPTQ_P: 20},
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 16, 32, 64, 128, 256, 512, 1024),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
    )

    # for transformers/optimum tests compat
    QUANT_TYPE = "torch"

    # Row decode reads the packed words that back the requested tokens and
    # writes only those rows; whole-table decode writes and rereads the complete
    # unquantized table. Both crossover points below are measured, not guessed.
    #
    # 1. Table size. For continuous layouts a small table is cheaper to decode
    #    whole: the fixed launch cost of the row gather dominates. Measured FP16
    #    single-token decode on an independent NVIDIA and an AMD ROCm host:
    #    full-table decode is 2.5x faster at a 32 MiB table (68.5 us vs
    #    27.5 us), the paths cross at 64 MiB (70.4 vs 89.3 us), and row decode
    #    is 2.7x faster at 128 MiB. Planar layouts are exempt: whole-table
    #    planar decode materializes the full int32 code table and dense table
    #    (339 MiB transient for a 48 MiB table), while row decode reads only
    #    the requested words (~0.03 MiB) and is faster above a few MiB.
    # 2. Query width. Every extra token adds gather + scratch traffic
    #    proportional to its rows, while whole-table decode is constant. The
    #    measured crossover is relative to the vocabulary, not an absolute
    #    token count: on NVIDIA and ROCm hosts with 64 MiB to 1 GiB tables and
    #    hidden sizes 512-4096, row decode wins up to roughly 1/8 to 1/16 of
    #    the vocabulary. A divisor of 12 sits between the measured crossovers.
    #    On a 65536 x 1024 table, 1025 and 2048 tokens use 14 and 28 MiB with
    #    row decode versus 132 and 136 MiB with whole-table decode, and row
    #    decode is faster at both sizes.
    EMBEDDING_ROW_DECODE_VOCAB_DIVISOR = 12
    EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 64 * 1024 * 1024

    #: Row decode decodes bounded chunks so the transient code/scale tensors
    #: stay proportional to the chunk instead of the whole query. CPU has no
    #: kernel-launch amortization to recover, so the accelerator cutoffs above
    #: do not apply there (#5772). Accelerator chunks bound scratch on large
    #: vocabularies while keeping ordinary prefills in a single launch.
    EMBEDDING_CPU_ROW_DECODE_CHUNK = 8192
    EMBEDDING_GPU_ROW_DECODE_CHUNK = 8192

    #: Dtype the forward returns. A quantized embedding's stored ``scales`` keep
    #: the checkpoint dtype (FP16 for GPTQ), which is not the model's compute
    #: dtype; returning it promoted a BF16 residual stream to FP32 and made a
    #: bf16 ``lm_head`` reject the activations (#5116). Set from the embedding
    #: the module replaced, or from the model dtype on a requantize.
    #:
    #: The value is held by a zero-element non-persistent buffer, not a plain
    #: attribute: ``.to()``/``.float()``/``.half()`` only convert parameters and
    #: buffers, so an attribute kept the pre-cast dtype and the embedding then
    #: fed BF16 activations into the FP32 layers ``model.float()`` produced
    #: (#5394).
    _EMBEDDING_OUTPUT_DTYPE_BUFFER = "_embedding_output_dtype_anchor"

    def set_embedding_output_dtype(self, dtype: Optional[torch.dtype]) -> None:
        """Record the dtype this embedding must return to the residual stream."""

        name = self._EMBEDDING_OUTPUT_DTYPE_BUFFER
        anchor = self._buffers.get(name)
        # Only a module that already ran a forward is frozen; before that
        # (including construction, before ``scales`` exists) any dtype is fine.
        if (dtype is not None and getattr(self, "_forward_dtype_lock", None) is not None
                and dtype != self.embedding_output_dtype()):
            require_no_forward(self, f"change the embedding output dtype to {dtype}")
        if dtype is None:
            # Reset to the scale dtype, which is the historical fallback and
            # keeps following later module casts.
            if anchor is not None:
                self._buffers[name] = torch.zeros(0, dtype=self.scales.dtype)
            return
        if anchor is None:
            self.register_buffer(name, torch.zeros(0, dtype=dtype), persistent=False)
        else:
            self._buffers[name] = anchor.to(dtype)

    def embedding_output_dtype(self) -> torch.dtype:
        """The dtype ``forward`` returns: the recorded one, else the scale dtype."""

        anchor = self._buffers.get(self._EMBEDDING_OUTPUT_DTYPE_BUFFER)
        return anchor.dtype if anchor is not None else self.scales.dtype

    def _embedding_decode_dtype(self, output_dtype: torch.dtype) -> torch.dtype:
        # Preserve the stored scale and round once to the output dtype.
        return torch.promote_types(self._decode_dtype(), output_dtype)

    def dequantize_weight_tiled(
        self,
        *,
        dtype: torch.dtype,
        decode_dtype: torch.dtype,
        chunk_bytes: int = 8 * 1024 * 1024,
    ) -> torch.Tensor:
        """Materialize the dense embedding table in bounded row chunks.

        The row decoder already decodes selected token rows without retaining
        dense state.  Feeding it contiguous row ranges writes the published
        table directly in the requested dtype, so an FP32 decode no longer
        lives beside the full narrowed table.
        """

        qweight = getattr(self, "qweight", None)
        if not isinstance(qweight, torch.Tensor):
            return self.dequantize_weight(dtype=decode_dtype).to(dtype=dtype)
        state = self._embedding_row_decode_state()
        if state is None:
            return self.dequantize_weight(dtype=decode_dtype).to(dtype=dtype)

        rows = int(self.in_features)
        cols = int(self.out_features)
        device = qweight.device
        table = torch.empty((rows, cols), dtype=dtype, device=device)
        if rows == 0 or cols == 0:
            return table
        decode_bytes = max(1, torch.finfo(decode_dtype).bits // 8)
        row_tile = max(1, chunk_bytes // max(1, cols * decode_bytes))
        with torch.no_grad():
            for start in range(0, rows, row_tile):
                stop = min(start + row_tile, rows)
                indices = torch.arange(
                    start, stop, device=device, dtype=torch.int64
                )
                tile = self._dequantize_embedding_row_chunk(
                    indices, state, decode_dtype
                )
                table[start:stop].copy_(tile.to(dtype))
                del tile, indices
        return table

    def _embedding_row_decode_state(self):
        """Keep the group and zero-point metadata used by row decode.

        Accelerators also keep word and shift tables. CPU derives these offsets
        from the queried IDs. Packed-tensor cache keys detect replacement and
        mutation of the checkpoint state.
        """
        if dynamo_is_compiling():
            # `tensor_cache_key` reads `is_inference()`/`_version`/`data_ptr()`,
            # all hard dynamo graph breaks, and publishing the metadata is a
            # state write. The eager warmup built it for this constant
            # checkpoint, so a traced graph reads it; without a warmup it
            # returns None and the forward takes the whole-table
            # `F.embedding` path, which is traceable on its own.
            state = getattr(self, "_embedding_row_state", None)
            return None if state is None else state[1]
        key = (
            tensor_cache_key(self.qweight),
            tensor_cache_key(self.g_idx),
            tensor_cache_key(self.qzeros),
            self.bits,
            self.planar,
            self.pack_dtype,
        )
        state = getattr(self, "_embedding_row_state", None)
        if state is not None and state[0] == key:
            return state[1]

        device = self.qweight.device
        if self.g_idx.numel() != self.in_features:
            return None

        word_rows = None
        shifts = None
        if device.type != "cpu" and not self.planar:
            tokens = torch.arange(self.in_features, device=device, dtype=torch.int32)
            if self.bits in (2, 4, 8):
                # One storage word holds `pack_factor` consecutive codes, so the
                # word row and the intra-word shift follow the actual
                # `pack_dtype_bits` (8/16/32/64), not a fixed 32-bit width.
                word_rows = torch.div(
                    tokens, self.pack_factor, rounding_mode="floor"
                ).to(torch.int32)
                shifts = (tokens.remainder(self.pack_factor) * self.bits).to(torch.int32)
            else:
                # Continuous 3-bit GPTQ packs 32 codes into three 32-bit words;
                # `_validate()` admits this layout only for torch.int32 storage.
                word_rows = (torch.div(tokens, 32, rounding_mode="floor") * 3).to(torch.int32)

        groups = self.g_idx.to(device=device, dtype=torch.int32)
        num_groups = self.scales.shape[0]
        if int(groups.min()) < -num_groups or int(groups.max()) >= num_groups:
            return None
        if int(groups.min()) < 0:
            groups = torch.where(groups < 0, groups + num_groups, groups)
        groups = groups.to(torch.int32)

        metadata = {
            "word_rows": word_rows,
            "shifts": shifts,
            "groups": groups,
            "zeros": self._embedding_zero_points(),
        }
        self._embedding_row_state = (key, metadata)
        return metadata

    def _embedding_zero_points(self) -> torch.Tensor:
        """Decode the zero-point table once; it is permitted packed metadata.

        Kept apart from ``_zeros_cache`` (the streaming/GEMV layout) so a
        model that alternates between row decode and whole-table decode does
        not invalidate either decoding.
        """
        key = (tensor_cache_key(self.qzeros), self.scales.shape, self.bits, self.planar)
        if self._embedding_zeros is not None and self._embedding_zeros_key == key:
            return self._embedding_zeros
        self._embedding_zeros = self.unpack_zero_points()
        self._embedding_zeros_key = key
        return self._embedding_zeros

    def _embedding_row_codes(self, rows: torch.Tensor, state) -> torch.Tensor:
        """Decode packed codes for `rows` only, keeping `qweight` untouched."""
        qweight = self.qweight

        if self.planar:
            return planar_decode_rows(qweight, rows, self.bits)

        packed_rows = state["word_rows"]
        if self.bits in (2, 4, 8):
            if packed_rows is None:
                # These widths divide the storage word into a power-of-two
                # number of consecutive codes.
                word_rows = rows >> (self.pack_factor.bit_length() - 1)
                shifts = (rows & (self.pack_factor - 1)) * self.bits
            else:
                word_rows = packed_rows.index_select(0, rows)
                shifts = state["shifts"].index_select(0, rows)
            words = qweight.index_select(0, word_rows)
            codes = torch.bitwise_and(words >> shifts.view(-1, 1), self.maxq)
            return codes.to(self.dequant_dtype)

        # Continuous 3-bit: 32 codes per 3-word block in the 10-1-10-1-10
        # layout, so a handful of codes straddle two words. Only the requested
        # rows are read; the neighbouring word is fetched per row.
        word_rows = (rows >> 5) * 3 if packed_rows is None else packed_rows.index_select(0, rows)
        base = qweight.index_select(0, word_rows)
        word1 = qweight.index_select(0, word_rows + 1)
        word2 = qweight.index_select(0, word_rows + 2)
        idx = rows.remainder(32).view(-1, 1)
        codes = (base >> (idx * 3)) & 0x7
        codes = torch.where(idx == 10, ((base >> 30) & 0x3) | ((word1 & 0x1) << 2), codes)
        codes = torch.where((idx >= 11) & (idx <= 20), (word1 >> (1 + (idx - 11) * 3)) & 0x7, codes)
        codes = torch.where(idx == 21, ((word1 >> 31) & 0x1) | ((word2 & 0x3) << 1), codes)
        codes = torch.where(idx >= 22, (word2 >> (2 + (idx - 22) * 3)) & 0x7, codes)
        return codes.to(self.dequant_dtype)

    def _dequantize_embedding_rows(
        self, input_ids: torch.Tensor, decode_dtype: torch.dtype
    ) -> torch.Tensor:
        """Dequantize only the requested embedding rows.

        The result is transient scratch for this forward: only the packed
        `qweight`/`qzeros`/`scales`/`g_idx` metadata persists afterwards.
        CPU and accelerator queries are decoded in bounded chunks so the
        intermediate code and scale tensors stay proportional to the chunk,
        not the whole query.
        """
        self._init_wf_unsqueeze_buffers()
        state = self._embedding_row_decode_state()
        rows = input_ids.reshape(-1).to(device=self.qweight.device)
        is_cpu = self.qweight.device.type == "cpu"
        chunk = int(
            self.EMBEDDING_CPU_ROW_DECODE_CHUNK
            if is_cpu
            else self.EMBEDDING_GPU_ROW_DECODE_CHUNK
        )
        decode_chunk = self._dequantize_embedding_row_chunk
        if is_cpu and chunk > 0 and rows.numel() >= 1024 and not dynamo_is_compiling():
            # Repeated prefill tokens can reference the same packed row
            # hundreds of times. Keep the dynamic unique shape out of traces.
            decode_chunk = self._dequantize_cpu_embedding_row_chunk
        if chunk <= 0 or rows.numel() <= chunk:
            return decode_chunk(rows, state, decode_dtype)
        result = torch.empty(
            rows.numel(), self.out_features, dtype=decode_dtype, device=rows.device
        )
        for start in range(0, rows.numel(), chunk):
            stop = min(start + chunk, rows.numel())
            result[start:stop] = decode_chunk(rows[start:stop], state, decode_dtype)
        return result

    def _dequantize_cpu_embedding_row_chunk(self, rows, state, decode_dtype):
        unique, inverse = torch.unique(rows, return_inverse=True)
        if unique.numel() * 4 > rows.numel() * 3:
            return self._dequantize_embedding_row_chunk(rows, state, decode_dtype)
        decoded = self._dequantize_embedding_row_chunk(unique, state, decode_dtype)
        return decoded.index_select(0, inverse)

    def _dequantize_embedding_row_chunk(self, rows, state, decode_dtype):
        """Decode one bounded batch of packed embedding rows."""
        if rows.dtype == torch.int64 and rows.is_cuda:
            # CUDA ``index_select`` narrows int64 indices to int32 in its
            # small-index path. Gather the group table first so the original
            # token IDs are bounds-checked before any packed lookup reads them.
            groups = torch.gather(state["groups"], 0, rows)
        else:
            groups = state["groups"].index_select(0, rows)
        codes = self._embedding_row_codes(rows, state)
        scales = self.scales.index_select(0, groups)
        zeros = state["zeros"].index_select(0, groups)
        # The row gather multiplies in the scale dtype too; a half scale that
        # overflows must decode wide exactly like the whole-table path (#5606).
        if decode_dtype != self.scales.dtype:
            return scales.to(decode_dtype) * (codes.to(decode_dtype) - zeros.to(decode_dtype))
        return scales * (codes - zeros)

    def _embedding_row_decode_eligible(self, input_ids: torch.Tensor) -> bool:
        """Cheap gate for row decode; CPU and accelerator policies differ.

        The accelerator gate amortizes kernel-launch cost with a measured
        table-size minimum for continuous layouts and keeps row decode to
        queries small relative to the vocabulary. Planar layouts skip the
        table-size minimum because whole-table planar decode materializes the
        full int32 code table and dense table, while row decode reads only the
        requested packed words and keeps transient scratch bounded. The query
        gate is not an absolute token cap: the measured full-table crossover
        scales with the vocabulary size. CPU gathers only the queried rows, so
        it uses row decode whenever the query is no wider than the table;
        whole-table decode is reserved for queries with more lookups than
        vocabulary rows, where it decodes each row once instead of repeatedly
        (#5772).
        """
        if self.training or self.qweight is None:
            return False
        if input_ids.dtype not in (torch.int32, torch.int64):
            return False
        if input_ids.device != self.qweight.device:
            return False
        if self.qweight.device.type == "cpu":
            return input_ids.numel() <= self.in_features
        if (
            not self.planar
            and self.in_features * self.out_features * self.scales.element_size()
            < self.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES
        ):
            return False
        return (
            input_ids.numel() * self.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR
            <= self.in_features
        )

    def _validate_embedding_input_ids(self, input_ids: torch.Tensor) -> None:
        """Reject token IDs outside ``[0, in_features)`` before indexing.

        CUDA ``index_select`` narrows int64 indices to int32 in its small-index
        path, so an ID such as ``2**32`` would otherwise alias a valid row.
        Eager CUDA normally bounds-checks int64 IDs through ``torch.gather``.
        A zero-width table has no column to gather, so it uses the async
        assertion shared with compiled forwards.
        """
        if input_ids.dtype not in (torch.int32, torch.int64):
            return
        invalid = (input_ids < 0) | (input_ids >= self.in_features)
        if input_ids.is_cuda or dynamo_is_compiling():
            # `_check_tensor_all` reads a scalar and breaks the graph; the
            # async assert stays in the compiled graph.
            torch._assert_async(invalid.logical_not().all(), "index out of range in self")
        elif bool(invalid.any()):
            raise IndexError("index out of range in self")

    def forward(self, input_ids: torch.Tensor):
        output_dtype = self.embedding_output_dtype()
        if input_ids.numel() == 0:
            return torch.empty(
                (*input_ids.shape, self.out_features),
                dtype=output_dtype,
                device=self.scales.device,
            )
        # Eager CUDA normally checks bounds during indexing. An empty table
        # width can skip those checks, so validate IDs explicitly in that case
        # and in compiled forwards.
        if not input_ids.is_cuda or self.out_features == 0 or dynamo_is_compiling():
            self._validate_embedding_input_ids(input_ids)
        decode_dtype = self._embedding_decode_dtype(output_dtype)
        if (
            self._embedding_row_decode_eligible(input_ids)
            and self._embedding_row_decode_state() is not None
        ):
            rows = self._dequantize_embedding_rows(input_ids, decode_dtype)
            return rows.to(output_dtype).reshape(*input_ids.shape, self.out_features)
        weight = self.dequantize_weight(dtype=decode_dtype)
        if input_ids.dtype == torch.int64 and input_ids.is_cuda and weight.shape[1] != 0:
            # ``F.embedding`` reaches ``index_select``, which narrows int64
            # indices to int32 on CUDA. Gather one column first so the
            # original IDs are bounds-checked without a host sync.
            torch.gather(weight[:, 0], 0, input_ids.reshape(-1))
        return F.embedding(input_ids, weight).to(output_dtype)


__all__ = ["TorchLinear", "TorchQuantEmbeddings", "dequantize_model"]
