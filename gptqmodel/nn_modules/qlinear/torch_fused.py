# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


from typing import Optional

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...looper.linear_mode import LinearMode
from ...models._const import DEVICE, PLATFORM, normalize_device
from ...nn_modules.qlinear import (
    PackableQuantLinear,
    detach_cpu_operand,
)
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.torch import TORCH_HAS_FUSED_OPS, dynamo_is_compiling
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._cpu_int4pack_layout import (
    bounded_checkpoint_gptq_weight,
    int4pack_decode_dtype,
    runtime_int4pack_dense_weight,
)
from ._dequantize_model import dequantize_quantized_model
from ._fused_train_state import (
    bind_runtime_qzeros,
    capture_fused_train_state,
    empty_fused_linear_output,
    ensure_cpu_inference_layout,
    finalize_fused_train_state,
    fused_autograd_needs_dense,
    fused_autograd_requires_dense,
    refinalize_fused_state_after_apply,
    refresh_runtime_zero_offsets,
    restore_fused_train_state,
)
from ._numerics import (
    cpu_matmul_preserve_dtype,
    fp32_bias_operand,
    linear_wide_bias,
    matmul_fp32_reduce,
    needs_wide_bias_epilogue,
)
from ._runtime_cache import build_group_ret_idx, tensor_cache_key


log = setup_logger()

# ``aten::_weight_int4pack_mm_for_cpu`` accepts only these group sizes. A
# per-channel checkpoint (``group_size == -1``) is packed as one group per
# input row, so its resolved group size is ``in_features``. Declaring -1/16 as
# supported without this check let AUTO select this kernel on CPU for a
# checkpoint whose first forward then raised inside the aten op.
CPU_INT4PACK_GROUP_SIZES = (32, 64, 128, 256)
# ``aten::_convert_weight_to_int4pack_for_cpu`` requires the packed row width
# to be a multiple of 16.  The XPU path packs the same logical layout with a
# nibble pack factor of 8, so it keeps the smaller declaration and the CPU
# contract is checked separately.
CPU_INT4PACK_OUT_FEATURES_DIVISIBLE_BY = 16


def _validate_cpu_int4pack_out_features(
    cls,
    *,
    out_features: Optional[int],
    device: Optional[DEVICE | torch.device],
):
    """Reject a CPU output width the packed int4 kernel cannot consume."""
    if device is None or normalize_device(device) != DEVICE.CPU:
        return True, None
    if out_features is None or out_features % CPU_INT4PACK_OUT_FEATURES_DIVISIBLE_BY == 0:
        return True, None
    return False, NotImplementedError(
        f"{cls}: CPU int4pack requires out_features to be divisible by "
        f"{CPU_INT4PACK_OUT_FEATURES_DIVISIBLE_BY}: actual out_features = "
        f"`{out_features}`. Select `backend=\"gptq_torch\"` for this "
        "checkpoint on CPU."
    )


def _validate_cpu_int4pack_group_size(
    cls,
    *,
    group_size: int,
    in_features: Optional[int],
    device: Optional[DEVICE | torch.device],
):
    """Reject a CPU group size the packed int4 kernel cannot consume.

    XPU keeps the declared -1/16 support: its fused op is a different kernel
    with a different contract.
    """
    if device is None or normalize_device(device) != DEVICE.CPU:
        return True, None
    if group_size == -1:
        if in_features is None:
            # The model-wide selector runs before a module's in_features is
            # known. Per-module selection re-validates with the resolved size,
            # so defer the decision instead of rejecting every per-channel
            # checkpoint here.
            return True, None
        resolved = in_features
    else:
        resolved = group_size
    if (
        getattr(cls, "CPU_INT4PACK_REQUIRES_DIVISIBLE_IN_FEATURES", True)
        and in_features is not None
        and in_features % resolved
    ):
        return False, NotImplementedError(
            f"{cls}: CPU int4pack requires in_features to be divisible by the "
            f"resolved group_size: actual in_features = `{in_features}`, "
            f"resolved group_size = `{resolved}`. Select "
            "`backend=\"gptq_torch\"` for this checkpoint on CPU."
        )
    if resolved in CPU_INT4PACK_GROUP_SIZES:
        return True, None
    return False, NotImplementedError(
        f"{cls}: CPU int4pack only supports group_size "
        f"{list(CPU_INT4PACK_GROUP_SIZES)}, or a per-channel group equal to "
        f"in_features: resolved group_size = `{resolved}`. Select "
        "`backend=\"gptq_torch\"` for this checkpoint on CPU."
    )


# TODO: CPU works, not yet working for cuda fused int4 ops
def pack_scales_and_zeros(scales, zeros):
    assert scales.shape == zeros.shape
    # assert scales.dtype == torch.bfloat16
    # assert zeros.dtype == torch.bfloat16
    return (
        torch.cat(
            [
                scales.reshape(scales.size(0), scales.size(1), 1),
                zeros.reshape(zeros.size(0), zeros.size(1), 1),
            ],
            2,
        )
        .contiguous()
    )


def _int4pack_output_dtype(x, out_dtype):
    """The dtype a caller expects back: the requested one, else the input's."""

    return x.dtype if out_dtype is None else out_dtype


def _fused_bias_epilogue(
    out: torch.Tensor,
    bias: torch.Tensor,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Add the stored bias to a fused product with one output rounding.

    Biased half-precision CPU products arrive as an FP32 plane; XPU products
    arrive in the activation dtype. Adding the bias on the wide plane in place
    keeps the previous FP32 (or FP64-bias) promotion and single output cast
    without keeping a second full-width sum plane alive.
    """

    wide_bias = fp32_bias_operand(bias, out.device)
    if wide_bias.dtype == torch.float64:
        # An FP64 bias promotes the sum. Widening the product directly is exact
        # for half and FP32 operands and avoids an intermediate FP32 plane.
        if out.dtype != torch.float64:
            out = out.to(torch.float64)
    elif out.dtype not in (torch.float32, torch.float64):
        out = out.float()
    out.add_(wide_bias)
    return out if out.dtype == target_dtype else out.to(target_dtype)


@torch.library.custom_op(
    "gptqmodel::int4pack_mm_cast",
    mutates_args=(),
    device_types="cpu",
)
def _int4pack_mm_cast_op(
    x: torch.Tensor,
    qweight: torch.Tensor,
    group_size: int,
    scales_and_zeros: torch.Tensor,
    compute_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """The casting int4pack product as one opaque, fake-able custom op.

    This used to run through a ``torch.compiler.disable``d Python helper, so
    dynamo stopped there and every BF16 or biased FP16 CPU layer paid a graph
    break per quantized linear (#5110). As a custom op it keeps the same eager
    math (cast the operands, call ``_weight_int4pack_mm_for_cpu``, cast the
    result) while giving dynamo a schema and a FakeTensor implementation, so
    the casts and the extern GEMM lift into one inductor node. The casts live
    *inside* the op, so inductor never has to lower the extern GEMM on a
    separate graph-computed Pointwise layout (#4068).
    """

    x_compute = x.to(compute_dtype)
    if not x_compute.is_contiguous():
        # ``Tensor.to(dtype)`` preserves non-dense strides (for example a
        # transposed view), and the native CPU op rejects them. Normalize
        # inside the custom op as well so a direct caller is safe (#5770).
        x_compute = x_compute.contiguous()
    scales_compute = scales_and_zeros.to(compute_dtype)
    if not scales_compute.is_contiguous():
        scales_compute = scales_compute.contiguous()
    out = torch.ops.aten._weight_int4pack_mm_for_cpu(
        x_compute, qweight, group_size, scales_compute
    )
    # Release the widened operands before the output cast so the cast does not
    # overlap their full-size allocation.
    del x_compute, scales_compute
    return out.to(output_dtype)


@_int4pack_mm_cast_op.register_fake
def _(
    x: torch.Tensor,
    qweight: torch.Tensor,
    group_size: int,
    scales_and_zeros: torch.Tensor,
    compute_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    # ``_weight_int4pack_mm_for_cpu`` returns ``[rows, out_features]``; the
    # packed ``qweight`` carries ``out_features`` on its first axis.
    return torch.empty(
        (x.shape[0], qweight.shape[0]), dtype=output_dtype, device=x.device
    )


def _cpu_int4pack_mm(x, qweight, group_size, scales_and_zeros, out_dtype=None):
    """Run int4pack with FP32 operands without expanding stored weights.

    FP32 and BF16 inputs, and FP16 inputs whose caller requests an FP32
    product, accumulate in FP32. ``out_dtype`` lets a biased layer keep that
    product until the bias has been added, so the epilogue rounds once instead
    of overflowing or rounding the pre-bias sum.

    When the operands already carry the compute dtype there is no cast to
    fuse, the extern op receives real graph inputs, and inductor lowers it
    directly (measured on torch 2.16.0.dev CPU). The casting case goes through
    :func:`_int4pack_mm_cast_op`, a custom op, so it traces as well (#5110).
    """
    if not x.is_contiguous():
        # Row-gap views such as ``x[:, 1, :]`` and column strides such as
        # ``x[:, ::2]`` are accepted by the Python wrappers, but the native
        # CPU op requires a contiguous activation. Normalize at this shared
        # boundary so ATen/Fused GPTQ and AWQ callers all get the same
        # contract; a contiguous input passes through without an allocation.
        x = x.contiguous()
    if out_dtype == torch.float32:
        # A biased half-precision layer adds the stored bias to an FP32
        # product, so the wide output is part of the epilogue contract.
        compute_dtype = torch.float32
    elif x.dtype is scales_and_zeros.dtype:
        # The ATen CPU op accepts BF16 operands directly and accumulates them
        # in FP32. Widening BF16 activations (and metadata) to FP32 here sent
        # the call to the scalar FP32 kernel, which is two orders of magnitude
        # slower on an AVX512-BF16 host. The values are unchanged: a BF16
        # input widened to FP32 is exact and both kernels accumulate in FP32.
        compute_dtype = x.dtype
    elif x.dtype in (torch.float32, torch.bfloat16):
        compute_dtype = torch.float32
    else:
        compute_dtype = scales_and_zeros.dtype
    if x.dtype is compute_dtype and scales_and_zeros.dtype is compute_dtype:
        out = torch.ops.aten._weight_int4pack_mm_for_cpu(
            x, qweight, group_size, scales_and_zeros
        )
        return out if out_dtype is None else out.to(out_dtype)
    return _int4pack_mm_cast_op(
        x,
        qweight,
        group_size,
        scales_and_zeros,
        compute_dtype,
        _int4pack_output_dtype(x, out_dtype),
    )


def _cpu_int4pack_mm_cast(
    x,
    qweight,
    group_size,
    scales_and_zeros,
    compute_dtype,
    out_dtype,
):
    """Compatibility wrapper for the old casting-helper name.

    The casting product is a traceable custom op now
    (:func:`_int4pack_mm_cast_op`), so a caller that resolved this name keeps
    working and no longer breaks the graph.
    """

    return _int4pack_mm_cast_op(
        x,
        qweight,
        group_size,
        scales_and_zeros,
        compute_dtype,
        _int4pack_output_dtype(x, out_dtype),
    )


class Int4PackedOp(torch.nn.Module):
    def __init__(self, qweight_uint8, scales_and_zeros, group_size, out_dtype=None):
        super().__init__()
        self.register_buffer("qweight_uint8", qweight_uint8, persistent=False)
        self.register_buffer("scales_and_zeros", scales_and_zeros, persistent=False)
        self.group_size = group_size
        self.out_dtype = out_dtype

    def forward(self, x):
        return _cpu_int4pack_mm(
            x,
            self.qweight_uint8,
            self.group_size,
            self.scales_and_zeros,
            out_dtype=self.out_dtype,
        )


class TorchFusedLinear(PackableQuantLinear):



    # CPU, torch 2.11.0+cu130: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all reach it for every dtype/bias combination,
    # including BF16 (the CPU AUTO dtype for this kernel) and biased FP16.
    # Three things used to break dynamo: the `_cpu_transform_lock` RLock around
    # the one-time packed-buffer rewrite (now skipped while tracing; the eager
    # warmup builds the layout), `_refresh_fused_op`'s `tensor_cache_key`, and
    # a `torch.compiler.disable`d casting helper for the BF16/biased cases.
    # The casting product is now a custom op with a FakeTensor impl
    # (`_int4pack_mm_cast_op`), so #4068 no longer forces those layers eager
    # (#5110).
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH_FUSED,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 50, FORMAT.GPTQ_V2: 50},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.CPU, DEVICE.XPU),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float32, torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
    )

    # for transformers/optimum tests compat
    QUANT_TYPE = "torch_fused"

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
        **kwargs,
    ):
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_TORCH_FUSED),
            adapter=adapter,
            register_buffers=register_buffers,
            enable_wf_unsqueeze=kwargs.pop("enable_wf_unsqueeze", True),
            **kwargs)

        self.linear_mode = None # either train or inference
        self.dequant_dtype = torch.int16 if self.bits == 8 else torch.int8

    @classmethod
    def _validate(
        cls,
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = False,
        pack_dtype: torch.dtype = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        in_features: int = None,
        out_features: int = None,
        device: Optional[DEVICE | torch.device] = None,
        trainable: Optional[bool] = None,
        adapter: Optional[Adapter] = None,
    ):
        ok, err = super()._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )
        if not ok:
            return ok, err
        ok, err = _validate_cpu_int4pack_group_size(
            cls, group_size=group_size, in_features=in_features, device=device
        )
        if not ok:
            return ok, err
        return _validate_cpu_int4pack_out_features(
            cls, out_features=out_features, device=device
        )

    def post_init(self):
        super().post_init()
        self.optimize()

    # The CPU ATen int4pack permutation has a verified inverse, so the
    # checkpoint qweight is rebuilt on save instead of kept resident.
    _FUSED_TRAIN_STATE_REBUILD = "gptq"

    def _fused_train_state_names(self):
        """Checkpoint operands the current fused transform rewrites.

        ``transform_cpu`` keeps ``scales`` in the checkpoint dtype and layout,
        so the live buffer is the checkpoint tensor and a snapshot clone would
        only be a byte-identical second copy. The XPU transform narrows
        ``scales`` in place, so it still needs the snapshot.
        """

        if getattr(self, "qweight", None) is not None and self.qweight.device.type == "cpu":
            return ("qweight", "qzeros")
        return ("qweight", "qzeros", "scales")

    def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
        if self.optimized:
            return

        super().optimize(backend=backend, mode=mode, fullgraph=fullgraph)

    def clear_weight_cache(self) -> None:
        """Drop derived state that depends on the loaded packed buffers.

        ``ret_idx`` is indexing metadata, not a packed weight, but it is only
        valid for the ``g_idx`` it was built from. ``load_state_dict`` copies
        into the existing buffers, so neither the object identity nor the
        version of ``g_idx`` is guaranteed to change; the base class calls this
        hook on load and on device/dtype moves instead.

        Once transformed, the fused op also owns a ``scales_and_zeros`` tensor
        derived from the checkpoint's scales and zero points. A state-dict load
        copies those buffers in place, leaving that derived tensor stale. The
        packed ``qweight`` stays valid, so ``linear_mode`` is preserved and the
        op is simply rebuilt from the current packed weight and metadata; no
        dense weight is created.

        The checkpoint snapshot is deliberately *not* restored here. This hook
        also runs for moves and explicit cache clears, where the caller expects
        the live packed buffers to stay authoritative. Restoring the snapshot
        would overwrite uncommitted metadata changes and put the checkpoint
        layout back into the inference kernel. Only an explicit checkpoint load,
        export, or training resume restores it.
        """
        self.ret_idx = None
        self._ret_idx_key = None
        self._ret_idx_identity = None
        self._fused_state_key = None
        self._refresh_fused_op()

    def _refresh_fused_op(self) -> None:
        """Rebuild the packed fused op after its source buffers changed."""
        if getattr(self, "linear_mode", None) != LinearMode.INFERENCE:
            return
        qweight = getattr(self, "qweight", None)
        scales = getattr(self, "scales", None)
        qzeros = getattr(self, "qzeros", None)
        if qweight is None or scales is None or qzeros is None:
            return
        if qweight.device.type != "cpu":
            # The xpu path reads ``scales``/``qzeros`` directly; nothing derived.
            return
        key = tuple(tensor_cache_key(tensor) for tensor in (qweight, scales, qzeros))
        if getattr(self, "_fused_state_key", None) == key:
            return
        # Preserve the original compute precision, but do not narrow source
        # metadata replaced by a load, move, or mutation at a wider dtype.
        current = getattr(self, "scales_and_zeros", None)
        dtype = current.dtype if isinstance(current, torch.Tensor) else scales.dtype
        dtype = torch.promote_types(dtype, torch.promote_types(scales.dtype, qzeros.dtype))
        scale_key = tensor_cache_key(scales)
        recomputed = None
        if (
            scale_key != getattr(self, "_fused_scale_key", None)
            and tensor_cache_key(qzeros) == getattr(self, "_fused_zero_key", None)
        ):
            # Only ``scales`` changed. The live ``qzeros`` are affine offsets
            # derived from the previous scale, so rebuild them from the
            # checkpoint zero codes instead of republishing the stale pair
            # (#5372). A replaced or edited ``qzeros`` is an explicit offset
            # and keeps the historical meaning.
            recomputed = refresh_runtime_zero_offsets(self, bits=self.bits, dtype=dtype)
            if recomputed is not None:
                qzeros = recomputed
        self.scales_and_zeros = pack_scales_and_zeros(scales.to(dtype), qzeros.to(dtype))
        # ``qzeros`` is byte-identical to the packed metadata's zero column.
        # Keep it as a view instead of a second allocation, then key the cache
        # on the view that is actually installed.
        if bind_runtime_qzeros(self):
            key = tuple(tensor_cache_key(tensor) for tensor in (qweight, scales, self.qzeros))
        elif recomputed is not None:
            self.qzeros = qzeros
        self.torch_fused_op = Int4PackedOp(
            self.qweight, self.scales_and_zeros, self.group_size
        ).eval()
        self._fused_state_key = key
        self._fused_scale_key = scale_key
        self._fused_zero_key = tensor_cache_key(self.qzeros)

    def _apply(self, fn, recurse: bool = True):
        """Re-finalize the checkpoint layout after a device move.

        The runtime int4pack layout is device-specific, so a cross-device move
        restores the checkpoint snapshot and the next forward transforms for
        the new device. Weight dtypes are frozen after the first forward
        (contracts/kernel/forward-dtype.md).
        """

        scales = getattr(self, "scales", None)
        transformed = self.linear_mode == LinearMode.INFERENCE and isinstance(scales, torch.Tensor)
        device = scales.device if transformed else None
        result = super()._apply(fn, recurse=recurse)
        refinalize_fused_state_after_apply(self, device)
        return result

    def _build_ret_idx(self) -> torch.Tensor:
        if dynamo_is_compiling():
            # `tensor_cache_key` (`is_inference`/`_version`/`data_ptr`) is a
            # hard dynamo graph break and publishing ``ret_idx`` is a state
            # write a graph must not perform. The eager warmup built it for
            # this constant ``g_idx``, so a traced graph reads it (and only
            # derives it inline if the cache is still empty).
            existing = getattr(self, "ret_idx", None)
            if isinstance(existing, torch.Tensor) and existing.numel() == self.g_idx.shape[0]:
                return existing
            return build_group_ret_idx(self.g_idx)

        key = tensor_cache_key(self.g_idx)
        existing = getattr(self, "ret_idx", None)
        total = self.g_idx.shape[0]
        if (
            isinstance(existing, torch.Tensor)
            and existing.numel() == total
            and getattr(self, "_ret_idx_key", None) == key
        ):
            return existing

        ret_idx = build_group_ret_idx(self.g_idx)
        self.ret_idx = ret_idx
        # The permutation changed, so any cached identity verdict for the
        # previous ``g_idx`` is stale. Callers may rebuild ``ret_idx``
        # explicitly before the next forward; the base class recomputes the
        # verdict from the new key.
        self._ret_idx_identity = None
        self._ret_idx_key = key
        return ret_idx

    def train(self, mode: bool = True):
        old_train = self.training
        if mode == old_train:
            return self

        from ...utils.model import convert_gptq_v1_to_v2_format_module

        if mode and self.linear_mode == LinearMode.INFERENCE:
            restore_fused_train_state(self)
            self.linear_mode = None
            self.torch_fused_op = None
            self.scales_and_zeros = None
        elif not mode and self.linear_mode == LinearMode.TRAIN:
            # The dense-dequant path holds no derived state, so clearing the
            # latch lets the next forward choose the fused layout again. A
            # forward taken in training mode must not pin the module to dense
            # dequantization after a later `eval()` (#4907).
            self.linear_mode = None

        if (KERNEL_FEATURE.TRAINING_USE_TORCH_KERNEL in self.SUPPORTS):
            # training starts
            if mode:
                # one time clone v1 qzeros and save both v1 and v2 qzeros in memory
                if self.qzero_format() == 1:
                    if not hasattr(self, "qzeros_data_v1"):
                        self.qzeros_data_v1 = self.qzeros.data.clone()
                        convert_gptq_v1_to_v2_format_module(self)
                        self.qzeros_data_v2 = self.qzeros.data
                    else:
                        self.qzeros.data = self.qzeros_data_v2
                        self.qzero_format(format=2)

            # training switching to inference/eval
            else:
                if hasattr(self, "qzeros_data_v1"):
                    # switch qzero back to v1 for inference/eval
                    self.qzeros.data = self.qzeros_data_v1
                    self.qzero_format(format=1)

        return super().train(mode=mode)

    def transform_xpu(self, dtype):
        self.scales = self.scales.to(dtype).contiguous()
        # Unpack qzeros
        zeros = torch.bitwise_right_shift(
            torch.unsqueeze(self.qzeros, 2).expand(-1, -1, self.pack_factor),
            self.wf_unsqueeze_zero  # self.wf.unsqueeze(0),
        ).to(self.dequant_dtype)
        zeros = torch.bitwise_and(zeros, self.maxq).reshape(zeros.shape[0], -1)
        # Unpack and reorder qweight
        weight = torch.bitwise_and(
            torch.bitwise_right_shift(
                torch.unsqueeze(self.qweight, 1).expand(-1, self.pack_factor, -1),
                self.wf_unsqueeze_neg_one  # self.wf.unsqueeze(-1)
            ).to(self.dequant_dtype),
            self.maxq
        )
        ret_idx = self._build_ret_idx()
        weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2]).index_select(0, ret_idx).t()
        # Pack qweight
        packed = torch.zeros(weight.shape[0], weight.shape[1] // self.pack_factor, dtype=torch.int32, device=weight.device)
        for col in range(weight.shape[1] // self.pack_factor):
            for i in range(self.pack_factor):
                packed_col = weight[:, col * self.pack_factor + i].to(torch.int32)
                packed[:, col] |= packed_col << (i * self.bits)

        self.qweight = packed.contiguous()
        self.qzeros = zeros.contiguous()

    def transform_cpu(self, dtype, do_scales_and_zeros: bool = True):
        if do_scales_and_zeros:
            # The CPU op consumes affine offsets, not GPTQ integer zero codes.
            # Import here because torch_aten_kernel also imports the fused op.
            from .torch_aten_kernel import _cpu_int4pack_scale_dtype, _cpu_int4pack_zero_offsets

            zero_codes = torch.bitwise_right_shift(
                torch.unsqueeze(self.qzeros, 2).expand(-1, -1, self.pack_factor),
                self.wf_unsqueeze_zero,
            ).to(torch.uint8)
            zero_codes = torch.bitwise_and(zero_codes, self.maxq).reshape(self.scales.shape)
            compute_dtype = _cpu_int4pack_scale_dtype(
                self.scales,
                zero_codes,
                self.bits,
                dtype,
                wide_bias=needs_wide_bias_epilogue(self.bias, dtype),
            )
        else:
            compute_dtype = dtype
        # ``compute_scales`` is the packed runtime metadata; ``self.scales``
        # keeps the checkpoint dtype so a later forward or save cannot persist
        # a narrowed scale (issue #4178).
        compute_scales = self.scales.to(compute_dtype).contiguous()
        # Unpack and reorder qweight
        weight = torch.bitwise_and(
            torch.bitwise_right_shift(
                torch.unsqueeze(self.qweight, 1).expand(-1, self.pack_factor, -1),
                self.wf_unsqueeze_neg_one  # self.wf.unsqueeze(-1)
            ).to(self.dequant_dtype),
            self.maxq
        )
        ret_idx = self._build_ret_idx()
        weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2]).index_select(0, ret_idx).t()
        self.qweight = torch.ops.aten._convert_weight_to_int4pack_for_cpu(weight.int(), 1).contiguous()

        if do_scales_and_zeros:
            # Keep the checkpoint zero codes: the affine offsets installed
            # below are derived from ``scales`` and must be rebuilt if the
            # caller changes them (#5372).
            self._cpu_zero_codes = zero_codes
            self.qzeros = _cpu_int4pack_zero_offsets(zero_codes, compute_scales, self.bits).to(compute_dtype).contiguous()
            self.scales_and_zeros = pack_scales_and_zeros(compute_scales, self.qzeros)
            bind_runtime_qzeros(self)
        self._cpu_transform_dtype = dtype
        # ``qweight`` now holds int4pack words: drop the checkpoint clone if
        # the inverse reproduces exactly the bytes captured before the pack.
        finalize_fused_train_state(self)
        # ``scales`` keeps the checkpoint dtype and ``g_idx`` is still the
        # loader's tensor, so both stay views of the shard's ``safetensors``
        # mapping; either one alone pins every page the loader touched (#4785).
        # Detach them now that the runtime layout is built; values, dtype and
        # order are unchanged.
        self.scales = detach_cpu_operand(self.scales)
        self.g_idx = detach_cpu_operand(getattr(self, "g_idx", None))
        # Record the inputs the installed affine offsets were derived from so a
        # later scale-only change can rebuild them (#5372).
        self._fused_scale_key = tensor_cache_key(self.scales)
        self._fused_zero_key = tensor_cache_key(self.qzeros)

    def transform(self, dtype, device):
        if device == "xpu":
            self.transform_xpu(dtype)
        elif device == "cpu":
            self.transform_cpu(dtype)
        else:
            raise NotImplementedError

    def _dense_weight_for_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Checkpoint-layout dense weight for a call that cannot use the fused op."""
        num_itr = self.g_idx.shape[0] // x.shape[-1]
        # Decode in a dtype that holds every stored weight; a half-precision
        # scale would otherwise overflow before the caller widens it (#5577).
        dtype = int4pack_decode_dtype(self, x.dtype)
        if getattr(self, "_cpu_transformed", False):
            return self.dequantize_weight(num_itr=num_itr, dtype=dtype)
        bounded = bounded_checkpoint_gptq_weight(
            self, num_itr=num_itr, dtype=dtype
        )
        if bounded is not None:
            return bounded
        return self.dequantize_weight(num_itr=num_itr, dtype=dtype)

    def _runtime_dense_weight(
        self,
        activation_dtype: torch.dtype | None = None,
        *,
        use_zero_codes: bool = False,
    ) -> torch.Tensor:
        """Decode the live CPU int4pack layout to a dense ``[in, out]`` weight."""
        return runtime_int4pack_dense_weight(
            self,
            activation_dtype=activation_dtype,
            use_zero_codes=use_zero_codes,
        )

    def _dense_matmul(self, x, dense_weight, bias):
        """Matmul a dense decode without narrowing an already-wide weight."""
        if dense_weight.dtype == x.dtype:
            if bias is not None:
                return matmul_fp32_reduce(x, dense_weight, bias)
            return cpu_matmul_preserve_dtype(x, dense_weight)
        # Wide decode: promote the activation for this call, accumulate in
        # FP32, add the stored bias there, and round once at output. The
        # reconstructed weight stays call-local.
        return linear_wide_bias(x, dense_weight.t(), bias)

    def _prepare_fused_inference_layout(self, x: torch.Tensor) -> bool:
        """Install the packed CPU/XPU inference layout once under ``_cpu_transform_lock``."""
        layout_dtype = (
            torch.bfloat16
            if x.dtype == torch.float32 and x.device.type != "cpu"
            else x.dtype
        )
        # The CPU fused op returns FP32 when a bias is present, so FP32, FP16
        # and BF16 can add the bias before the single output cast.
        fused_bias_safe = self.bias is None or layout_dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )
        if not (
            not self.training
            and self.linear_mode is None
            and TORCH_HAS_FUSED_OPS
            and x.device.type in ("cpu", "xpu")
            and fused_bias_safe
        ):
            return False
        with self._cpu_transform_lock:
            if self.linear_mode is not None or self.training:
                return False
            # one-time transform per module for cpu/xpu aten fused ops
            capture_fused_train_state(self)
            self.transform(layout_dtype, x.device.type)
            self.linear_mode = LinearMode.INFERENCE
            if x.device.type == "cpu":
                self._refresh_fused_op()
        return True

    def forward(self, x: torch.Tensor):
        if x.device.type == "cpu":
            empty_out = empty_fused_linear_output(self, x)
            if empty_out is not None:
                return empty_out

        out_shape = x.shape[:-1] + (self.out_features,)
        x = x.reshape(-1, x.shape[-1])
        input_dtype = x.dtype
        # The CPU int4pack op consumes FP32 activations natively, so narrowing
        # them to BF16 would round the input and the result for no speedup.
        # The XPU op keeps its BF16 contract.
        if input_dtype == torch.float32 and x.device.type != "cpu":
            x = x.to(torch.bfloat16)
        # The CPU fused op now returns FP32 when a bias is present, so FP32,
        # FP16 and BF16 can add the bias before the single output cast.
        fused_bias_safe = self.bias is None or x.dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )
        grad_needs_dense = fused_autograd_requires_dense(self, x)
        runtime_dense = False
        dense_weight = None
        if dynamo_is_compiling():
            # `_cpu_transform_lock` is an ``RLock``: dynamo cannot enter it (a
            # hard graph break), and the one-time ``transform()`` rewrites the
            # packed ``qweight``/``qzeros`` buffers in place, which a traced
            # graph must not do. The transform runs on the first eager forward
            # (and in ``optimize()``'s warmup), so the graph only reads the
            # resolved ``linear_mode``.
            #
            # A grad-requiring call cannot use the ``@torch.no_grad`` fused op
            # and must not restore the checkpoint layout by mutating buffers
            # inside the trace. Decode the live runtime operands instead
            # (#5369).
            runtime_dense = x.device.type == "cpu" and fused_autograd_needs_dense(self, x)
            if runtime_dense:
                # The eager refresh below cannot run inside a trace, so decode
                # the offsets from the checkpoint zero codes and the current
                # scales instead of the installed stale pair (#5571).
                dense_weight = runtime_int4pack_dense_weight(
                    self, use_zero_codes=True, activation_dtype=x.dtype
                )
            if (
                not runtime_dense
                and self.linear_mode is None
                and not self.training
                and not grad_needs_dense
                and TORCH_HAS_FUSED_OPS
                and fused_bias_safe
            ):
                # A cold trace must not bake in the dense branch: the
                # one-time transform only runs eagerly, so install the runtime
                # layout here and retrace into the fused path (#5515).
                ensure_cpu_inference_layout(self, x.dtype)
            linear_mode = self.linear_mode
        else:
            with self._cpu_transform_lock:
                force_dense = fused_autograd_needs_dense(self, x)
                if force_dense:
                    if x.device.type == "cpu":
                        # The fused op has no backward, so this call needs a
                        # dense weight. Decode the live runtime layout instead
                        # of restoring the checkpoint layout: the restore
                        # rewrites the packed buffers a concurrent no-grad
                        # forward is reading, so alternating grad/no-grad calls
                        # raced (#5509).
                        # Refresh first: a scale-only change leaves the
                        # installed ``qzeros`` offsets derived from the old
                        # scales, which the no-grad forward rebuilds but this
                        # decode used to read stale (#5571).
                        self._refresh_fused_op()
                        runtime_dense = True
                        dense_weight = self._runtime_dense_weight(
                            x.dtype,
                            use_zero_codes=torch.is_grad_enabled()
                            and self.scales.requires_grad,
                        )
                    else:
                        # XPU keeps the checkpoint-layout dense fallback; there
                        # is no CPU int4pack runtime decode for it.
                        if not restore_fused_train_state(self):
                            raise RuntimeError(
                                f"{type(self).__name__} cannot provide a gradient after the fused "
                                "inference transform because the checkpoint layout cannot be restored."
                            )
                elif (
                    self.linear_mode is None
                    and not self.training
                    and grad_needs_dense
                ):
                    # A concurrent first no-grad forward may install the runtime
                    # layout while this call decodes the checkpoint layout.
                    # Snapshot the weight under the lock so that transform
                    # cannot swap the buffers mid-read (#5509).
                    dense_weight = self._dense_weight_for_activation(x)
                if not force_dense:
                    if self.linear_mode is None and not grad_needs_dense:
                        self._prepare_fused_inference_layout(x)
                    if self.linear_mode is None and self.training:
                        # Only a training-mode forward pins the dense path until
                        # `eval()` clears the latch. An eval-mode grad forward takes
                        # the dense path for this call only: latching here made every
                        # later no-grad forward dequantize the weight (#5392).
                        self.linear_mode = LinearMode.TRAIN
            linear_mode = self.linear_mode

        if runtime_dense:
            if dense_weight is None:
                dense_weight = runtime_int4pack_dense_weight(
                    self, activation_dtype=x.dtype
                )
            dense_x = x
            if self._needs_activation_gather(x.device.type):
                dense_x = x[:, self._build_ret_idx().to(x.device)].contiguous()
            elif not dense_x.is_contiguous():
                dense_x = dense_x.contiguous()
            out = self._dense_matmul(dense_x, dense_weight, self.bias).reshape(out_shape)
        elif linear_mode == LinearMode.INFERENCE:
            out = self._fused_op_forward(x)
            if self.bias is not None:
                # BF16 has FP32's range; add its bias before the visible cast.
                out = _fused_bias_epilogue(out, self.bias, x.dtype)
            out = out.reshape(out_shape)
        else:
            # make sure dequant dtype matches input x
            if dense_weight is None:
                dense_weight = self._dense_weight_for_activation(x)
            out = self._dense_matmul(x, dense_weight, self.bias).reshape(out_shape)

        out = finish_adapter(x, out, self.adapter, output_dtype=torch.float32 if input_dtype == torch.float32 else None)
        return out

    def _needs_activation_gather(self, device_type: str) -> bool:
        """Whether ``_fused_op_forward`` must gather with ``ret_idx``.

        XPU keeps the main-branch behavior and always gathers, because that
        path has no coverage for activation views with a non-zero storage
        offset. CPU may skip the gather when the permutation is the identity.
        """
        return device_type == "xpu" or not self._ret_idx_is_identity()

    @torch.no_grad
    def _fused_op_forward(self, x):
        if not dynamo_is_compiling():
            # Rebuilds ``scales_and_zeros`` from a ``tensor_cache_key``
            # (`is_inference`/`_version`/`data_ptr`), which dynamo cannot trace,
            # and writes module state a graph must not mutate. The eager warmup
            # already refreshed it for the current packed buffers.
            self._refresh_fused_op()
        # The identity fast path is CPU-only. The XPU kernel has no coverage for
        # activation views with a non-zero storage offset, so keep the
        # main-branch unconditional gather (and its zero-offset copy) there.
        if self._needs_activation_gather(x.device.type):
            x = x[:, self._build_ret_idx().to(x.device)].contiguous()
        elif not x.is_contiguous():
            x = x.contiguous()
        # fused ops optimized for xpu using torch.ops
        # note _weight_int4pack_mm_with_scales_and_zeros is added by intel for xpu only
        if x.device.type == "xpu":
            out = torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
                x, self.qweight, self.group_size, self.scales, self.qzeros
            )
        elif x.device.type == "cpu":
            # A biased FP16 layer keeps the FP32 product until the bias is
            # added, then casts once; BF16 already has FP32's range.
            self.torch_fused_op.out_dtype = (
                torch.float32
                if self.bias is not None and x.dtype in (torch.float16, torch.bfloat16)
                else None
            )
            out = self.torch_fused_op(x)
        else:
            raise NotImplementedError

        return out

    # clear gptq only weights: useful in de-quantization
    def _empty_gptq_only_weights(self):
        self.qzeros = None
        self.qweight = None
        self.g_idx = None
        self.scales = None

def dequantize_model(model: torch.nn.Module, dtype: Optional[torch.dtype] = None):
    return dequantize_quantized_model(
        model,
        dtype,
        quantized_type=TorchFusedLinear,
        unsupported_backend_message=(
            "Only models loaded using TorchFusedLinear are supported for dequantization. "
            "Please load model using backend=BACKEND.GPTQ_TORCH_FUSED"
        ),
        decode_weight=lambda module, dtype: module.dequantize_weight(dtype=dtype),
    )


__all__ = ["TorchFusedLinear", "dequantize_model"]
