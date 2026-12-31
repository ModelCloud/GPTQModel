# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import math
from typing import Optional

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter
from ...looper.linear_mode import LinearMode
from ...models._const import DEVICE
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import (
    dequantize_gemm,
    reverse_awq_order,
    unpack_awq,
)
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.torch import TORCH_HAS_FUSED_OPS, dynamo_is_compiling
from . import AWQuantLinear, detach_cpu_operand
from ._adapter_output import finish_adapter
from ._awq_decode import AwqDecodeRangeMixin
from ._compile_support import COMPILE_LEVEL
from ._cpu_int4pack_layout import runtime_int4pack_dense_weight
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
    fp32_epilogue_context,
    linear_wide_bias,
    matmul_fp32_reduce,
    needs_wide_bias_epilogue,
)
from ._runtime_cache import tensor_cache_key
from .torch_fused import (
    Int4PackedOp,
    TorchFusedLinear,
    _fused_bias_epilogue,
    _validate_cpu_int4pack_group_size,
    _validate_cpu_int4pack_out_features,
    pack_scales_and_zeros,
)


log = setup_logger()


class TorchFusedAwqLinear(AwqDecodeRangeMixin, AWQuantLinear):
    """Torch fused AWQ variant based on GPTQ fused kernels via CPU int4 packing."""

    QUANT_TYPE = "torch_fused_awq"
    PACK_ARGS = ()  # its QUANT_TYPE never routed pack_module to pack()

    # Measured on CPU, torch 2.16.0.dev20261021+cpu: eager=True,
    # graph_breaks=0, dynamo/aot_eager/inductor all reach it for an unbiased
    # layer. The `_cpu_transform_lock` RLock around the one-time packed-buffer
    # rewrite is skipped while tracing. A biased FP16/BF16 layer asks for an
    # FP32 product, and inductor cannot lower
    # `aten::_weight_int4pack_mm_for_cpu` with a fused operand cast (#4068), so
    # that case stays eager. CPU/XPU-only, so no CUDA graph capture applies.


    # inherit from torch fused

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
        backends=(BACKEND.AWQ_TORCH_FUSED,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 20},
        bits=TorchFusedLinear.CONSTRAINTS.bits,
        group_sizes=TorchFusedLinear.CONSTRAINTS.group_sizes,
        desc_act=TorchFusedLinear.CONSTRAINTS.desc_act,
        sym=TorchFusedLinear.CONSTRAINTS.sym,
        in_features_divisible_by=TorchFusedLinear.CONSTRAINTS.in_features_divisible_by,
        out_features_divisible_by=TorchFusedLinear.CONSTRAINTS.out_features_divisible_by,
        devices=TorchFusedLinear.CONSTRAINTS.devices,
        platforms=TorchFusedLinear.CONSTRAINTS.platforms,
        pack_dtypes=TorchFusedLinear.CONSTRAINTS.pack_dtypes,
        adapters=TorchFusedLinear.CONSTRAINTS.adapters,
        dtypes=(torch.float32, torch.float16, torch.bfloat16),
    )

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("backend", BACKEND.AWQ_TORCH_FUSED)
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            adapter=adapter,
            # Skip base buffer init, we need to manually init buffers for awq
            register_buffers=False,
            **kwargs,
        )

        self.linear_mode = None

        # Create awq buffers
        if register_buffers:
            # AWQ packs each input row into pack_factor-wide columns for int4 lanes.
            pack_cols = max(1, self.out_features // self.pack_factor)
            qweight_shape = (self.in_features, pack_cols)
            group_size = max(int(self.group_size), 1)
            # Each group holds group_size input rows; ceil ensures remaining rows are included.
            group_rows = max(1, math.ceil(self.in_features / group_size))

            self.register_buffer(
                "qweight",
                torch.zeros(qweight_shape, dtype=self.pack_dtype),
            )

            self.register_buffer(
                "qzeros",
                torch.zeros((group_rows, pack_cols), dtype=self.pack_dtype),
            )

            self.register_buffer(
                "scales",
                torch.zeros((group_rows, self.out_features), dtype=torch.float16),
            )

            if bias:
                self.register_buffer("bias", torch.zeros(self.out_features, dtype=torch.float16))
            else:
                self.bias = None
        self._refresh_decode_range_fits()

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
        # The decode range is read by a compiled graph as a Python constant, so
        # it must be computed before ``optimize()`` traces the first forward.
        self._refresh_decode_range_fits()
        super().post_init()
        self.optimize()

    # The CPU ATen int4pack permutation has a verified inverse, so the
    # checkpoint qweight is rebuilt on save instead of kept resident.
    _FUSED_TRAIN_STATE_REBUILD = "awq"

    def _fused_train_state_names(self):
        """Checkpoint operands the current fused transform rewrites.

        ``transform_cpu_awq`` keeps ``scales`` in the checkpoint dtype and
        layout, so the live buffer is the checkpoint tensor and a snapshot
        clone would only be a byte-identical second copy. The XPU transform
        narrows ``scales`` in place, so it still needs the snapshot.
        """

        if getattr(self, "qweight", None) is not None and self.qweight.device.type == "cpu":
            return ("qweight", "qzeros")
        return ("qweight", "qzeros", "scales")

    def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
        if self.optimized:
            return

        super().optimize(backend=backend, mode=mode, fullgraph=fullgraph)

    def prepare_awq_fused_tensors(self, need_zeros: bool = True):
        self.scales.to(torch.float16).contiguous()

        iweight, izeros = unpack_awq(self.qweight, self.qzeros, self.bits)
        iweight, izeros = reverse_awq_order(iweight, izeros, self.bits)
        max_val = (1 << self.bits) - 1
        iweight = torch.bitwise_and(iweight, max_val)
        if izeros is None:
            raise RuntimeError("AWQ fused kernel requires zero points.")
        izeros = torch.bitwise_and(izeros, max_val)

        if need_zeros:
            zero_offset = 1 << (self.bits - 1)
            zeros = (zero_offset - izeros.reshape_as(self.scales).float()) * self.scales.float()

        gptq_qweight = self.pack_awq_qweight(iweight)
        gptq_qzeros = self.pack_awq_qzeros(izeros)
        return gptq_qweight, gptq_qzeros, self.scales, zeros if need_zeros else None

    def pack_awq_qweight(self, iweight: torch.Tensor) -> torch.Tensor:
        in_features, out_features = iweight.shape
        pack_factor = int(self.pack_factor)
        if in_features % pack_factor != 0:
            raise ValueError(
                f"AWQ in_features={in_features} must be divisible by pack_factor={pack_factor}."
            )
        rows = iweight.view(in_features // pack_factor, pack_factor, out_features)
        packed = torch.zeros(
            (rows.shape[0], out_features),
            dtype=self.pack_dtype,
            device=iweight.device,
        )
        shifts = range(0, pack_factor * self.bits, self.bits)
        for lane, shift in enumerate(shifts):
            packed |= rows[:, lane, :].to(torch.int32) << shift
        return packed.contiguous()

    def pack_awq_qzeros(self, izeros: torch.Tensor) -> torch.Tensor:
        pack_factor = int(self.pack_factor)
        if izeros.shape[1] % pack_factor != 0:
            raise ValueError(
                f"AWQ qzeros dimension {izeros.shape[1]} must be divisible by pack_factor={pack_factor}."
            )
        cols = izeros.view(izeros.shape[0], izeros.shape[1] // pack_factor, pack_factor)
        packed = torch.zeros(
            (cols.shape[0], cols.shape[1]),
            dtype=self.pack_dtype,
            device=izeros.device,
        )
        shifts = range(0, pack_factor * self.bits, self.bits)
        for lane, shift in enumerate(shifts):
            packed |= cols[:, :, lane].to(torch.int32) << shift
        return packed.contiguous()

    def transform_cpu_awq(self, dtype):
        # Unpack AWQ weights directly to integer form
        iweight, izeros = unpack_awq(self.qweight, self.qzeros, self.bits)
        iweight, izeros = reverse_awq_order(iweight, izeros, self.bits)
        max_val = (1 << self.bits) - 1
        iweight = torch.bitwise_and(iweight, max_val)
        izeros = torch.bitwise_and(izeros, max_val)

        # Compute zeros: (zero_offset - izeros) * scales
        zero_offset = 1 << (self.bits - 1)

        from .torch_aten_kernel import _cpu_int4pack_scale_dtype

        compute_dtype = _cpu_int4pack_scale_dtype(
            self.scales,
            izeros.reshape_as(self.scales),
            self.bits,
            dtype,
            wide_bias=needs_wide_bias_epilogue(self.bias, dtype),
        )

        # AWQ has no g_idx — weights are already in natural order, just transpose
        # iweight: (in_features, out_features) -> (out_features, in_features) for int4pack
        weight = iweight.t().contiguous()
        self.qweight = torch.ops.aten._convert_weight_to_int4pack_for_cpu(weight.int(), 1).contiguous()

        # Packed runtime metadata only: ``self.scales`` keeps the checkpoint
        # dtype so a later forward or save cannot persist a narrowed scale
        # (issue #4178).
        compute_scales = self.scales.to(dtype=compute_dtype).contiguous()
        # Keep the checkpoint zero codes: the affine offsets installed below
        # are derived from ``scales`` and must be rebuilt if the caller changes
        # them (#5372).
        self._cpu_zero_codes = izeros.reshape_as(self.scales)
        zeros = (zero_offset - izeros.reshape_as(compute_scales).float()) * compute_scales.float()
        self.qzeros = zeros.to(device=self.qweight.device, dtype=compute_dtype).contiguous()
        self.scales_and_zeros = pack_scales_and_zeros(compute_scales, self.qzeros)
        bind_runtime_qzeros(self)
        self._cpu_transform_dtype = dtype
        # ``qweight`` now holds int4pack words: drop the checkpoint clone if
        # the inverse reproduces exactly the bytes captured before the pack.
        finalize_fused_train_state(self)
        # AWQ has no ``g_idx``, but ``scales`` and ``bias`` are still the
        # loader's tensors and pin the shard mapping (#4785).
        self.scales = detach_cpu_operand(self.scales)
        self.bias = detach_cpu_operand(getattr(self, "bias", None))
        # Record the inputs the installed affine offsets were derived from so a
        # later scale-only change can rebuild them (#5372).
        self._fused_scale_key = tensor_cache_key(self.scales)
        self._fused_zero_key = tensor_cache_key(self.qzeros)

    def transform_xpu_awq(self, dtype):
        # Unpack AWQ weights directly to integer form
        iweight, izeros = unpack_awq(self.qweight, self.qzeros, self.bits)
        iweight, izeros = reverse_awq_order(iweight, izeros, self.bits)
        max_val = (1 << self.bits) - 1
        iweight = torch.bitwise_and(iweight, max_val)
        izeros = torch.bitwise_and(izeros, max_val)

        self.scales = self.scales.to(dtype).contiguous()

        # AWQ has no g_idx — pack weight directly for XPU without reordering
        # iweight: (in_features, out_features) -> transpose for XPU packing
        weight = iweight.t().contiguous()
        packed = torch.zeros(weight.shape[0], weight.shape[1] // self.pack_factor, dtype=torch.int32, device=weight.device)
        for col in range(weight.shape[1] // self.pack_factor):
            for i in range(self.pack_factor):
                packed_col = weight[:, col * self.pack_factor + i].to(torch.int32)
                packed[:, col] |= packed_col << (i * self.bits)
        self.qweight = packed.contiguous()
        # unpack_awq() returns int64, but the XPU fused op
        # `_weight_int4pack_mm_with_scales_and_zeros` requires int8 zero points.
        self.qzeros = izeros.to(torch.int8).contiguous()

    def transform_cpu(self, dtype):
        self.transform_cpu_awq(dtype)

    @torch.no_grad()
    def _fused_op_forward(self, x):
        # AWQ has no g_idx reordering — skip ret_idx
        if x.device.type == "xpu":
            out = torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
                x, self.qweight, self.group_size, self.scales, self.qzeros
            )
        elif x.device.type == "cpu":
            self.torch_fused_op.out_dtype = (
                torch.float32
                if self.bias is not None and x.dtype in (torch.float16, torch.bfloat16)
                else None
            )
            out = self.torch_fused_op(x)
        else:
            raise NotImplementedError
        return out

    def awq_weight_dequantize(self, device, dtype):
        # ``dequantize_gemm`` multiplies the integer codes by the scales, so a
        # half-precision decode can overflow before the result is widened.
        # Convert the temporary scales first; the checkpoint buffer keeps its
        # loaded dtype.
        scales = self.scales
        if scales.device != device or scales.dtype != dtype:
            scales = scales.to(device=device, dtype=dtype)
        return dequantize_gemm(
            qweight=self.qweight,
            qzeros=self.qzeros,
            scales=scales,
            bits=self.bits,
            group_size=self.group_size,
        ).to(device=device, dtype=dtype)

    def transform(self, dtype, device):
        if device == "cpu":
            self.transform_cpu(dtype)
        elif device == "xpu":
            self.transform_xpu_awq(dtype)
        else:
            raise NotImplementedError(
                "TorchFusedAwqLinear only supports fused transforms on CPU or XPU devices."
            )

    def clear_weight_cache(self) -> None:
        """Rebuild the packed fused op from the live buffers.

        The checkpoint snapshot is not restored here: a move or explicit clear
        must keep the live packed weight authoritative. Only checkpoint loads,
        export, and training resume restore the snapshot.
        """
        self._refresh_decode_range_fits()
        self._fused_state_key = None
        self._refresh_fused_op()

    def _refresh_fused_op(self) -> None:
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
        with fp32_epilogue_context(scales.device.type):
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

    def train(self, mode: bool = True):
        old_train = self.training
        if mode == old_train:
            return self
        if mode and self.linear_mode == LinearMode.INFERENCE:
            restore_fused_train_state(self)
            self.linear_mode = None
            self.torch_fused_op = None
            self.scales_and_zeros = None
        elif not mode and self.linear_mode == LinearMode.TRAIN:
            # The dense-dequant path holds no derived state, so clearing the
            # latch lets the next forward choose the fused layout again.
            # Without this a forward taken while the module was in training
            # mode pinned it to dense dequantization for the rest of its life,
            # so a later `eval()` could never recover (#4907, #5018).
            self.linear_mode = None
        return super().train(mode=mode)

    def _dense_weight_for_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Checkpoint-layout dense weight for a call that cannot use the fused op."""
        decode_dtype = self._decode_dtype_for_activation(x.dtype)
        return self.awq_weight_dequantize(device=x.device, dtype=decode_dtype)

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

    def _prepare_fused_inference_layout(self, x: torch.Tensor) -> bool:
        """Install the packed CPU/XPU AWQ inference layout once under ``_cpu_transform_lock``."""
        layout_dtype = (
            torch.bfloat16
            if x.dtype == torch.float32 and x.device.type != "cpu"
            else x.dtype
        )
        if not (
            not self.training
            and self.linear_mode is None
            and TORCH_HAS_FUSED_OPS
            and x.device.type in ("cpu", "xpu")
            # FP16 can overflow before a cancelling bias. FP32 and BF16
            # have FP32's range, so they can use the fused op and add
            # the bias once. The CPU fused op returns an FP32 product
            # for a biased FP16 layer, so it can add the bias before
            # the single visible cast too.
            and (
                self.bias is None
                or layout_dtype in (
                    torch.float32,
                    torch.bfloat16,
                    torch.float16,
                )
            )
        ):
            return False
        with self._cpu_transform_lock:
            if self.linear_mode is not None or self.training:
                return False
            capture_fused_train_state(self)
            self.transform(layout_dtype, x.device.type)
            self.linear_mode = LinearMode.INFERENCE
            if x.device.type == "cpu":
                self.torch_fused_op = Int4PackedOp(
                    self.qweight, self.scales_and_zeros, self.group_size
                ).eval()
        return True

    def forward(self, x: torch.Tensor):
        self.assert_supported_dtype(x.dtype)
        if x.device.type == "cpu":
            empty_out = empty_fused_linear_output(self, x)
            if empty_out is not None:
                return empty_out

        out_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])
        input_dtype = x_flat.dtype
        # The CPU int4pack op consumes FP32 activations natively, so narrowing
        # them to BF16 would round the input and the result for no speedup.
        # The XPU op keeps its BF16 contract.
        if input_dtype == torch.float32 and x_flat.device.type != "cpu":
            x_flat = x_flat.to(torch.bfloat16)
        grad_needs_dense = fused_autograd_requires_dense(self, x_flat)
        runtime_dense = False
        dense_weight = None
        if dynamo_is_compiling():
            # ``_cpu_transform_lock`` is an ``RLock``: dynamo cannot enter it (a
            # hard graph break), and the one-time ``transform()`` rewrites the
            # packed ``qweight``/``qzeros`` buffers in place, which a traced
            # graph must not do. The transform runs on the first eager forward
            # and in ``optimize()``'s warmup, so the graph only reads the
            # resolved ``linear_mode``.
            #
            # A grad-requiring call cannot use the ``@torch.no_grad`` fused op
            # and must not restore the checkpoint layout by mutating buffers
            # inside the trace. Decode the live runtime operands instead
            # (#5369).
            runtime_dense = x_flat.device.type == "cpu" and fused_autograd_needs_dense(self, x_flat)
            if runtime_dense:
                # The eager refresh below cannot run inside a trace, so decode
                # the offsets from the checkpoint zero codes and the current
                # scales instead of the installed stale pair (#5571).
                dense_weight = runtime_int4pack_dense_weight(self, use_zero_codes=True, activation_dtype=x_flat.dtype)
            if (
                not runtime_dense
                and self.linear_mode is None
                and not self.training
                and not grad_needs_dense
                and TORCH_HAS_FUSED_OPS
                and x_flat.dtype in (torch.float32, torch.bfloat16, torch.float16)
            ):
                # A cold trace must not bake in the dense branch: the
                # one-time transform only runs eagerly, so install the runtime
                # layout here and retrace into the fused path (#5515).
                ensure_cpu_inference_layout(self, x_flat.dtype)
            linear_mode = self.linear_mode
        else:
            with self._cpu_transform_lock:
                force_dense = fused_autograd_needs_dense(self, x_flat)
                if force_dense:
                    if x_flat.device.type == "cpu":
                        # The fused op has no backward, so this call needs a
                        # dense weight. Decode the live runtime layout instead
                        # of restoring the checkpoint layout: the restore
                        # rewrites the packed buffers a concurrent no-grad
                        # forward is reading, so alternating grad/no-grad calls
                        # raced (#5509).
                        # Refresh first: a scale-only change leaves the
                        # installed ``qzeros`` offsets derived from the old
                        # scales, which a no-grad forward rebuilds but this
                        # decode used to read stale (#5571).
                        self._refresh_fused_op()
                        runtime_dense = True
                        dense_weight = self._runtime_dense_weight(
                            x_flat.dtype,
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
                    dense_weight = self._dense_weight_for_activation(x_flat)
                if not force_dense:
                    if self.linear_mode is None and not grad_needs_dense:
                        self._prepare_fused_inference_layout(x_flat)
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
                    self, activation_dtype=x_flat.dtype
                )
            if dense_weight.dtype == x_flat.dtype:
                weight = dense_weight
                if self.bias is not None:
                    out = matmul_fp32_reduce(x_flat, weight, self.bias)
                else:
                    out = cpu_matmul_preserve_dtype(x_flat, weight)
            else:
                # Wide decode: promote the activation for this call, accumulate
                # in FP32, add the stored bias there, and round once at output.
                out = linear_wide_bias(x_flat, dense_weight.t(), self.bias)
        elif linear_mode == LinearMode.INFERENCE:
            # log.debug("awq calling fused op")
            out = self._fused_op_forward(x_flat)
            if self.bias is not None:
                out = _fused_bias_epilogue(out, self.bias, x_flat.dtype)
        else:
            # log.debug("awq dense path")
            if dense_weight is None:
                dense_weight = self._dense_weight_for_activation(x_flat)
            weight = dense_weight
            if weight.dtype == x_flat.dtype:
                if self.bias is not None:
                    out = matmul_fp32_reduce(x_flat, weight, self.bias)
                else:
                    out = cpu_matmul_preserve_dtype(x_flat, weight)
            else:
                # Wide decode: promote the activation for this call, accumulate
                # in FP32, add the stored bias there, and round once at output.
                # The reconstructed weight stays call-local.
                out = linear_wide_bias(x_flat, weight.t(), self.bias)
        out = finish_adapter(x_flat, out, self.adapter, output_dtype=torch.float32 if input_dtype == torch.float32 else None)
        return out.reshape(out_shape)

    def assert_supported_dtype(self, dtype: torch.dtype):
        if dtype not in self.CONSTRAINTS.dtypes:
            supported = ", ".join(str(d) for d in self.CONSTRAINTS.dtypes)
            raise TypeError(
                f"{self.__class__.__name__} only supports input dtypes [{supported}], but received {dtype}."
            )


__all__ = ["TorchFusedAwqLinear"]
