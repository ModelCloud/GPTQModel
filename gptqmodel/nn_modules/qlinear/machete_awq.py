# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.machete import (
    _validate_machete_device_support,
    machete_extension_available,
    machete_extension_error,
    machete_mm,
    machete_prepack_B,
    machete_runtime_error,
)
from ...utils.marlin import replace_parameter, replace_tensor
from ...utils.marlin_scalar_type import scalar_types
from ...utils.packed_repack import (
    repack_awq_packed_to_gptq,
    validate_packed_narrow_products,
)
from ...utils.packing_math import zero_points_in_scale_dtype
from ...utils.rocm import IS_ROCM
from ._activation import pack_activation
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_bias_operand


log = setup_logger()


def _awq_undo_interleave_order(num_bits: int) -> tuple[int, ...]:
    if num_bits == 4:
        return (0, 4, 1, 5, 2, 6, 3, 7)
    if num_bits == 8:
        # 8-bit AWQ is packed as a contiguous little-endian stream; only the
        # 4-bit layout carries the `[0, 2, 4, 6, 1, 3, 5, 7]` interleave.
        return (0, 1, 2, 3)
    raise ValueError(f"Unsupported AWQ num_bits={num_bits}")


def _undo_awq_interleave(values: torch.Tensor, num_bits: int) -> torch.Tensor:
    undo_interleave = _awq_undo_interleave_order(num_bits)
    if num_bits == 8:
        return values.contiguous()
    return (
        values.reshape(-1, len(undo_interleave))[:, undo_interleave]
        .reshape(values.shape)
        .contiguous()
    )


def _unpack_awq_zeros(
    packed: torch.Tensor, bits: int, groups: int, columns: int, device: torch.device,
) -> torch.Tensor:
    """Extract logical zero points directly into the validation table."""
    order = _awq_undo_interleave_order(bits)
    lanes = len(order)
    assert columns % lanes == 0
    assert packed.shape == (groups, columns // lanes)
    words = packed.detach().to(device=device, dtype=torch.int32)
    shifts = torch.tensor([lane * bits for lane in order], dtype=torch.int32, device=device)
    # Explicit output keeps logical columns contiguous even for strided words.
    zeros = torch.empty((groups, columns), dtype=torch.int32, device=device)
    torch.bitwise_right_shift(words.unsqueeze(-1), shifts, out=zeros.view(groups, columns // lanes, lanes))
    return zeros.bitwise_and_((1 << bits) - 1)


def _replace_registered_tensor(
    module: torch.nn.Module,
    name: str,
    new_tensor: torch.Tensor,
) -> None:
    if name in module._parameters:
        replace_parameter(
            module,
            name,
            torch.nn.Parameter(new_tensor, requires_grad=False),
        )
        return

    if name in module._buffers:
        current = getattr(module, name)
        if (
            current.dtype == new_tensor.dtype
            and current.untyped_storage().nbytes() == new_tensor.untyped_storage().nbytes()
        ):
            replace_tensor(module, name, new_tensor)
        else:
            module._buffers[name] = new_tensor
        return

    raise KeyError(f"{module.__class__.__name__}.{name} is not a registered tensor")


class AwqMacheteLinear(AWQuantLinear):
    # AWQ sub-kernel of the shared Machete backend. ``BACKEND.MACHETE`` plus
    # the checkpoint method/format selects this class; no separate AWQ-specific
    # backend name is required.
    # The native Machete mainloop requires ``group_size % TileShapeK(64) == 0``
    # (``machete_mainloop.cuh`` ``can_implement``, enforced by a TORCH_CHECK in
    # the launcher). Declaring 32 made AUTO rank this kernel above AwqMarlin for
    # AWQ gs=32 models, which then failed at the first forward. Keep the list in
    # step with ``query_machete_supported_group_sizes()``, as MacheteLinear does.




    QUANT_TYPE = "awq_machete"

    # Machete's custom op has no fake/meta kernel, and the runtime is
    # Hopper-only (SM90) while this GB10 is sm_121; dynamo cannot trace it.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MACHETE,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 100, FORMAT.MARLIN: 100},
        bits=(4, 8),
        group_sizes=(-1, 64, 128),
        desc_act=(False,),
        sym=(True, False),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(128,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    TYPE_MAP = {
        4: scalar_types.uint4,
        8: scalar_types.uint8,
    }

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
            register_buffers: bool = False,
            **kwargs):
        if bits not in self.TYPE_MAP:
            raise ValueError(f"Unsupported num_bits = {bits}. Supported: {list(self.TYPE_MAP.keys())}")

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.MACHETE),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs)

        self.weight_type = self.TYPE_MAP[self.bits]
        self.has_zero_points = True

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not machete_extension_available():
            return False, ImportError(machete_extension_error())
        return True, None

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            if IS_ROCM:
                raise NotImplementedError("Machete kernel is not supported on ROCm.")
            targets = (
                (device,)
                if isinstance(device, torch.device)
                else tuple(torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count()))
            )
            if not targets:
                raise NotImplementedError("Machete kernel requires CUDA.")
            for target in targets:
                if not _validate_machete_device_support(target):
                    raise NotImplementedError(machete_runtime_error(target))

    def post_init(self):
        device = self.qweight.device

        effective_group_size = self.in_features if self.group_size == -1 else self.group_size
        num_groups = self.in_features // effective_group_size
        qzeros_unpacked = _unpack_awq_zeros(self.qzeros, self.bits, num_groups, self.out_features, device)
        # Keep the logical zero point: the native mainloop subtracts it from the
        # upcast integer code before scaling, so the dequantized weight rounds
        # once from `(code - zero) * scale`. Validate before overwriting the
        # checkpoint's weight layout.
        qzeros_runtime = zero_points_in_scale_dtype(self.scales, qzeros_unpacked)

        # Repack the N-packed AWQ words into K-packed GPTQ words in bounded
        # tiles, then validate the packed payload without materialising the
        # full [K, N] int32 code matrix.
        qweight_packed = repack_awq_packed_to_gptq(
            self.qweight.data,
            self.weight_type,
            _awq_undo_interleave_order(self.bits),
            column_major=True,
        )
        validate_packed_narrow_products(
            qweight_packed,
            self.weight_type,
            self.scales,
            effective_group_size,
            zeros=qzeros_unpacked,
        )
        # Only the narrow runtime table needs to survive the packed weight copies.
        del qzeros_unpacked
        # Release the checkpoint weight before prepack allocates the final
        # output so the old plane does not coexist with both packed copies.
        _replace_registered_tensor(self, "qweight", torch.empty(0, dtype=self.pack_dtype, device=device))
        prepacked = machete_prepack_B(
            qweight_packed,
            a_type=self.scales.dtype,
            b_type=self.weight_type,
            group_scales_type=self.scales.dtype,
        )
        _replace_registered_tensor(self, "qweight", prepacked.contiguous())

        # Ensure scales are contiguous and resident on the correct device.
        _replace_registered_tensor(self, "scales", self.scales.contiguous())

        _replace_registered_tensor(self, "qzeros", qzeros_runtime)

        if self.bias is not None:
            self.bias = self.bias.to(device=device)

        super().post_init()

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        input_2d = pack_activation(x, None)
        # The generated asymmetric kernels require the activation, group scale
        # and group zero-point operands to share one dtype; the native
        # dispatcher rejects any other signature.
        activation_dtype = input_2d.dtype
        group_scales = self.scales.to(dtype=activation_dtype)
        group_zeros = self.qzeros.to(dtype=activation_dtype)

        mm_kwargs = {
            "a": input_2d,
            "b_q": self.qweight,
            "b_type": self.weight_type,
            "b_group_scales": group_scales,
            "b_group_zeros": group_zeros,
            "b_group_size": self.group_size,
        }

        if self.bias is None:
            output = machete_mm(**mm_kwargs)
        else:
            # The 16-bit images round the fp32 accumulator in the CUTLASS
            # epilogue, so adding the bias to that tensor double-rounds every
            # row and turns a pre-bias partial sum above 65504 into inf even
            # when the biased result is finite (#5725). Ask for the fp32 image
            # and round once, after the bias joins the complete reduction.
            output = machete_mm(**mm_kwargs, out_type=torch.float32)
            bias = fp32_bias_operand(self.bias, output.device)
            if torch.promote_types(output.dtype, bias.dtype) == output.dtype:
                # The native image is a fresh call-owned tensor; folding the
                # bias into it avoids a second full output-sized FP32 copy.
                output.add_(bias)
            else:
                output = output + bias
            output = output.to(dtype=activation_dtype)

        result = output.reshape(x.shape[:-1] + (self.out_features,))

        return finish_adapter(x, result, self.adapter)


__all__ = ["AwqMacheteLinear"]
