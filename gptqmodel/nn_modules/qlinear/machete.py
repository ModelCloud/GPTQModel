# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.machete import (
    _validate_machete_device_support,
    check_machete_supports_shape,
    machete_extension_available,
    machete_extension_error,
    machete_mm,
    machete_prepack_B,
    machete_runtime_error,
    query_machete_supported_group_sizes,
    query_machete_supported_quant_types,
    unpack_quantized_values_into_int32,
)
from ...utils.marlin import replace_parameter
from ...utils.marlin_scalar_type import scalar_types
from ...utils.packed_repack import (
    permute_gptq_packed_rows,
    validate_packed_narrow_products,
)
from ...utils.packing_math import zero_points_in_scale_dtype
from ...utils.rocm import IS_ROCM
from ._activation import pack_activation
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_bias_operand


log = setup_logger()

MACHETE_ROCM_UNSUPPORTED = (
    "Machete (BACKEND.MACHETE) is CUDA-only: it is a Hopper CUTLASS GEMM "
    "(SM90) with no HIP port. Use BACKEND.GPTQ_TORCH (or AUTO) on ROCm."
)


class MacheteLinear(GPTQQuantLinear):
    # GPTQ sub-kernel of the shared Machete backend. ``BACKEND.MACHETE`` plus
    # the checkpoint method/format selects this class; no separate GPTQ-specific
    # backend name is required.



    # Hopper-only (SM90 CUTLASS images); this GB10 is sm_121, so the extension
    # cannot run here. machete_mm has no fake/meta impl, so dynamo breaks:
    # conservative EAGER, no capture measured.
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MACHETE,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 100},
        bits=(4, 8),
        group_sizes=(-1, 64, 128),
        desc_act=(True, False),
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

    QUANT_TYPE = "machete"

    TYPE_MAP = {
        (4, True): scalar_types.uint4b8,
        (8, True): scalar_types.uint8b128,
        (4, False): scalar_types.uint4,
        (8, False): scalar_types.uint8,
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
            register_buffers: bool = False,
            adapter: Adapter = None,
            **kwargs):
        if (bits, sym) not in self.TYPE_MAP:
            raise ValueError(f"Unsupported quantization config: bits={bits}, sym={sym}")

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.MACHETE),
            adapter=adapter,
            register_buffers=False,
            **kwargs)

        # Quantized weights (packed)
        self.register_parameter(
            "qweight",
            torch.nn.Parameter(
                torch.empty(
                    self.in_features // self.pack_factor,
                    self.out_features,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            ),
        )

        # Activation order indices
        self.register_parameter(
            "g_idx",
            torch.nn.Parameter(
                torch.empty(self.in_features, dtype=torch.int32),
                requires_grad=False,
            ),
        )

        # Scales
        grouped_rows = math.ceil(self.in_features / self.group_size)
        self.register_parameter(
            "scales",
            torch.nn.Parameter(
                torch.empty(
                    grouped_rows,
                    self.out_features,
                    dtype=torch.float16,
                ),
                requires_grad=False,
            ),
        )

        # Register GPTQ checkpoint-compatible qzero storage even for symmetric
        # configs so the checkpoint loader can bind tensors before post_init().
        self.register_parameter(
            "qzeros",
            torch.nn.Parameter(
                torch.empty(
                    grouped_rows,
                    self.out_features // self.pack_factor,
                    dtype=self.pack_dtype,
                ),
                requires_grad=False,
            ),
        )

        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features), dtype=torch.float16))
        else:
            self.bias = None

        self.weight_type = self.TYPE_MAP[(self.bits, self.sym)]
        self.has_zero_points = False

        # Buffer storing permutation applied to activations (empty when unused)
        self.register_buffer("input_perm", torch.empty(0, dtype=torch.int32))

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # Hopper-only CUTLASS kernel: reject ROCm before probing the extension.
        if IS_ROCM:
            return False, NotImplementedError(MACHETE_ROCM_UNSUPPORTED)
        if not machete_extension_available():
            return False, ImportError(machete_extension_error())
        return True, None

    @classmethod
    def _validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        in_features = args.get("in_features")
        out_features = args.get("out_features")
        if in_features is not None and out_features is not None:
            supported, reason = check_machete_supports_shape(in_features, out_features)
            if not supported:
                return False, ValueError(reason)

        bits = args.get("bits")
        sym = args.get("sym", True)
        quant_type = cls.TYPE_MAP.get((bits, sym))
        if quant_type is None:
            return False, ValueError(f"Machete does not support bits={bits}, sym={sym}")
        if quant_type not in query_machete_supported_quant_types(zero_points=not sym):
            return False, ValueError(f"Machete does not support bits={bits}, sym={sym}")

        group_size = args.get("group_size")
        dtype = args.get("dtype") or torch.float16
        if group_size not in query_machete_supported_group_sizes(dtype):
            return False, ValueError(
                f"Machete does not support group_size={group_size} for dtype={dtype}"
            )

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

        if not self.sym:
            qzeros_unpacked = unpack_quantized_values_into_int32(
                self.qzeros.data, self.weight_type, packed_dim=1,
            )
            # Keep the logical zero point: the native mainloop subtracts it
            # from the upcast integer code before scaling, so the dequantized
            # weight rounds once from `(code - zero) * scale` instead of adding
            # a pre-rounded `-zero * scale` offset. Validate before overwriting
            # the checkpoint's weight layout.
            qzeros_runtime = zero_points_in_scale_dtype(self.scales, qzeros_unpacked)

        input_perm = None
        if self.desc_act:
            # Resolve negative checkpoint indices before sorting. Machete
            # consumes fixed-size groups in scale-table order after prepack.
            groups = torch.where(self.g_idx < 0, self.g_idx + self.scales.shape[0], self.g_idx)
            sorted_g_idx, perm = torch.sort(groups, stable=True)
            perm = perm.to(torch.int32)
            # An already ordered g_idx needs no activation permutation; skipping
            # the identity gather avoids a full activation copy on every forward.
            identity_perm = torch.arange(
                self.in_features, dtype=perm.dtype, device=perm.device
            )
            if not torch.equal(sorted_g_idx, identity_perm // self.group_size):
                raise ValueError("Machete g_idx must map rows to the configured contiguous group sizes.")
            if not torch.equal(perm, identity_perm):
                input_perm = perm

        # Only reorder packed rows when the activations will also be reordered.
        # Produce the column-major prepack input in one allocation; the former
        # row-major result needed a second full-plane transpose.
        if input_perm is not None:
            qweight_packed = permute_gptq_packed_rows(
                self.qweight.data, self.weight_type,
                input_perm, column_major=True
            )
        else:
            # Validation reads strided words directly into private decode tiles.
            qweight_packed = self.qweight.data

        # Reject an out-of-range dequantized weight product before any
        # registered tensor is rewritten, so a failed load leaves the
        # checkpoint layout intact.  Validate the packed payload in bounded
        # tiles instead of materialising the full unpacked int32 matrix.
        if self.sym:
            validate_packed_narrow_products(
                qweight_packed, self.weight_type, self.scales, self.group_size
            )
        else:
            validate_packed_narrow_products(
                qweight_packed,
                self.weight_type,
                self.scales,
                self.group_size,
                zeros=qzeros_unpacked,
            )
            # Only the narrow runtime table needs to survive the packed weight copies.
            del qzeros_unpacked

        if self.desc_act:
            replace_parameter(
                self,
                "g_idx",
                torch.nn.Parameter(sorted_g_idx.to(device=device), requires_grad=False),
            )
            if input_perm is None:
                self.input_perm = torch.empty(0, dtype=torch.int32, device=device)
            else:
                self.input_perm = input_perm.to(device=device)
        else:
            self.input_perm = torch.empty(0, dtype=torch.int32, device=device)

        # Machete's prepack expects the packed payload in column-major order.
        # Clone once after validation so even a column-major checkpoint
        # with a nonzero storage offset gets independent, aligned staging.
        if input_perm is None:
            qweight_packed = qweight_packed.t().clone(memory_format=torch.contiguous_format).t()
        # The checkpoint parameter is no longer needed once the staged plane
        # exists; release it before prepack allocates the final output so the
        # two packed planes do not coexist with the old checkpoint plane.
        replace_parameter(
            self,
            "qweight",
            torch.nn.Parameter(
                torch.empty(0, dtype=self.pack_dtype, device=device),
                requires_grad=False,
            ),
        )
        prepacked = machete_prepack_B(
            qweight_packed,
            a_type=self.scales.dtype,
            b_type=self.weight_type,
            group_scales_type=self.scales.dtype,
        )
        replace_parameter(
            self,
            "qweight",
            torch.nn.Parameter(prepacked.contiguous(), requires_grad=False),
        )

        scales = self.scales.data.contiguous()
        replace_parameter(
            self,
            "scales",
            torch.nn.Parameter(scales, requires_grad=False),
        )

        if self.sym:
            replace_parameter(
                self,
                "qzeros",
                torch.nn.Parameter(
                    torch.empty(0, dtype=self.pack_dtype, device=device),
                    requires_grad=False,
                ),
            )
            self.has_zero_points = False
        else:
            replace_parameter(
                self,
                "qzeros",
                torch.nn.Parameter(qzeros_runtime, requires_grad=False),
            )
            self.has_zero_points = True

        if self.bias is not None:
            self.bias = self.bias.to(device=device)

        super().post_init()
        # ``qweight`` is now Machete-prepacked and ``qzeros`` is a logical
        # zero-point table in the scale dtype (or empty); neither can be
        # inverted back to checkpoint words.
        self._native_shuffled = True

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "input_perm") and self.input_perm is not None:
            buf.append(self.input_perm)
        return buf

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        # Machete's matmul addresses the activation rows densely, so a strided
        # view (for example `hidden_states[:, -1:, :]` with batch > 1) must be
        # packed first. Pack the permuted rows in one copy when desc_act is on.
        input_2d = pack_activation(x, self.input_perm)

        # The generated asymmetric kernels require the activation, group scale
        # and group zero-point operands to share one dtype; the native
        # dispatcher rejects any other signature. Derive both launch operands
        # from the locked activation dtype and leave checkpoint storage as is.
        activation_dtype = input_2d.dtype
        group_scales = self.scales
        if group_scales.dtype != activation_dtype:
            group_scales = group_scales.to(dtype=activation_dtype)

        if self.has_zero_points:
            assert self.qzeros is not None and self.qzeros.numel() > 0, (
                "Asymmetric MacheteLinear requires non-empty qzeros after post_init()."
            )
            group_zeros = self.qzeros
            if group_zeros.dtype != activation_dtype:
                group_zeros = group_zeros.to(dtype=activation_dtype)
        else:
            group_zeros = None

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


__all__ = ["MacheteLinear"]
