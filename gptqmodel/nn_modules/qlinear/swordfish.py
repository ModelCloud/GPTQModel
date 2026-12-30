# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Swordfish (Blackwell sm100/sm110) weight-quantized linear layer."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear, GPTQQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.marlin import replace_parameter
from ...utils.marlin_scalar_type import scalar_types
from ...utils.packed_repack import repack_awq_packed_to_gptq
from ...utils.rocm import IS_ROCM
from ...utils.swordfish import (
    _validate_swordfish_device_support,
    check_swordfish_supports_shape,
    query_swordfish_supported_group_sizes,
    query_swordfish_supported_quant_types,
    swordfish_dequant_dense,
    swordfish_extension_available,
    swordfish_extension_error,
    swordfish_mm,
    swordfish_prepack_B,
    swordfish_runtime_error,
)
from ._activation import pack_activation
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    fp32_bias_operand,
    fp32_epilogue_context,
    linear_wide_bias,
    linear_wide_bias_tiled,
    wide_bias_is_tileable,
)


log = setup_logger()

SWORDFISH_ROCM_UNSUPPORTED = (
    "Swordfish (BACKEND.SWORDFISH) is CUDA-only: it is a Blackwell CUTLASS "
    "GEMM for NVIDIA tensor cores and has no HIP port. "
    "Use BACKEND.GPTQ_TORCH / AWQ_GEMM_TRITON (or AUTO) on ROCm."
)

# Swordfish ABI v1 block width (``kBlockN`` / ``kBlockK`` in
# ``swordfish_types.cuh``). ``swordfish_dequant_dense`` can decode any whole
# number of packed N blocks: the packed weight's leading axis is ``N / 64``,
# and each block's scales and zero points are contiguous column slices. The
# Python wide-bias epilogue therefore reconstructs the weight in column tiles
# instead of one full ``[K, N]`` panel when the batch is large enough that
# multiple GEMM calls do not regress latency.
_SWORDFISH_BLOCK_N = 64
_SWORDFISH_BLOCK_K = 64
_SWORDFISH_WIDE_TILE_COLS = 1024
_SWORDFISH_WIDE_TILE_MIN_ROWS = 2048
_SWORDFISH_WIDE_CHUNK_BYTES = 64 * 1024 * 1024


def _swordfish_wide_tile_width(out_features: int) -> int:
    tiles = (out_features + _SWORDFISH_WIDE_TILE_COLS - 1) // _SWORDFISH_WIDE_TILE_COLS
    tile_width = (out_features + tiles - 1) // tiles
    tile_width = (
        (tile_width + _SWORDFISH_BLOCK_N - 1) // _SWORDFISH_BLOCK_N
    ) * _SWORDFISH_BLOCK_N
    return min(out_features, max(_SWORDFISH_BLOCK_N, tile_width))


def _swordfish_wide_tile_eligible(
    x: torch.Tensor,
    qweight: torch.Tensor,
    group_scales: torch.Tensor,
    group_zeros: Optional[torch.Tensor],
    bias: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
) -> bool:
    if x.device.type != "cuda" or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if qweight.device != x.device or group_scales.device != x.device:
        return False
    if not qweight.is_contiguous() or not group_scales.is_contiguous():
        return False
    if qweight.dtype != torch.int32:
        return False
    if group_scales.dim() != 2:
        return False
    if group_scales.dtype != x.dtype or group_scales.shape[-1] != out_features:
        return False
    if (
        in_features % _SWORDFISH_BLOCK_K != 0
        or out_features % _SWORDFISH_BLOCK_N != 0
        or qweight.dim() != 3
        or qweight.shape[0] != out_features // _SWORDFISH_BLOCK_N
        or qweight.shape[1] != in_features // _SWORDFISH_BLOCK_K
    ):
        return False
    if group_zeros is not None:
        if (
            group_zeros.device != x.device
            or group_zeros.dtype != x.dtype
            or not group_zeros.is_contiguous()
            or group_zeros.dim() != 2
            or group_zeros.shape != group_scales.shape
        ):
            return False
    if not wide_bias_is_tileable(bias, out_features):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or bias.requires_grad):
        return False
    return True


def _wide_bias_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    group_scales: torch.Tensor,
    group_zeros: Optional[torch.Tensor],
    bias: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    in_features: int,
    out_features: int,
) -> torch.Tensor:
    """Add the checkpoint bias to the complete FP32 reduction, once.

    The Swordfish GEMM has no bias epilogue and stores its result in the
    activation dtype. Reconstructing the weight for this call is the only
    supported wide path: ``linear_wide_bias`` keeps the product and the stored
    bias in FP32 and rounds exactly once. For large batches the reconstruction
    runs in packed-block column tiles so neither the weight nor the FP32
    product is materialized at full layer size; small batches keep one GEMM so
    decode latency does not pay per-tile launch overhead. The scratch is
    call-local; no state is retained after the forward.
    """

    rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
    if rows >= _SWORDFISH_WIDE_TILE_MIN_ROWS and _swordfish_wide_tile_eligible(
        x,
        qweight,
        group_scales,
        group_zeros,
        bias,
        in_features=in_features,
        out_features=out_features,
    ):
        tile_width = _swordfish_wide_tile_width(out_features)

        def weight_tile(start: int, stop: int) -> torch.Tensor:
            block_start = start // _SWORDFISH_BLOCK_N
            block_stop = stop // _SWORDFISH_BLOCK_N
            scales_tile = group_scales[:, start:stop].contiguous()
            zeros_tile = (
                group_zeros[:, start:stop].contiguous()
                if group_zeros is not None
                else None
            )
            return swordfish_dequant_dense(
                b_packed=qweight[block_start:block_stop],
                group_scales=scales_tile,
                group_zps=zeros_tile,
                num_bits=bits,
                group_size=group_size,
                size_k=in_features,
                size_n=stop - start,
                transpose=False,
            )

        return linear_wide_bias_tiled(
            x,
            weight_tile,
            out_features,
            bias,
            tile_width=tile_width,
            weight_dtype=x.dtype,
            chunk_bytes=_SWORDFISH_WIDE_CHUNK_BYTES,
        ).reshape(-1, out_features)

    weight = swordfish_dequant_dense(
        b_packed=qweight,
        group_scales=group_scales,
        group_zps=group_zeros,
        num_bits=bits,
        group_size=group_size,
        size_k=in_features,
        size_n=out_features,
        transpose=False,
    )
    # ``linear_wide_bias`` expects an ``[out_features, in_features]`` operand;
    # the dequantizer returns the checkpoint ``[in_features, out_features]``
    # orientation.
    if (
        x.device.type in ("cuda", "cpu")
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and weight.device == x.device
        and bias is not None
        and bias.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or weight.requires_grad or bias.requires_grad)
        )
    ):
        # Keep the same wide FP32 reduction and single output rounding, but
        # release the call-local reconstructed weight before the bias add and
        # output cast, and fold the bias into the product in place instead of
        # holding a second full output-sized FP32 tensor.
        flat_x = x.reshape(-1, x.shape[-1])
        with fp32_epilogue_context(x.device.type):
            if x.device.type == "cuda":
                output = torch.mm(flat_x, weight, out_dtype=torch.float32)
            else:
                output = torch.mm(
                    flat_x.to(dtype=torch.float32),
                    weight.to(dtype=torch.float32),
                )
        del weight
        output.add_(fp32_bias_operand(bias, output.device))
        return output.to(dtype=x.dtype)

    return linear_wide_bias(x, weight.t(), bias)


class SwordfishLinear(GPTQQuantLinear):
    # GPTQ sub-kernel of the shared Swordfish backend. ``BACKEND.SWORDFISH``
    # plus the checkpoint method/format selects this class; no separate
    # GPTQ-specific backend name is required.
    SUPPORTS_BACKENDS = [BACKEND.SWORDFISH]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ: 101}
    SUPPORTS_BITS = [4, 8]
    SUPPORTS_GROUP_SIZE = [-1, 32, 64, 128]
    SUPPORTS_DESC_ACT = [True, False]
    SUPPORTS_SYM = [True, False]
    SUPPORTS_SHARDS = False
    SUPPORTS_SHARDED_LOAD = False
    SUPPORTS_TRAINING = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [64]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [64]

    SUPPORTS_DEVICES = [DEVICE.CUDA]
    SUPPORTS_PLATFORM = [PLATFORM.LINUX]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = [Lora]
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]

    REQUIRES_FORMAT_V2 = True

    QUANT_TYPE = "swordfish"

    # Swordfish's custom op has no fake/meta kernel, and the runtime only
    # targets sm100/sm103/sm110 (this GB10 is sm_121); dynamo cannot trace it.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False

    TYPE_MAP = {
        (4, True): scalar_types.uint4b8,
        (8, True): scalar_types.uint8b128,
        (4, False): scalar_types.uint4,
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
        format=None,
        **kwargs,
    ):
        if (bits, sym) not in self.TYPE_MAP:
            raise ValueError(f"Unsupported quantization config: bits={bits}, sym={sym}")

        self.compute_dtype = kwargs.get("dtype") or torch.float16

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.SWORDFISH),
            adapter=adapter,
            register_buffers=False,
            format=format,
            **kwargs,
        )

        # Pre-allocate checkpoint-compatible GPTQ buffer shapes so that
        # checkpoint loading and manual `pack` both write to the same
        # fields.  post_init() repacks qweight into the Swordfish ABI.
        self.register_parameter(
            "qweight",
            torch.nn.Parameter(
                torch.empty(
                    (self.in_features // self.pack_factor, self.out_features),
                    dtype=self.pack_dtype,
                ),
                requires_grad=False,
            ),
        )

        self.register_parameter(
            "g_idx",
            torch.nn.Parameter(
                torch.empty(self.in_features, dtype=torch.int32),
                requires_grad=False,
            ),
        )

        grouped_rows = math.ceil(self.in_features / self.group_size)
        self.register_parameter(
            "scales",
            torch.nn.Parameter(
                torch.empty(
                    (grouped_rows, self.out_features),
                    dtype=self.compute_dtype,
                ),
                requires_grad=False,
            ),
        )

        self.register_parameter(
            "qzeros",
            torch.nn.Parameter(
                torch.empty(
                    (grouped_rows, self.out_features // self.pack_factor),
                    dtype=self.pack_dtype,
                ),
                requires_grad=False,
            ),
        )

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((self.out_features,), dtype=self.compute_dtype),
            )
        else:
            self.bias = None

        self.weight_type = self.TYPE_MAP[(self.bits, self.sym)]
        self.has_zero_points = False

        self.register_buffer("input_perm", torch.empty(0, dtype=torch.int32))

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # Check the architecture before the runtime probe: the CUTLASS
        # ``sm100``/``sm110`` GEMM only targets NVIDIA tensor cores and the
        # extension cannot be built against HIP.
        if IS_ROCM:
            return False, NotImplementedError(SWORDFISH_ROCM_UNSUPPORTED)
        if not swordfish_extension_available():
            return False, ImportError(swordfish_extension_error())
        return True, None

    @classmethod
    def _validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        in_features = args.get("in_features")
        out_features = args.get("out_features")
        if in_features is not None and out_features is not None:
            supported, reason = check_swordfish_supports_shape(in_features, out_features)
            if not supported:
                return False, ValueError(reason)

        bits = args.get("bits")
        sym = args.get("sym", True)
        desc_act = args.get("desc_act", False)
        if bits == 8 and desc_act:
            return False, ValueError("Swordfish 8-bit weights do not support activation reordering (desc_act).")
        if bits == 8 and not sym:
            return False, ValueError("Swordfish 8-bit weights do not support zero points (sym=False).")

        quant_type = cls.TYPE_MAP.get((bits, sym))
        if quant_type is None:
            return False, ValueError(f"Swordfish does not support bits={bits}, sym={sym}")
        if quant_type not in query_swordfish_supported_quant_types(zero_points=not sym):
            return False, ValueError(f"Swordfish does not support bits={bits}, sym={sym}")

        group_size = args.get("group_size")
        dtype = args.get("dtype") or torch.float16
        if group_size not in query_swordfish_supported_group_sizes(dtype):
            return False, ValueError(
                f"Swordfish does not support group_size={group_size} for dtype={dtype}"
            )

        if in_features is not None and group_size is not None and group_size != -1:
            if in_features % group_size != 0 or group_size % 32 != 0:
                return False, ValueError(
                    f"Swordfish requires in_features % group_size == 0 and group_size % 32 == 0, "
                    f"got in_features={in_features}, group_size={group_size}"
                )

        return True, None

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            if IS_ROCM:
                raise NotImplementedError("Swordfish kernel is not supported on ROCm.")
            targets = (
                (device,)
                if isinstance(device, torch.device)
                else tuple(torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count()))
            )
            if not targets:
                raise NotImplementedError("Swordfish kernel requires CUDA.")
            for target in targets:
                if not _validate_swordfish_device_support(target):
                    raise NotImplementedError(swordfish_runtime_error(target))

    def post_init(self):
        device = self.qweight.device

        perm = None
        input_perm = None
        if self.desc_act:
            perm = torch.argsort(self.g_idx, stable=True).to(torch.int32)
            identity_perm = torch.arange(
                self.in_features, dtype=perm.dtype, device=perm.device
            )
            if not torch.equal(perm, identity_perm):
                input_perm = perm
            # g_idx is not needed at runtime once the permutation is folded
            # into the packed weight.
            replace_parameter(
                self,
                "g_idx",
                torch.nn.Parameter(
                    torch.empty(0, dtype=torch.int32, device=device),
                    requires_grad=False,
                ),
            )

        prepacked = swordfish_prepack_B(
            self.qweight.data,
            self.in_features,
            self.out_features,
            num_bits=self.bits,
            perm=perm,
        )
        replace_parameter(
            self,
            "qweight",
            torch.nn.Parameter(prepacked.contiguous(), requires_grad=False),
        )

        scales = self.scales.data.contiguous()
        if scales.dtype != self.compute_dtype:
            scales = scales.to(self.compute_dtype)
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
            # AWQ-style zero points: fold (half_range - zp) * scale into fp group tensor.
            from ...utils.machete import unpack_quantized_values_into_int32

            half_range = float(1 << (self.bits - 1))
            qzeros_unpacked = unpack_quantized_values_into_int32(
                self.qzeros.data,
                self.weight_type,
                packed_dim=1,
            )
            qzeros_fp = ((half_range - qzeros_unpacked.to(scales.dtype)) * scales).contiguous()
            replace_parameter(
                self,
                "qzeros",
                torch.nn.Parameter(qzeros_fp, requires_grad=False),
            )
            self.has_zero_points = True

        # Store the permutation for activation reordering in forward().
        if input_perm is not None:
            self.input_perm = input_perm.to(device=device)
        else:
            self.input_perm = torch.empty(0, dtype=torch.int32, device=device)

        if self.bias is not None:
            # ``bias`` is checkpoint state: keep its stored width and values.
            # The forward uses a wide epilogue instead of narrowing it here.
            self.bias = self.bias.to(device=device)

        super().post_init()
        # ``qweight`` is Swordfish-prepacked and ``qzeros`` is a float offset
        # table (or empty); the checkpoint words cannot be reconstructed.
        self._native_shuffled = True

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "input_perm") and self.input_perm is not None:
            buf.append(self.input_perm)
        return buf

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        # The native ABI requires a contiguous [M, K] activation. Pack the
        # permuted rows in one copy when desc_act is active.
        input_2d = pack_activation(x, self.input_perm)

        group_scales = self.scales
        if group_scales.dtype != input_2d.dtype:
            group_scales = group_scales.to(dtype=input_2d.dtype)

        if self.has_zero_points:
            assert self.qzeros is not None and self.qzeros.numel() > 0, (
                "Asymmetric SwordfishLinear requires non-empty qzeros after post_init()."
            )
            group_zeros = self.qzeros
            if group_zeros.dtype != input_2d.dtype:
                group_zeros = group_zeros.to(dtype=input_2d.dtype)
        else:
            group_zeros = None

        # Swordfish expects -1 for channelwise/per-output-channel; the base
        # class stores that as in_features for its own shape bookkeeping.
        kernel_group_size = -1 if self.requested_group_size == -1 else self.group_size
        if self.bias is not None:
            output = _wide_bias_linear(
                input_2d,
                self.qweight,
                group_scales,
                group_zeros,
                self.bias,
                bits=self.bits,
                group_size=kernel_group_size,
                in_features=self.in_features,
                out_features=self.out_features,
            )
        else:
            output = swordfish_mm(
                a=input_2d,
                b_packed=self.qweight,
                group_scales=group_scales,
                group_size=kernel_group_size,
                size_k=self.in_features,
                size_n=self.out_features,
                group_zps=group_zeros,
                num_bits=self.bits,
                dense_m_override=self.kernel.swordfish_dense_m,
                deterministic=self.kernel.swordfish_deterministic,
            )

        result = output.reshape(x.shape[:-1] + (self.out_features,))
        if self.adapter is not None:
            result = self.adapter.apply(x=x, out=result)

        return result


def _unpack_cols_torch(
    packed_q_w: torch.Tensor,
    num_bits: int,
    size_k: int,
    size_n: int,
) -> torch.Tensor:
    """GPU-friendly unpacking of int32-packed quantized weights into columns."""
    pack_factor = 32 // num_bits
    assert size_n % pack_factor == 0, f"size_n={size_n} not divisible by pack_factor={pack_factor}"
    assert packed_q_w.shape == (
        size_k,
        size_n // pack_factor,
    ), f"packed_q_w.shape={packed_q_w.shape} != ({size_k}, {size_n // pack_factor})"

    mask = (1 << num_bits) - 1
    q_res = torch.zeros((size_k, size_n), dtype=torch.int32, device=packed_q_w.device)
    for i in range(pack_factor):
        vals = (packed_q_w & mask).to(torch.int32)
        q_res[:, i::pack_factor] = vals
        packed_q_w = packed_q_w >> num_bits

    return q_res.contiguous()


def _awq_undo_interleave_order(num_bits: int) -> tuple[int, ...]:
    if num_bits == 4:
        return (0, 4, 1, 5, 2, 6, 3, 7)
    if num_bits == 8:
        return (0, 2, 1, 3)
    raise ValueError(f"Unsupported AWQ num_bits={num_bits}")


def _undo_awq_interleave(values: torch.Tensor, num_bits: int) -> torch.Tensor:
    undo_interleave = _awq_undo_interleave_order(num_bits)
    return (
        values.reshape(-1, len(undo_interleave))[:, undo_interleave]
        .reshape(values.shape)
        .contiguous()
    )


class AwqSwordfishLinear(AWQuantLinear):
    # AWQ sub-kernel of the shared Swordfish backend. ``BACKEND.SWORDFISH``
    # plus the checkpoint method/format selects this class; no separate
    # AWQ-specific backend name is required.
    SUPPORTS_BACKENDS = [BACKEND.SWORDFISH]
    SUPPORTS_METHODS = [METHOD.AWQ]
    SUPPORTS_FORMATS = {FORMAT.GEMM: 101}
    SUPPORTS_BITS = [4]
    SUPPORTS_GROUP_SIZE = [-1, 32, 64, 128]
    SUPPORTS_DESC_ACT = [False]
    SUPPORTS_SYM = [True, False]
    SUPPORTS_SHARDS = False
    SUPPORTS_SHARDED_LOAD = False
    SUPPORTS_TRAINING = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [64]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [64]

    SUPPORTS_DEVICES = [DEVICE.CUDA]
    SUPPORTS_PLATFORM = [PLATFORM.LINUX]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = [Lora]
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]

    REQUIRES_FORMAT_V2 = False

    QUANT_TYPE = "awq_swordfish"

    # Same Swordfish custom op as SwordfishLinear: no fake/meta kernel, and
    # this GB10 (sm_121) is outside its sm100/sm103/sm110 targets.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False

    TYPE_MAP = {
        (4, True): scalar_types.uint4b8,
        (4, False): scalar_types.uint4,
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
        **kwargs,
    ):
        if (bits, sym) not in self.TYPE_MAP:
            raise ValueError(f"Unsupported quantization config: bits={bits}, sym={sym}")

        self.compute_dtype = kwargs.get("dtype") or torch.float16

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.SWORDFISH),
            adapter=adapter,
            register_buffers=False,
            **kwargs,
        )

        pack_factor = self.pack_dtype_bits // self.bits

        self.register_parameter(
            "qweight",
            torch.nn.Parameter(
                torch.empty(
                    (self.in_features, self.out_features // pack_factor),
                    dtype=self.pack_dtype,
                ),
                requires_grad=False,
            ),
        )

        effective_group_size = self.in_features if self.requested_group_size == -1 else self.group_size
        grouped_rows = math.ceil(self.in_features / effective_group_size)
        self.register_parameter(
            "scales",
            torch.nn.Parameter(
                torch.empty(
                    (grouped_rows, self.out_features),
                    dtype=self.compute_dtype,
                ),
                requires_grad=False,
            ),
        )

        self.register_parameter(
            "qzeros",
            torch.nn.Parameter(
                torch.empty(
                    (grouped_rows, self.out_features // pack_factor),
                    dtype=self.pack_dtype,
                ),
                requires_grad=False,
            ),
        )

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((self.out_features,), dtype=self.compute_dtype),
            )
        else:
            self.bias = None

        self.weight_type = self.TYPE_MAP[(self.bits, self.sym)]
        self.has_zero_points = not self.sym

        self.register_buffer("input_perm", torch.empty(0, dtype=torch.int32))

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # Check the architecture before the runtime probe: the CUTLASS
        # ``sm100``/``sm110`` GEMM only targets NVIDIA tensor cores and the
        # extension cannot be built against HIP.
        if IS_ROCM:
            return False, NotImplementedError(SWORDFISH_ROCM_UNSUPPORTED)
        if not swordfish_extension_available():
            return False, ImportError(swordfish_extension_error())
        return True, None

    @classmethod
    def _validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        in_features = args.get("in_features")
        out_features = args.get("out_features")
        if in_features is not None and out_features is not None:
            supported, reason = check_swordfish_supports_shape(in_features, out_features)
            if not supported:
                return False, ValueError(reason)

        bits = args.get("bits")
        sym = args.get("sym", True)
        quant_type = cls.TYPE_MAP.get((bits, sym))
        if quant_type is None:
            return False, ValueError(f"AwqSwordfishLinear does not support bits={bits}, sym={sym}")
        if quant_type not in query_swordfish_supported_quant_types(zero_points=not sym):
            return False, ValueError(
                f"Swordfish does not support AWQ {bits}-bit weights with sym={sym} (zero_points={not sym})"
            )

        group_size = args.get("group_size")
        dtype = args.get("dtype") or torch.float16
        if group_size not in query_swordfish_supported_group_sizes(dtype):
            return False, ValueError(
                f"Swordfish does not support group_size={group_size} for dtype={dtype}"
            )

        if in_features is not None and group_size is not None and group_size != -1:
            if in_features % group_size != 0 or group_size % 32 != 0:
                return False, ValueError(
                    f"AwqSwordfishLinear requires in_features % group_size == 0 and group_size % 32 == 0, "
                    f"got in_features={in_features}, group_size={group_size}"
                )

        return True, None

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            if IS_ROCM:
                raise NotImplementedError("Swordfish kernel is not supported on ROCm.")
            targets = (
                (device,)
                if isinstance(device, torch.device)
                else tuple(torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count()))
            )
            if not targets:
                raise NotImplementedError("Swordfish kernel requires CUDA.")
            for target in targets:
                if not _validate_swordfish_device_support(target):
                    raise NotImplementedError(swordfish_runtime_error(target))

    def post_init(self):
        device = self.qweight.device

        # Repack the AWQ N-packed words into the contiguous GPTQ K-packed
        # layout expected by swordfish_prepack_B without materialising the
        # full [K, N] int32/int64 code matrices.
        packed = repack_awq_packed_to_gptq(
            self.qweight.data,
            self.weight_type,
            _awq_undo_interleave_order(self.bits),
        )

        prepacked = swordfish_prepack_B(
            packed,
            self.in_features,
            self.out_features,
            num_bits=self.bits,
            perm=None,
        )
        replace_parameter(
            self,
            "qweight",
            torch.nn.Parameter(prepacked.contiguous(), requires_grad=False),
        )

        scales = self.scales.data.contiguous()
        if scales.dtype != self.compute_dtype:
            scales = scales.to(self.compute_dtype)
        replace_parameter(
            self,
            "scales",
            torch.nn.Parameter(scales, requires_grad=False),
        )

        effective_group_size = self.in_features if self.requested_group_size == -1 else self.group_size
        num_groups = self.in_features // effective_group_size

        expected_zp = 1 << (self.bits - 1)
        if self.sym:
            # Symmetric AWQ checkpoints are consumed without zero points, but
            # only if the stored zero points are exactly 2^(bits-1).
            qzeros_unpacked = _unpack_cols_torch(
                self.qzeros,
                self.bits,
                num_groups,
                self.out_features,
            )
            qzeros_unpacked = _undo_awq_interleave(qzeros_unpacked, self.bits)
            if torch.any(qzeros_unpacked != expected_zp):
                raise ValueError(
                    f"AwqSwordfishLinear symmetric checkpoint expects all zero points "
                    f"to be {expected_zp} (2^(bits-1))."
                )

        if self.has_zero_points:
            qzeros_unpacked = _unpack_cols_torch(
                self.qzeros,
                self.bits,
                num_groups,
                self.out_features,
            )
            qzeros_unpacked = _undo_awq_interleave(qzeros_unpacked, self.bits)

            half_range = float(1 << (self.bits - 1))
            qzeros_fp = ((half_range - qzeros_unpacked.to(scales.dtype)) * scales).contiguous()
            replace_parameter(
                self,
                "qzeros",
                torch.nn.Parameter(qzeros_fp, requires_grad=False),
            )
        else:
            replace_parameter(
                self,
                "qzeros",
                torch.nn.Parameter(
                    torch.empty(0, dtype=scales.dtype, device=device), requires_grad=False
                ),
            )

        self.input_perm = torch.empty(0, dtype=torch.int32, device=device)

        if self.bias is not None:
            # ``bias`` is checkpoint state: keep its stored width and values.
            # The forward uses a wide epilogue instead of narrowing it here.
            self.bias = self.bias.to(device=device)

        super().post_init()
        self._native_shuffled = True

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "input_perm") and self.input_perm is not None:
            buf.append(self.input_perm)
        return buf

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        # Keep the native ABI independent of the caller's input strides.
        input_2d = pack_activation(x, None)

        group_scales = self.scales
        if group_scales.dtype != input_2d.dtype:
            group_scales = group_scales.to(dtype=input_2d.dtype)

        group_zeros = self.qzeros if self.has_zero_points else None
        if group_zeros is not None and group_zeros.dtype != input_2d.dtype:
            group_zeros = group_zeros.to(dtype=input_2d.dtype)

        kernel_group_size = -1 if self.requested_group_size == -1 else self.group_size
        if self.bias is not None:
            output = _wide_bias_linear(
                input_2d,
                self.qweight,
                group_scales,
                group_zeros,
                self.bias,
                bits=self.bits,
                group_size=kernel_group_size,
                in_features=self.in_features,
                out_features=self.out_features,
            )
        else:
            output = swordfish_mm(
                a=input_2d,
                b_packed=self.qweight,
                group_scales=group_scales,
                group_size=kernel_group_size,
                size_k=self.in_features,
                size_n=self.out_features,
                group_zps=group_zeros,
                num_bits=self.bits,
                dense_m_override=self.kernel.swordfish_dense_m,
                deterministic=self.kernel.swordfish_deterministic,
            )

        result = output.reshape(x.shape[:-1] + (self.out_features,))
        if self.adapter is not None:
            result = self.adapter.apply(x=x, out=result)

        return result


__all__ = ["SwordfishLinear", "AwqSwordfishLinear"]
