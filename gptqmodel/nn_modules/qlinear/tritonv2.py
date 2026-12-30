# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from functools import lru_cache
from typing import Optional, Tuple

import torch

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.python import has_gil_disabled
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._g_idx import validate_g_idx_bounds
from ._numerics import linear_wide_bias_tiled, wide_bias_is_tileable
from .torch import TorchLinear


log = setup_logger()


_validate_g_idx_bounds = validate_g_idx_bounds


# The range-safe fallback below used to reconstruct the full FP32 weight and
# the full FP32 activation/product planes.  Large prefill batches now decode
# one aligned output-column tile at a time and reduce bounded row chunks into
# one preallocated activation-dtype output.  Decode-sized and mid batches keep
# the untiled path because splitting their GEMMs measured slower than the
# extra transient allocation.
_WIDE_PREFILL_MIN_ROWS = 2048
_WIDE_PREFILL_MIN_WEIGHT_BYTES = 64 * 1024 * 1024
_WIDE_PREFILL_WIDE_WEIGHT_BYTES = 128 * 1024 * 1024
_WIDE_PREFILL_COLUMNS = 1024
_WIDE_PREFILL_WIDE_COLUMNS = 2048
_WIDE_PREFILL_MAX_TILE_BYTES = 128 * 1024 * 1024
_WIDE_PREFILL_CHUNK_BYTES = 256 * 1024 * 1024
_WIDE_TILE_ALIGN = 32


def _wide_tile_plan(in_features: int, out_features: int, rows: int) -> Tuple[int, int] | None:
    """Return ``(columns, chunk_bytes)`` for a tiled FP32 decode, or ``None``.

    Only large prefills pay for extra dequant and GEMM launches.  A full FP32
    weight below 64 MiB stays on the untiled path.  Weights up to 128 MiB use
    2048-column tiles so the GEMM stays wide, while larger weights use
    1024-column tiles to keep each tile near cache capacity.  A tile wider
    than 128 MiB is halved until it fits.  Batches whose FP32 activation plane
    exceeds the chunk budget stay untiled so the helper never repeats the
    promotion for every column tile.
    """

    if (
        in_features <= 0
        or out_features < _WIDE_TILE_ALIGN
        or rows < _WIDE_PREFILL_MIN_ROWS
        or rows * in_features * 4 > _WIDE_PREFILL_CHUNK_BYTES
    ):
        return None

    full_bytes = in_features * out_features * 4
    if full_bytes < _WIDE_PREFILL_MIN_WEIGHT_BYTES:
        return None
    target = _WIDE_PREFILL_WIDE_COLUMNS if full_bytes <= _WIDE_PREFILL_WIDE_WEIGHT_BYTES else _WIDE_PREFILL_COLUMNS
    while target > _WIDE_TILE_ALIGN and in_features * target * 4 > _WIDE_PREFILL_MAX_TILE_BYTES:
        target //= 2
    columns = min(target, out_features)
    if columns >= out_features or columns < _WIDE_TILE_ALIGN:
        return None
    return columns, _WIDE_PREFILL_CHUNK_BYTES


class TritonV2Linear(TorchLinear):
    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TRITON]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ: 40, FORMAT.GPTQ_V2: 40}
    SUPPORTS_BITS = [2, 4, 8]
    SUPPORTS_GROUP_SIZE = [-1, 16, 32, 64, 128, 256, 512, 1024]
    SUPPORTS_DESC_ACT = [True, False]
    SUPPORTS_SYM = [True, False]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = True
    SUPPORTS_AUTO_PADDING = True
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [32]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [32]

    # TODO: ROCM also has Triton support. Need to validate ROCM for triton
    SUPPORTS_DEVICES = [DEVICE.CUDA]  # Intel XPU can use Triton but this has not been validated yet
    # `post_init` only validates g_idx bounds with CPU Torch ops; the Triton
    # kernel runs after the offload hook materializes the layer on the execution
    # device, so a CPU-mapped layer loads correctly.
    SUPPORTS_CPU_OFFLOAD = True
    SUPPORTS_PLATFORM = [PLATFORM.LINUX, PLATFORM.WIN32]
    SUPPORTS_PACK_DTYPES = [torch.int32, torch.int16, torch.int8]
    SUPPORTS_ADAPTERS = [Lora]

    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]

    REQUIRES_FORMAT_V2 = True

    # GB10 (sm_121), torch 2.11.0+cu130: eager=True, graph_breaks=2 (the tensor
    # `_version` read in the weight-cache key), so dynamo/aot/inductor reject
    # it; explicit CUDA-graph capture succeeds and matches eager.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = True

    # for transformers/optimum tests compat
    QUANT_TYPE = "tritonv2"

    """
    Triton v2 quantized linear layer.

    Calls dequant kernel (see triton_utils/dequant) to dequantize the weights then uses
    torch.matmul to compute the output whereas original `triton` quantized linear layer fused
    dequant and matmul into single kernel.add()
    """

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features,
        out_features,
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
            backend=kwargs.pop("backend", BACKEND.GPTQ_TRITON),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # Probe the runtime here and report a failure instead of raising. The
        # base ``validate`` consults ``cached_validate_once`` before any shape
        # checks, so a missing/incompatible Triton must fail closed: otherwise
        # selection accepts this kernel and the first forward import fails.
        try:
            import triton  # noqa: F401  # validate Triton is importable
            import triton.language as tl  # noqa: F401  # ensure Triton language bindings load
            from packaging import version
            from triton import __version__ as triton_version

            from ..triton_utils.dequant import QuantLinearFunction  # noqa: F401  # dependency check for validate_once
        except Exception as exc:
            return False, exc

        triton_v = version.parse(triton_version)

        if triton_v < version.parse("2.0.0"):
            return False, ImportError(f"triton version must be >= 2.0.0: actual = {triton_version}")

        # GIL=0 is tested with Triton 3.4.0 and it works
        if has_gil_disabled() and triton_v < version.parse("3.4.0"):
            return False, RuntimeError(
                "GIL is disabled and not compatible with current Triton. Please upgrade to Triton >= 3.4.0"
            )

        return True, None

    @classmethod
    def validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        device = args.get("device")

        ok, error = cls.cached_validate_once()
        if not ok:
            return False, error

        if device == DEVICE.XPU and not triton_xpu_available():
            return False, RuntimeError("The Triton GPTQ decoder failed its Intel XPU runtime check.")

        return cls._validate(**args)

    def post_init(self):
        super().post_init()

        # The Triton dequant kernel indexes the per-group scales/qzeros buffers
        # with the checkpoint's g_idx and performs no upper-bound check (only a
        # negative-value wrap), so a crafted g_idx entry >= num_groups reads out
        # of bounds on the device (CWE-125). Validate once here at load — the
        # Torch backend's scales[g_idx] gather already faults safely on the same
        # input — instead of letting the raw value reach the kernel.
        _validate_g_idx_bounds(self.g_idx, self.scales, layer_name=type(self).__name__)

    def _wide_fallback_plan(self, x: torch.Tensor) -> Tuple[int, int, torch.dtype] | None:
        """Return the bounded tiled plan for an overflowing activation forward."""

        if self.adapter is not None or self.planar or IS_ROCM:
            return None
        if torch.is_grad_enabled() or dynamo_is_compiling():
            return None
        if x.device.type != "cuda" or not x.is_contiguous():
            return None
        if not wide_bias_is_tileable(self.bias, self.out_features):
            return None
        if self.bits not in (2, 4, 8) or self.pack_dtype_bits not in (8, 16, 32):
            return None
        pack_scale = self.pack_dtype_bits // self.bits
        if pack_scale < 1 or 32 % pack_scale:
            return None
        if self.qzero_format() != 2:
            return None
        if self.out_features % _WIDE_TILE_ALIGN:
            return None
        if self.g_idx.ndim != 1 or self.g_idx.shape[0] != self.in_features:
            return None
        tensors = (self.qweight, self.scales, self.qzeros, self.g_idx)
        if any(tensor.device != x.device for tensor in tensors):
            return None
        qweight, scales, qzeros, g_idx = tensors
        if not (
            qweight.is_contiguous() and scales.is_contiguous() and qzeros.is_contiguous() and g_idx.is_contiguous()
        ):
            return None
        num_groups = scales.shape[0]
        expected_qweight = (
            (self.in_features + pack_scale - 1) // pack_scale,
            self.out_features,
        )
        if qweight.shape != expected_qweight or scales.shape != (num_groups, self.out_features):
            return None
        expected_zeros = (num_groups, self.out_features // pack_scale)
        if qzeros.shape != expected_zeros:
            return None
        rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
        if (
            max(
                self.in_features * self.out_features,
                qweight.numel(),
                scales.numel(),
                rows * self.out_features,
            )
            >= 2**31
        ):
            return None
        # The range-safe fallback writes its decoded weight in FP32.  A
        # pathological checkpoint whose decoded weight exceeds FP32 keeps the
        # existing Torch FP64 path.
        decode_dtype = self._forward_decode_dtype(x.dtype)
        if decode_dtype != torch.float32:
            return None
        wide_bytes = (
            8 if (x.dtype == torch.float64 or (self.bias is not None and self.bias.dtype == torch.float64)) else 4
        )
        if rows * self.in_features * wide_bytes > _WIDE_PREFILL_CHUNK_BYTES:
            return None
        plan = _wide_tile_plan(self.in_features, self.out_features, rows)
        if plan is None:
            return None
        return plan[0], plan[1], decode_dtype

    def _forward_wide_tiled(self, x: torch.Tensor, out_shape) -> Optional[torch.Tensor]:
        """Reduce an overflowing activation-dtype forward in bounded tiles."""

        plan = self._wide_fallback_plan(x)
        if plan is None:
            return None
        columns, chunk_bytes, decode_dtype = plan

        from ..triton_utils.dequant import dequant

        def weight_tile(start: int, stop: int) -> torch.Tensor:
            return dequant(
                decode_dtype,
                self.qweight,
                self.scales,
                self.qzeros,
                self.g_idx,
                self.bits,
                self.pack_dtype_bits,
                self.maxq,
                columns=(start, stop),
            )

        out = linear_wide_bias_tiled(
            x,
            weight_tile,
            self.out_features,
            self.bias,
            tile_width=columns,
            weight_dtype=decode_dtype,
            chunk_bytes=chunk_bytes,
        )
        return out if out.shape == out_shape else out.reshape(out_shape)

    def forward(self, x):
        if self.training:
            return super().forward(x)

        if x.numel() == 0:
            # The Torch empty-batch path validates the width and keeps the
            # input, scales, bias and adapter connected to autograd without
            # decoding the weight or launching a zero-grid kernel.
            return super().forward(x)

        if torch.is_grad_enabled() and self.scales is not None and self.scales.requires_grad:
            # QuantLinearFunction differentiates only the input and bias. Keep
            # scale gradients on the differentiable Torch decode path.
            return super().forward(x)

        from ..triton_utils.dequant import QuantLinearFunction

        out_shape = x.shape[:-1] + (self.out_features,)
        x2 = self._apply_rotation_to_input(x.reshape(-1, x.shape[-1]))
        input_scale = self._input_channel_scale()
        out = self._try_forward_fused(x2, out_shape, input_scale)
        if out is not None:
            return out

        # The Triton decoder writes to the activation dtype. If a decoded
        # weight would overflow there, use the range-safe Torch reduction.
        if not self._decoded_weight_fits(x.dtype):
            if input_scale is None and x2.ndim == 2 and x2.shape[0] >= _WIDE_PREFILL_MIN_ROWS:
                out = self._forward_wide_tiled(x2, out_shape)
                if out is not None:
                    return out
            if self._should_use_streaming(x2):
                return self._forward_streaming(x2, out_shape)
            return self._forward_dequantized(x2, out_shape, input_scale)

        out = QuantLinearFunction.apply(
            x2,
            self.qweight,
            self.scales,
            self.qzeros,
            self.g_idx,
            self.bits,
            self.pack_dtype_bits,
            self.maxq,
            self.bias,
        ).reshape(out_shape)

        if self.adapter:
            out = finish_adapter(x2.reshape(x.shape), out, self.adapter)

        return out.to(dtype=x.dtype)


__all__ = ["TritonV2Linear"]


def triton_xpu_available():
    try:
        return _probe_decoder(torch.device("xpu", torch.xpu.current_device()))
    except Exception:
        return False


@lru_cache
def _probe_decoder(device):
    """Check the actual packed decoder once per device without consuming RNG state."""
    from ..triton_utils.dequant import dequant

    weights = torch.full((4, 32), 0x33333333, dtype=torch.int32, device=device)
    zeros = torch.full((1, 4), 0x11111111, dtype=torch.int32, device=device)
    scales = torch.full((1, 32), 0.5, dtype=torch.float16, device=device)
    groups = torch.zeros(32, dtype=torch.int32, device=device)
    result = dequant(torch.float16, weights, scales, zeros, groups, 4, 32, 15)
    return torch.equal(result, scales.new_ones((32, 32)))
