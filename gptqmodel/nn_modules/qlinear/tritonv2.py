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
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._g_idx import validate_g_idx_bounds
from .torch import TorchLinear


log = setup_logger()


_validate_g_idx_bounds = validate_g_idx_bounds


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
            **kwargs)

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
            return False, ImportError(
                f"triton version must be >= 2.0.0: actual = {triton_version}"
            )

        # GIL=0 is tested with Triton 3.4.0 and it works
        if has_gil_disabled() and triton_v < version.parse("3.4.0"):
            return False, RuntimeError(
                "GIL is disabled and not compatible with current Triton. "
                "Please upgrade to Triton >= 3.4.0"
            )

        return True, None

    @classmethod
    def validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        device = args.get('device')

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
        _validate_g_idx_bounds(
            self.g_idx, self.scales, layer_name=type(self).__name__
        )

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
