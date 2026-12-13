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
        # log.debug(f"triton register_buffers: {register_buffers}")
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

        # if self.group_size != self.in_features:
        #     self.padded_infeatures = self.in_features + (-self.in_features % self.group_size)
        # else:
        #     self.padded_infeatures = self.in_features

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
            from ..triton_utils.mixin import TritonModuleMixin  # noqa: F401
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

        # xpu requires extra runtime checks to see if triton actually works
        if device == DEVICE.XPU and not triton_xpu_available():
            return False, ValueError(
                "Trying to use the triton backend and xpu device, but it could not be imported. Please install triton by [intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton)")

        ok, error = cls.cached_validate_once()
        if not ok:
            return False, error

        return cls._validate(**args)

    def post_init(self):
        # if self.padded_infeatures != self.in_features:
        #     self.qweight.resize_(self.padded_infeatures // self.pack_factor, self.out_features)
        #     self.qzeros.resize_(
        #         math.ceil(self.padded_infeatures / self.group_size),
        #         self.out_features // self.pack_factor
        #     )
        #     self.scales.resize_((math.ceil(self.padded_infeatures / self.group_size), self.out_features), )
        #     self.g_idx = torch.tensor([i // self.group_size for i in range(self.padded_infeatures)], dtype=torch.int32,
        #                               device=self.g_idx.device)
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

        if x.numel() == 0 and x.shape[-1] == self.in_features:
            out = super().forward(x)
            if torch.is_grad_enabled() and self.bias is not None and self.bias.requires_grad:
                # The Triton autograd function also returns a zero bias gradient.
                out = out + self.bias.to(dtype=out.dtype)
            return out

        from ..triton_utils.dequant import QuantLinearFunction

        # The fused GEMV / small-M GEMM already dispatch from
        # ``TorchLinear._forward_eager`` on Ada, Blackwell and ROCm.  This
        # backend used to bypass them and always dequantize the whole weight,
        # which made decode slower than ``BACKEND.TORCH`` on the same hardware.
        x2 = x.reshape(-1, x.shape[-1])
        if self._can_use_rocm_gemv(x2) or self._can_use_rocm_gemm(x2):
            x2 = self._apply_rotation_to_input(x2)
            return TorchLinear._forward_eager(
                self, x2, x.shape[:-1] + (self.out_features,)
            )

        # ``QuantLinearFunction`` decodes the packed weight into the activation
        # dtype before the matmul, so a decoded weight outside that dtype's
        # finite range becomes ``inf`` and ``0 * inf`` becomes ``NaN`` (#5738).
        # The fused gates above already reject that case; this covers the
        # whole-weight decode. Keep the #5606 range-safe decode: the parent
        # widens the decode and reduction when the reconstructed weight does
        # not fit the activation dtype. Checking here keeps the hot fused path
        # on its single existing range check.
        if not self._decoded_weight_fits(x.dtype):
            return super().forward(x)

        x = self._apply_rotation_to_input(x)

        # if in_features is padded, we need to pad the input as well
        # if x.size(-1) != self.padded_infeatures:
        #     x = F.pad(x, (0, self.padded_infeatures - self.in_features))

        out_shape = x.shape[:-1] + (self.out_features,)

        out = QuantLinearFunction.apply(
            x.reshape(-1, x.shape[-1]),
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
            out = self.adapter.apply(x=x, out=out)

        return out.to(dtype=x.dtype)


__all__ = ["TritonV2Linear"]


# test triton on XPU to ensure special Intel/Triton is installed as we cannot check based on triton package meta data
def triton_test_add(x: torch.Tensor, y: torch.Tensor):
    import triton  # noqa: F401  # ensure Triton language bindings load
    import triton.language as tl  # noqa: F401  # ensure Triton language bindings load

    from gptqmodel.utils.triton_jit import jit as triton_jit

    # don't put it on top-level to avoid crash if triton was not installed
    @triton_jit
    def add_kernel(x_ptr,  # *Pointer* to first input vector.
                   y_ptr,  # *Pointer* to second input vector.
                   output_ptr,  # *Pointer* to output vector.
                   n_elements,  # Size of the vector.
                   BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                   ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y  # noqa: F841

    output = torch.empty_like(x)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


@lru_cache
def triton_xpu_available():
    size = 1024
    x = torch.rand(size, device='xpu:0')
    y = torch.rand(size, device='xpu:0')

    try:
        triton_test_add(x, y)
        return True
    except Exception:
        return False
