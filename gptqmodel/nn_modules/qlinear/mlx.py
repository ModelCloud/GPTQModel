# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq
# Marlin format: IST-DASLab contributors, MIT, https://github.com/IST-DASLab/marlin
# BitBLAS format: Microsoft Research contributors, Apache-2.0, https://github.com/microsoft/BitBLAS
# Format references: Paro (z-lab), QQQ (vLLM, Apache-2.0), GGUF (ggml-org),
# and bitsandbytes (Tim Dettmers and contributors); their licenses are noted
# in the source implementations and method-specific runtime modules.
"""Validated GPT-QModel checkpoint holders for MLX native linear inference."""

import platform
from importlib import import_module

import numpy as np
import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD, SINQ_SUPPORTED_GROUP_SIZES
from ...quantization import fitq_codec as codec
from ...quantization.cptc_yaqa import TILE_COLUMNS
from ...utils.backend import BACKEND
from ...utils.mlx_packing import (
    repack_awq,
    repack_awq_4bit,
    repack_awq_bitblas,
    repack_awq_gemv,
    repack_awq_gemv_fast,
    repack_gptq,
    repack_gptq_bitblas,
)
from . import AWQuantLinear, BaseQuantLinear, GPTQQuantLinear
from ._compile_support import COMPILE_LEVEL
from .bitsandbytes import BitsAndBytesLinear
from .cptc import CPTCLinear
from .fitq import FITQLinear
from .gemv_awq import AwqGEMVLinear
from .gemv_fast_awq import AwqGEMVFastLinear, LLMAwqLinear
from .gguf import GGUFTorchLinear
from .llvq_torch import LLVQLinear
from .macaq import MacaqLinear
from .nf12 import NF12Linear
from .nvfp4 import NVFP4Linear
from .paro import ParoLinear
from .qqq import QQQTorchLinear
from .sinq import SinqLinear
from .tetra_torch import TetraLinear
from .torch import TorchLinear
from .torch_awq import AwqTorchLinear
from .tt_blockfloat import (
    BLOCKFLOAT_BLOCK,
    TTBlockfloatEmbedding,
    TTBlockfloatLinear,
    packed_code_bytes,
)
from .twla import TwlaTorchLinear
from .vptq_torch import VPTQLinear


class _MlxLinearContract:
    """Share the MLX runtime and packed-layout checks across GPTQ and AWQ."""

    tp_layout = None

    MODEL_FRAME_WEIGHT_SUPPORTED = False
    MODEL_FRAME_WEIGHT_LAYOUT = None

    def __init__(self, *args, **kwargs):
        if kwargs.setdefault("backend", BACKEND.MLX) != BACKEND.MLX:
            raise ValueError("MLX quantized linear requires backend=BACKEND.MLX")
        super().__init__(*args, **kwargs)

    @classmethod
    def validate_once(cls):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return False, NotImplementedError("MLX quantized linear requires Apple Silicon")
        try:
            import mlx.core as mx
            import_module("mlx_lm")
        except ImportError:
            return False, ImportError("Install gptqmodel[mlx] for MLX inference")
        if not mx.metal.is_available():
            return False, NotImplementedError("MLX quantized linear requires Metal")
        return True, None

    @classmethod
    def _validate_source(cls, **kwargs):
        """Validate a packed source layer for the host-side numpy repack.

        ``pack_source`` only decodes and repacks checkpoint words in numpy, so
        it runs on any OS. Apple Silicon and Metal are requirements of the MLX
        runtime, enforced by :meth:`validate_once` when the loader instantiates
        the kernel, not of the export/convert path. The repack emits float16
        MLX scales regardless of the checkpoint's storage dtype, so callers
        pass ``dtype=None`` and let ``pack_source`` perform the cast.
        """
        return cls._validate(check_platform=False, **kwargs)

    @classmethod
    def _validate(cls, **kwargs):
        ok, err = super()._validate(**kwargs)
        if not ok:
            return ok, err
        group_size = kwargs.get("group_size", 128)
        in_features = kwargs.get("in_features")
        effective_group_size = in_features if group_size == -1 else group_size
        supported = (effective_group_size in (16, 32, 64, 128, 256, 512, 1024)
                     or (group_size == -1 and (in_features is None or (in_features >= 128 and in_features % 128 == 0))))
        if not supported:
            return False, NotImplementedError(
                f"MLX affine conversion cannot map group_size {effective_group_size} to a supported group"
            )
        if effective_group_size == 16 and in_features is not None and in_features % 32:
            return False, NotImplementedError("MLX group-16 inference requires in_features divisible by 32")
        return True, None

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls.SOURCE_LINEAR):
            return False
        ok, _ = cls._validate_source(
            bits=module.bits,
            group_size=module.requested_group_size,
            desc_act=module.desc_act,
            sym=module.sym,
            in_features=module.in_features,
            out_features=module.out_features,
            pack_dtype=getattr(module, "pack_dtype", torch.int32),
            dtype=None,
            device=DEVICE.MPS,
            adapter=module.adapter,
        )
        return ok and cls._source_layout_compatible(module)

    @classmethod
    def mlx_params(cls, module):
        # MLX affine accepts 32–128 values per group and no native 7-bit codes.
        # Group 16 is split across two group-32 matmuls in MlxGroup16Linear.
        return {"group_size": max(32, min(module.group_size, 128)),
                "bits": 8 if module.bits == 7 else module.bits, "mode": "affine"}

    @classmethod
    def pack_source(cls, module):
        """Return MLX affine weight arrays and the layer's quantization config."""
        if not cls.source_compatible(module):
            raise ValueError(f"{cls.__name__} cannot consume this packed layer")
        args = (
            module.qweight.detach().to("cpu").numpy(),
            module.qzeros.detach().to("cpu").numpy(),
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features,
            module.out_features,
        )
        weight, scales, biases = cls.REPACK(*args, module.bits, getattr(module, "planar", False))
        params = cls.mlx_params(module)
        group_size = params["group_size"]
        if module.group_size > group_size:
            repeats = module.group_size // group_size
            scales = scales.repeat(repeats, axis=1)
            biases = biases.repeat(repeats, axis=1)
        return weight, scales, biases, params

    def forward(self, _x):
        raise RuntimeError("MLX checkpoint holders must be converted to mlx.nn.QuantizedLinear before inference")


class MlxQuantLinear(_MlxLinearContract, TorchLinear):
    """GPTQ v2 holder validated by GPT-QModel, then transferred to MLX."""

    # MLX arrays; mx.compile owns the graph

    # Loader AUTO selects MLX only for inference; direct backend selection uses this registry entry.
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.GPTQ,),
        formats={
            FORMAT.GPTQ: 0,
            FORMAT.GPTQ_V2: 0,
            FORMAT.GPTQ_P: 0,
        },
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 16, 32, 64, 128, 256, 512, 1024),
        desc_act=(False,),
        sym=(True, False),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
        compile_eager_reason=TorchLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = TorchLinear
    REPACK = staticmethod(repack_gptq)

    @staticmethod
    def _source_layout_compatible(module):
        # GPTQ_P checkpoints store raw zero codes despite the holder's default
        # qzero_format metadata of 1; only legacy GPTQ subtracts one on disk.
        if module.qzero_format() != 2 and module.format != FORMAT.GPTQ_P:
            return False
        groups = module.in_features // module.group_size
        if (tuple(module.qweight.shape) != (module.in_features * module.bits // 32, module.out_features)
                or tuple(module.qzeros.shape) != (groups, module.out_features * module.bits // 32)
                or tuple(module.scales.shape) != (groups, module.out_features)
                or tuple(module.g_idx.shape) != (module.in_features,)):
            return False
        expected = torch.arange(module.in_features, device=module.g_idx.device) // module.group_size
        return torch.equal(module.g_idx, expected)

class GPTQMarlinMlxQuantLinear(_MlxLinearContract, TorchLinear):
    """Legacy Marlin checkpoint holder transcoded to packed GPTQ MLX inference."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.MARLIN: 0},
        bits=(4, 8),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(False,),
        sym=(True,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
        compile_eager_reason=TorchLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = TorchLinear
    REPACK = staticmethod(repack_gptq)

    @staticmethod
    def _source_layout_compatible(module):
        if module.format != FORMAT.MARLIN or module.qzero_format() == 2:
            return False
        groups = module.in_features // module.group_size
        if (tuple(module.qweight.shape) != (module.in_features * module.bits // 32, module.out_features)
                or tuple(module.qzeros.shape) != (groups, module.out_features * module.bits // 32)
                or tuple(module.scales.shape) != (groups, module.out_features)
                or tuple(module.g_idx.shape) != (module.in_features,)):
            return False
        expected = torch.arange(module.in_features, device=module.g_idx.device) // module.group_size
        return torch.equal(module.g_idx, expected)

    @classmethod
    def pack_source(cls, module):
        # Legacy FORMAT.MARLIN checkpoints retain GPTQ-v1's stored
        # zero-minus-one convention. Marlin CUDA drops qzeros because the
        # format is symmetric; MLX needs the actual zero.
        if not cls.source_compatible(module):
            raise ValueError("GPTQMarlinMlxQuantLinear cannot consume this Marlin checkpoint")
        qzeros = module.qzeros.detach().to("cpu").numpy().astype(np.uint32)
        mask = (1 << module.bits) - 1
        per_word = 32 // module.bits
        shifts = np.arange(per_word, dtype=np.uint32) * module.bits
        zeros = ((qzeros[..., None] >> shifts) & mask) + 1
        repacked_zeros = np.bitwise_or.reduce(
            (zeros & mask).astype(np.uint32) << shifts,
            axis=-1,
        ).astype(np.int32)
        weight, scales, biases = repack_gptq(
            module.qweight.detach().to("cpu").numpy(),
            repacked_zeros,
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features,
            module.out_features,
            module.bits,
            False,
        )
        params = cls.mlx_params(module)
        if module.group_size > params["group_size"]:
            repeats = module.group_size // params["group_size"]
            scales = scales.repeat(repeats, axis=1)
            biases = biases.repeat(repeats, axis=1)
        return weight, scales, biases, params


class GPTQBitBLASMlxQuantLinear(_MlxLinearContract, GPTQQuantLinear):
    """BitBLAS checkpoint holder transcoded to packed GPTQ MLX inference."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.BITBLAS: 0},
        bits=(2, 4, 8),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(False,),
        sym=(True, False),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    def __init__(
        self,
        bits,
        group_size,
        sym,
        desc_act,
        in_features,
        out_features,
        bias=False,
        pack_dtype=torch.int32,
        adapter=None,
        register_buffers=True,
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
            adapter=adapter,
            register_buffers=False,
            format=FORMAT.BITBLAS,
            **kwargs,
        )
        if not register_buffers:
            return
        groups = self.in_features // self.group_size
        self.register_buffer(
            "qweight",
            torch.zeros(
                (self.out_features, self.in_features * self.bits // 8),
                dtype=torch.int8,
            ),
        )
        self.register_buffer(
            "scales",
            torch.zeros((self.out_features, groups), dtype=torch.float16),
        )
        zero_shape = (
            (groups, self.out_features * self.bits // 8)
            if not self.sym else (0,)
        )
        self.register_buffer("qzeros", torch.zeros(zero_shape, dtype=torch.int8))
        if bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls):
            return False
        ok, _ = cls._validate_source(
            bits=module.bits,
            group_size=module.requested_group_size,
            desc_act=module.desc_act,
            sym=module.sym,
            in_features=module.in_features,
            out_features=module.out_features,
            pack_dtype=module.pack_dtype,
            dtype=None,
            device=DEVICE.MPS,
            adapter=module.adapter,
        )
        groups = module.in_features // module.group_size
        zero_shape = (0,) if module.sym else (
            groups,
            module.out_features * module.bits // 8,
        )
        return ok and (
            tuple(module.qweight.shape)
            == (module.out_features, module.in_features * module.bits // 8)
            and tuple(module.scales.shape) == (module.out_features, groups)
            and tuple(module.qzeros.shape) == zero_shape
        )

    @classmethod
    def pack_source(cls, module):
        if not cls.source_compatible(module):
            raise ValueError("BitBLAS GPTQ layout cannot be transferred to MLX")
        weight, scales, biases = repack_gptq_bitblas(
            module.qweight.detach().cpu().numpy(),
            module.qzeros.detach().cpu().numpy(),
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features,
            module.out_features,
            module.bits,
            module.sym,
        )
        params = cls.mlx_params(module)
        if module.group_size > params["group_size"]:
            repeats = module.group_size // params["group_size"]
            scales = scales.repeat(repeats, axis=1)
            biases = biases.repeat(repeats, axis=1)
        return weight, scales, biases, params


class AwqMlxQuantLinear(_MlxLinearContract, AwqTorchLinear):
    """AWQ GEMM holder validated by GPT-QModel, then transferred to MLX."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 0},
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(False,),
        sym=(True, False),
        in_features_divisible_by=(8,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = AwqTorchLinear
    REPACK = staticmethod(repack_awq)

    @staticmethod
    def _source_layout_compatible(module):
        if isinstance(module, ParoLinear):
            return False
        groups = module.in_features // module.group_size
        return (
            tuple(module.qweight.shape) == (
                module.in_features, (module.out_features * module.bits + 31) // 32,
            )
            and tuple(module.qzeros.shape) == (
                groups, (module.out_features * module.bits + 31) // 32,
            )
            and tuple(module.scales.shape) == (groups, module.out_features)
        )


class AWQMarlinMlxQuantLinear(AwqMlxQuantLinear):
    """AWQ Marlin checkpoint holder transcoded to packed MLX inference."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.MARLIN: 0},
        bits=(4, 8),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(8,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )


class AWQBitBLASMlxQuantLinear(_MlxLinearContract, AWQuantLinear):
    """AWQ BitBLAS checkpoint holder transcoded to packed MLX inference."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.BITBLAS: 0},
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(16,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    def __init__(
        self,
        bits,
        group_size,
        sym,
        desc_act,
        in_features,
        out_features,
        bias=False,
        pack_dtype=torch.int32,
        adapter=None,
        register_buffers=True,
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
            adapter=adapter,
            register_buffers=False,
            **kwargs,
        )
        self.format = FORMAT.BITBLAS
        if not register_buffers:
            return
        groups = self.in_features // self.group_size
        self.register_buffer(
            "qweight",
            torch.zeros(
                (self.out_features, self.in_features * self.bits // 8),
                dtype=torch.int8,
            ),
        )
        self.register_buffer(
            "qzeros",
            torch.zeros(
                (groups, self.out_features * self.bits // 8),
                dtype=torch.int8,
            ),
        )
        self.register_buffer(
            "scales",
            torch.zeros((self.out_features, groups), dtype=torch.float16),
        )
        if bias:
            self.register_buffer(
                "bias", torch.zeros(self.out_features, dtype=torch.float16),
            )
        else:
            self.bias = None

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls):
            return False
        ok, _ = cls._validate_source(
            bits=module.bits,
            group_size=module.requested_group_size,
            desc_act=module.desc_act,
            sym=module.sym,
            in_features=module.in_features,
            out_features=module.out_features,
            pack_dtype=module.pack_dtype,
            dtype=None,
            device=DEVICE.MPS,
            adapter=module.adapter,
        )
        groups = module.in_features // module.group_size
        return ok and (
            tuple(module.qweight.shape)
            == (module.out_features, module.in_features * module.bits // 8)
            and tuple(module.qzeros.shape)
            == (groups, module.out_features * module.bits // 8)
            and tuple(module.scales.shape) == (module.out_features, groups)
        )

    @classmethod
    def pack_source(cls, module):
        if not cls.source_compatible(module):
            raise ValueError("AWQ BitBLAS layout cannot be transferred to MLX")
        weight, scales, biases = repack_awq_bitblas(
            module.qweight.detach().cpu().numpy(),
            module.qzeros.detach().cpu().numpy(),
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features,
            module.out_features,
            module.bits,
        )
        params = cls.mlx_params(module)
        if module.group_size > params["group_size"]:
            repeats = module.group_size // params["group_size"]
            scales = scales.repeat(repeats, axis=1)
            biases = biases.repeat(repeats, axis=1)
        return weight, scales, biases, params


class AwqGemvMlxQuantLinear(_MlxLinearContract, AwqGEMVLinear):
    """AWQ GEMV output-major checkpoint holder converted to MLX affine."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMV: 0},
        bits=(4,),
        group_sizes=(-1, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(64,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = AwqGEMVLinear

    @classmethod
    def validate(cls, *args, **kwargs):
        # The CUDA GEMV holder limits normalized groups to 64/128. MLX can
        # split a full-width (-1) group into native affine groups exactly.
        return BaseQuantLinear.validate.__func__(cls, *args, **kwargs)

    @staticmethod
    def _source_layout_compatible(module):
        groups = module.in_features // module.group_size
        return (tuple(module.qweight.shape) == (module.out_features, module.in_features // 8)
                and module.qzeros.shape[0] == module.out_features
                and module.qzeros.shape[1] >= (groups + 7) // 8
                and module.scales.shape[0] == module.out_features
                and module.scales.shape[1] >= groups)

    @classmethod
    def pack_source(cls, module):
        import numpy as np

        if not cls.source_compatible(module):
            raise ValueError("AWQ GEMV layout cannot be transferred to MLX")
        weight, scales, biases = repack_awq_gemv(
            module.qweight.detach().cpu().numpy(), module.qzeros.detach().cpu().numpy(),
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features, module.out_features, module.group_size,
        )
        params = cls.mlx_params(module)
        if module.group_size > params["group_size"]:
            repeats = module.group_size // params["group_size"]
            scales, biases = np.repeat(scales, repeats, axis=1), np.repeat(biases, repeats, axis=1)
        return weight, scales, biases, params


class _MlxGemvFastTransfer(_MlxLinearContract):
    """Shared packed transfer for GEMV_FAST and LLM_AWQ checkpoint names."""

    @staticmethod
    def _source_layout_compatible(module):
        groups = module.in_features // module.group_size
        return (tuple(module.qweight.shape) == (module.out_features // 4, module.in_features)
                and tuple(module.scales.shape) == tuple(module._runtime_zeros().shape)
                and module.scales.shape[1] == module.out_features
                and module.scales.shape[0] >= groups)

    @classmethod
    def pack_source(cls, module):
        import numpy as np

        if not cls.source_compatible(module):
            raise ValueError("AWQ GEMV_FAST layout cannot be transferred to MLX")
        weight, scales, biases = repack_awq_gemv_fast(
            module.qweight.detach().cpu().numpy(),
            module._runtime_zeros().detach().cpu().numpy(),
            module.scales.detach().cpu().numpy(),
            module.in_features, module.out_features, module.group_size,
        )
        params = cls.mlx_params(module)
        if module.group_size > params["group_size"]:
            repeats = module.group_size // params["group_size"]
            scales, biases = np.repeat(scales, repeats, axis=1), np.repeat(biases, repeats, axis=1)
        return weight, scales, biases, params


class AwqGemvFastMlxQuantLinear(_MlxGemvFastTransfer, AwqGEMVFastLinear):
    """AWQ GEMV_FAST holder with exact packed MLX transfer."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMV_FAST: 0},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int16,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = AwqGEMVFastLinear


class LLMAwqMlxQuantLinear(_MlxGemvFastTransfer, LLMAwqLinear):
    """LLM_AWQ holder with exact packed MLX transfer."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.LLM_AWQ: 0},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int16,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = LLMAwqLinear


class ParoMlxQuantLinear(_MlxLinearContract, ParoLinear):
    """Paro holder with the source AWQ codes and learned rotation state."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.PARO,),
        formats={FORMAT.PARO: 0},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
        compile_eager_reason=ParoLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = ParoLinear
    REPACK = staticmethod(repack_awq_4bit)

    @staticmethod
    def _source_layout_compatible(module):
        groups = module.in_features // module.group_size
        if (tuple(module.qweight.shape) != (module.in_features, module.out_features // 8)
                or tuple(module.qzeros.shape) != (groups, module.out_features // 8)
                or tuple(module.scales.shape) != (groups, module.out_features)
                or tuple(module.theta.shape) != (module.krot, module.in_features // 2)
                or tuple(module.pairs.shape) != (module.krot, module.in_features)
                or tuple(module.channel_scales.shape) != (1, module.in_features)):
            return False
        pairs = module.pairs.detach().to("cpu", torch.int64).reshape(module.krot, groups, module.group_size)
        expected = torch.arange(module.group_size).expand(module.krot, groups, -1)
        return torch.equal(pairs.sort(dim=-1, stable=True).values, expected)


class QQQMlxQuantLinear(_MlxLinearContract, QQQTorchLinear):
    """QQQ holder for exact INT8 weights and dynamic input quantization on MLX."""

    # MLX arrays; mx.compile owns the graph
    # The torch parent opts into the #4669 policy (#5102), but MLX runs
    # mx.compile, not torch.compile: this holder was never traced or timed, so
    # it must not inherit that opt-in.

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.QQQ,),
        formats={FORMAT.QQQ: 0},
        bits=(4,),
        group_sizes=(-1, 128),
        desc_act=(True, False),
        sym=(True,),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(64,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = QQQTorchLinear

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, QQQTorchLinear):
            return False
        ok, _ = cls._validate_source(
            bits=module.bits, group_size=-1 if module.group_size == module.in_features else module.group_size,
            desc_act=module.desc_act, sym=module.sym,
            in_features=module.in_features, out_features=module.out_features,
            pack_dtype=torch.int32, dtype=torch.float16,
            device=DEVICE.MPS, adapter=module.adapter,
        )
        return ok and cls._source_layout_compatible(module)

    @staticmethod
    def _source_layout_compatible(module):
        return (tuple(module.B.shape) == (module.in_features // 16, module.out_features * 2)
                and tuple(module.s_channel.shape) == (1, module.out_features)
                and tuple(module.s_group.shape) ==
                ((module.in_features // module.group_size, module.out_features)
                 if module.group_size != module.in_features else (0,)))

    @classmethod
    def mlx_params(cls, module):
        # Whole-row QQQ codes are signed nibbles scaled by 16. Grouped QQQ
        # rounds each group's scaled nibbles to INT8 and needs the 8-bit path.
        bits = 4 if module.group_size == module.in_features else 8
        return {"group_size": 64 if module.in_features == 64 else 128, "bits": bits, "mode": "affine"}

    @classmethod
    def pack_source(cls, module):
        import numpy as np

        if not cls.source_compatible(module):
            raise ValueError("QQQ layer cannot be transferred to MLX")
        if module.group_size == module.in_features:
            # XOR the sign bit so MLX's unsigned affine codes decode to
            # QQQ's signed two's-complement nibbles without rounding.
            codes = module._unpack_weight_codes().to("cpu", torch.uint8).numpy().T
            codes = np.ascontiguousarray(codes ^ np.uint8(8))
            lanes = codes.reshape(module.out_features, module.in_features // 8, 8)
            packed = np.zeros((module.out_features, module.in_features // 8), dtype=np.uint32)
            for lane in range(8):
                packed |= lanes[:, :, lane].astype(np.uint32) << (4 * lane)
            group_size = cls.mlx_params(module)["group_size"]
            shape = (module.out_features, module.in_features // group_size)
            scales = np.full(shape, 16, dtype=np.float32)
            biases = np.full(shape, -128, dtype=np.float32)
            return packed, scales, biases, cls.mlx_params(module)
        weight, _ = module._dequantize_weight_for_torch()
        weight = weight.detach().to("cpu", torch.int16).numpy().T
        if np.any((weight < -128) | (weight > 127)):
            raise ValueError("QQQ weights exceed the signed INT8 range")
        codes = (weight + 128).astype(np.uint8)
        packed = np.ascontiguousarray(codes).view(np.uint32).reshape(module.out_features, -1)
        group_size = cls.mlx_params(module)["group_size"]
        groups = module.in_features // group_size
        scales = np.ones((module.out_features, groups), dtype=np.float32)
        biases = np.full_like(scales, -128)
        return packed, scales, biases, cls.mlx_params(module)


class GGUFMlxQuantLinear(_MlxLinearContract, GGUFTorchLinear):
    """GGUF affine checkpoint holder using exact source block codes on MLX."""

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.GGUF,),
        formats={FORMAT.GGUF: 0},
        bits=(1, 2, 4, 5, 6, 8),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32),
        adapters=(),
        dtypes=(torch.float16,),
        compile_eager_reason=GGUFTorchLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = GGUFTorchLinear

    @classmethod
    def source_compatible(cls, module):
        from ...utils.mlx_gguf_packing import MLX_GGUF_QTYPES

        if not isinstance(module, GGUFTorchLinear) or module.gguf_tensor_qtype not in MLX_GGUF_QTYPES:
            return False
        ok, _ = cls._validate_source(
            bits=int(module.bits), group_size=-1, desc_act=False, sym=True,
            in_features=module.in_features, out_features=module.out_features,
            pack_dtype=torch.int32, dtype=torch.float16, device=DEVICE.MPS,
            adapter=module.adapter,
        )
        return (ok and module.in_features % module.gguf_block_size == 0
                and tuple(module.qweight.shape) ==
                (module.out_features, module.in_features // module.gguf_block_size * module.gguf_type_size))

    @classmethod
    def mlx_params(cls, module):
        qtype = module.gguf_tensor_qtype
        return {
            "group_size": {"Q2_0": 64, "Q1_0": 128, "Q1_0_g128": 128,
                           "TQ1_0": 128, "TQ2_0": 128, "NVFP4": 16}.get(qtype, 32),
            "bits": {"Q1_0": 2, "Q1_0_g128": 2, "Q2_0": 2,
                     "TQ1_0": 2, "TQ2_0": 2}.get(qtype, int(module.bits)),
            "mode": qtype.lower() if qtype in {"MXFP4", "NVFP4"} else "affine",
        }

    @classmethod
    def pack_source(cls, module):
        from ...utils.mlx_gguf_packing import repack_gguf_affine, repack_gguf_float4

        if not cls.source_compatible(module):
            raise ValueError("GGUF block layout cannot be transferred to MLX")
        repack = repack_gguf_float4 if module.gguf_tensor_qtype in {"MXFP4", "NVFP4"} else repack_gguf_affine
        return repack(
            module.qweight.detach().cpu().numpy(), module.gguf_tensor_qtype, module.in_features,
        )


class _MlxDenseContract(_MlxLinearContract):
    """Validate MLX native dense runtime used after one-time source decoding."""

    @classmethod
    def _validate(cls, **kwargs):
        # Dense weight-only formats still use BaseQuantLinear validation, but
        # have no affine group constraints from _MlxLinearContract.
        return BaseQuantLinear._validate.__func__(cls, **kwargs)

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls.SOURCE_LINEAR) or module.adapter is not None:
            return False
        ok, _ = cls._validate_source(
            bits=module.bits, group_size=-1, desc_act=False, sym=True,
            in_features=module.in_features, out_features=module.out_features,
            pack_dtype=torch.int32, dtype=torch.float16, device=DEVICE.MPS,
        )
        return ok


class BitsAndBytesMlxQuantLinear(_MlxDenseContract, BitsAndBytesLinear):
    """BNB checkpoint holder transferred to packed MLX Metal matmul."""

    # MLX arrays; mx.compile owns the graph
    # The Torch BnB declaration covers the CUDA 4/8-bit dequant+matmul forward.
    # This holder runs native Metal matmuls, which were never traced or timed,
    # so it does not inherit the Torch opt-in (#4984).

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.BITSANDBYTES,),
        formats={FORMAT.BITSANDBYTES: 0},
        bits=(4, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(),
        dtypes=(torch.float16,),
    )

    SOURCE_LINEAR = BitsAndBytesLinear

    @classmethod
    def validate_once(cls):
        ok, err = _MlxLinearContract.validate_once()
        return (ok, err) if not ok else BitsAndBytesLinear.validate_once()

    @classmethod
    def native_payload(cls, module):
        """Return packed codes, decoded scales, codebook, and bias."""
        if not cls.source_compatible(module):
            raise ValueError("BitsAndBytes layer cannot be transferred to MLX")
        if module.bits == 4:
            state = module._refresh_quant_state()
            scales = state.absmax
            if state.state2 is not None:
                library = __import__("bitsandbytes")
                scales = library.functional.dequantize_blockwise(scales, quant_state=state.state2)
                scales = scales + state.offset
            codebook = state.code
        else:
            scales = module.weight_scb
            codebook = None
        payload = {
            "weight": module.weight.detach().cpu().numpy(),
            "scales": scales.detach().to("cpu", torch.float32).numpy(),
            "codebook": None if codebook is None else codebook.detach().to("cpu", torch.float32).numpy(),
            "bias": None if module.bias is None else module.bias.detach().to("cpu", torch.float32).numpy(),
            "bits": module.bits,
            "block_size": module.bnb_block_size,
            "in_features": module.in_features,
            "out_features": module.out_features,
        }
        if module.bits == 8:
            from .mlx_bitsandbytes import repack_int8_affine

            affine = repack_int8_affine(
                payload["weight"], payload["scales"], module.in_features, module.out_features,
            )
            if affine is not None:
                payload["weight"], payload["scales"], payload["affine_biases"], payload["block_size"] = affine
        return payload


class MacaqMlxQuantLinear(_MlxDenseContract, MacaqLinear):
    """MACaQ MXFP4 holder loaded into MLX's native MXFP4 Metal matmul.

    MACaQ's checkpoint bytes are already the OCP MXFP4 layout MLX expects: one
    E2M1 nibble per value (low nibble first) and one E8M0 byte per 32 values.
    The transfer is therefore a plain ``uint8 -> uint32`` reinterpretation with
    no requantization, and the rotated-frame pre-scale/Hadamard state moves
    across unchanged.
    """

    # MLX arrays; mx.compile owns the graph
    # The Torch MACaQ declaration covers the MXFP4 dequant/Hadamard forward.
    # This holder runs native Metal matmuls, which were never traced or timed,
    # so it does not inherit the Torch opt-in (#4984).

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.MACAQ,),
        formats={FORMAT.MXFP4_MACAQ: 0, FORMAT.MXFP4: 0},
        bits=(4,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32, torch.uint8),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
    )

    SOURCE_LINEAR = MacaqLinear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        groups = module.in_features // 32
        return (
            module.block_size == 32
            and tuple(module.W_packed.shape) == (module.out_features, module.in_features // 2)
            and tuple(module.W_scales.view(torch.uint8).shape) == (module.out_features, groups)
            and (module.pre_scale is None or tuple(module.pre_scale.shape) == (module.in_features,))
            and (module.BH is None or tuple(module.BH.shape) == (module.had_block, module.had_block))
        )

    @classmethod
    def stock_compatible(cls, module):
        """Whether the layer is exactly a stock MLX ``QuantizedLinear(mode="mxfp4")``.

        A W4A16 layer quantized with ``rotation="none"`` and
        ``pre_mode="none"`` has no activation transform, so its packed words
        and E8M0 bytes are a plain MXFP4 linear that stock ``mlx_lm.load``
        reconstructs. W4A4 layers keep the custom runtime: stock MLX-LM only
        builds weight-only ``QuantizedLinear``.
        """
        return (
            cls.source_compatible(module)
            and module.activation_precision == "w4a16"
            and module.plain_mxfp4
        )

    @classmethod
    def mlx_params(cls, module):
        del module
        return {"group_size": 32, "bits": 4, "mode": "mxfp4"}

    @classmethod
    def pack_source(cls, module):
        """Stock MXFP4 arrays for a :meth:`stock_compatible` layer, unchanged."""
        if not cls.stock_compatible(module):
            raise ValueError(f"MACaQ layer {module.name} needs the custom MLX runtime")
        payload = cls.native_payload(module)
        return payload["weight"], payload["scales"], None, cls.mlx_params(module)

    @classmethod
    def native_payload(cls, module):
        """Return MLX MXFP4 words, E8M0 scales, and the rotation state."""
        if not cls.source_compatible(module):
            raise ValueError(f"MACaQ layer {module.name} cannot be transferred to MLX")
        words = np.ascontiguousarray(module.W_packed.detach().to("cpu").numpy())
        # Absent transforms (`rotation="none"`, `pre_mode="none"`) travel as
        # identities so the MLX layer keeps one parameter layout, and the
        # flags let it skip their dispatch.
        apply_rotation = module.BH is not None
        apply_pre_scale = module.pre_scale is not None
        bh = (module.BH.detach().to("cpu", torch.float32) if apply_rotation
              else torch.eye(module.had_block, dtype=torch.float32))
        pre_scale = (module.pre_scale.detach().to("cpu", torch.float32) if apply_pre_scale
                     else torch.ones(module.in_features, dtype=torch.float32))
        return {
            "weight": words.view(np.uint32).reshape(module.out_features, module.in_features // 8),
            "scales": module.W_scales.detach().view(torch.uint8).to("cpu").numpy(),
            "pre_scale": pre_scale.numpy(),
            "BH": bh.numpy(),
            "apply_rotation": apply_rotation,
            "apply_pre_scale": apply_pre_scale,
            "bias": None if module.bias is None else module.bias.detach().to("cpu", torch.float32).numpy(),
            "had_block": module.had_block,
            "activation_precision": module.activation_precision,
            "compute_dtype": module.compute_dtype,
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class NF12MlxQuantLinear(_MlxDenseContract, NF12Linear):
    """NF12 holder decoded by the MLX Metal kernels.

    NF12 stores a lossless 12-bit BF16 stream, so the packed bytes and the
    escape table move across unchanged and Metal decodes them exactly.
    """

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.NF12,),
        formats={FORMAT.NF12: 0},
        bits=(12,),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
        compile_eager_reason=NF12Linear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = NF12Linear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        return (
            tuple(module.nf12_packed.shape) == (module.out_features, module.in_features * 3 // 2)
            and module.nf12_packed.dtype == torch.uint8
            and module.nf12_escapes.dtype == torch.int16
            and module.nf12_escapes.dim() == 2
            and module.nf12_escapes.shape[1] == 8
            and module.nf12_exp_base.numel() == 1
        )

    @classmethod
    def native_payload(cls, module):
        """Return the packed NF12 stream and escape table unchanged."""
        if not cls.source_compatible(module):
            raise ValueError(f"NF12 layer {module.name} cannot be transferred to MLX")
        escapes = module.nf12_escapes.detach().to("cpu").numpy()
        if escapes.shape[0] == 0:
            # Metal buffers need a real row; a weight with no escaped groups
            # never indexes the table, so one zero row is inert.
            escapes = np.zeros((1, 8), dtype=np.int16)
        return {
            "packed": module.nf12_packed.detach().to("cpu").numpy(),
            "escapes": escapes,
            "exp_base": int(module.nf12_exp_base.detach().to("cpu").reshape(-1)[0]),
            "bias": None if module.bias is None else module.bias.detach().to("cpu", torch.float32).numpy(),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class FITQMlxQuantLinear(_MlxDenseContract, FITQLinear):
    """FITQ trellis holder decoded by the MLX Metal kernels.

    The 16x16 tile streams, fp16 row scales and packed rotation signs move
    across unchanged. Metal decodes the tiles in the GEMV kernel for token
    decode and into a rotated-basis workspace for larger batches.
    """

    # MLX arrays; mx.compile owns the graph

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.FITQ,),
        formats={FORMAT.FITQ: 0},
        bits=(2, 2.5, 3, 3.5, 4, 5, 6),
        in_features_divisible_by=(16,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_eager_reason=FITQLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = FITQLinear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        code = codec.get_code(module.fitq_code)
        tiles = (module.out_features // codec.TILE) * (module.in_features // codec.TILE)
        return (
            tuple(module.fitq_streams.shape) == (tiles, code.W)
            and module.fitq_streams.dtype == torch.int32
            and tuple(module.fitq_s_row.shape) == (module.out_features,)
            and module.fitq_s_row.dtype == torch.int16
            and tuple(module.fitq_sign_in.shape) == ((module.in_features + 31) // 32,)
            and module.fitq_sign_in.dtype == torch.int32
            and tuple(module.fitq_sign_out.shape) == ((module.out_features + 31) // 32,)
            and module.fitq_sign_out.dtype == torch.int32
        )

    @classmethod
    def native_payload(cls, module):
        """Return the packed streams, row scales, signs and rotation metadata."""
        if not cls.source_compatible(module):
            raise ValueError(f"FITQ layer {module.name} cannot be transferred to MLX")
        module.validate_meta()
        _, rot_in, rot_out, unit = module._host_meta()
        return {
            "streams": module.fitq_streams.detach().to("cpu").numpy(),
            "s_row": module.fitq_s_row.view(torch.float16).detach().to("cpu").numpy(),
            "sign_in": module.fitq_sign_in.detach().to("cpu").numpy(),
            "sign_out": module.fitq_sign_out.detach().to("cpu").numpy(),
            "code": module.fitq_code,
            "rot_in": int(rot_in),
            "rot_out": int(rot_out),
            "unit": float(unit),
            "bias": None if module.bias is None else module.bias.detach().to("cpu", torch.float32).numpy(),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class LLVQMlxQuantLinear(_MlxDenseContract, LLVQLinear):
    """LLVQ shell-index holder decoded by the MLX Metal kernels.

    The six-byte shell words, row scales, gain centroids and the Tetra-style
    rotation state move across unchanged. Metal unranks each word with the
    shared Leech-lattice suffix tables and fuses the block dot product for
    short token batches.
    """


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.LLVQ,),
        formats={FORMAT.LLVQ: 0},
        bits=(2,),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_eager_reason=LLVQLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = LLVQLinear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        tail = getattr(module, "tail", None)
        return (
            tuple(module.shell_codes.shape) == (module.out_features, module.nblocks, 6)
            and module.shell_codes.dtype == torch.uint8
            and tuple(module.row_scales.shape) == (module.out_features,)
            and tuple(module.gain_centroids.shape) == (2,)
            and tuple(module.rotation_signs.shape) == (module.in_features,)
            and tuple(module.rotation_small.shape) == (module.rotation_k, module.rotation_k)
            and module.rotation_m * module.rotation_k == module.in_features
            and (module.tail_len == 0 or (
                tail is not None
                and tuple(tail.shape) == (module.out_features, module.tail_len)
            ))
        )

    @classmethod
    def native_payload(cls, module):
        """Return packed shell words and the rotation/gain metadata."""
        if not cls.source_compatible(module):
            raise ValueError(f"LLVQ layer {module.name} cannot be transferred to MLX")
        return {
            "codes": module.shell_codes.detach().to("cpu").numpy(),
            "row_scales": module.row_scales.detach().to("cpu", torch.float32).numpy(),
            "gain_centroids": module.gain_centroids.detach().to("cpu", torch.float32).numpy(),
            "rotation_signs": module.rotation_signs.detach().to("cpu", torch.float32).numpy(),
            "rotation_small": module.rotation_small.detach().to("cpu", torch.float32).numpy(),
            "tail": (
                module.tail.detach().to("cpu", torch.float32).numpy()
                if module.tail_len else None
            ),
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class TetraMlxQuantLinear(_MlxDenseContract, TetraLinear):
    """Tetra 24-coordinate codebook holder decoded by MLX Metal."""


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.TETRA,),
        formats={FORMAT.TETRA: 0},
        bits=(2,),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_eager_reason=TetraLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = TetraLinear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        tail = getattr(module, "tail", None)
        return (
            tuple(module.codes.shape) == (module.out_features, module.nblocks, 6)
            and module.codes.dtype == torch.uint8
            and tuple(module.row_scales.shape) == (module.out_features,)
            and tuple(module.gain_centroids.shape) == (2,)
            and tuple(module.rotation_signs.shape) == (module.in_features,)
            and tuple(module.rotation_small.shape) == (module.rotation_k, module.rotation_k)
            and module.rotation_m * module.rotation_k == module.in_features
            and (module.tail_len == 0 or (
                tail is not None
                and tuple(tail.shape) == (module.out_features, module.tail_len)
            ))
        )

    @classmethod
    def native_payload(cls, module):
        """Return packed Tetra words and the rotation/gain metadata."""
        if not cls.source_compatible(module):
            raise ValueError(f"Tetra layer {module.name} cannot be transferred to MLX")
        return {
            "codes": module.codes.detach().to("cpu").numpy(),
            "row_scales": module.row_scales.detach().to("cpu", torch.float32).numpy(),
            "gain_centroids": module.gain_centroids.detach().to("cpu", torch.float32).numpy(),
            "rotation_signs": module.rotation_signs.detach().to("cpu", torch.float32).numpy(),
            "rotation_small": module.rotation_small.detach().to("cpu", torch.float32).numpy(),
            "tail": (
                module.tail.detach().to("cpu", torch.float32).numpy()
                if module.tail_len else None
            ),
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class CPTCMlxQuantLinear(_MlxDenseContract, CPTCLinear):
    """CPTC trellis holder decoded by the MLX Metal kernels."""


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.CPTC,),
        formats={FORMAT.CPTC: 0},
        bits=(1, 2, 3, 4, 5, 6),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    SOURCE_LINEAR = CPTCLinear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        for name, (shape, dtype) in module._payload_layout().items():
            tensor = getattr(module, name, None)
            if tensor is None or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                return False
        return True

    @classmethod
    def native_payload(cls, module):
        """Return packed trellis bytes, table, coefficients and optional scales."""
        if not cls.source_compatible(module):
            raise ValueError(f"CPTC layer {module.name} cannot be transferred to MLX")
        anchor = getattr(module, "cptc_scale_anchor_bits", None)
        scales = module._scale_values() if anchor is None else anchor.view(torch.float32)
        return {
            "packed": module.cptc_packed.detach().to("cpu").numpy(),
            "table": module.cptc_table.detach().to("cpu").numpy(),
            "coefficients": module.cptc_coeffs.detach().to("cpu").numpy(),
            "scales": None if scales is None else scales.detach().to("cpu").numpy(),
            "bits": module.bits,
            "trellis_depth": module.spec.trellis_depth,
            "table_q": module.spec.table_q,
            "block_size": module.spec.block_size,
            "yaqa": bool(module.yaqa),
            "input_signs": (
                module.cptc_input_signs.detach().to("cpu", torch.float32).numpy()
                if module.yaqa else None
            ),
            "output_signs": (
                module.cptc_output_signs.detach().to("cpu", torch.float32).numpy()
                if module.yaqa else None
            ),
            "tile_rows": int(module.tile_rows),
            "tile_columns": TILE_COLUMNS,
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class NVFP4MlxQuantLinear(_MlxDenseContract, NVFP4Linear):
    """NVFP4 E2M1/E4M3 holder decoded by the MLX Metal kernels."""


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.NVFP4,),
        formats={FORMAT.NVFP4: 0},
        bits=(4,),
        in_features_divisible_by=(16,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.uint8, torch.int32),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    SOURCE_LINEAR = NVFP4Linear

    @classmethod
    def source_compatible(cls, module):
        if not super().source_compatible(module):
            return False
        return (
            module.bits == 4
            and module.in_features % 16 == 0
            and module.weight.ndim == 2
            and module.weight.dtype == torch.uint8
            and tuple(module.weight.shape)
            == (module.out_features, module.in_features // 2)
            and module.weight_scale.dtype == torch.uint8
            and tuple(module.weight_scale.shape)
            == (module.out_features, module.in_features // 16)
            and module.weight_scale_2.numel() == 1
        )

    @classmethod
    def native_payload(cls, module):
        """Return packed E2M1 nibbles, E4M3 block scales and the global scale."""
        if not cls.source_compatible(module):
            raise ValueError(f"NVFP4 layer {module.name} cannot be transferred to MLX")
        return {
            "weight": module.weight.detach().to("cpu").numpy(),
            "weight_scale": module.weight_scale.detach().to("cpu").numpy(),
            "weight_scale_2": float(
                module.weight_scale_2.detach().to("cpu", torch.float32).reshape(-1)[0]
            ),
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class SINQMlxQuantLinear(_MlxLinearContract, SinqLinear):
    """SINQ's GPTQ-shaped payload transferred to an MLX affine matmul."""


    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
        KERNEL_FEATURE.PARTIAL_GROUPS,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.SINQ,),
        formats={FORMAT.SINQ: 0},
        bits=(2, 3, 4, 8),
        group_sizes=tuple(SINQ_SUPPORTED_GROUP_SIZES),
        desc_act=(False,),
        sym=(False,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16,),
        compile_eager_reason=SinqLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = SinqLinear

    @classmethod
    def _source_layout_compatible(cls, module):
        if module.codebook != "uniform" or module.sinq_scale.ndim != 1:
            return False
        if module.in_features % 32 or module.out_features % 32:
            return False
        groups = module.in_features // module.group_size
        expected_gidx = (
            torch.arange(module.in_features, dtype=module.g_idx.dtype)
            // module.group_size
        )
        return (
            tuple(module.qweight.shape)
            == (module.in_features * module.bits // 32, module.out_features)
            and tuple(module.qzeros.shape)
            == (groups, module.out_features * module.bits // 32)
            and tuple(module.scales.shape) == (groups, module.out_features)
            and tuple(module.g_idx.shape) == (module.in_features,)
            and tuple(module.sinq_scale.shape) == (module.in_features,)
            and torch.equal(module.g_idx.detach().cpu(), expected_gidx.cpu())
        )

    @classmethod
    def pack_source(cls, module):
        """Return MLX affine words plus the separate input-column scale."""
        if not cls.source_compatible(module):
            raise ValueError("SINQ layer cannot be transferred to MLX")
        weight, scales, biases = repack_gptq(
            module.qweight.detach().to("cpu").numpy(),
            module.qzeros.detach().to("cpu").numpy(),
            module.scales.detach().to("cpu", torch.float16).numpy(),
            module.in_features,
            module.out_features,
            module.bits,
            False,
        )
        params = cls.mlx_params(module)
        group_size = params["group_size"]
        if module.group_size > group_size:
            repeats = module.group_size // group_size
            scales = scales.repeat(repeats, axis=1)
            biases = biases.repeat(repeats, axis=1)
        return weight, scales, biases, params


class TWLAMlxQuantLinear(_MlxDenseContract, TwlaTorchLinear):
    """TWLA ternary holder decoded by the MLX Metal group kernels."""


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.TWLA,),
        formats={FORMAT.TWLA: 0},
        bits=(2,),
        group_sizes=(-1, 16, 32, 64, 128, 256, 512, 1024),
        desc_act=(False,),
        sym=(False,),
        in_features_divisible_by=(16,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_eager_reason=TwlaTorchLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = TwlaTorchLinear

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls.SOURCE_LINEAR) or module.adapter is not None:
            return False
        ok, _ = cls._validate_source(
            bits=module.bits,
            group_size=module.group_size,
            desc_act=module.desc_act,
            sym=module.sym,
            in_features=module.in_features,
            out_features=module.out_features,
            pack_dtype=getattr(module, "pack_dtype", torch.int32),
            dtype=None,
            device=DEVICE.MPS,
            adapter=module.adapter,
        )
        if not ok:
            return False
        groups = (
            1 if module.group_size == -1
            else (module.in_features + module.group_size - 1) // module.group_size
        )
        dim_l, dim_r = module.twla_l.shape[0], module.twla_r.shape[0]
        g_idx = getattr(module, "g_idx", None)
        return (
            module.bits == 2
            and module.in_features % 16 == 0
            and tuple(module.qweight.shape)
            == (module.in_features // 16, module.out_features)
            and module.qweight.dtype == torch.int32
            and tuple(module.scales.shape) == (groups, module.out_features)
            and tuple(module.shifts.shape) == (groups, module.out_features)
            and (
                g_idx is None
                or tuple(g_idx.shape) == (module.in_features,)
            )
            and tuple(module.twla_l.shape) == (dim_l, dim_l)
            and tuple(module.twla_r.shape) == (dim_r, dim_r)
            and dim_l * dim_r == module.in_features
            and 2 <= int(module.act_bits) <= 16
            and 0.0 < float(module.act_clip) <= 1.0
        )

    @classmethod
    def native_payload(cls, module):
        """Return ternary words, group scales/shifts, rotations and bias."""
        if not cls.source_compatible(module):
            raise ValueError(f"TWLA layer {module.name} cannot be transferred to MLX")
        return {
            "qweight": module.qweight.detach().to("cpu").numpy(),
            "scales": module.scales.detach().to("cpu", torch.float32).numpy(),
            "shifts": module.shifts.detach().to("cpu", torch.float32).numpy(),
            "twla_l": module.twla_l.detach().to("cpu", torch.float32).numpy(),
            "twla_r": module.twla_r.detach().to("cpu", torch.float32).numpy(),
            "group_size": module.group_size,
            "twla_enabled": bool(module.twla_enabled),
            "act_bits": int(module.act_bits),
            "act_clip": float(module.act_clip),
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }


class VPTQMlxQuantLinear(_MlxDenseContract, VPTQLinear):
    """VPTQ codebook holder decoded by the MLX Metal gather path."""


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.VPTQ,),
        formats={FORMAT.VPTQ: 0},
        bits=(1, 2, 3, 4, 5, 6, 7, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    SOURCE_LINEAR = VPTQLinear

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls.SOURCE_LINEAR) or module.adapter is not None:
            return False
        if module.bits not in cls.CONSTRAINTS.bits:
            return False
        if module.in_features <= 0 or module.out_features <= 0:
            return False
        if tuple(module.indices.shape) != (
            module.group_num, module.num_indices, module.packed_words,
        ):
            return False
        if module.indices.dtype != torch.int32:
            return False
        if module.centroids.weight.numel() < (
            module.group_num * module.num_centroids * module.vector_len
        ):
            return False
        if module.enable_residual and module.res_centroids.weight.numel() < (
            module.group_num * module.num_res_centroids * module.vector_len
        ):
            return False
        if module.enable_outlier and module.outlier_centroids.weight.numel() < (
            module.outlier_num_centroids * module.outlier_vector_len
        ):
            return False
        if module.enable_norm:
            size = module.in_features if module.norm_dim == 0 else module.out_features
            if module.weight_scale.shape != (size,) or module.weight_bias.shape != (size,):
                return False
        if module.enable_perm and module.inverse_perm.shape != (module.in_features,):
            return False
        return True

    @classmethod
    def native_payload(cls, module):
        """Return the packed indices, codebooks, norm and permutation state."""
        if not cls.source_compatible(module):
            raise ValueError(f"VPTQ layer {module.name} cannot be transferred to MLX")
        payload = {
            "indices": module.indices.detach().to("cpu").numpy(),
            "centroids": module.centroids.weight.detach().to("cpu").numpy(),
            "group_num": module.group_num,
            "num_centroids": module.num_centroids,
            "num_indices": module.num_indices,
            "group_size": module.group_size,
            "vector_len": module.vector_len,
            "index_bits": module.index_bits,
            "row_padding": module.row_padding,
            "num_res_centroids": module.num_res_centroids,
            "res_index_bits": module.res_index_bits,
            "outlier_num_centroids": module.outlier_num_centroids,
            "outlier_num_indices": module.outlier_num_indices,
            "outlier_size": module.outlier_size,
            "outlier_vector_len": module.outlier_vector_len,
            "outlier_row_padding": module.outlier_row_padding,
            "norm_dim": module.norm_dim,
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": module.in_features,
            "out_features": module.out_features,
        }
        payload["res_centroids"] = (
            None if not module.enable_residual
            else module.res_centroids.weight.detach().to("cpu").numpy()
        )
        payload["outlier_centroids"] = (
            None if not module.enable_outlier
            else module.outlier_centroids.weight.detach().to("cpu").numpy()
        )
        payload["outlier_indices"] = (
            None if not module.enable_outlier
            else module.outlier_indices.detach().to("cpu").numpy()
        )
        payload["inverse_perm"] = (
            None if not module.enable_perm
            else module.inverse_perm.detach().to("cpu").numpy()
        )
        payload["weight_scale"] = (
            None if not module.enable_norm
            else module.weight_scale.detach().to("cpu").numpy()
        )
        payload["weight_bias"] = (
            None if not module.enable_norm
            else module.weight_bias.detach().to("cpu", torch.float32).numpy()
        )
        return payload


class TTBlockfloatMlxQuantLinear(_MlxDenseContract, TTBlockfloatLinear):
    """Tenstorrent block-float holder decoded by the MLX Metal kernels."""


    TRAITS = frozenset()
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.MLX,),
        methods=(METHOD.TT_BLOCKFLOAT,),
        formats={FORMAT.TT_BLOCKFLOAT: 0},
        bits=(2, 4, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.MPS,),
        platforms=(PLATFORM.DARWIN,),
        pack_dtypes=(torch.uint8,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_eager_reason=TTBlockfloatLinear.CONSTRAINTS.compile_eager_reason,
    )

    SOURCE_LINEAR = TTBlockfloatLinear

    @classmethod
    def source_compatible(cls, module):
        if not isinstance(module, cls.SOURCE_LINEAR) or module.adapter is not None:
            return False
        if module.bits not in cls.CONSTRAINTS.bits:
            return False
        if module.block != BLOCKFLOAT_BLOCK:
            return False
        if module.block_axis not in ("in", "out"):
            return False
        rows, columns = (
            (module.out_features, module.in_features)
            if module.block_axis == "in"
            else (module.in_features, module.out_features)
        )
        if columns % module.block:
            return False
        if tuple(module.codes.shape) != (
            packed_code_bytes(rows * columns, module.bits),
        ):
            return False
        if tuple(module.exponents.shape) != (rows, columns // module.block):
            return False
        return True

    @classmethod
    def native_payload(cls, module):
        """Return packed codes, exponents, geometry and the dense bias."""
        if not cls.source_compatible(module):
            raise ValueError(f"TT block-float layer {module.name} cannot be transferred to MLX")
        return {
            "codes": module.codes.detach().to("cpu").numpy(),
            "exponents": module.exponents.detach().to("cpu").numpy(),
            "code_shape": tuple(int(v) for v in module.code_shape),
            "bits": int(module.bits),
            "block": int(module.block),
            "block_axis": module.block_axis,
            "bias": (
                None if module.bias is None
                else module.bias.detach().to("cpu", torch.float32).numpy()
            ),
            "in_features": int(module.in_features),
            "out_features": int(module.out_features),
        }

    @classmethod
    def embedding_payload(cls, module):
        """Return the storage buffers of a block-float embedding table."""
        if not isinstance(module, TTBlockfloatEmbedding):
            raise ValueError("not a TT block-float embedding")
        return {
            "codes": module.codes.detach().to("cpu").numpy(),
            "exponents": module.exponents.detach().to("cpu").numpy(),
            "code_shape": tuple(int(v) for v in module.code_shape),
            "bits": int(module.bits),
            "block": int(module.block),
            "block_axis": module.block_axis,
            "num_embeddings": int(module.num_embeddings),
            "embedding_dim": int(module.embedding_dim),
            "dtype": module.output_dtype,
        }
