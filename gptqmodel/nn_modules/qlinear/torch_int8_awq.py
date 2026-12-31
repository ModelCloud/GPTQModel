# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Credit: int8 kernel sync adapted from Yintong Lu (yintong-lu), vLLM PR #35697.


from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ._compile_support import COMPILE_LEVEL


class TorchInt8AwqLinear(AWQuantLinear):
    """Retired backend entry retained to provide actionable migration errors."""

    # Retired backend: __init__ always raises NotImplementedError, so there is
    # no forward to compile or capture. Declared conservatively for the registry.

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        backends=(BACKEND.AWQ_TORCH_INT8,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 0},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU,),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    QUANT_TYPE = "torch_int8_awq"
    PACK_ARGS = ()  # its QUANT_TYPE never routed pack_module to pack()

    def __init__(self, *args, **kwargs):
        _, error = self.validate_once()
        raise error

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        return False, NotImplementedError(
            "AWQ_TORCH_INT8 is retired: expanding AWQ INT4 weights to persistent INT8 is disabled. "
            "Use BACKEND.AUTO to select a packed kernel, or BACKEND.AWQ_TORCH for a portable fallback."
        )


__all__ = ["TorchInt8AwqLinear"]
