# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Backend selection and execution settings for GPT-QModel.

Example: ``GPTQModel.load(path, backend=MarlinConfig(fp32=False))``.
"""

from .dtypes import DtypeConfig, DtypePlan
from .utils.backend import BACKEND
from .utils.backend_config import (
    AttnConfig,
    AutoAttn,
    AwqGemmConfig,
    AwqTorchConfig,
    AwqTritonConfig,
    BackendConfig,
    BitsAndBytesConfig,
    EagerAttn,
    EXL3CUDAConfig,
    Flash2Attn,
    Flash3Attn,
    Flash4Attn,
    FlexAttn,
    GGUFCPPConfig,
    GGUFCUDAConfig,
    GGUFTorchConfig,
    MarlinConfig,
    ParoCUDAConfig,
    ParoTritonConfig,
    RuntimeConfig,
    SDPAttn,
    SwordfishConfig,
    TorchConfig,
    TTBlockFloatConfig,
)
from .utils.kernel import KernelConfig


__all__ = [
    "BACKEND", "BackendConfig", "MarlinConfig", "TorchConfig", "AwqTorchConfig", "AwqGemmConfig",
    "AwqTritonConfig", "SwordfishConfig", "GGUFTorchConfig", "GGUFCPPConfig", "GGUFCUDAConfig",
    "ParoCUDAConfig", "ParoTritonConfig", "BitsAndBytesConfig", "TTBlockFloatConfig", "EXL3CUDAConfig", "RuntimeConfig",
    "DtypeConfig", "DtypePlan", "KernelConfig",
    "AttnConfig", "AutoAttn", "EagerAttn", "Flash2Attn", "Flash3Attn", "Flash4Attn", "FlexAttn", "SDPAttn",
]
