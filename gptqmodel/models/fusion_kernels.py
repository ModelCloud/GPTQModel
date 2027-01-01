# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Explicit native storage contracts for projection fusion.

These contracts describe output axes in finalized packed layouts. No backend is
selected or substituted here; an unknown exact kernel type remains ineligible.
"""

from __future__ import annotations

from functools import lru_cache

from ..nn_modules.qlinear._fusion_layout import FusionKernelSpec as FusionKernelSpec


@lru_cache(maxsize=1)
def kernel_specs():
    from ..nn_modules.qlinear.allspark import AllSparkLinear
    from ..nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
    from ..nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from ..nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
    from ..nn_modules.qlinear.gemm_awq import AwqGEMMLinear
    from ..nn_modules.qlinear.gemm_awq_triton import AwqGEMMTritonLinear
    from ..nn_modules.qlinear.gemv_awq import AwqGEMVLinear, AwqGEMVTritonLinear
    from ..nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, LLMAwqLinear
    from ..nn_modules.qlinear.marlin import MarlinLinear
    from ..nn_modules.qlinear.marlin_awq import AwqMarlinLinear
    from ..nn_modules.qlinear.torch import TorchLinear
    from ..nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
    from ..nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
    from ..nn_modules.qlinear.torch_awq import AwqTorchLinear
    from ..nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
    from ..nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
    from ..nn_modules.qlinear.torch_fused import TorchFusedLinear
    from ..nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
    from ..nn_modules.qlinear.torch_int8 import TorchInt8Linear
    from ..nn_modules.qlinear.w4a_floatx import W4AFP8Linear

    kernels = (
        TorchLinear,
        W4AFP8Linear,
        AwqTorchLinear,
        MarlinLinear,
        AwqMarlinLinear,
        TorchAtenLinear,
        TorchAtenAwqLinear,
        TorchCpuAvx512Linear,
        TorchCpuAvx512AwqLinear,
        TorchFusedLinear,
        TorchFusedAwqLinear,
        AwqGEMMLinear,
        AwqGEMMTritonLinear,
        AwqGEMVLinear,
        AwqGEMVTritonLinear,
        AwqGEMVFastLinear,
        LLMAwqLinear,
        ExllamaV2Linear,
        AwqExllamaV2Linear,
        AllSparkLinear,
        AllSparkAwqLinear,
        TorchInt8Linear,
    )
    return {kernel: vars(kernel)["FUSION_LAYOUT"] for kernel in kernels}


def kernel_spec(module):
    """Only an exact layout declaration opts a kernel into fusion."""
    return vars(type(module)).get("FUSION_LAYOUT")
