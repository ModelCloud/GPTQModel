# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kernel declarations that drive `gptqmodel_post_init`, offload reselection and `pack_module`.

These used to be `isinstance` checks against the ExLlamaV2 and Marlin classes and
`QUANT_TYPE` string tests in `gptqmodel/utils/model.py`. The tests pin every kernel
class to the route those checks gave it.
"""

import inspect

import pytest

from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.nn_modules.qlinear.gemm_awq_triton import AwqGEMMTritonLinear
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels


def _package_kernels():
    iter_quant_linear_kernels()  # imports every kernel module that loads here
    seen, stack = set(), [BaseQuantLinear]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return sorted(
        (cls for cls in seen if cls.__module__.startswith("gptqmodel.")),
        key=lambda cls: f"{cls.__module__}.{cls.__qualname__}",
    )


KERNELS = _package_kernels()
# Concrete kernels: `pack_module` read `QUANT_TYPE` unconditionally, so a class
# without one could never be packed there.
QUANT_TYPE_KERNELS = [cls for cls in KERNELS if getattr(cls, "QUANT_TYPE", None) is not None]
AWQ_PACK_ARGS = ("scales", "zeros", "g_idx")


@pytest.mark.parametrize("cls", QUANT_TYPE_KERNELS, ids=lambda cls: cls.__qualname__)
def test_pack_args_keep_the_quant_type_routing(cls):
    quant_type = cls.QUANT_TYPE
    if quant_type == "qqq":
        expected = ("scales", "s_extra")
    elif quant_type.startswith("awq_") or quant_type == "llm-awq":
        expected = AWQ_PACK_ARGS
    else:
        expected = ()
    assert cls.PACK_ARGS == expected

    # Kernels without `pack()` are load-only and never reach `pack_module`.
    if expected and hasattr(cls, "pack"):
        params = inspect.signature(cls.pack).parameters
        takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        assert takes_kwargs or set(expected) <= set(params), (cls, list(params))


def test_post_init_routes_are_declared_by_exllamav2_and_marlin():
    assert len(KERNELS) > 40
    exllamav2 = {cls for cls in KERNELS if issubclass(cls, (ExllamaV2Linear, AwqExllamaV2Linear))}
    marlin = {cls for cls in KERNELS if issubclass(cls, (MarlinLinear, AwqMarlinLinear))}
    assert exllamav2 and marlin

    assert {cls for cls in KERNELS if cls.POST_INIT_SCRATCH_SPACE} == exllamav2
    assert {cls for cls in KERNELS if cls.POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT} == marlin
    assert {cls for cls in KERNELS if cls.OFFLOAD_REPLACEMENT is not None} == marlin
    # `gptqmodel_post_init` sizes only the AWQ scratch from the load limits.
    assert [METHOD.AWQ in cls.SUPPORTS_METHODS for cls in (ExllamaV2Linear, AwqExllamaV2Linear)] == [False, True]


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (
            MarlinLinear,
            (METHOD.GPTQ, FORMAT.GPTQ_V2, (None, FORMAT.GPTQ, FORMAT.GPTQ_V2), BACKEND.GPTQ_TORCH,
             (TritonV2Linear, TorchLinear)),
        ),
        (
            AwqMarlinLinear,
            (METHOD.AWQ, FORMAT.GEMM, (None, FORMAT.GEMM), BACKEND.AWQ_TORCH,
             (AwqGEMMTritonLinear, AwqTorchLinear)),
        ),
    ],
    ids=["gptq", "awq"],
)
def test_offload_replacement_reads_the_marlin_checkpoint_layout(cls, expected):
    assert cls.OFFLOAD_REPLACEMENT == expected
    method, live_format, _, cpu_backend, kernels = cls.OFFLOAD_REPLACEMENT
    for kernel in kernels:
        assert method in kernel.SUPPORTS_METHODS
        assert live_format in kernel.SUPPORTS_FORMATS
    assert cpu_backend in kernels[-1].SUPPORTS_BACKENDS
