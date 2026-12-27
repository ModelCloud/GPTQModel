# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kernel declarations that drive `gptqmodel_post_init`, offload reselection and `pack_module`.

These used to be `isinstance` checks against the ExLlamaV2 and Marlin classes and
`QUANT_TYPE` string tests in `gptqmodel/utils/model.py`. The tests pin every kernel
class to the route those checks gave it.
"""

import inspect
import threading

import pytest
import torch

from gptqmodel.nn_modules.qlinear import AWQuantLinear, BaseQuantLinear
from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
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
from gptqmodel.utils.importer import _supports_pack_api, iter_quant_linear_kernels
from gptqmodel.utils.model import pack_module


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
    elif quant_type == "sinq":
        # GPTQ-shaped tensors, the per-input-channel SINQ scale (#6481), and
        # optional fitted NF4/NF3 codebook indices (#8219).
        expected = ("scales", "zeros", "g_idx", "s_extra", "codes")
    elif quant_type.startswith("awq_") or quant_type == "llm-awq" or cls is AllSparkAwqLinear:
        # AllSpark's QUANT_TYPE is "allspark", so the string test sent it to
        # `pack_original`, which it lacks; it packs through its AWQ `pack()`.
        expected = AWQ_PACK_ARGS
    else:
        expected = ()
    assert cls.PACK_ARGS == expected

    # Kernels without `pack()` are load-only and never reach `pack_module`.
    if expected and hasattr(cls, "pack"):
        params = inspect.signature(cls.pack).parameters
        takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        assert takes_kwargs or set(expected) <= set(params), (cls, list(params))


@pytest.mark.parametrize(
    "cls",
    [cls for cls in QUANT_TYPE_KERNELS if issubclass(cls, AWQuantLinear) and _supports_pack_api(cls)],
    ids=lambda cls: cls.__qualname__,
)
def test_packable_awq_kernels_pack_through_their_own_pack(cls):
    # `AWQuantLinear` has no pack_original/pack_block/pack_gpu, so an empty
    # PACK_ARGS sends a packable AWQ kernel to a packer it does not have.
    assert cls.PACK_ARGS == AWQ_PACK_ARGS
    assert not hasattr(cls, "pack_original")


@torch.inference_mode()
def test_pack_module_packs_allspark_awq_like_the_torch_awq_kernel(monkeypatch):
    """`quantize(backend=BACKEND.ALLSPARK)` raised AttributeError: pack_original."""
    # Packing is CPU tensor math; only the kernel's forward needs an Ampere+ GPU.
    monkeypatch.setattr(AllSparkAwqLinear, "validate", classmethod(lambda cls, **_kw: (True, None)))
    torch.manual_seed(0)
    in_features, out_features = 128, 64
    linear = torch.nn.Linear(in_features, out_features, bias=True).half()
    # RTN/AWQ hand pack_module per-channel (out, groups) scales and zero codes.
    weight = linear.weight.float()
    w_min = weight.amin(dim=1, keepdim=True).clamp(max=0)
    w_max = weight.amax(dim=1, keepdim=True).clamp(min=0)
    scales = ((w_max - w_min) / 255).half()
    zeros = torch.round(-w_min / scales.float()).clamp(0, 255).half()

    packed = {}
    for kernel in (AllSparkAwqLinear, AwqTorchLinear):
        module = kernel(
            bits=8, group_size=-1, sym=False, desc_act=False,
            in_features=in_features, out_features=out_features, bias=True,
            dtype=torch.float16, register_buffers=True,
        )
        label = pack_module(
            name="proj",
            qModules={"proj": module},
            q_scales=scales.clone(),
            q_zeros=zeros.clone(),
            q_g_idx=None,
            layers={"proj": linear},
            quant_linear_cls=kernel,
            lock=threading.Lock(),
        )
        assert label == "module.pack"
        packed[kernel] = module

    allspark, reference = packed[AllSparkAwqLinear], packed[AwqTorchLinear]
    # Byte-compatible AWQ GEMM checkpoint tensors: `pack()` uses the shared packer.
    for buffer in ("qweight", "qzeros", "scales", "bias"):
        assert torch.equal(getattr(allspark, buffer), getattr(reference, buffer)), buffer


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
