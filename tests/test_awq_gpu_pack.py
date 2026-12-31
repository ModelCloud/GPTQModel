# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""AWQ packing must select CUDA without changing a single packed byte.

AWQ has one N-axis packer per kernel, implemented as tensor operations.  The
GPU path stages the source weight/affine tables and reuses that packer, then
returns the packed buffers to CPU for the checkpoint/module contract.  These
tests pin the CPU/GPU byte identity across the common AWQ families and the
two public dispatch paths (``hf_pack_layer`` and ``pack_module``).
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import pack_module
from gptqmodel.utils.packing import hf_pack_layer


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="AWQ GPU packing requires a CUDA device",
)

K, N = 512, 256
PACKED_KEYS = ("qweight", "qzeros", "scales", "bias", "g_idx")


def _inputs(bits, group_size, dtype=torch.float16, seed=1000):
    torch.manual_seed(seed + bits + group_size)
    linear = nn.Linear(K, N, bias=True).to(dtype)
    groups = K // group_size
    scales = (torch.rand(N, groups, dtype=torch.float32) * 0.05 + 1e-3).to(dtype)
    zeros = torch.randint(0, 1 << bits, (N, groups), dtype=torch.int32)
    return linear, scales, zeros


def _make(module_cls, *, bits, group_size, backend):
    kwargs = {
        "bits": bits,
        "group_size": group_size,
        "sym": False,
        "desc_act": False,
        "in_features": K,
        "out_features": N,
        "bias": True,
        "register_buffers": True,
    }
    if backend is not None:
        kwargs["backend"] = backend
    return module_cls(**kwargs)


def _assert_packed_identical(cpu_module, gpu_module):
    for key in PACKED_KEYS:
        cpu_value = getattr(cpu_module, key, None)
        gpu_value = getattr(gpu_module, key, None)
        assert (cpu_value is None) == (gpu_value is None), f"`{key}` presence differs"
        if cpu_value is None:
            continue
        assert gpu_value.device.type == "cpu", f"packed `{key}` must return to CPU"
        assert torch.equal(cpu_value, gpu_value), f"packed `{key}` bytes differ"


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_awq_torch_gpu_pack_is_byte_identical(bits, dtype):
    linear, scales, zeros = _inputs(bits, 32, dtype)
    cpu = _make(AwqTorchLinear, bits=bits, group_size=32, backend=BACKEND.AWQ_TORCH)
    gpu = _make(AwqTorchLinear, bits=bits, group_size=32, backend=BACKEND.AWQ_TORCH)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_torch_group_sizes_keep_exact_bytes(group_size):
    linear, scales, zeros = _inputs(4, group_size)
    cpu = _make(AwqTorchLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_TORCH)
    gpu = _make(AwqTorchLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_TORCH)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="Native AWQ GEMM requires NVIDIA CUDA",
)
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_gemm_gpu_pack_is_byte_identical(group_size):
    linear, scales, zeros = _inputs(4, group_size)
    cpu = _make(AwqGEMMLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_GEMM)
    gpu = _make(AwqGEMMLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_GEMM)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)


@pytest.mark.parametrize("group_size", [64, 128])
def test_awq_gemv_gpu_pack_is_byte_identical(group_size):
    linear, scales, zeros = _inputs(4, group_size)
    cpu = _make(AwqGEMVLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_GEMV)
    gpu = _make(AwqGEMVLinear, bits=4, group_size=group_size, backend=BACKEND.AWQ_GEMV)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)


def test_awq_gemv_fast_gpu_pack_preserves_word_dtype():
    linear, scales, zeros = _inputs(4, 128)
    cpu = _make(AwqGEMVFastLinear, bits=4, group_size=128, backend=BACKEND.AWQ_GEMV_FAST)
    gpu = _make(AwqGEMVFastLinear, bits=4, group_size=128, backend=BACKEND.AWQ_GEMV_FAST)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)
    assert gpu.qweight.dtype == cpu.qweight.dtype


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_allspark_awq_gpu_pack_is_byte_identical(group_size, monkeypatch):
    # The forward kernel has a narrower hardware range than the PyTorch
    # tensor operations used by pack and pack_gpu. This test never runs forward.
    monkeypatch.setattr(AllSparkAwqLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))

    linear, scales, zeros = _inputs(8, group_size)
    cpu = _make(AllSparkAwqLinear, bits=8, group_size=group_size, backend=None)
    gpu = _make(AllSparkAwqLinear, bits=8, group_size=group_size, backend=None)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)


def test_awq_gpu_pack_preserves_conv1d_weight_layout():
    from gptqmodel_torch.conv1d import Conv1D

    torch.manual_seed(7)
    linear = Conv1D(nf=N, nx=K).to(torch.float16)
    scales = (torch.rand(N, K // 32, dtype=torch.float32) * 0.05 + 1e-3).to(torch.float16)
    zeros = torch.randint(0, 16, (N, K // 32), dtype=torch.int32)
    cpu = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    gpu = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    cpu.pack(linear, scales, zeros)
    gpu.cuda().pack_gpu(linear, scales, zeros)
    _assert_packed_identical(cpu, gpu)
    assert linear.weight.device.type == "cpu"


def test_awq_gpu_pack_does_not_move_or_mutate_source_linear():
    linear, scales, zeros = _inputs(4, 32)
    original = linear.weight.detach().clone()
    module = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    module.cuda().pack_gpu(linear, scales, zeros)
    assert linear.weight.device.type == "cpu"
    assert torch.equal(linear.weight, original)
    assert module.qweight.device.type == "cpu"


@pytest.mark.parametrize("pack_impl,device", [("auto", "cuda"), ("gpu", "cuda")])
def test_hf_pack_layer_awq_gpu_path_matches_cpu_reference(pack_impl, device):
    linear, scales, zeros = _inputs(4, 32)
    reference = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    reference.pack(linear, scales, zeros)
    module = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    returned = hf_pack_layer(module, linear, scales, zeros, pack_impl=pack_impl, device=device)
    assert returned is module
    _assert_packed_identical(reference, module)


def test_hf_pack_layer_awq_auto_respects_explicit_cpu_target(monkeypatch):
    linear, scales, zeros = _inputs(4, 32)
    calls = []
    monkeypatch.setattr(
        AwqTorchLinear,
        "pack_gpu",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    module = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    hf_pack_layer(module, linear, scales, zeros, pack_impl="auto", device="cpu")
    assert calls == []
    assert module.qweight.device.type == "cpu"


def test_pack_module_selects_gpu_for_gemv_fast_int16_words():
    linear, scales, zeros = _inputs(4, 128)
    module = _make(AwqGEMVFastLinear, bits=4, group_size=128, backend=BACKEND.AWQ_GEMV_FAST)
    reference = _make(AwqGEMVFastLinear, bits=4, group_size=128, backend=BACKEND.AWQ_GEMV_FAST)
    reference.pack(linear, scales, zeros)
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        method="awq",
        format="gemv_fast",
        pack_impl="auto",
        placement=PlacementConfig(device="cuda"),
    )
    label = pack_module(
        module=module,
        layer=linear,
        name="layer",
        scales=scales,
        zeros=zeros,
        g_idx=torch.arange(K, dtype=torch.int32) // 128,
        quantization=config,
        device=torch.device("cuda"),
    )
    assert label == "module.pack_gpu"
    _assert_packed_identical(reference, module)


def test_pack_module_selects_awq_gpu_packer():
    linear, scales, zeros = _inputs(4, 32)
    module = _make(AwqTorchLinear, bits=4, group_size=32, backend=BACKEND.AWQ_TORCH)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        method="awq",
        format="gemm",
        pack_impl="auto",
        placement=PlacementConfig(device="cuda"),
    )
    label = pack_module(
        module=module,
        layer=linear,
        name="layer",
        scales=scales,
        zeros=zeros,
        g_idx=torch.arange(K, dtype=torch.int32) // 32,
        quantization=config,
        device=torch.device("cuda"),
    )
    assert label == "module.pack_gpu"
    assert module.qweight.device.type == "cpu"
