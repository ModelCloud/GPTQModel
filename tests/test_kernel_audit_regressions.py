# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import importlib
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.nn_modules.qlinear import (
    exllamav2,
    exllamav2_awq,
    gemm_awq,
    machete,
)
from gptqmodel.nn_modules.qlinear._fused_train_state import _materialize_snapshot_entry
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, pack_intweight
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCudaKernel, _GGMLBridge
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.cpp import load_pack_block_extension
from gptqmodel.utils.cpu_features import avx512_bf16_error, has_avx512_bf16
from gptqmodel.utils.marlin_scratch import MarlinScratchContext
from tests.accelerator_gates import requires_nvidia_cuda


# The AVX512 layers transform through the compiled AVX512-BF16 kernel, which
# refuses to run on a host without the instruction set.
requires_avx512_bf16 = pytest.mark.skipif(not has_avx512_bf16(), reason=avx512_bf16_error())


@pytest.mark.parametrize(
    ("module_name", "class_name", "dense_method"),
    (
        (
            "gptqmodel.nn_modules.qlinear.torch_aten_kernel",
            "TorchAtenLinear",
            "dequantize_weight",
        ),
        (
            "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq",
            "TorchAtenAwqLinear",
            "awq_weight_dequantize",
        ),
        (
            "gptqmodel.nn_modules.qlinear.torch_fused",
            "TorchFusedLinear",
            "dequantize_weight",
        ),
        (
            "gptqmodel.nn_modules.qlinear.torch_fused_awq",
            "TorchFusedAwqLinear",
            "awq_weight_dequantize",
        ),
    ),
)
def test_fused_cpu_layer_restores_checkpoint_state_before_training(
    monkeypatch,
    module_name,
    class_name,
    dense_method,
):
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    monkeypatch.setattr(module, "TORCH_HAS_FUSED_OPS", True, raising=False)
    monkeypatch.setattr(module, "_has_local_int4pack_cpu_ops", lambda: True, raising=False)

    layer = cls(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=True,
    )
    original_shape = tuple(layer.qweight.shape)

    def fake_transform(*_args, **_kwargs):
        layer.qweight = torch.zeros((16, 16), dtype=torch.int32)
        layer.scales = torch.zeros((1, 32), dtype=torch.float16)
        layer.qzeros = torch.zeros((1, 32), dtype=torch.float16)
        layer.scales_and_zeros = torch.zeros((1, 32, 2), dtype=torch.float16)
        # Mirror the real CPU transform's runtime-layout markers.
        layer._cpu_transformed = True
        layer._cpu_transform_dtype = torch.float16

    monkeypatch.setattr(layer, "transform", fake_transform)
    monkeypatch.setattr(
        layer,
        "_fused_op_forward",
        lambda x: torch.ones((x.shape[0], 32), dtype=x.dtype, device=x.device),
    )
    monkeypatch.setattr(
        layer,
        dense_method,
        lambda *_args, **_kwargs: torch.ones((32, 32), dtype=torch.float16),
    )

    x = torch.randn(2, 32, dtype=torch.float16)
    layer.eval()
    layer(x)
    assert str(getattr(layer.linear_mode, "name", layer.linear_mode)).upper() == "INFERENCE"
    assert not any(
        name.startswith("_fused_train_state_") for name in layer.state_dict()
    )

    layer._suspend_fused_train_restore = True
    layer.clear_weight_cache()
    assert layer._fused_train_state is not None
    layer.__dict__.pop("_suspend_fused_train_restore")

    # Weight dtypes are frozen after the first forward
    # (contracts/kernel/forward-dtype.md); the cast is rejected untouched.
    with pytest.raises(RuntimeError, match="frozen after the first forward"):
        layer.to(dtype=torch.bfloat16)
    assert layer.scales.dtype == torch.float16

    layer.train()
    assert tuple(layer.qweight.shape) == original_shape
    x.requires_grad_(True)
    out = layer(x)
    assert str(getattr(layer.linear_mode, "name", layer.linear_mode)).upper() == "TRAIN"
    assert tuple(layer.qweight.shape) == original_shape
    assert out.requires_grad
    out.sum().backward()


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    (
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel", "TorchAtenLinear"),
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq", "TorchAtenAwqLinear"),
        ("gptqmodel.nn_modules.qlinear.torch_fused", "TorchFusedLinear"),
        ("gptqmodel.nn_modules.qlinear.torch_fused_awq", "TorchFusedAwqLinear"),
    ),
)
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"),
    ((torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)),
)
def test_cpu_layer_rejects_dtype_change_after_forward(
    module_name,
    class_name,
    source_dtype,
    target_dtype,
):
    """Weight dtypes are frozen after the first forward.

    contracts/kernel/forward-dtype.md: a post-forward ``to(dtype)`` is a
    caller bug. It raises before touching the runtime layout, so the layer keeps
    serving its locked dtype bit-identically. A cast before the first forward
    stays allowed.
    """

    from tests.module_tree.test_fusion_kernel_backends import _projection

    cls = getattr(importlib.import_module(module_name), class_name)
    if target_dtype not in cls.CONSTRAINTS.dtypes:
        pytest.skip(f"{class_name} does not support {target_dtype}")

    torch.manual_seed(1234)
    linear = torch.nn.Linear(256, 256, bias=True)
    layer, _weight, _bias, _checkpoint = _projection(cls, linear, source_dtype, "cpu")
    fresh = copy.deepcopy(layer)

    layer.eval()
    activation = torch.randn(2, 5, 256, dtype=source_dtype)
    with torch.no_grad():
        before = layer(activation)
    dtypes = {name: tensor.dtype for name, tensor in layer.state_dict(keep_vars=True).items()}
    with pytest.raises(RuntimeError, match="frozen after the first forward"):
        layer.to(dtype=target_dtype)
    assert {name: tensor.dtype for name, tensor in layer.state_dict(keep_vars=True).items()} == dtypes
    with torch.no_grad():
        torch.testing.assert_close(layer(activation), before, rtol=0, atol=0)

    fresh.to(dtype=target_dtype)
    fresh.eval()
    with torch.no_grad():
        assert fresh(activation.to(target_dtype)).dtype == target_dtype


@pytest.mark.parametrize(
    ("module_name", "class_name", "requires_avx512"),
    (
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel", "TorchAtenLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq", "TorchAtenAwqLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_fused", "TorchFusedLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_fused_awq", "TorchFusedAwqLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_cpu_avx512", "TorchCpuAvx512Linear", True),
        ("gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", "TorchCpuAvx512AwqLinear", True),
    ),
)
def test_device_move_restores_checkpoint_layout(module_name, class_name, requires_avx512):
    """A device move must not hand one backend's packed layout to another.

    The CPU int4pack packing is not the XPU packing, so the runtime layout is
    only valid for the device that produced it. ``meta`` is used as the move
    target because the CPU backends have no second real device; the decision
    under test is the device change, not the destination kernel. A meta tensor
    carries no values, so the checkpoint layout has to come from the snapshot
    descriptor instead of a rebuild that reads the runtime words (#5533).
    """

    from tests.module_tree.test_fusion_kernel_backends import _projection

    cls = getattr(importlib.import_module(module_name), class_name)
    if requires_avx512:
        ok, error = cls.cached_validate_once()
        if not ok:
            pytest.skip(f"{class_name} requires AVX512-BF16: {error}")

    torch.manual_seed(1234)
    linear = torch.nn.Linear(256, 256, bias=True)
    layer, _weight, _bias, _checkpoint = _projection(cls, linear, torch.bfloat16, "cpu")
    checkpoint_shape = tuple(layer.qweight.shape)
    checkpoint_dtype = layer.qweight.dtype
    checkpoint_layout = {
        name: (tuple(tensor.shape), tensor.dtype)
        for name, tensor in layer.state_dict().items()
    }

    layer.eval()
    with torch.no_grad():
        layer(torch.randn(2, 5, 256, dtype=torch.bfloat16))
    runtime_shape = tuple(layer.qweight.shape)
    assert (runtime_shape, layer.qweight.dtype) != (checkpoint_shape, checkpoint_dtype)

    layer._apply(lambda tensor: tensor.to("meta") if isinstance(tensor, torch.Tensor) else tensor)

    # The transform rewrites ``qzeros`` for every CPU int4pack kernel and
    # ``scales`` for the AVX512 AWQ pair, so the move must restore every
    # checkpoint operand, not just the packed ``qweight``.
    assert {
        name: (tuple(tensor.shape), tensor.dtype)
        for name, tensor in layer.state_dict().items()
    } == checkpoint_layout
    assert tuple(layer.qweight.shape) == checkpoint_shape
    assert layer.qweight.dtype == checkpoint_dtype
    assert getattr(layer, "linear_mode", None) is None
    assert getattr(layer, "_cpu_transformed", False) is False
    assert getattr(layer, "_fused_train_state", None) is None


@pytest.mark.parametrize(
    ("module_name", "class_name", "requires_avx512"),
    (
        ("gptqmodel.nn_modules.qlinear.torch", "TorchLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel", "TorchAtenLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq", "TorchAtenAwqLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_fused", "TorchFusedLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_fused_awq", "TorchFusedAwqLinear", False),
        ("gptqmodel.nn_modules.qlinear.torch_cpu_avx512", "TorchCpuAvx512Linear", True),
        ("gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", "TorchCpuAvx512AwqLinear", True),
    ),
)
def test_meta_to_empty_roundtrip_restores_exact_output(module_name, class_name, requires_avx512):
    """``meta`` -> ``to_empty`` -> ``load_state_dict`` must preserve the output.

    The GPTQ torch kernels keep their unpack shift tables as non-persistent
    buffers, so ``to_empty`` materializes them from uninitialized storage and
    the subsequent load cannot restore them. The AVX512 AWQ transform also
    replaced ``qweight`` with its runtime layout, so a meta move must restore
    the checkpoint layout before ``to_empty``; otherwise the load either
    crashes on the retained meta scales or copies into the wrong shape.
    """

    from tests.module_tree.test_fusion_kernel_backends import _projection

    cls = getattr(importlib.import_module(module_name), class_name)
    if requires_avx512:
        ok, error = cls.cached_validate_once()
        if not ok:
            pytest.skip(f"{class_name} requires AVX512-BF16: {error}")

    torch.manual_seed(1234)
    linear = torch.nn.Linear(256, 256, bias=True)
    layer, _weight, _bias, _checkpoint = _projection(cls, linear, torch.bfloat16, "cpu")
    state = {name: value.clone() for name, value in layer.state_dict().items()}
    activation = torch.randn(2, 5, 256, dtype=torch.bfloat16)

    layer.eval()
    with torch.no_grad():
        expected = layer(activation)

    layer._apply(lambda tensor: tensor.to("meta") if isinstance(tensor, torch.Tensor) else tensor)
    layer.to_empty(device="cpu")
    layer.load_state_dict(state)

    with torch.no_grad():
        actual = layer(activation)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gemv_fast_rejects_unaligned_shapes_before_packing():
    with pytest.raises(ValueError, match="in_features"):
        pack_intweight(torch.zeros((8, 96), dtype=torch.int32), interleave=4, kstride=64)
    with pytest.raises(ValueError, match="out_features"):
        pack_intweight(torch.zeros((6, 128), dtype=torch.int32), interleave=4, kstride=64)

    ok, error = AwqGEMVFastLinear.validate(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=96,
        out_features=8,
        pack_dtype=torch.int16,
        dtype=torch.float16,
    )
    assert not ok
    assert isinstance(error, NotImplementedError)

    ok, error = AwqGEMVFastLinear.validate(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=128,
        pack_dtype=torch.int16,
        dtype=torch.float16,
    )
    assert not ok
    assert isinstance(error, NotImplementedError)

    ok, error = AwqGEMVFastLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=64,
        pack_dtype=torch.int16,
        dtype=torch.float16,
    )
    assert not ok
    assert isinstance(error, NotImplementedError)


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="the native AWQ GEMM contract is CUDA-only"
)
def test_awq_gemm_validation_matches_native_width_and_group_contract(monkeypatch):
    monkeypatch.setattr(gemm_awq, "awq_runtime_available", lambda: True)
    gemm_awq.AwqGEMMLinear.cached_validate_once.cache_clear()

    ok, _ = gemm_awq.AwqGEMMLinear.validate(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=96,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert not ok

    ok, _ = gemm_awq.AwqGEMMLinear.validate(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=128,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert not ok

    ok, _ = gemm_awq.AwqGEMMLinear.validate(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=64,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert not ok

    ok, _ = gemm_awq.AwqGEMMLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=128,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert ok

    ok, _ = gemm_awq.AwqGEMMLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=192,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert not ok


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="Machete is CUDA-only"
)
def test_machete_validation_checks_extension_availability(monkeypatch):
    monkeypatch.setattr(machete, "machete_extension_available", lambda: False)
    monkeypatch.setattr(
        machete,
        "machete_extension_error",
        lambda: RuntimeError("forced unavailable"),
    )
    machete.MacheteLinear.cached_validate_once.cache_clear()

    once, _ = machete.MacheteLinear.validate_once()
    validated, error = machete.MacheteLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=128,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert not once
    assert not validated
    assert isinstance(error, ImportError)


def test_torch_linear_rejects_non_int32_three_bit_packing():
    ok, error = TorchLinear.validate(
        bits=3,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=32,
        out_features=32,
        pack_dtype=torch.int8,
        dtype=torch.float16,
        device=torch.device("cpu"),
    )
    assert not ok
    assert isinstance(error, NotImplementedError)


def test_native_pack_block_rejects_partial_output_words():
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        # The shape check lives in the C++ op; without a JIT toolchain (ninja)
        # there is no native op to exercise.
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    weight = torch.zeros((33, 32), dtype=torch.float32)
    scales = torch.ones((1, 33), dtype=torch.float32)
    zeros = torch.zeros((1, 33), dtype=torch.float32)
    g_idx = torch.zeros(32, dtype=torch.int32)

    with pytest.raises(RuntimeError, match="out_features"):
        pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)


@pytest.mark.parametrize(
    ("bits", "zero", "overflow_scale"),
    (
        (2, 1, 3.0 * 2.0**125),
        (3, 3, 3.0 * 2.0**124),
        (4, 7, 3.0 * 2.0**123),
        (8, 127, 2.0**121 - 2.0**98),
    ),
)
def test_native_pack_block_keeps_exact_codes_when_affine_sum_overflows(bits, zero, overflow_scale):
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    max_q = (1 << bits) - 1
    if max_q + 1 <= 32:
        codes = torch.arange(32, dtype=torch.int32) % (max_q + 1)
    else:
        selected = torch.tensor([0, 127, 128, 129, 130, 254, 255], dtype=torch.int32)
        codes = selected[torch.arange(32) % len(selected)]
    zeros = torch.full((1, 32), zero, dtype=torch.int32)
    g_idx = torch.zeros(32, dtype=torch.int32)

    for scale in (1.0, overflow_scale):
        weight = ((codes - zero).to(torch.float32) * scale).unsqueeze(1).expand(32, 32).contiguous()
        scales = torch.full((1, 32), scale, dtype=torch.float32)
        qweight, _ = pack_block_cpu(weight, scales, zeros, g_idx, bits, 32, 32, 1)
        assert torch.equal(qweight[0] & max_q, codes)


def test_native_pack_block_preserves_affine_tie_rounding():
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    ties = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5], dtype=torch.float32)
    expected = torch.tensor([8, 10, 10, 12, 12], dtype=torch.int32)
    rows = torch.arange(32) % len(ties)
    weight = ties[rows].unsqueeze(1).expand(32, 32).contiguous()
    scales = torch.ones((1, 32), dtype=torch.float32)
    zeros = torch.full((1, 32), 8, dtype=torch.int32)
    g_idx = torch.zeros(32, dtype=torch.int32)

    qweight, _ = pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)
    assert torch.equal(qweight[0] & 15, expected[rows])


@pytest.mark.parametrize("group", [0, 1, 2**32, -(2**32), 2**63 - 1])
def test_native_pack_block_validates_group_index_before_narrowing(group):
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    weight = torch.ones((32, 32), dtype=torch.float32)
    scales = torch.ones((1, 32), dtype=torch.float32)
    zeros = torch.zeros((1, 32), dtype=torch.int32)
    g_idx = torch.full((32,), group, dtype=torch.int64)

    if group == 0:
        pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)
        return

    with pytest.raises(RuntimeError, match=r"g_idx\[0\]=.*out of range for groups=1"):
        pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)


_NATIVE_PACK_DTYPE_PAIRS = (
    (torch.float32, torch.float32),
    (torch.float64, torch.float64),
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float32),
    (torch.bfloat16, torch.float32),
    (torch.float64, torch.float32),
    (torch.float32, torch.float16),
    (torch.float32, torch.bfloat16),
    (torch.int32, torch.float32),
)


def _native_pack_expected_codes(weight, scales, zeros, g_idx, bits):
    groups = scales.shape[0]
    max_q = (1 << bits) - 1
    g_idx_long = g_idx.to(torch.long)
    normalized = torch.where(g_idx_long < 0, g_idx_long + groups, g_idx_long)
    weight_f = weight.to(torch.float32)
    scales_f = scales.to(torch.float32)
    scale_zeros = zeros.to(torch.int32).to(torch.float32) * scales_f
    scale_for_input = scales_f[normalized].t()
    offset_for_input = scale_zeros[normalized].t()
    scale_safe = torch.where(
        scale_for_input == 0,
        torch.full_like(scale_for_input, 1e-6),
        scale_for_input,
    )
    affine = weight_f + offset_for_input
    return torch.round(affine / scale_safe).clamp(0, max_q).to(torch.int32).t().contiguous()


def _native_pack_expected_words(bits, codes):
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        rows = codes.shape[0] // pack_factor
        shifts = torch.arange(pack_factor, dtype=torch.int64).view(1, pack_factor, 1) * bits
        return (
            (codes.reshape(rows, pack_factor, -1).to(torch.int64) << shifts)
            .sum(dim=1)
            .to(torch.int32)
        )

    groups = codes.shape[0] // 32
    packed = torch.zeros((groups * 3, codes.shape[1]), dtype=torch.int32)
    for group in range(groups):
        x = codes[group * 32:(group + 1) * 32]
        a = torch.zeros_like(x[0])
        for j in range(10):
            a |= x[j] << (3 * j)
        a |= x[10] << 30
        b = (x[10] >> 2) & 1
        for j in range(10):
            b |= x[11 + j] << (3 * j + 1)
        b |= x[21] << 31
        c = (x[21] >> 1) & 0x3
        for j in range(10):
            c |= x[22 + j] << (3 * j + 2)
        packed[group * 3 + 0] = a
        packed[group * 3 + 1] = b
        packed[group * 3 + 2] = c
    return packed


@pytest.mark.parametrize("bits", (2, 3, 4, 8))
@pytest.mark.parametrize(("weight_dtype", "scales_dtype"), _NATIVE_PACK_DTYPE_PAIRS)
def test_native_pack_block_matches_independent_oracle(bits, weight_dtype, scales_dtype):
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    in_features, out_features, group_size = 64, 64, 32
    groups = in_features // group_size
    max_q = (1 << bits) - 1
    generator = torch.Generator().manual_seed(1234)

    g_idx = torch.tensor([0, 1, -1, -2] * 16, dtype=torch.int32)
    g_norm = torch.where(g_idx < 0, g_idx + groups, g_idx).long()
    zeros = torch.randint(0, max_q + 1, (groups, out_features), dtype=torch.int32, generator=generator)
    scales = (
        torch.rand((groups, out_features), dtype=torch.float64, generator=generator) * 0.02 + 0.005
    ).to(scales_dtype)
    codes = torch.randint(0, max_q + 1, (in_features, out_features), dtype=torch.int32, generator=generator)
    scale_ref = scales.to(torch.float64)[g_norm]
    zero_ref = zeros.to(torch.float64)[g_norm]
    weight_grid = (scale_ref * (codes.to(torch.float64) - zero_ref)).to(weight_dtype)
    weight = weight_grid.t()

    qweight, qzeros = pack_block_cpu(weight, scales, zeros, g_idx, bits, 32, 32, 1)

    expected_codes = _native_pack_expected_codes(weight, scales, zeros, g_idx, bits)
    expected_qweight = _native_pack_expected_words(bits, expected_codes)
    expected_qzeros = _native_pack_expected_words(
        bits,
        zeros.to(torch.int32).t().contiguous(),
    ).t().contiguous()
    assert torch.equal(qweight, expected_qweight)
    assert torch.equal(qzeros, expected_qzeros)


def test_native_pack_block_threaded_matches_single_thread():
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    out_features, in_features = 64, 512
    groups = in_features // 128
    weight = torch.randn((out_features, in_features), dtype=torch.float16)
    scales = torch.rand((groups, out_features), dtype=torch.float32) * 0.02 + 0.005
    zeros = torch.randint(0, 16, (groups, out_features), dtype=torch.int32)
    g_idx = torch.arange(in_features, dtype=torch.int32) // 128

    single = pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)
    threaded = pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 4)
    assert torch.equal(single[0], threaded[0])
    assert torch.equal(single[1], threaded[1])


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_native_pack_block_avoids_full_fp32_weight_materialization(dtype):
    from gptqmodel.nn_modules.qlinear.pack_block_ext import pack_block_cpu

    if load_pack_block_extension() is None:
        pytest.skip("pack_block_cpu native extension could not be built on this host")

    out_features, in_features = 512, 4096
    groups = in_features // 128
    weight = torch.randn((out_features, in_features), dtype=dtype)
    scales = torch.rand((groups, out_features), dtype=torch.float32) * 0.02 + 0.005
    zeros = torch.randint(0, 8, (groups, out_features), dtype=torch.int32)
    g_idx = torch.arange(in_features, dtype=torch.int32) // 128

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=False,
    ) as profiler:
        qweight, _ = pack_block_cpu(weight, scales, zeros, g_idx, 4, 32, 32, 1)

    allocations = [
        event.cpu_memory_usage
        for event in profiler.events()
        if (event.cpu_memory_usage or 0) > 0
    ]
    assert allocations, "profiler did not record any CPU allocations"
    full_fp32_copy_bytes = weight.nbytes * 2
    assert max(allocations) < full_fp32_copy_bytes, (
        f"pack_block_cpu allocated {max(allocations)} bytes in one event; "
        f"a full FP32 copy of the {dtype} weight would be {full_fp32_copy_bytes} bytes"
    )
    assert qweight.numel() > 0


def test_paro_runtime_dtype_does_not_mutate_checkpoint_metadata():
    from gptqmodel.nn_modules.qlinear.paro import ParoLinear

    module = SimpleNamespace(
        scales=torch.tensor([1.001, 1.003], dtype=torch.float16),
        bias=torch.tensor([0.3333, -0.3333], dtype=torch.float16),
        _runtime_dtype_key=None,
        _runtime_scales=None,
        _runtime_bias=None,
    )
    before_scales = module.scales.clone()
    before_bias = module.bias.clone()

    scales, bias = ParoLinear._runtime_dtype_tensors(
        module,
        torch.device("cpu"),
        torch.bfloat16,
        cache=True,
    )
    assert scales.dtype == torch.bfloat16
    assert bias.dtype == torch.bfloat16
    assert torch.equal(module.scales, before_scales)
    assert torch.equal(module.bias, before_bias)


def test_gguf_cuda_bf16_uses_fp32_without_range_loss():
    bridge = SimpleNamespace(ggml_type_f16=1, ggml_type_f32=2)
    x = torch.tensor([1e10, 1e-10], dtype=torch.bfloat16)

    normalized, ggml_type = _GGMLBridge._normalize_input_cuda(
        bridge,
        x,
        padded_in_features=2,
    )

    assert ggml_type == bridge.ggml_type_f32
    assert normalized.dtype == torch.float32
    assert torch.isfinite(normalized).all()
    assert normalized[0].item() > 1e9


def test_gguf_cuda_plan_key_tracks_inplace_weight_updates():
    module = SimpleNamespace(qweight=torch.zeros((32, 8), dtype=torch.uint8))
    x = torch.empty((1, 32), dtype=torch.float16)

    before = GGUFCudaKernel._cuda_plan_key(module, x)
    module.qweight.add_(1)
    after = GGUFCudaKernel._cuda_plan_key(module, x)

    assert before != after


def test_gguf_cuda_plan_cache_is_bounded_and_closes_evicted_plans():
    class Plan:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    module = SimpleNamespace(_ggml_cuda_plans=OrderedDict())
    plans = []
    for index in range(9):
        plan = Plan()
        plans.append(plan)
        key = (0, index, torch.float16, ())
        GGUFCudaKernel._remember_cuda_plan(
            module,
            key,
            plan,
            cached=False,
        )

    assert len(module._ggml_cuda_plans) == 8
    assert plans[0].closed
    assert not plans[-1].closed


def test_gguf_triton_rejects_wrong_input_width_before_device_dispatch():
    module = SimpleNamespace(in_features=32)
    with pytest.raises(ValueError, match="expected input width 32"):
        GGUFTritonKernel.forward(module, torch.zeros((1, 31)))


def test_marlin_scratch_context_honors_workspace_floor(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=20),
    )
    context = MarlinScratchContext("cuda:0")
    assert context._lock_workspace_bytes() == 128 * 4


@pytest.mark.parametrize(
    ("module", "class_name"),
    (
        (exllamav2, "ExllamaV2Linear"),
        (exllamav2_awq, "AwqExllamaV2Linear"),
    ),
)
def test_exllamav2_clear_releases_native_handle(monkeypatch, module, class_name):
    freed = []
    monkeypatch.setattr(
        module,
        "exllamav2_free_q_matrix",
        lambda handle, **_kwargs: freed.append(handle),
    )
    cls = getattr(module, class_name)
    layer = SimpleNamespace(q_handle=77, q_tensors={"qweight": torch.empty(0)})
    layer._release_q_handle = lambda: cls._release_q_handle(layer)

    cls.clear_weight_cache(layer)

    assert freed == [77]
    assert layer.q_handle is None


def test_exllamav2_handle_tracks_replaced_packed_tensors(monkeypatch):
    freed = []
    made = []

    def make_q_matrix(tensors, **_kwargs):
        made.append(tensors["qweight"].clone())
        return len(made)

    monkeypatch.setattr(exllamav2, "exllamav2_free_q_matrix", freed.append)
    layer = SimpleNamespace(
        qweight=torch.zeros((2, 2), dtype=torch.int32),
        qzeros=torch.zeros((1, 2), dtype=torch.int32),
        scales=torch.ones((1, 2), dtype=torch.float16),
        g_idx=torch.zeros(8, dtype=torch.int32),
        q_handle=None,
        q_tensors=None,
        _q_handle_key=None,
    )
    layer.ext_make_q_matrix = make_q_matrix
    layer._release_q_handle = lambda: exllamav2.ExllamaV2Linear._release_q_handle(
        layer
    )

    first = exllamav2.ExllamaV2Linear._ensure_q_handle(layer)
    layer.qweight = torch.ones_like(layer.qweight)
    second = exllamav2.ExllamaV2Linear._ensure_q_handle(layer)

    assert (first, second) == (1, 2)
    assert freed == [1]
    assert made[1].eq(1).all()


def test_exllamav2_gptq_forward_compacts_noncontiguous_activations(monkeypatch):
    seen = {}

    def fake_gemm(x, _handle, output, _force_cuda, **_kwargs):
        seen["contiguous"] = x.is_contiguous()
        seen["shape"] = tuple(x.shape)
        output.fill_(1)

    monkeypatch.setattr(exllamav2, "exllamav2_gemm_half_q_half", fake_gemm)
    layer = SimpleNamespace(
        q_handle=11,
        _fusion_native_view=False,
        out_features=3,
        bias=None,
        adapter=None,
    )
    layer._ensure_q_handle = lambda: 11
    layer.input_rows = lambda value: value.shape[0]
    layer.ext_gemm_half_q_half = lambda *args, **kwargs: exllamav2.ExllamaV2Linear.ext_gemm_half_q_half(
        layer,
        *args,
        **kwargs,
    )
    base = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    x = base[:, ::2]

    out = exllamav2.ExllamaV2Linear.forward(layer, x)

    assert seen == {"contiguous": True, "shape": (4, 2)}
    assert out.shape == (4, 3)
    assert out.dtype == torch.float16


def test_exllamav3_wide_inputs_route_to_torch_reconstruction():
    """Non-CUDA wide activations keep the bounded Torch reconstruction.

    #3717 pinned a native path that upcast wide inputs to FP32. #3731
    (``86a59903e``) replaced it with the bounded Torch reconstruction path,
    which receives the caller dtype as-is and upcasts internally inside
    ``ExllamaV3TorchLinear._forward_eager``. #5942 keeps that reconstruction
    for non-CUDA input while the CUDA native GEMM folds the bound into its own
    Hadamard and epilogue (covered by ``test_exl3_native_guard_5942``).
    """
    seen = {}

    class TorchInner:
        def forward(self, x):
            seen["input_dtype"] = x.dtype
            return torch.ones(x.shape[:-1] + (4,), dtype=x.dtype)

    class NativeInner:
        def forward(self, x, _params, *, out_dtype=None):
            seen["native"] = (x.dtype, out_dtype)
            return torch.ones(x.shape[:-1] + (4,), dtype=out_dtype or x.dtype)

    layer = SimpleNamespace(
        # #4835: ``forward`` asks the module whether it must reconstruct through
        # the portable kernel before it looks at the input width.
        _needs_torch_fallback=lambda: False,
        _ensure_torch_inner=lambda: TorchInner(),
        _ensure_inner=lambda: pytest.fail("wide inputs must not use the native kernel"),
        out_features=4,
    )
    # 1e10 overflows FP16 (max 65504); routing through the FP32 Torch inner
    # keeps the result finite.
    x = torch.tensor([[1e10, 1e-10]], dtype=torch.bfloat16)

    out = ExllamaV3Linear.forward(layer, x)

    # The Torch inner owns the FP32 upcast; the wrapper only sees the caller dtype.
    assert seen == {"input_dtype": torch.bfloat16}
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # FP16 keeps the native kernel behind the same input-range guard as BF16
    # and asks it for an FP32 result, so an in-range input cannot overflow the
    # GEMM output (#5331, #5838). One activation dtype per module
    # (contracts/kernel/forward-dtype.md), so the FP16 case uses its own layer.
    seen.clear()
    layer = SimpleNamespace(
        _needs_torch_fallback=lambda: False,
        _ensure_torch_inner=lambda: pytest.fail("FP16 must keep the native path"),
        _ensure_inner=lambda: NativeInner(),
        _native_bf16_input=lambda x: (x.to(torch.float16), torch.ones(x.shape[:-1] + (1,))),
        _rescale_native_output=lambda result, scale: result.float() * scale,
        # The real probe reduces the row bound; this CPU input is finite. The
        # folded-guard op is absent from this fake build, so the eager native
        # fallback must still run (#5942).
        _native_input_is_finite=lambda x: True,
        _guarded_native_forward=lambda x: None,
        out_features=4,
    )
    out = ExllamaV3Linear.forward(layer, torch.ones((1, 2), dtype=torch.float16))

    assert seen == {"native": (torch.float16, torch.float32)}
    assert out.dtype == torch.float16


@pytest.mark.parametrize(
    ("class_name", "expected_dtype"),
    (
        ("TorchAtenLinear", torch.bfloat16),
        ("TorchAtenAwqLinear", torch.bfloat16),
        ("TorchFusedLinear", torch.bfloat16),
        ("TorchFusedAwqLinear", torch.bfloat16),
        pytest.param("TorchCpuAvx512Linear", torch.bfloat16, marks=requires_avx512_bf16),
        pytest.param("TorchCpuAvx512AwqLinear", torch.bfloat16, marks=requires_avx512_bf16),
    ),
)
def test_cpu_inference_forward_preserves_checkpoint_save_layout(class_name, expected_dtype):
    """A plain inference forward must not corrupt what ``save()`` writes.

    The CPU W4A16 kernels rewrite ``qweight``/``qzeros``/``scales`` into their
    int4pack runtime layout *in place*. The checkpoint layout survives only in
    ``_fused_train_state``, so the export path and ``load_state_dict`` must
    both restore it first. Otherwise ``state_dict()``/``save()`` emit runtime
    shapes under checkpoint keys and the written file cannot be loaded into a
    fresh model.
    """

    from tests.module_tree.test_fusion_kernel_backends import _projection

    module = importlib.import_module(
        {
            "TorchAtenLinear": "gptqmodel.nn_modules.qlinear.torch_aten_kernel",
            "TorchAtenAwqLinear": "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq",
            "TorchFusedLinear": "gptqmodel.nn_modules.qlinear.torch_fused",
            "TorchFusedAwqLinear": "gptqmodel.nn_modules.qlinear.torch_fused_awq",
            "TorchCpuAvx512Linear": "gptqmodel.nn_modules.qlinear.torch_cpu_avx512",
            "TorchCpuAvx512AwqLinear": "gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq",
        }[class_name]
    )
    cls = getattr(module, class_name)
    if not getattr(getattr(cls, "CONSTRAINTS", None), "dtypes", [expected_dtype]) or expected_dtype not in cls.CONSTRAINTS.dtypes:
        pytest.skip(f"{class_name} does not support {expected_dtype}")

    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.utils.model import get_state_dict_for_save

    config = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=64,
        attention_bias=True,
        mlp_bias=True,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype=expected_dtype).eval()
    parent = model.model.layers[0].mlp
    for name in ("gate_proj", "up_proj"):
        projection, _weight, _bias, _checkpoint = _projection(
            cls, getattr(parent, name), expected_dtype, "cpu"
        )
        setattr(parent, name, projection)

    def exported():
        return {
            name: (tuple(entry.shape), entry.torch_dtype)
            for name, entry in get_state_dict_for_save(model).items()
            if name.endswith(("gate_proj.qweight", "gate_proj.qzeros", "gate_proj.bias"))
        }

    pristine = exported()
    x = torch.randn(2, 5, 256, dtype=expected_dtype)
    with torch.inference_mode():
        baseline = parent(x).clone()

    # One inference forward moves the operands into the int4pack runtime layout.
    assert tuple(parent.gate_proj.qweight.shape) != pristine[
        "model.layers.0.mlp.gate_proj.qweight"
    ][0]

    # The export path restores the checkpoint layout before serializing.
    assert exported() == pristine

    # Loading that checkpoint back into the now-transformed model restores the
    # layout first, so strict loading does not report a size mismatch.
    checkpoint = {
        name: tensor.clone() for name, tensor in model.state_dict().items()
    }
    with torch.inference_mode():
        parent(x)
    model.load_state_dict(checkpoint, strict=True)
    assert exported() == pristine

    # The round trip is numerically lossless.
    with torch.inference_mode():
        restored = parent(x).clone()
    torch.testing.assert_close(restored.float(), baseline.float(), rtol=2e-3, atol=2e-3)


def _transformed_layer(cls, *, seed=17):
    """Build a finalized CPU layer and drive one inference forward."""

    from tests.module_tree.test_fusion_kernel_backends import _projection

    dtype = torch.bfloat16
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=64,
        attention_bias=True,
        mlp_bias=True,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).to(dtype).eval()
    layer, _weight, _bias, _checkpoint = _projection(
        cls, model.model.layers[0].mlp.gate_proj, dtype, "cpu"
    )
    x = torch.randn(2, 5, 256, dtype=dtype)

    class _Holder(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.proj = module

        def forward(self, x):
            return self.proj(x)

    holder = _Holder(layer).eval()
    with torch.inference_mode():
        baseline = holder(x).clone()
    return holder, x, baseline


@pytest.mark.parametrize(
    ("class_name", "module_path"),
    (
        ("TorchAtenLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel"),
        ("TorchAtenAwqLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq"),
        ("TorchFusedLinear", "gptqmodel.nn_modules.qlinear.torch_fused"),
        ("TorchFusedAwqLinear", "gptqmodel.nn_modules.qlinear.torch_fused_awq"),
        pytest.param("TorchCpuAvx512Linear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512", marks=requires_avx512_bf16),
        pytest.param("TorchCpuAvx512AwqLinear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", marks=requires_avx512_bf16),
    ),
)
@pytest.mark.parametrize("assign", (False, True))
def test_transformed_cpu_layer_round_trips_its_own_state_dict(class_name, module_path, assign):
    """A transformed layer must accept its own ``state_dict()`` back.

    ``state_dict()`` emits the checkpoint-layout snapshot, not the int4pack
    runtime operands, so a self round-trip is a checkpoint load. The load
    restores the snapshot and replaces the live runtime layout, and the
    resulting forward must remain numerically lossless.
    """

    from tests.test_torch_weight_storage import state_tensors

    cls = getattr(importlib.import_module(module_path), class_name)
    if torch.bfloat16 not in getattr(getattr(cls, "CONSTRAINTS", None), "dtypes", [torch.bfloat16]):
        pytest.skip(f"{class_name} does not support {torch.bfloat16}")

    holder, x, baseline = _transformed_layer(cls)
    layer = holder.proj
    assert layer._fused_train_state, "the forward must have captured a snapshot"
    for tensor in state_tensors(layer):
        assert tensor.numel() < layer.in_features * layer.out_features
    # ``scales`` is shape-identical across both layouts; it must never be the
    # operand that decides the load.
    live_qweight = tuple(layer.qweight.shape)
    snapshot_qweight = tuple(
        _materialize_snapshot_entry(layer, layer._fused_train_state["qweight"]).shape
    )
    assert live_qweight != snapshot_qweight
    if class_name.startswith("TorchCpuAvx512"):
        # The AVX512 transform widens ``scales`` in place, so it remains a
        # rewritten checkpoint operand and needs a snapshot.
        assert tuple(layer.scales.shape) == tuple(
            layer._buffers[layer._fused_train_state["scales"]].shape
        )
    else:
        # The int4pack transform leaves ``scales`` in the checkpoint layout, so
        # the live tensor *is* the checkpoint tensor; a second copy would be a
        # byte-identical duplicate.
        assert "scales" not in layer._fused_train_state

    state = {name: value.clone() for name, value in layer.state_dict().items()}
    layer.load_state_dict(state, assign=assign)

    # The state dict described the checkpoint, so the load restored that
    # layout instead of keeping the kernel-private runtime shapes.
    assert tuple(layer.qweight.shape) == snapshot_qweight
    assert layer._fused_train_state is None

    with torch.inference_mode():
        restored = holder(x).clone()
    torch.testing.assert_close(restored.float(), baseline.float(), rtol=2e-3, atol=2e-3)
    for tensor in state_tensors(layer):
        assert tensor.numel() < layer.in_features * layer.out_features

    # A self round-trip still needs its original packed checkpoint layout for save.
    from gptqmodel.utils.model import get_state_dict_for_save

    exported = get_state_dict_for_save(holder)
    assert exported["proj.qweight"].shape == snapshot_qweight


def test_edited_checkpoint_scales_export_instead_of_stale_snapshot():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
    from gptqmodel.utils.model import get_state_dict_for_save

    holder, _x, _baseline = _transformed_layer(TorchAtenLinear)
    state = {name: value.clone() for name, value in holder.proj.state_dict().items()}
    checkpoint = dict(state)
    for name, entry in holder.proj._fused_train_state.items():
        checkpoint[name] = _materialize_snapshot_entry(holder.proj, entry).clone()
    state["scales"].mul_(2)
    holder.proj.load_state_dict(state, assign=True)

    # ``state_dict()`` is a checkpoint, so an edited checkpoint load updates
    # the exportable snapshot rather than being rejected as runtime garbage.
    exported = get_state_dict_for_save(holder)
    torch.testing.assert_close(exported["proj.scales"].source, state["scales"])
    assert exported["proj.qweight"].shape == checkpoint["qweight"].shape

    holder.proj.load_state_dict(checkpoint)
    assert get_state_dict_for_save(holder)["proj.qweight"].shape == checkpoint["qweight"].shape


def test_runtime_load_materializes_inference_g_idx():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear

    holder, x, baseline = _transformed_layer(TorchAtenLinear)
    with torch.inference_mode():
        holder.proj.g_idx = holder.proj.g_idx.clone()
    assert torch.is_inference(holder.proj.g_idx)
    state = {name: value.clone() for name, value in holder.proj.state_dict().items()}
    holder.proj.load_state_dict(state, assign=False)

    with torch.inference_mode():
        actual = holder(x).clone()
    torch.testing.assert_close(actual.float(), baseline.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    ("class_name", "module_path"),
    (
        ("TorchAtenLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel"),
        ("TorchAtenAwqLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq"),
        ("TorchFusedLinear", "gptqmodel.nn_modules.qlinear.torch_fused"),
        ("TorchFusedAwqLinear", "gptqmodel.nn_modules.qlinear.torch_fused_awq"),
        pytest.param("TorchCpuAvx512Linear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512", marks=requires_avx512_bf16),
        pytest.param("TorchCpuAvx512AwqLinear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", marks=requires_avx512_bf16),
    ),
)
def test_checkpoint_layout_gate_uses_discriminating_operands(class_name, module_path):
    """The layout gate must not be fooled by a shape the transform preserves.

    This pins the gate itself: given a runtime dict, only the operands whose
    shape actually changed decide. A load that supplies changes only in the
    shape-preserving ``scales`` operand must still be classified as runtime.
    """

    from gptqmodel.nn_modules.qlinear._fused_train_state import (
        state_dict_matches_checkpoint_layout,
        state_dict_matches_runtime_layout,
    )

    cls = getattr(importlib.import_module(module_path), class_name)
    if torch.bfloat16 not in getattr(getattr(cls, "CONSTRAINTS", None), "dtypes", [torch.bfloat16]):
        pytest.skip(f"{class_name} does not support {torch.bfloat16}")

    holder, _x, _baseline = _transformed_layer(cls)
    layer = holder.proj
    runtime = {name: value.clone() for name, value in layer.state_dict().items()}
    for name in layer._fused_train_state:
        runtime[name] = getattr(layer, name).clone()
    assert state_dict_matches_runtime_layout(layer, runtime)
    assert not state_dict_matches_checkpoint_layout(layer, runtime)

    checkpoint = {
        name: _materialize_snapshot_entry(layer, entry).clone()
        for name, entry in layer._fused_train_state.items()
    }
    assert state_dict_matches_checkpoint_layout(layer, checkpoint)
    assert not state_dict_matches_runtime_layout(layer, checkpoint)


@pytest.mark.parametrize(
    ("class_name", "module_path"),
    (
        ("TorchAtenLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel"),
        ("TorchAtenAwqLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq"),
        ("TorchFusedLinear", "gptqmodel.nn_modules.qlinear.torch_fused"),
        ("TorchFusedAwqLinear", "gptqmodel.nn_modules.qlinear.torch_fused_awq"),
        pytest.param("TorchCpuAvx512Linear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512", marks=requires_avx512_bf16),
        pytest.param("TorchCpuAvx512AwqLinear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", marks=requires_avx512_bf16),
    ),
)
@pytest.mark.parametrize("assign", (False, True))
def test_transformed_cpu_layer_accepts_partial_checkpoint_state(class_name, module_path, assign):
    from tests.test_torch_weight_storage import state_tensors

    cls = getattr(importlib.import_module(module_path), class_name)
    if torch.bfloat16 not in getattr(getattr(cls, "CONSTRAINTS", None), "dtypes", [torch.bfloat16]):
        pytest.skip(f"{class_name} does not support bfloat16")
    holder, x, baseline = _transformed_layer(cls)
    layer = holder.proj
    saved = _materialize_snapshot_entry(layer, layer._fused_train_state["qweight"]).clone()
    missing = holder.load_state_dict({"proj.qweight": saved}, strict=False, assign=assign)
    assert "proj.qzeros" in missing.missing_keys
    assert torch.equal(layer.qweight, saved)
    with torch.inference_mode():
        actual = holder(x)
        holder(x)
    torch.testing.assert_close(actual.float(), baseline.float(), rtol=2e-3, atol=2e-3)
    assert all(tensor.numel() < layer.in_features * layer.out_features for tensor in state_tensors(layer))


@pytest.mark.parametrize("assign", (False, True))
def test_transformed_cpu_layer_keeps_partial_runtime_state(assign):
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
    from gptqmodel.utils.model import get_state_dict_for_save
    from tests.test_torch_weight_storage import state_tensors

    holder, x, _ = _transformed_layer(TorchAtenLinear)
    layer = holder.proj
    runtime_shape = tuple(layer.qweight.shape)
    updated = layer.qweight.clone()
    updated.view(-1)[0] ^= 1
    layer.load_state_dict({"qweight": updated}, strict=False, assign=assign)
    assert tuple(layer.qweight.shape) == runtime_shape
    assert torch.equal(layer.qweight, updated)
    with torch.inference_mode():
        assert torch.isfinite(holder(x)).all()
        holder(x)
    assert all(tensor.numel() < layer.in_features * layer.out_features for tensor in state_tensors(layer))
    with pytest.raises(RuntimeError, match="modified CPU int4pack runtime state"):
        get_state_dict_for_save(holder)


@pytest.mark.parametrize("assign", (False, True))
def test_transformed_cpu_layer_keeps_shared_shape_update(assign):
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
    from gptqmodel.utils.model import get_state_dict_for_save

    holder, x, baseline = _transformed_layer(TorchAtenLinear)
    layer = holder.proj
    runtime_shape = tuple(layer.qweight.shape)
    updated = layer.scales.clone() * 2
    layer.load_state_dict({"scales": updated}, strict=False, assign=assign)
    assert tuple(layer.qweight.shape) == runtime_shape
    assert torch.equal(layer.scales, updated)
    with torch.inference_mode():
        actual = holder(x)
    assert not torch.equal(actual, baseline)
    with pytest.raises(RuntimeError, match="modified CPU int4pack runtime state"):
        get_state_dict_for_save(holder)


def test_transformed_cpu_layer_rejects_mixed_layout_without_mutation():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear

    holder, _x, _baseline = _transformed_layer(TorchAtenLinear)
    layer = holder.proj
    runtime_qweight = layer.qweight.clone()
    checkpoint_qweight = _materialize_snapshot_entry(
        layer, layer._fused_train_state["qweight"]
    ).clone()
    with pytest.raises(RuntimeError, match="mixed or invalid CPU int4pack"):
        layer.load_state_dict({"qweight": checkpoint_qweight, "qzeros": layer.qzeros.clone()}, strict=False)
    assert torch.equal(layer.qweight, runtime_qweight)
    assert layer._fused_train_state


def test_empty_partial_load_does_not_restore_transformed_layer():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear

    holder, _x, _baseline = _transformed_layer(TorchAtenLinear)
    layer = holder.proj
    runtime_shape = tuple(layer.qweight.shape)
    layer.load_state_dict({}, strict=False)
    assert tuple(layer.qweight.shape) == runtime_shape
    assert layer._fused_train_state


@pytest.mark.parametrize(
    ("class_name", "module_path"),
    (
        ("TorchAtenLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel"),
        ("TorchAtenAwqLinear", "gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq"),
        ("TorchFusedLinear", "gptqmodel.nn_modules.qlinear.torch_fused"),
        ("TorchFusedAwqLinear", "gptqmodel.nn_modules.qlinear.torch_fused_awq"),
        pytest.param("TorchCpuAvx512Linear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512", marks=requires_avx512_bf16),
        pytest.param("TorchCpuAvx512AwqLinear", "gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq", marks=requires_avx512_bf16),
    ),
)
def test_fused_cpu_group_preserves_checkpoint_save_layout(class_name, module_path):
    """Fusing CPU projections must not corrupt what ``save()`` writes.

    ``FusionKernelSpec.prepare()`` finalizes sources outside their own
    ``forward``, so it never hit the ``capture_fused_train_state`` call that a
    plain inference forward makes. The fused group then published int4pack
    shapes under the source checkpoint keys and the export path had no snapshot
    to restore, so a fused model serialized a checkpoint that no fresh model
    could load. ``fuse(False)`` inherited the same gap.
    """

    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.models.fusion import FusionDecision, _FusionGroup
    from gptqmodel.utils.model import get_state_dict_for_save
    from tests.module_tree.test_fusion_kernel_backends import _projection

    cls = getattr(importlib.import_module(module_path), class_name)
    dtype = torch.bfloat16
    if not getattr(getattr(cls, "CONSTRAINTS", None), "dtypes", [dtype]) or dtype not in cls.CONSTRAINTS.dtypes:
        pytest.skip(f"{class_name} does not support {dtype}")

    torch.manual_seed(31)
    config = LlamaConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=64,
        attention_bias=True,
        mlp_bias=True,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype).eval()
    parent = model.model.layers[0].mlp
    modules = []
    for name in ("gate_proj", "up_proj"):
        projection, _weight, _bias, _checkpoint = _projection(
            cls, getattr(parent, name), dtype, "cpu"
        )
        setattr(parent, name, projection)
        modules.append(projection)

    def exported():
        return {
            name: tuple(entry.shape)
            for name, entry in get_state_dict_for_save(model).items()
            if name.endswith(("gate_proj.qweight", "gate_proj.qzeros", "gate_proj.scales"))
        }

    pristine = exported()
    x = torch.randn(2, 7, 512, dtype=dtype)
    with torch.inference_mode():
        baseline = parent(x).clone()

    decision = FusionDecision("gate_up", "mlp", ("mlp.gate_proj", "mlp.up_proj"))
    group = _FusionGroup(decision, parent, modules, activation_dtype=dtype)
    try:
        group.install()
        # Install finalizes the sources and publishes fused views; the export
        # must still describe the checkpoint it replaced.
        assert exported() == pristine
        with torch.inference_mode():
            fused = parent(x).clone()
        torch.testing.assert_close(fused.float(), baseline.float(), rtol=2e-3, atol=2e-3)
        assert exported() == pristine
    finally:
        group.remove()

    # Unfusing without an intervening export must land on checkpoint shapes too.
    assert exported() == pristine
    with torch.inference_mode():
        restored = parent(x).clone()
    torch.testing.assert_close(restored.float(), baseline.float(), rtol=2e-3, atol=2e-3)
