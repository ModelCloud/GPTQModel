# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device coverage for the portable SINQ kernel and quantizer."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization import FORMAT, METHOD, SINQConfig
from gptqmodel.quantization.sinq import SINQ
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear
from gptqmodel.utils.packing import hf_pack_layer


pytestmark = [pytest.mark.gpu]

if not torch.cuda.is_available():
    pytest.skip("SINQ device tests require an accelerator", allow_module_level=True)


def _device() -> torch.device:
    return torch.device("cuda")


def _make_linear(dtype: torch.dtype) -> nn.Linear:
    torch.manual_seed(1234)
    linear = nn.Linear(64, 32, bias=False, dtype=dtype, device=_device())
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn(32, 64, dtype=dtype, device=_device()) * 0.02
        )
    return linear


def _quantize_and_pack(
    dtype: torch.dtype,
    *,
    bits: int = 4,
    codebook: str = "uniform",
    compile: bool = False,
):
    source = _make_linear(dtype)
    task = SINQ(
        source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            offload_to_disk=False,
        ),
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()

    pack_source = nn.Linear(
        64,
        32,
        bias=False,
        dtype=torch.float32 if codebook != "uniform" else dtype,
        device=_device(),
    )
    with torch.no_grad():
        pack_source.weight.copy_(getattr(task, "pack_weight", replay))

    module = SinqLinear(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        dtype=dtype,
        compile=compile,
        codebook=codebook,
    )
    module.pack(pack_source, scales, zeros, g_idx, s_extra=task.sinq_scale)
    module.to(_device())
    module.post_init()
    return source, task, module


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_quantize_pack_and_forward(dtype):
    source, task, module = _quantize_and_pack(dtype)

    assert source.weight.device.type == "cuda"
    assert task.sinq_scale.device.type == "cuda"
    assert torch.isfinite(task.sinq_scale).all()
    assert (task.sinq_scale > 0).all()

    x = torch.randn(3, 64, dtype=dtype, device=_device())
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(x.double() * module.sinq_scale.double(), raw_weight.T.double()).to(dtype)
    actual = module(x)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(module(x), actual, rtol=0, atol=0)

    state = module.state_dict()
    assert "weight" not in state
    assert state["sinq_scale"].dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_quantizer_matches_cpu(dtype):
    torch.manual_seed(1234)
    weight = torch.randn(32, 64, dtype=dtype) * 0.02
    cpu_source = nn.Linear(64, 32, bias=False, dtype=dtype)
    device_source = nn.Linear(64, 32, bias=False, dtype=dtype, device=_device())
    with torch.no_grad():
        cpu_source.weight.copy_(weight)
        device_source.weight.copy_(weight.to(_device()))

    cpu_task = SINQ(
        cpu_source,
        SINQConfig(bits=4, group_size=32, offload_to_disk=False),
    )
    cpu_replay, cpu_scales, cpu_zeros, *_ = cpu_task.quantize()
    device_task = SINQ(
        device_source,
        SINQConfig(bits=4, group_size=32, offload_to_disk=False),
    )
    device_replay, device_scales, device_zeros, *_ = device_task.quantize()

    torch.testing.assert_close(
        device_task.sinq_scale.cpu().float(),
        cpu_task.sinq_scale.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_scales.cpu().float(),
        cpu_scales.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_zeros.cpu().float(),
        cpu_zeros.float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        device_replay.cpu().float(),
        cpu_replay.float(),
        rtol=2e-3,
        atol=2e-3,
    )


def test_sinq_device_group_gate_matches_uniform_paths():
    weight = torch.zeros(8, 16)
    weight[:, :8] = torch.linspace(-0.1, 0.1, 64).reshape(8, 8)
    weight[0, 8] = 10.0
    device_source = nn.Linear(16, 8, bias=False, device=_device())
    with torch.no_grad():
        device_source.weight.copy_(weight.to(_device()))

    group_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=5.0,
            gate_scope="group",
            offload_to_disk=False,
        ),
    )
    group_replay, group_scales, group_zeros, *_ = group_task.quantize()
    assert group_task.sinkhorn_stats["applied_tiles"] == 1
    assert group_task.sinkhorn_stats["tiles"] == 2

    # The heavy-tailed second tile is gated and must be bit-identical to the
    # all-identity path, including the unit column scale.
    rtn_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=1e-6,
            gate_scope="module",
            offload_to_disk=False,
        ),
    )
    rtn_replay, rtn_scales, rtn_zeros, *_ = rtn_task.quantize()
    assert torch.equal(group_replay[:, 8:], rtn_replay[:, 8:])
    assert torch.equal(group_scales[:, 1:], rtn_scales[:, 1:])
    assert torch.equal(group_zeros[:, 1:], rtn_zeros[:, 1:])
    assert torch.equal(
        group_task.sinq_scale[8:],
        torch.ones_like(group_task.sinq_scale[8:]),
    )

    # The low-kurtosis first tile follows the fully normalized path.
    all_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=None,
            gate_scope="module",
            offload_to_disk=False,
        ),
    )
    all_replay, all_scales, all_zeros, *_ = all_task.quantize()
    assert torch.equal(group_replay[:, :8], all_replay[:, :8])
    assert torch.equal(group_scales[:, :1], all_scales[:, :1])
    assert torch.equal(group_zeros[:, :1], all_zeros[:, :1])
    assert torch.equal(
        group_task.sinq_scale[:8],
        all_task.sinq_scale[:8],
    )


def test_sinq_device_hf_pack_stages_partial_words_and_bias_on_cpu():
    device = _device()
    source = nn.Linear(33, 9, bias=True, dtype=torch.float16, device=device)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[:, -1] = 0.5
        source.bias.fill_(-0.5)
    scales = torch.full((9, 2), 0.125, device=device)
    zeros = torch.full_like(scales, 8)
    g_idx = torch.arange(33, dtype=torch.int32, device=device) // 32
    column_scale = torch.ones(33, device=device)
    column_scale[-1] = 2.0
    module = SinqLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=33,
        out_features=9,
        bias=True,
        register_buffers=False,
        dtype=torch.float16,
        compile=False,
    )
    hf_pack_layer(
        module, source, scales=scales, zeros=zeros, g_idx=g_idx, scales_extra=column_scale,
    )
    assert all(value.device.type == "cpu" for value in module.state_dict().values())
    assert source.weight.device == source.bias.device == scales.device

    module.to(device).eval()
    module.post_init()
    x = torch.zeros(2, 33, dtype=torch.float16, device=device)
    x[:, -1] = 2
    expected = torch.full((2, 9), 1.5, dtype=torch.float16, device=device)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_sinq_device_forward_dtype_contract():
    _, _, module = _quantize_and_pack(torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16, device=_device())

    module(x)
    with pytest.raises(RuntimeError, match="forward received"):
        module(x.to(torch.float16))


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_nf_codebook_forward_and_cpu_parity(dtype, codebook, bits):
    _, _, module = _quantize_and_pack(dtype, bits=bits, codebook=codebook)

    assert module.codebook == codebook
    assert module.sinq_zero.device.type == "cuda"
    assert torch.isfinite(module.sinq_zero).all()

    torch.manual_seed(1234)
    weight = torch.randn(32, 64, dtype=dtype) * 0.02
    cpu_source = nn.Linear(64, 32, bias=False, dtype=dtype)
    device_source = nn.Linear(64, 32, bias=False, dtype=dtype, device=_device())
    with torch.no_grad():
        cpu_source.weight.copy_(weight)
        device_source.weight.copy_(weight.to(_device()))
    cpu_task = SINQ(
        cpu_source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            offload_to_disk=False,
        ),
    )
    device_task = SINQ(
        device_source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            offload_to_disk=False,
        ),
    )
    cpu_replay, cpu_scales, cpu_zeros, *_ = cpu_task.quantize()
    device_replay, device_scales, device_zeros, *_ = device_task.quantize()

    torch.testing.assert_close(
        device_task.sinq_scale.cpu().float(),
        cpu_task.sinq_scale.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_scales.cpu().float(),
        cpu_scales.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_zeros.cpu().float(),
        cpu_zeros.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_replay.cpu().float(),
        cpu_replay.float(),
        rtol=2e-3,
        atol=2e-3,
    )

    x = torch.randn(3, 64, dtype=dtype, device=_device())
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.T.double(),
    ).to(dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == dtype


@pytest.mark.parametrize("compile", [False, True])
def test_sinq_device_forward_decodes_in_activation_dtype(monkeypatch, compile):
    # A batch above one takes the dense decode fallback; the fused single-token
    # path is covered separately below.
    _, _, module = _quantize_and_pack(torch.bfloat16, compile=compile)
    x = torch.randn(3, 64, dtype=torch.bfloat16, device=_device())
    raw_weight = type(module).dequantize_weight(module, dtype=torch.float64)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.double().T,
    ).to(x.dtype)

    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    actual = module(x)

    assert calls == [torch.bfloat16]
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_sinq_device_fused_decode_matches_dense_path(monkeypatch):
    _, _, module = _quantize_and_pack(torch.bfloat16)
    module.eval()
    x = torch.randn(1, 1, module.in_features, dtype=torch.bfloat16, device=_device())
    flat_x = x.reshape(1, -1)
    if not module._can_use_rocm_gemv(flat_x):
        pytest.skip("fused GPTQ GEMV is not available for this device or shape")

    dense_weight = module.effective_weight(dtype=x.dtype)
    expected = linear_wide_bias(flat_x, dense_weight.T, module.bias).reshape(1, 1, -1)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    actual = module(x)

    assert calls == []
    assert actual.shape == expected.shape
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_sinq_device_fused_decode_handles_activation_scale_overflow(monkeypatch):
    device = _device()
    source = nn.Linear(64, 32, bias=True, dtype=torch.float16, device=device)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[:, 0] = 28000.0
        source.bias.fill_(-28000.0)
    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=True,
        register_buffers=False,
        dtype=torch.float16,
        compile=False,
    )
    column_scale = torch.ones(64, dtype=torch.float32)
    column_scale[0] = 3.0
    module.pack(
        source,
        torch.full((32, 1), 4000.0, dtype=torch.float16),
        torch.full((32, 1), 8.0),
        torch.zeros(64, dtype=torch.int32),
        s_extra=column_scale,
    )
    module.to(device).eval()
    module.post_init()

    x = torch.zeros(1, 1, 64, dtype=torch.float16, device=device)
    x[0, 0, 0] = 1.0
    flat_x = x.reshape(1, -1)
    if not module._can_use_rocm_gemv(flat_x):
        pytest.skip("fused GPTQ GEMV is not available for this device or shape")

    # The decoded weight itself fits FP16, but folding the column scale into it
    # overflows. The fused kernel multiplies the activation by the scale in
    # FP32, so its bias-cancelled output stays finite.
    with torch.inference_mode():
        folded = module.effective_weight(dtype=torch.float16)
        assert torch.isinf(folded).any()
        expected = F.linear(
            x.double() * module.sinq_scale.double(),
            module.dequantize_weight(dtype=torch.float32).double().T,
            module.bias.double(),
        ).to(x.dtype)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    with torch.inference_mode():
        actual = module(x)

    assert calls == []
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_sinq_device_kernel_selection():
    kernel = select_quant_linear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        device="cuda",
        backend=BACKEND.GPTQ_TORCH,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )

    assert kernel is SinqLinear
