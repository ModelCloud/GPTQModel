# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Integrated MDBF native-backend dispatch and oracle tests."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_native import MDBFNativeLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.mdbf_triton_kernel import TRITON_AVAILABLE
from gptqmodel.utils import mdbf_native
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import normalize_backend, select_quant_linear
from tests.kernels._mdbf_accuracy import assert_mdbf_close, mixed_range_projection


requires_native = pytest.mark.skipif(
    not torch.cuda.is_available() or not mdbf_native.any_available(),
    reason="MDBF native inference requires a supported SM89, SM120, or gfx1201 GPU",
)


def _pair(in_features, out_features, *, dtype, target_bits=2.5, paths=2, envelope_rank=2):
    torch.manual_seed(37)
    source = nn.Linear(in_features, out_features, bias=True, dtype=dtype)
    reference = MDBFLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=1,
    )
    candidate = MDBFNativeLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=1,
    )
    reference.pack_original(source)
    candidate.pack_original(source)
    return source, reference.cuda().eval(), candidate.cuda().eval()


def _dense_oracle(module, inputs):
    weight = module.dequantize_weight().double()
    bias = None if module.bias is None else module.bias.double()
    return F.linear(inputs.double(), weight, bias)


@requires_native
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("in_features,out_features", [(67, 65), (129, 67)])
def test_forward_matches_independent_dense_oracle(dtype, in_features, out_features):
    _, _, module = _pair(in_features, out_features, dtype=dtype, target_bits=2.5, paths=2)
    generator = torch.Generator().manual_seed(41)
    for tokens in (0, 1, 7, 512):
        inputs = torch.randn(tokens, in_features, generator=generator, dtype=dtype).cuda()
        expected = _dense_oracle(module, inputs)
        with torch.inference_mode():
            actual = module(inputs)
        assert actual.dtype == dtype
        assert actual.shape == (tokens, out_features)
        if tokens:
            assert_mdbf_close(actual, expected)
        else:
            assert actual.numel() == 0


@requires_native
def test_repeated_forward_is_deterministic_and_retains_no_factor_scratch():
    _, _, module = _pair(67, 65, dtype=torch.float16, paths=2)
    inputs = torch.randn(7, 67, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        first = module(inputs)
        second = module(inputs)
    assert torch.equal(first, second)

    allowed = {
        "mdbf_u_signs",
        "mdbf_v_signs",
        "mdbf_u_row",
        "mdbf_u_rank",
        "mdbf_v_row",
        "mdbf_v_rank",
        "bias",
    }
    for name, _ in module.named_buffers():
        assert name in allowed
    for name, value in module.__dict__.items():
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            assert value.shape != (module.out_features, module.in_features), name


@requires_native
def test_forward_dtype_lock_and_gradient_fallback():
    _, _, module = _pair(67, 65, dtype=torch.float16, paths=1)
    with torch.inference_mode():
        module(torch.randn(2, 67, dtype=torch.float16, device="cuda"))
    with pytest.raises(Exception):
        module(torch.randn(2, 67, dtype=torch.bfloat16, device="cuda"))

    gradient_module = MDBFNativeLinear(1, 67, 65, bias=True, target_bits=2.5, paths=1, admm_steps=0)
    source = nn.Linear(67, 65, bias=True, dtype=torch.float32)
    gradient_module.pack_original(source)
    gradient_module = gradient_module.cuda().eval()
    inputs = torch.randn(3, 67, device="cuda", requires_grad=True)
    output = gradient_module(inputs)
    assert output.requires_grad
    output.sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


def _fill_overflowing_projection(module):
    rank = module._rank
    with torch.no_grad():
        for name, buf in module.named_buffers():
            if name.endswith("signs"):
                buf.zero_()
            elif name == "mdbf_u_row":
                buf.fill_(0.25 / rank)
            elif name in ("mdbf_u_rank", "mdbf_v_rank"):
                buf.fill_(1.0)
            elif name == "mdbf_v_row":
                buf.fill_(128.0)


@requires_native
@pytest.mark.parametrize("tokens", [1, 64])
def test_projected_activation_overflow_stays_finite(tokens):
    reference = MDBFLinear(
        1,
        16,
        16,
        bias=False,
        target_bits=2.5,
        envelope_rank=1,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    candidate = MDBFNativeLinear(
        1,
        16,
        16,
        bias=False,
        target_bits=2.5,
        envelope_rank=1,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    _fill_overflowing_projection(reference)
    _fill_overflowing_projection(candidate)
    candidate.clear_weight_cache()
    reference = reference.cuda().eval()
    candidate = candidate.cuda().eval()
    assert candidate._fp16_factors_safe() is True

    inputs = torch.zeros((tokens, 16), dtype=torch.float16, device="cuda")
    inputs[:, 0] = 1000.0
    with torch.inference_mode():
        expected = reference(inputs)
        actual = candidate(inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_native
@pytest.mark.parametrize("paths", [1, 2])
def test_projection_overflow_preserves_small_components(paths):
    module, inputs, expected = mixed_range_projection(MDBFNativeLinear, 64, paths)
    with torch.inference_mode():
        torch.testing.assert_close(module(inputs), expected, rtol=0, atol=0)
        # Exercise the ordinary FP16 split again with the same loaded weights.
        torch.testing.assert_close(module(inputs[1:]), expected[1:], rtol=0, atol=0)


@requires_native
def test_multi_path_projection_overflow_preserves_path_sum():
    reference = MDBFLinear(
        1, 64, 64, bias=False, target_bits=2.5, envelope_rank=1,
        paths=2, admm_steps=0, register_buffers=True,
    )
    candidate = MDBFNativeLinear(
        1, 64, 64, bias=False, target_bits=2.5, envelope_rank=1,
        paths=2, admm_steps=0, register_buffers=True,
    )
    for module in (reference, candidate):
        rank = module._rank
        with torch.no_grad():
            for name, buf in module.named_buffers():
                if name.endswith("signs"):
                    buf.zero_()
                elif name == "mdbf_u_row":
                    buf.fill_(0.25 / rank)
                elif name in ("mdbf_u_rank", "mdbf_v_rank"):
                    buf.fill_(1.0)
                elif name == "mdbf_v_row":
                    buf[0].fill_(128.0)
                    buf[1].fill_(64.0)
    candidate.clear_weight_cache()
    reference = reference.cuda().eval()
    candidate = candidate.cuda().eval()

    inputs = torch.zeros((64, 64), dtype=torch.float16, device="cuda")
    inputs[:, 0] = 1000.0
    with torch.inference_mode():
        expected = reference(inputs)
        actual = candidate(inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_native
def test_auto_selects_native_and_reference_paths_remain_explicit():
    assert normalize_backend("mdbf_native", quant_method=METHOD.MDBF) == BACKEND.MDBF_NATIVE
    assert normalize_backend(BACKEND.MDBF_NATIVE, quant_method=METHOD.MDBF) == BACKEND.MDBF_NATIVE

    device = torch.device("cuda", torch.cuda.current_device())
    selected = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        backend=BACKEND.AUTO,
        format=FORMAT.MDBF,
        quant_method=METHOD.MDBF,
        device=device,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert selected is MDBFNativeLinear

    native = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        backend=BACKEND.MDBF_NATIVE,
        format=FORMAT.MDBF,
        quant_method=METHOD.MDBF,
        device=device,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert native is MDBFNativeLinear

    reference = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        backend=BACKEND.MDBF_TORCH,
        format=FORMAT.MDBF,
        quant_method=METHOD.MDBF,
        device=device,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert reference is MDBFLinear

    triton = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        backend=BACKEND.MDBF_TRITON,
        format=FORMAT.MDBF,
        quant_method=METHOD.MDBF,
        device=device,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert triton is MDBFTritonLinear


@requires_native
def test_forward_dispatches_through_native_backend(monkeypatch):
    _, _, module = _pair(67, 65, dtype=torch.float16, paths=1)
    calls = []
    real_linear = mdbf_native.linear

    def traced(*args, **kwargs):
        calls.append(mdbf_native.architecture(args[0].device))
        return real_linear(*args, **kwargs)

    monkeypatch.setattr(mdbf_native, "linear", traced)
    inputs = torch.randn(4, 67, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        module(inputs)
    assert calls == [mdbf_native.architecture(torch.device("cuda"))]


def test_native_kernel_declarations():
    assert MDBFNativeLinear.CONSTRAINTS.devices == (DEVICE.CUDA, DEVICE.ROCM)
    assert (KERNEL_FEATURE.GRAPH_CAPTURE in MDBFNativeLinear.SUPPORTS) is False
    assert MDBFNativeLinear.CONSTRAINTS.methods == (METHOD.MDBF,)
    assert MDBFNativeLinear.CONSTRAINTS.formats == {FORMAT.MDBF: 120}


@pytest.mark.parametrize("layer,device", [
    (MDBFLinear, "cpu"),
    pytest.param(MDBFTritonLinear, "cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not TRITON_AVAILABLE, reason="Triton GPU required",
    )),
    pytest.param(MDBFNativeLinear, "cuda", marks=requires_native),
])
@pytest.mark.parametrize("input_grad", [False, True])
def test_empty_mdbf_backward_keeps_bias(layer, device, input_grad):
    module = layer(1, 128, 64, bias=True, target_bits=2.5).to(device)
    module.bias.requires_grad_()
    x = torch.empty(2, 0, 128, device=device, requires_grad=input_grad)
    output = module(x)
    assert output.shape == (2, 0, 64)
    output.sum().backward()
    torch.testing.assert_close(module.bias.grad, torch.zeros_like(module.bias))
    if input_grad:
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
