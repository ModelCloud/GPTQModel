# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra runtime kernel contract.

The portable Tetra linear decodes its packed 48-bit words into a temporary
dense tile for the current GEMM and retains no dense weight.  These tests pin
the forward-dtype contract, the FP32 bias epilogue, the checkpoint buffer
set, and the absence of a persistent decoded cache.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import METHOD, TetraConfig
from gptqmodel.quantization.tetra import Tetra
from gptqmodel.utils.backend import BACKEND


DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _quantize(in_features=120, out_features=64, seed=0):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features, bias=True)
    weight = layer.weight.data.float()
    generator = torch.Generator().manual_seed(seed + 1)
    hessian = torch.randn(in_features, in_features, generator=generator)
    hessian = hessian @ hessian.t() / in_features + torch.eye(in_features)
    task = Tetra(layer, TetraConfig(search_effort="fast", percdamp=0.05))
    task.nsamples = 256
    result, loss = task.quantize_weight(weight, hessian)
    return layer, result, loss


def _build(linear, result, dtype):
    module = TetraLinear(
        bits=2,
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=linear.bias is not None,
        register_buffers=False,
        backend=BACKEND.TETRA_TORCH,
        dtype=dtype,
    )
    module.pack(linear=linear, tetra_result=result)
    return module


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_dtype_and_bias_epilogue(dtype):
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, dtype).to(device)
    x = torch.randn(5, linear.in_features, device=device, dtype=dtype)
    out = module(x)
    assert out.dtype == dtype
    assert out.shape == (5, linear.out_features)

    # Independent oracle: the wide reduction of the decoded weight plus one
    # bias add, rounded once to the public dtype.
    reference = torch.nn.functional.linear(
        x.float(),
        result.quantized_weight.float().to(device),
        linear.bias.float().to(device),
    ).to(dtype)
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)

    # A second forward in the same dtype stays correct and keeps the packed
    # payload unchanged.
    before = module.codes.clone()
    out2 = module(x)
    torch.testing.assert_close(out2, out, rtol=0, atol=0)
    assert torch.equal(module.codes, before)


@pytest.mark.parametrize(
    "amp_dtype,value,bias,expected",
    [(torch.bfloat16, 257.0, -256.0, 1.0), (torch.float16, 65520.0, -65504.0, 16.0)],
)
def test_fp32_epilogue_under_autocast(amp_dtype, value, bias, expected):
    device = _device()
    # One zero codeword and one exact tail column, with identity rotation.
    module = TetraLinear(bits=2, in_features=25, out_features=1, bias=True)
    module.tail.fill_(value)
    module.bias.fill_(bias)
    module.to(device)
    x = torch.zeros(2, 25, dtype=amp_dtype, device=device)
    x[:, -1] = 1
    reference = torch.full((2, 1), expected, dtype=x.dtype, device=device)
    torch.testing.assert_close(module(x), reference, rtol=0, atol=0)

    with torch.autocast(device.type, dtype=amp_dtype):
        output = module(x)
        assert torch.is_autocast_enabled(device.type)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_forward_rejects_a_second_dtype():
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, torch.float16).to(device)
    module(torch.randn(2, linear.in_features, device=device, dtype=torch.float16))
    with pytest.raises(Exception):
        module(torch.randn(2, linear.in_features, device=device, dtype=torch.bfloat16))


def test_no_persistent_dense_weight():
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, torch.float16).to(device)
    module(torch.randn(2, linear.in_features, device=device, dtype=torch.float16))
    # Only the declared packed buffers may remain; no attribute holds a dense
    # decoded weight after the forward returns.
    allowed = {
        "codes",
        "row_scales",
        "gain_centroids",
        "tail",
        "rotation_signs",
        "rotation_small",
        "bias",
    }
    for name, value in module.__dict__.items():
        if isinstance(value, torch.Tensor) and value.dim() == 2 and value.shape == (
            module.out_features,
            module.in_features,
        ):
            pytest.fail(f"TetraLinear retained a dense weight in `{name}`")
    for name, buffer in module.named_buffers():
        assert name.split(".")[0] in allowed
    assert module.clear_weight_cache() is None


def test_tail_columns_stay_exact():
    # A width that is not a multiple of 24 keeps the tail unquantized; it only
    # absorbs the earlier blocks' error feedback.
    linear, result, _ = _quantize(in_features=120, out_features=64)
    assert result.tail.shape == (64, 0)
    linear, result, _ = _quantize(in_features=125, out_features=64)
    assert result.tail.shape == (64, 5)
    quantized = result.quantized_weight.float()
    # The tail is never quantized: the rotated reconstruction reproduces the
    # stored tail exactly.
    from gptqmodel.quantization.tetra import TetraRotation

    rotation = TetraRotation(125, 1234)
    torch.testing.assert_close(
        rotation.apply_rows(quantized)[:, 120:],
        result.tail,
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize("in_features", [120, 125])
def test_checkpoint_state_dict_round_trip(in_features):
    device = _device()
    linear, result, _ = _quantize(in_features=in_features)
    module = _build(linear, result, torch.float16).to(device)
    state = {key: value.clone() for key, value in module.state_dict().items()}
    required = set(module.CHECKPOINT_REQUIRED_BUFFERS)
    if in_features % 24 == 0:
        required.remove("tail")
    assert state.keys() == required
    twin = _build(linear, result, torch.float16).to(device)
    twin.load_state_dict(state)
    x = torch.randn(3, linear.in_features, device=device, dtype=torch.float16)
    torch.testing.assert_close(twin(x), module(x), rtol=0, atol=0)


def test_declares_expected_device_families():
    assert DEVICE.CUDA in TetraLinear.SUPPORTS_DEVICES
    assert DEVICE.ROCM in TetraLinear.SUPPORTS_DEVICES
    assert TetraLinear.SUPPORTS_BITS == [2]
    assert TetraLinear.SUPPORTS_METHODS == [METHOD.TETRA]
