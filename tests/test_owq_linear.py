# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.owq import OWQLinear
from gptqmodel.quantization.config import OWQConfig
from gptqmodel.quantization.owq import OWQ


def _quantized_result(dtype, out_features=5, in_features=36, bits=3, weak=2):
    linear = torch.nn.Linear(in_features, out_features, bias=True).to(dtype)
    torch.manual_seed(7)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, dtype=dtype) * 0.1)
        linear.bias.copy_(torch.randn(out_features, dtype=dtype))
    config = OWQConfig(
        bits=bits,
        weak_columns=weak,
        selection_steps=4,
        search_steps=6,
    )
    task = OWQ(linear, config)
    x = torch.randn(3, in_features, dtype=dtype)
    task.add_batch(x.unsqueeze(1), None)
    result, _, _ = task.quantize()
    return linear, result


def _module_for(result, linear, dtype):
    module = OWQLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        weak_columns=result.weak_columns,
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(linear=linear, owq_result=result)
    return module


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_matches_independent_decode_and_dtype(dtype):
    linear, result = _quantized_result(dtype)
    module = _module_for(result, linear, dtype)
    module.eval()
    torch.manual_seed(11)
    x = torch.randn(7, result.in_features, dtype=dtype)
    with torch.inference_mode():
        output = module(x)
        expected = torch.nn.functional.linear(
            x.to(torch.float64),
            result.quantized_weight.to(torch.float64),
            linear.bias.to(torch.float64),
        ).to(dtype)
    assert output.dtype == dtype
    assert output.shape == (7, result.out_features)
    # The kernel accumulates FP32; the FP64 oracle may differ by rounding only.
    tolerance = 2e-2 if dtype == torch.float16 else 3e-2
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)


def test_forward_bias_is_added_once_and_no_dense_weight_is_retained():
    dtype = torch.float32
    linear, result = _quantized_result(dtype)
    module = _module_for(result, linear, dtype)
    x = torch.randn(4, result.in_features, dtype=dtype)
    with torch.inference_mode():
        y = module(x)
        y_again = module(x)
    assert torch.equal(y, y_again)
    reference = torch.nn.functional.linear(x, result.quantized_weight, linear.bias)
    torch.testing.assert_close(y, reference, rtol=1e-5, atol=1e-5)

    state = module.state_dict()
    assert set(state) == {
        "owq_qweight",
        "owq_scales",
        "owq_zeros",
        "owq_weak_weight",
        "owq_weak_indices",
        "bias",
    }
    assert not any(
        tensor.numel() == module.in_features * module.out_features
        for tensor in state.values()
    )


def test_empty_input_and_forward_dtype_lock():
    dtype = torch.float32
    linear, result = _quantized_result(dtype)
    module = _module_for(result, linear, dtype)
    empty = module(torch.empty(0, result.in_features, dtype=dtype))
    assert empty.shape == (0, result.out_features)
    assert empty.dtype == dtype

    x = torch.randn(2, result.in_features, dtype=dtype)
    with torch.inference_mode():
        module(x)
    with pytest.raises(RuntimeError):
        module(x.to(torch.float16))


def test_pack_validation_rejects_bad_payload_without_mutating_buffers():
    dtype = torch.float32
    linear, result = _quantized_result(dtype)
    module = _module_for(result, linear, dtype)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad = type(result)(
        codes=result.codes.clone(),
        scales=result.scales.clone(),
        zeros=result.zeros.clone(),
        weak_indices=result.weak_indices.clone(),
        weak_weight=result.weak_weight.clone(),
        quantized_weight=result.quantized_weight,
        in_features=result.in_features,
        out_features=result.out_features,
        bits=result.bits,
        weak_columns=result.weak_columns,
        layout_version=result.layout_version,
    )
    bad.scales = bad.scales * -1
    with pytest.raises(ValueError):
        module.pack(linear=linear, owq_result=bad)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_forward_on_accelerator(bits, dtype):
    linear, result = _quantized_result(dtype, bits=bits, weak=3)
    linear.to("cuda")
    result.codes = result.codes.to("cuda")
    result.scales = result.scales.to("cuda")
    result.zeros = result.zeros.to("cuda")
    result.weak_indices = result.weak_indices.to("cuda")
    result.weak_weight = result.weak_weight.to("cuda")
    module = OWQLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        weak_columns=result.weak_columns,
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(linear=linear, owq_result=result)
    module = module.to("cuda")
    module.eval()
    torch.manual_seed(23)
    x = torch.randn(5, result.in_features, dtype=dtype, device="cuda")
    with torch.inference_mode():
        output = module(x)
        expected = torch.nn.functional.linear(
            x.to(torch.float64),
            result.quantized_weight.to(device="cuda", dtype=torch.float64),
            linear.bias.to(torch.float64),
        ).to(dtype)
    assert output.dtype == dtype and output.device.type == "cuda"
    torch.testing.assert_close(output, expected, rtol=3e-2, atol=3e-2)
