# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization.config import QuikConfig
from gptqmodel.quantization.quik import QUIK


def _quantized_result(dtype, out_features=5, in_features=36, bits=4, kept=4, activation_bits=16):
    linear = torch.nn.Linear(in_features, out_features, bias=True).to(dtype)
    torch.manual_seed(7)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, dtype=dtype) * 0.2)
        linear.bias.copy_(torch.randn(out_features, dtype=dtype))
    config = QuikConfig(
        bits=bits,
        kept_columns=kept,
        activation_bits=activation_bits,
        offload=OffloadConfig(enabled=False),
    )
    task = QUIK(linear, config)
    x = torch.randn(3, in_features, dtype=dtype)
    task.add_batch(x.unsqueeze(1), None)
    result, _, _ = task.quantize()
    return linear, result


def _module_for(result, linear, dtype):
    module = QUIKLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        kept_columns=result.kept_columns,
        activation_bits=result.activation_bits,
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(linear=linear, quik_result=result)
    return module


def _a4_oracle(x, result, bias):
    rows, cols = result.codes.shape
    perm = result.perm.to(torch.long)
    low_indices = perm[: cols]
    kept_indices = perm[cols:]
    x_low = x.to(torch.float64)[:, low_indices]
    x_kept = x.to(torch.float64)[:, kept_indices]
    m = x_low.amin(dim=1, keepdim=True)
    span = (x_low.amax(dim=1, keepdim=True) - m).clamp_min(15e-6)
    unsigned_codes = (15 * (x_low - m) / span).round().clamp(0, 15)
    decoded_x = m + unsigned_codes * (span / 15)
    weight = result.codes.double() * result.scales.double().unsqueeze(1)
    y = decoded_x @ weight.t() + x_kept @ result.kept_weight.double().t()
    if bias is not None:
        y = y + bias.to(torch.float64)
    return y


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_matches_independent_decode_and_dtype(dtype):
    linear, result = _quantized_result(dtype, activation_bits=16)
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
    tolerance = 2e-2 if dtype == torch.float16 else 3e-2
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_a4_forward_matches_independent_oracle(dtype):
    linear, result = _quantized_result(dtype, activation_bits=4, kept=3)
    module = _module_for(result, linear, dtype)
    module.eval()
    torch.manual_seed(19)
    x = torch.randn(6, result.in_features, dtype=dtype)
    with torch.inference_mode():
        output = module(x)
        expected = _a4_oracle(x, result, linear.bias).to(dtype)
    assert output.dtype == dtype
    tolerance = 3e-2 if dtype == torch.float16 else 4e-2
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
        "quik_qweight",
        "quik_scales",
        "quik_rows_sum",
        "quik_kept_weight",
        "quik_perm",
        "quik_inv_perm",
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
        kept_weight=result.kept_weight.clone(),
        perm=result.perm.clone(),
        inv_perm=result.inv_perm.clone(),
        rows_sum=result.rows_sum.clone(),
        quantized_weight=result.quantized_weight,
        in_features=result.in_features,
        out_features=result.out_features,
        bits=result.bits,
        kept_columns=result.kept_columns,
        activation_bits=result.activation_bits,
        layout_version=result.layout_version,
    )
    bad.scales = bad.scales * -1
    with pytest.raises(ValueError):
        module.pack(linear=linear, quik_result=bad)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


def test_pack_rejects_finite_inconsistent_rows_sum_before_copy():
    dtype = torch.float32
    linear, result = _quantized_result(dtype, activation_bits=4)
    module = _module_for(result, linear, dtype)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad = replace(result, rows_sum=result.rows_sum + 1)
    assert torch.isfinite(bad.rows_sum).all()
    with pytest.raises(ValueError, match="rows_sum"):
        module.pack(linear=linear, quik_result=bad)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


def test_loaded_state_rejects_inconsistent_rows_sum_and_round_trips():
    dtype = torch.float32
    linear, result = _quantized_result(dtype, activation_bits=4)
    module = _module_for(result, linear, dtype)
    x = torch.randn(3, result.in_features, dtype=dtype)
    with torch.inference_mode():
        expected = module(x)
    good_state = {name: tensor.clone() for name, tensor in module.state_dict().items()}

    bad_state = {name: tensor.clone() for name, tensor in good_state.items()}
    bad_state["quik_rows_sum"] += 1
    assert torch.isfinite(bad_state["quik_rows_sum"]).all()
    module.load_state_dict(bad_state)
    with pytest.raises(ValueError, match="rows_sum"):
        module.validate_decode_range()
    with pytest.raises(ValueError, match="rows_sum"):
        module(x)

    module.load_state_dict(good_state)
    module.validate_decode_range()
    with torch.inference_mode():
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_pack_preserves_canonical_bias_dtype():
    linear, result = _quantized_result(torch.float16)
    with torch.no_grad():
        linear.bias = torch.nn.Parameter(torch.full((result.out_features,), 1 + 2**-12))
    module = QUIKLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        kept_columns=result.kept_columns,
        activation_bits=result.activation_bits,
        dtype=torch.float16,
        bias=True,
    )
    module.pack(linear, quik_result=result)
    assert module.bias.dtype == torch.float32
    torch.testing.assert_close(module.bias, linear.bias, rtol=0, atol=0)
    x = torch.zeros((1, result.in_features), dtype=torch.float32)
    torch.testing.assert_close(module(x)[0], linear.bias, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_on_accelerator(bits, activation_bits, dtype, monkeypatch):
    linear, result = _quantized_result(
        torch.float32, bits=bits, kept=3, activation_bits=activation_bits
    )
    module = _module_for(result, linear, torch.float32).to("cuda").eval()
    # Force a final partial tile on the tiny fixture.
    tile_budget = "A4_DECODE_TILE_VALUES" if activation_bits == 4 else "DECODE_TILE_VALUES"
    monkeypatch.setattr(module, tile_budget, 2 * result.in_features)
    expected_weight = result.quantized_weight.to("cuda", dtype=torch.float64)
    expected_bias = linear.bias.to(device="cuda", dtype=torch.float64)
    torch.manual_seed(23)
    for rows in (1, 513):
        x = torch.randn(result.in_features, rows, dtype=dtype, device="cuda").t()
        with torch.inference_mode():
            output = module(x)
            if activation_bits == 4:
                expected = _a4_oracle(x.cpu(), result, linear.bias).to(device=x.device, dtype=dtype)
            else:
                expected = torch.nn.functional.linear(x.double(), expected_weight, expected_bias).to(dtype)
        assert output.dtype == dtype and output.device.type == "cuda"
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_a4_finite_activations_across_wide_range(dtype):
    linear, result = _quantized_result(dtype, activation_bits=4, kept=3)
    module = _module_for(result, linear, dtype)
    low = result.perm[:2].long()
    x = torch.zeros((2, result.in_features), dtype=dtype)
    extent = 60000 if dtype == torch.float16 else 80000
    x[0, low] = torch.tensor([-extent, extent], dtype=dtype)
    x[1, low] = torch.tensor([-3.0, 5.0], dtype=dtype)
    with torch.inference_mode():
        output = module(x)
        expected = _a4_oracle(x, result, linear.bias).to(dtype)
    torch.testing.assert_close(output, expected, rtol=0.006, atol=0.012)


@pytest.mark.parametrize("field", ["codes", "kept_weight", "rows_sum"])
def test_pack_rejects_lossy_payload_before_copy(field):
    linear, result = _quantized_result(torch.float16)
    module = _module_for(result, linear, torch.float16)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    if field == "codes":
        # Removing one column still produces the same number of packed words.
        result.codes = result.codes[:, :-1]
    elif field == "kept_weight":
        result.kept_weight = torch.full_like(result.kept_weight, 70000, dtype=torch.float32)
    else:
        result.rows_sum = result.rows_sum.half()
    with pytest.raises(ValueError, match=field):
        module.pack(linear=linear, quik_result=result)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


@pytest.mark.parametrize("activation_bits", [4, 16])
def test_inference_forward_does_not_retain_decoded_tiles(activation_bits):
    linear, result = _quantized_result(torch.float32, activation_bits=activation_bits)
    module = _module_for(result, linear, torch.float32)
    x = torch.randn(2, result.in_features, requires_grad=True)
    with torch.enable_grad():
        output = module(x)
    assert output.grad_fn is None
    assert not output.requires_grad
    torch.testing.assert_close(output, module(x.detach()))


_DEVICE_PARAMS = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="accelerator unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", _DEVICE_PARAMS)
@pytest.mark.parametrize("shift", [0.0, 1000.0, -1000.0])
def test_a4_inactive_low_columns_preserve_bias_only_output(shift, device):
    linear = torch.nn.Linear(32, 1)
    with torch.no_grad():
        linear.weight.fill_(1)
        linear.weight[0, 0] = 0
        linear.bias.fill_(0.25)
    task = QUIK(
        linear,
        QuikConfig(
            bits=4,
            kept_columns=0,
            activation_bits=4,
            offload=OffloadConfig(enabled=False),
        ),
    )
    task.add_batch(torch.eye(32).unsqueeze(0), None)
    result, _, _ = task.quantize()
    module = _module_for(result, linear, torch.float32).to(device)

    x = torch.full((8, 32), shift, dtype=torch.float32)
    x[:, 0] = torch.tensor(
        [0.0, 1.0, 63422.0, 1e6, 3e38, -63422.0, -1e6, -3e38], dtype=torch.float32
    ) + shift
    x = x.to(device)
    with torch.inference_mode():
        output = module(x)
    expected = _a4_oracle(x.cpu(), result, linear.bias).to(torch.float32)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICE_PARAMS)
@pytest.mark.parametrize("tiled", [False, True])
def test_a4_arbitrary_minima_and_signed_weights_match_oracle(monkeypatch, tiled, device):
    linear, result = _quantized_result(torch.float32, activation_bits=4, kept=3)
    module = _module_for(result, linear, torch.float32).to(device)
    if tiled:
        monkeypatch.setattr(
            module, "A4_DECODE_TILE_VALUES", 2 * result.in_features
        )
    torch.manual_seed(29)
    base = torch.randn(result.in_features)
    rows = [
        base,
        base + 1000.0,
        base - 1000.0,
        torch.rand(result.in_features) * 10.0,
        -torch.rand(result.in_features) * 10.0,
        torch.linspace(-1000.0, 1000.0, result.in_features),
        torch.full((result.in_features,), 12345.0),
        torch.linspace(-60000.0, 60000.0, result.in_features),
    ]
    x = torch.stack(rows).to(device)
    with torch.inference_mode():
        output = module(x)
    expected = _a4_oracle(x.cpu(), result, linear.bias).to(torch.float32)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.cpu(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", _DEVICE_PARAMS)
@pytest.mark.parametrize("tiled", [False, True])
def test_a4_signed_weights_cancel_with_negative_minimum(
    monkeypatch, tiled, device
):
    in_features = 8
    out_features = 5
    step = 1234567.0
    minimum = -14.0 * step
    linear = torch.nn.Linear(in_features, out_features)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, 0] = 1.0
        linear.weight[:, 1] = -6.0 / 7.0
        linear.bias.fill_(0.25)
    task = QUIK(
        linear,
        QuikConfig(
            bits=4,
            kept_columns=0,
            activation_bits=4,
            offload=OffloadConfig(enabled=False),
        ),
    )
    task.add_batch(torch.eye(in_features).unsqueeze(0), None)
    result, _, _ = task.quantize()
    module = _module_for(result, linear, torch.float32).to(device)
    if tiled:
        monkeypatch.setattr(
            module, "A4_DECODE_TILE_VALUES", 2 * in_features
        )

    x = torch.full((4, in_features), minimum + 8.0 * step)
    x[:, 0] = minimum + 2.0 * step
    x[:, 1] = minimum
    x[:, 2] = minimum
    x[:, 3] = minimum + 15.0 * step
    x = x.to(device)
    with torch.inference_mode():
        output = module(x)
    expected = _a4_oracle(x.cpu(), result, linear.bias).to(torch.float32)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=1e-2)
