# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear import owq as owq_linear
from gptqmodel.nn_modules.qlinear.owq import OWQLinear
from gptqmodel.quantization.config import OWQConfig
from gptqmodel.quantization.owq import OWQ


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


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


@pytest.mark.parametrize("tile_rows", [None, 2])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    dtype = torch.float32
    linear, result = _quantized_result(dtype)
    module = _module_for(result, linear, dtype).eval()
    if tile_rows is not None:
        module.DECODE_TILE_VALUES = tile_rows * module.in_features
    x = torch.randn(2, result.in_features, dtype=dtype, requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    assert out.numel() > 0
    assert out.grad_fn is None
    assert not out.requires_grad
    assert not saved_shapes
    with torch.no_grad():
        expected = module(x.detach())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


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
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_on_accelerator(bits, dtype, monkeypatch):
    weight_dtype = torch.float32
    linear, result = _quantized_result(weight_dtype, bits=bits, weak=3)
    module = _module_for(result, linear, weight_dtype).to("cuda").eval()
    # Force a final partial tile on the tiny fixture.
    monkeypatch.setattr(module, "DECODE_TILE_VALUES", 2 * result.in_features)
    expected_weight = (
        (result.codes.double() - result.zeros.double().unsqueeze(1))
        * result.scales.double().unsqueeze(1)
    )
    expected_weight[:, result.weak_indices.long()] = result.weak_weight.double()
    expected_weight = expected_weight.to("cuda")
    expected_bias = linear.bias.to(device="cuda", dtype=torch.float64)

    torch.manual_seed(23)
    for rows in (1, 513):
        x = torch.randn(result.in_features, rows, dtype=dtype, device="cuda").t()
        with torch.inference_mode():
            output = module(x)
            expected = torch.nn.functional.linear(x.double(), expected_weight, expected_bias).to(dtype)
        assert output.dtype == dtype and output.device.type == "cuda"
        torch.testing.assert_close(output, expected)


def test_pack_preserves_canonical_bias_dtype():
    linear, result = _quantized_result(torch.float16)
    with torch.no_grad():
        linear.bias = torch.nn.Parameter(torch.full((result.out_features,), 1 + 2**-12))
    module = OWQLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        weak_columns=result.weak_columns,
        dtype=torch.float16,
        bias=True,
    )

    module.pack(linear, owq_result=result)

    assert module.bias.dtype == torch.float32
    torch.testing.assert_close(module.bias, linear.bias, rtol=0, atol=0)
    x = torch.zeros((1, result.in_features), dtype=torch.float32)
    torch.testing.assert_close(module(x)[0], linear.bias, rtol=0, atol=0)


def test_checkpoint_rejects_codes_that_overflow_fp32_decode():
    module = OWQLinear(bits=3, in_features=3, out_features=1, dtype=torch.float32)
    state = module.state_dict()
    state["owq_scales"] = torch.tensor([torch.finfo(torch.float32).max])
    # One step is finite even though unused codes in this grid overflow.
    state["owq_qweight"] = torch.tensor([[1, 0, 0]], dtype=torch.int32)
    module.load_state_dict(state)
    module.post_init()
    x = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(module(x), state["owq_scales"].view(1, 1), rtol=0, atol=0)

    bad_module = OWQLinear(bits=3, in_features=3, out_features=1, dtype=torch.float32)
    state["owq_qweight"] = torch.tensor([[2, 0, 0]], dtype=torch.int32)
    bad_module.load_state_dict(state)
    with pytest.raises(ValueError, match="FP32"):
        bad_module.post_init()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("rows_per_tile", [1, 2])
def test_forward_decodes_tiles_without_scalar_reads(device, bits, rows_per_tile):
    linear, result = _quantized_result(
        torch.float32, out_features=7, in_features=35, bits=bits, weak=2
    )
    module = _module_for(result, linear, torch.float32).to(device).eval()
    module.DECODE_TILE_VALUES = rows_per_tile * module.in_features
    x = torch.randn(5, module.in_features, device=device)
    with torch.no_grad():
        expected = module(x)
        recorder = _ScalarReadRecorder()
        with recorder:
            actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert recorder.reads == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator stream")
def test_unpack_plan_is_rebuilt_on_a_different_stream():
    linear, result = _quantized_result(torch.float32, out_features=7, in_features=35)
    module = _module_for(result, linear, torch.float32).cuda().eval()
    module.DECODE_TILE_VALUES = 2 * module.in_features
    x = torch.eye(module.in_features, device=module.owq_qweight.device)[:3]
    ready = torch.cuda.Event()
    ready.record()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_event(ready)
    second.wait_event(ready)
    with patch.object(owq_linear, "_build_unpack_plan", wraps=owq_linear._build_unpack_plan) as build:
        with torch.cuda.stream(first):
            a = module(x)
            module(x)
        with torch.cuda.stream(second):
            b = module(x)
            module(x)
            assert build.call_count == 2
            c = deepcopy(module)(x)
        first.synchronize()
        second.synchronize()
        assert build.call_count == 3
    expected = result.quantized_weight[:, :3].T + linear.bias
    torch.testing.assert_close(a.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(b.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
