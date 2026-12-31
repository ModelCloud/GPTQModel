# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SlimLLMLinear packing, bounded decode, dtype and persistence contracts."""

from __future__ import annotations

import cProfile

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import slim_llm_tensor_rules
from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.slim_llm import SlimLLMQuantResult, fit_slim_llm_weight
from gptqmodel.quantization.slim_llm_codec import (
    SLIM_LLM_LAYOUT_VERSION,
    decode_slim_llm_rows,
    pack_grouped_codes,
    slim_llm_group_lengths,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def _linear_and_result(in_features=12, out_features=5, device="cpu", dtype=torch.float32):
    linear = torch.nn.Linear(in_features, out_features, bias=True, device=device).to(dtype)
    generator = torch.Generator().manual_seed(71)
    weight = torch.randn(out_features, in_features, generator=generator).to(device=device, dtype=torch.float32)
    bias = torch.randn(out_features, generator=generator).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(weight.to(dtype))
        linear.bias.copy_(bias.to(dtype))
    activation = torch.randn(16, in_features, generator=torch.Generator().manual_seed(72)).to(device)
    hessian = (2.0 / activation.shape[0]) * (activation.t() @ activation)
    result = fit_slim_llm_weight(
        weight,
        hessian=hessian,
        activation=activation,
        bits=2,
        group_size=4,
        use_sba=True,
        use_sqc=True,
        tau_steps=4,
        damp_percent=0.01,
    )
    return linear, result


def _module(result, linear, dtype=torch.float32, device="cpu"):
    module = SlimLLMLinear(
        bits=result.base_bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        group_size=result.group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear, slim_result=result)
    return module


def test_kernel_selection_declarations_and_tensor_rules():
    kernel = select_quant_linear(
        bits=2,
        group_size=4,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.SLIM_LLM,
        quant_method=METHOD.SLIM_LLM,
        pack=True,
        in_features=12,
        out_features=5,
    )
    assert kernel is SlimLLMLinear
    assert SlimLLMLinear.CONSTRAINTS.backends == (BACKEND.SLIM_LLM_TORCH,)
    assert SlimLLMLinear.CONSTRAINTS.methods == (METHOD.SLIM_LLM,)
    assert SlimLLMLinear.CONSTRAINTS.formats == {FORMAT.SLIM_LLM: 100}
    assert SlimLLMLinear.CONSTRAINTS.bits == (2, 3, 4)
    assert SlimLLMLinear.CONSTRAINTS.desc_act == (False,)
    assert SlimLLMLinear.CONSTRAINTS.sym == (False,)
    assert BACKEND.SLIM_LLM_TORCH.value == "slim_llm_torch"
    assert any(cls is SlimLLMLinear for cls in iter_quant_linear_kernels())
    SlimLLMLinear.verify_supports_params()
    rules = slim_llm_tensor_rules(
        {"in_features": 12, "out_features": 5, "group_size": 4, "bias": True}
    )
    assert set(rules) == {"slim_codes", "slim_bits", "slim_scales", "slim_zeros", "bias"}
    assert rules["slim_bits"].shape[0].maximum == 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_forward_matches_independent_decode(dtype):
    linear, result = _linear_and_result(dtype=dtype)
    module = _module(result, linear, dtype=dtype)
    x = torch.randn(7, result.in_features, dtype=dtype, generator=torch.Generator().manual_seed(81))
    with torch.inference_mode():
        output = module(x)
        expected = torch.nn.functional.linear(
            x.double(), result.quantized_weight.double(), linear.bias.double()
        ).to(dtype)
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


def test_multi_tile_forward_and_no_dense_cache(monkeypatch):
    linear, result = _linear_and_result()
    module = _module(result, linear)
    monkeypatch.setattr(SlimLLMLinear, "DECODE_TILE_VALUES", 4)
    x = torch.randn(9, result.in_features, generator=torch.Generator().manual_seed(82))
    with torch.inference_mode():
        output = module(x)
        again = module(x)
        expected = torch.nn.functional.linear(x, result.quantized_weight, linear.bias)
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)
    assert torch.equal(output, again)
    state = module.state_dict()
    assert set(state) == {"slim_codes", "slim_bits", "slim_scales", "slim_zeros", "bias"}
    assert not any(
        tensor.numel() == module.in_features * module.out_features
        for tensor in state.values()
    )
    assert not any(
        isinstance(value, torch.Tensor)
        and value.numel() == module.in_features * module.out_features
        for value in vars(module).values()
    )
    assert module.clear_weight_cache() is None


def test_empty_input_and_forward_dtype_lock():
    linear, result = _linear_and_result()
    module = _module(result, linear)
    empty = module(torch.empty(0, result.in_features))
    assert empty.shape == (0, result.out_features)
    x = torch.randn(2, result.in_features)
    with torch.inference_mode():
        module(x)
    with pytest.raises(RuntimeError):
        module(x.half())


@pytest.mark.parametrize("operand_name", ["slim_scales", "slim_zeros", "bias"])
def test_empty_forward_preserves_weight_side_gradients(operand_name):
    linear, result = _linear_and_result()
    module = _module(result, linear)
    operand = getattr(module, operand_name).requires_grad_()
    x = torch.randn(2, result.in_features)
    module(x).sum().backward()
    assert operand.grad is not None
    operand.grad = None

    output = module(x[:0])
    assert output.shape == (0, result.out_features)
    assert output.requires_grad
    output.sum().backward()
    torch.testing.assert_close(operand.grad, torch.zeros_like(operand))


def test_autograd_does_not_save_dense_decoded_weight():
    linear, result = _linear_and_result()
    module = _module(result, linear)
    x = torch.randn(3, result.in_features, requires_grad=True)
    saved = []

    def pack(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = module(x)
    assert out.requires_grad
    assert (module.out_features, module.in_features) not in saved
    out.sum().backward()
    assert x.grad is not None


def test_pack_rejects_corrupt_result_without_mutation():
    linear, result = _linear_and_result()
    module = _module(result, linear)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad = type(result)(
        codes=result.codes.clone(),
        group_bits=result.group_bits.clone(),
        scales=result.scales.clone(),
        zeros=result.zeros.clone(),
        quantized_weight=result.quantized_weight,
        in_features=result.in_features,
        out_features=result.out_features,
        base_bits=result.base_bits,
        group_size=result.group_size,
        layout_version=result.layout_version,
        stats=dict(result.stats),
    )
    bad.scales = bad.scales * 0
    with pytest.raises(ValueError):
        module.pack(linear=linear, slim_result=bad)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_forward_on_accelerator():
    linear, result = _linear_and_result(device="cuda")
    module = _module(result, linear, device="cuda")
    x = torch.randn(4, result.in_features, device="cuda")
    with torch.inference_mode():
        out = module(x)
        expected = torch.nn.functional.linear(
            x.double(), result.quantized_weight.double(), linear.bias.double()
        )
    torch.testing.assert_close(out.double(), expected, rtol=3e-2, atol=3e-2)


def _count_tolist_calls(fn) -> int:
    with cProfile.Profile() as prof:
        fn()
    return sum(entry.callcount for entry in prof.getstats() if "tolist" in str(entry.code))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"))])
def test_forward_reads_group_bits_once_across_tiles(monkeypatch, device):
    linear, result = _linear_and_result(out_features=32, device=device)
    module = _module(result, linear, device=device)
    with torch.inference_mode():
        # Cold unvalidated forward also reads slim_bits once by reusing the validated layout.
        module._packed_validated = False
        assert _count_tolist_calls(lambda: module(torch.randn(1, result.in_features, device=device))) == 1
        assert _count_tolist_calls(lambda: module(torch.empty(0, result.in_features, device=device))) == 0
        for rows in (1, 512, 513):
            x = torch.randn(rows, result.in_features, device=device)
            for budget in (384, 48):
                monkeypatch.setattr(SlimLLMLinear, "DECODE_TILE_VALUES", budget)
                monkeypatch.setattr(SlimLLMLinear, "PREFILL_TILE_VALUES", budget)
                assert _count_tolist_calls(lambda: module(x)) == 1
    monkeypatch.setattr(SlimLLMLinear, "DECODE_TILE_VALUES", 48)
    x_grad = torch.randn(3, result.in_features, device=device, requires_grad=True)
    assert _count_tolist_calls(lambda: module(x_grad).sum().backward()) == 1
    assert x_grad.grad is not None


@pytest.mark.parametrize("base_bits,widths", [(2, [1, 2, 3, 1]), (3, [2, 3, 4, 2])])
def test_tiled_forward_mixed_widths_partial_group_and_bias_cancellation(monkeypatch, base_bits, widths):
    out_features, in_features, group_size = 9, 14, 4
    lengths = slim_llm_group_lengths(in_features, group_size)
    assert lengths == (4, 4, 4, 2)
    generator = torch.Generator().manual_seed(99)
    code_groups = [
        torch.randint(0, 1 << bits, (out_features, length), generator=generator, dtype=torch.int64)
        for length, bits in zip(lengths, widths)
    ]
    codes = pack_grouped_codes(code_groups, widths)
    group_bits = torch.tensor(widths, dtype=torch.uint8)
    row_ids = torch.arange(out_features, dtype=torch.float32).unsqueeze(1)
    col_ids = torch.arange(len(lengths), dtype=torch.float32).unsqueeze(0)
    scales = (0.125 + 0.0625 * (row_ids % 4) + 0.03125 * col_ids).to(torch.float16)
    zeros = (0.5 + 0.25 * (row_ids % 3) - 0.125 * col_ids).to(torch.float16)
    expected_weight = torch.cat(
        [
            (
                zeros[:, idx : idx + 1].double()
                + (2.0 * group.double() - 1.0) * scales[:, idx : idx + 1].double()
                if bits == 1
                else scales[:, idx : idx + 1].double() * (group.double() - zeros[:, idx : idx + 1].double())
            )
            for idx, (group, bits) in enumerate(zip(code_groups, widths))
        ],
        dim=1,
    )
    x_decode = torch.randn(5, in_features, generator=torch.Generator().manual_seed(101), dtype=torch.float32)
    x_decode[0] *= 1024.0
    x_prefill = torch.randn(513, in_features, generator=torch.Generator().manual_seed(102), dtype=torch.float32)
    x_prefill[0].copy_(x_decode[0])
    # Build bias that cancels row 0's large dot product in FP32 to test epilogue ordering across tiles.
    base_dots = x_decode[0].double() @ expected_weight.t()
    bias = (-base_dots).to(torch.float32)
    linear = torch.nn.Linear(in_features, out_features, bias=True)
    with torch.no_grad():
        linear.weight.copy_(expected_weight.to(torch.float32))
        linear.bias.copy_(bias)
    result = SlimLLMQuantResult(
        codes=codes,
        group_bits=group_bits,
        scales=scales,
        zeros=zeros,
        quantized_weight=expected_weight.to(torch.float32),
        in_features=in_features,
        out_features=out_features,
        base_bits=base_bits,
        group_size=group_size,
        layout_version=SLIM_LLM_LAYOUT_VERSION,
        stats={},
    )
    module = _module(result, linear)
    monkeypatch.setattr(SlimLLMLinear, "DECODE_TILE_VALUES", in_features * 2)
    monkeypatch.setattr(SlimLLMLinear, "PREFILL_TILE_VALUES", in_features * 2)
    with torch.inference_mode():
        out_decode = module(x_decode)
        out_prefill = module(x_prefill)
    expected_decode = torch.nn.functional.linear(x_decode.double(), expected_weight, bias.double()).to(torch.float32)
    expected_prefill = torch.nn.functional.linear(x_prefill.double(), expected_weight, bias.double()).to(torch.float32)
    # Row 0 has dot-product magnitude ~1e3 canceled by FP32 bias, so 1-2 FP32 ULP is ~3e-4.
    torch.testing.assert_close(out_decode, expected_decode, rtol=1e-5, atol=5e-4)
    torch.testing.assert_close(out_prefill, expected_prefill, rtol=1e-5, atol=5e-4)
    assert out_decode[0].abs().max().item() < 1e-3
    assert out_prefill[0].abs().max().item() < 1e-3
    module_fp16 = _module(result, linear, dtype=torch.float16)
    with torch.inference_mode():
        out_fp16 = module_fp16(x_decode.half())
    expected_fp16 = torch.nn.functional.linear(x_decode.half().double(), expected_weight, bias.double()).to(torch.float16)
    torch.testing.assert_close(out_fp16, expected_fp16, rtol=1e-2, atol=1e-2)
    for mod in (module, module_fp16):
        assert not any(
            tensor.numel() == mod.in_features * mod.out_features
            for tensor in mod.state_dict().values()
        )
        assert not any(
            isinstance(value, torch.Tensor) and value.numel() == mod.in_features * mod.out_features
            for value in vars(mod).values()
        )
    x_grad = x_decode.clone().requires_grad_()
    out_grad = module(x_grad)
    torch.testing.assert_close(out_grad.detach(), expected_decode, rtol=1e-5, atol=5e-4)
    out_grad.sum().backward()
    assert x_grad.grad is not None


def test_decode_slim_llm_rows_preserves_validation_and_empty_slice():
    _, result = _linear_and_result(out_features=6, in_features=12)
    assert (
        _count_tolist_calls(
            lambda: decode_slim_llm_rows(
                result.codes,
                result.group_bits,
                result.scales,
                result.zeros,
                out_features=result.out_features,
                in_features=result.in_features,
                group_size=result.group_size,
                row_start=2,
                row_stop=2,
                dtype=torch.float32,
                validate=False,
            )
        )
        == 0
    )
    assert (
        _count_tolist_calls(
            lambda: decode_slim_llm_rows(
                result.codes,
                result.group_bits,
                result.scales,
                result.zeros,
                out_features=result.out_features,
                in_features=result.in_features,
                group_size=result.group_size,
                row_start=0,
                row_stop=2,
                dtype=torch.float32,
                validate=True,
            )
        )
        == 1
    )
    bad_bits = result.group_bits.clone()
    bad_bits[0] = 9
    with pytest.raises(ValueError, match="between 1 and 8"):
        decode_slim_llm_rows(
            result.codes,
            bad_bits,
            result.scales,
            result.zeros,
            out_features=result.out_features,
            in_features=result.in_features,
            group_size=result.group_size,
            validate=True,
        )
    with pytest.raises(ValueError, match="bytes"):
        decode_slim_llm_rows(
            result.codes[:-1],
            result.group_bits,
            result.scales,
            result.zeros,
            out_features=result.out_features,
            in_features=result.in_features,
            group_size=result.group_size,
            row_start=1,
            row_stop=1,
            validate=True,
        )
