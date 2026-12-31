# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SlimLLMLinear packing, bounded decode, dtype and persistence contracts."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import slim_llm_tensor_rules
from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.slim_llm import fit_slim_llm_weight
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
