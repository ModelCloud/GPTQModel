# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SpQRLinear packing, decode, forward, and persistence contracts."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import spqr_tensor_rules
from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.spqr import fit_spqr_weight
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def _result(in_features=32, out_features=5, dtype=torch.float32, device="cpu"):
    linear = torch.nn.Linear(in_features, out_features, bias=True, device=device).to(dtype)
    torch.manual_seed(23)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, device=device) * 0.2)
        linear.bias.copy_(torch.randn(out_features, device=device))
    result = fit_spqr_weight(
        linear.weight.detach().float(),
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    return linear, result


def _module(result, linear, dtype=torch.float32, device="cpu"):
    module = SpQRLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    return module


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=3,
        group_size=16,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.SPQR,
        quant_method=METHOD.SPQR,
        pack=True,
        in_features=32,
        out_features=5,
    )
    assert kernel is SpQRLinear
    assert SpQRLinear.CONSTRAINTS.backends == (BACKEND.SPQR_TORCH,)
    assert SpQRLinear.CONSTRAINTS.methods == (METHOD.SPQR,)
    assert SpQRLinear.CONSTRAINTS.formats == {FORMAT.SPQR: 100}
    assert SpQRLinear.CONSTRAINTS.bits == (3,)
    assert SpQRLinear.CONSTRAINTS.desc_act == (False,)
    assert SpQRLinear.CONSTRAINTS.sym == (False,)
    assert BACKEND.SPQR_TORCH.value == "spqr_torch"
    assert any(cls is SpQRLinear for cls in iter_quant_linear_kernels())
    SpQRLinear.verify_supports_params()
    rules = spqr_tensor_rules(
        {"in_features": 32, "out_features": 5, "bits": 3, "row_group_size": 16}
    )
    assert "spqr_qweight" in rules
    assert rules["spqr_cols"].shape[0].maximum == 5 * 32


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_forward_matches_explicit_decode_and_bias(dtype):
    linear, result = _result(dtype=dtype)
    module = _module(result, linear, dtype=dtype)
    torch.manual_seed(31)
    x = torch.randn(7, result.in_features, dtype=dtype)
    with torch.inference_mode():
        output = module(x)
        expected = torch.nn.functional.linear(
            x.double(),
            result.quantized_weight.double(),
            linear.bias.double(),
        ).to(dtype)
    assert output.dtype == dtype
    assert output.shape == (7, result.out_features)
    tolerance = 2e-2 if dtype is torch.float16 else 3e-2
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)


def test_forward_decodes_multiple_output_row_tiles(monkeypatch):
    linear, result = _result()
    module = _module(result, linear)
    monkeypatch.setattr(SpQRLinear, "DECODE_TILE_VALUES", 2)
    torch.manual_seed(37)
    x = torch.randn(6, result.in_features)
    with torch.inference_mode():
        output = module(x)
        expected = torch.nn.functional.linear(
            x.double(),
            result.quantized_weight.double(),
            linear.bias.double(),
        ).float()
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


def test_variable_shape_sparse_state_reloads_and_decodes():
    linear = torch.nn.Linear(32, 5, bias=True)
    weight = torch.full((5, 32), 0.1, dtype=torch.float32)
    weight[0, 3] = 5.0
    with torch.no_grad():
        linear.weight.copy_(weight)
        linear.bias.zero_()
    result = fit_spqr_weight(
        linear.weight.detach(),
        hessian=None,
        outlier_relative_threshold=1e-7,
        simplified_outliers=True,
    )
    assert result.nnz == 1
    source = _module(result, linear)
    assert source.spqr_cols.data_ptr() != result.cols.data_ptr()
    assert source.spqr_vals.data_ptr() != result.vals.data_ptr()
    target = SpQRLinear(
        bits=3,
        in_features=32,
        out_features=5,
        bias=True,
        row_group_size=16,
        layout_version="spqr-v1",
    )
    assert target.spqr_cols.numel() == 0
    target.load_state_dict(source.state_dict(), strict=True)
    assert target.spqr_cols.shape == source.spqr_cols.shape
    assert target.spqr_vals.shape == source.spqr_vals.shape
    x = torch.randn(3, 32)
    with torch.inference_mode():
        torch.testing.assert_close(target(x), source(x), rtol=0, atol=0)


def test_no_dense_weight_retained_and_state_dict_is_packed():
    linear, result = _result()
    module = _module(result, linear)
    x = torch.randn(4, result.in_features)
    with torch.inference_mode():
        y = module(x)
        again = module(x)
    assert torch.equal(y, again)
    state = module.state_dict()
    assert set(state) == {
        "spqr_qweight",
        "spqr_group_codes",
        "spqr_ss",
        "spqr_zs",
        "spqr_sz",
        "spqr_zz",
        "spqr_rows",
        "spqr_cols",
        "spqr_vals",
        "bias",
    }
    assert not any(
        tensor.numel() == module.in_features * module.out_features
        for tensor in state.values()
    )
    for value in vars(module).values():
        if isinstance(value, torch.Tensor):
            assert value.numel() != module.in_features * module.out_features
    for value in module.buffers():
        assert value.numel() != module.in_features * module.out_features
    assert module.clear_weight_cache() is None


def test_empty_input_and_forward_dtype_lock():
    linear, result = _result()
    module = _module(result, linear)
    empty = module(torch.empty(0, result.in_features))
    assert empty.shape == (0, result.out_features)
    x = torch.randn(2, result.in_features)
    with torch.inference_mode():
        module(x)
    with pytest.raises(RuntimeError):
        module(x.half())


def test_pack_rejects_corrupt_result_without_mutating_buffers():
    linear, result = _result()
    module = _module(result, linear)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad = type(result)(
        qweight=result.qweight.clone(),
        group_codes=result.group_codes.clone(),
        ss=result.ss.clone(),
        zs=result.zs.clone(),
        sz=result.sz.clone(),
        zz=result.zz.clone(),
        rows=result.rows.clone(),
        cols=result.cols.clone(),
        vals=result.vals.clone(),
        quantized_weight=result.quantized_weight,
        in_features=result.in_features,
        out_features=result.out_features,
        bits=result.bits,
        group_size=result.group_size,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        stats=dict(result.stats),
    )
    bad.ss = bad.ss * 0
    with pytest.raises(ValueError):
        module.pack(linear=linear, spqr_result=bad)
    for name, tensor in before.items():
        assert torch.equal(getattr(module, name), tensor)


def test_autograd_forward_does_not_save_dense_weight():
    linear, result = _result()
    module = _module(result, linear)
    x = torch.randn(4, result.in_features, requires_grad=True)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    def unpack(tensor):
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = module(x)
    assert out.requires_grad
    assert (module.out_features, module.in_features) not in saved_shapes
    out.sum().backward()
    assert x.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_forward_on_accelerator():
    linear, result = _result(device="cuda")
    module = _module(result, linear, device="cuda")
    x = torch.randn(5, result.in_features, device="cuda")
    with torch.inference_mode():
        out = module(x)
        expected = torch.nn.functional.linear(
            x.double(),
            result.quantized_weight.double(),
            linear.bias.double(),
        )
    assert out.device.type == "cuda"
    torch.testing.assert_close(out.double(), expected, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("name", ["spqr_qweight", "spqr_vals"])
def test_load_rejects_wrong_dtype_before_sparse_resize(name):
    linear, result = _result()
    source = _module(result, linear)
    state = source.state_dict()
    state["spqr_cols"] = torch.zeros(1, dtype=torch.int32)
    state["spqr_vals"] = torch.ones(1, dtype=torch.float16)
    state["spqr_rows"][1:] = 1
    state[name] = state[name].float()
    target = SpQRLinear(bits=3, in_features=32, out_features=5, bias=True)
    with pytest.raises(RuntimeError, match=name):
        target.load_state_dict(state)
    assert target.spqr_cols.numel() == target.spqr_vals.numel() == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@pytest.mark.parametrize("input_grad", [False, True])
def test_empty_spqr_preserves_operand_gradients(device, input_grad):
    linear, result = _result()
    module = _module(result, linear).to(device)
    operands = (module.bias, module.spqr_ss, module.spqr_zs, module.spqr_sz, module.spqr_zz)
    for operand in operands:
        operand.requires_grad_(True)
    x = torch.empty((2, 0, result.in_features), device=device, requires_grad=input_grad)
    out = module(x)
    assert out.shape == (2, 0, result.out_features)
    out.sum().backward()
    for operand in operands:
        torch.testing.assert_close(operand.grad, torch.zeros_like(operand))
    if input_grad:
        torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory stats")
def test_cpu_result_repack_uses_existing_cuda_buffers():
    linear, result = _result(in_features=256, out_features=128)
    module = _module(result, linear, device="cuda")
    module.spqr_qweight.zero_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    module.pack(linear=linear, spqr_result=result)
    torch.cuda.synchronize()
    scratch = torch.cuda.max_memory_allocated() - before
    assert torch.equal(module.spqr_qweight.cpu(), result.qweight)
    assert scratch < result.qweight.nbytes
