# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuantLinear packing, forward, dtype and storage contract tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import duquant_tensor_rules
from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.duquant import fit_duquant
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def _case(in_features=8, out_features=4, block_size=4, shared_rotation=False):
    torch.manual_seed(11)
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.4
    bias = torch.randn(out_features, dtype=torch.float32)
    activations = torch.randn(16, in_features, dtype=torch.float32)
    linear = torch.nn.Linear(in_features, out_features, bias=True)
    with torch.no_grad():
        linear.weight.copy_(weight)
        linear.bias.copy_(bias)
    result = fit_duquant(
        weight,
        activations,
        block_size=block_size,
        shared_rotation=shared_rotation,
        max_rotation_steps=3,
        permutation_rounds=1,
        rotation_seed=7,
        smoothing=True,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
    )
    return linear, result


def _module(result, linear, dtype=torch.float32):
    module = DuQuantLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        block_size=result.block_size,
        shared_rotation=result.shared_rotation,
        activation_bits=result.activation_bits,
        clip_ratio_activation=result.clip_ratio_activation,
        layout_version=result.layout_version,
        dtype=dtype,
    )
    module.pack(linear=linear, duquant_result=result)
    return module


def _rne_np(values):
    return np.rint(values)


def _apply_block_np(x, rotation, block_size):
    in_features = x.shape[-1]
    k = in_features // block_size
    blocks = x.reshape(x.shape[0], k, block_size)
    if rotation.shape[0] == 1:
        out = np.einsum("tki,ij->tkj", blocks, rotation[0])
    else:
        out = np.einsum("tki,kij->tkj", blocks, rotation)
    return out.reshape(x.shape)


def _oracle_decoded_weight(result):
    codes = result.codes.detach().cpu().numpy()
    in_features = result.in_features
    q = np.zeros((result.out_features, in_features), dtype=np.float64)
    for j in range(in_features):
        byte = codes[:, j // 2].astype(np.int64)
        q[:, j] = byte & 0xF if j % 2 == 0 else (byte >> 4) & 0xF
    delta = result.delta.detach().to(torch.float32).numpy()[:, None].astype(np.float64)
    zero = result.zero.detach().cpu().numpy().astype(np.float64)[:, None]
    weight = (q - zero) * delta
    rotations = result.rotations.detach().to(torch.float32).numpy().astype(np.float64)
    if rotations.shape[0] >= 2:
        weight = _apply_block_np(weight, np.swapaxes(rotations[1], -1, -2), result.block_size)
    if result.permutation_rounds:
        perm = result.perm.detach().cpu().numpy()
        inv = np.argsort(perm)
        weight = weight[:, inv]
    if rotations.shape[0] >= 1:
        weight = _apply_block_np(weight, np.swapaxes(rotations[0], -1, -2), result.block_size)
    scale = result.smooth_scale.detach().to(torch.float32).numpy().astype(np.float64)
    return weight / scale[None, :]


def _oracle_forward(x, result, bias):
    x = x.detach().cpu().to(torch.float32).numpy().astype(np.float64)
    scale = result.smooth_scale.detach().to(torch.float32).numpy().astype(np.float64)
    x = x / scale[None, :]
    rotations = result.rotations.detach().to(torch.float32).numpy().astype(np.float64)
    if rotations.shape[0] >= 1:
        x = _apply_block_np(x, rotations[0], result.block_size)
    if result.permutation_rounds:
        x = x[:, result.perm.detach().cpu().numpy()]
    if rotations.shape[0] >= 2:
        x = _apply_block_np(x, rotations[1], result.block_size)
    clip = float(result.clip_ratio_activation)
    low = clip * x.min(axis=1, keepdims=True)
    high = clip * x.max(axis=1, keepdims=True)
    delta = np.clip((high - low) / 15.0, 1e-5, 1e4)
    delta = delta.astype(np.float16).astype(np.float64)
    refit = (np.abs(low) > 1e4 * delta) & ((low > 0) | (high < 0))
    delta[refit] = np.clip(np.maximum(high[refit], -low[refit]) / 15.0, 1e-5, 1e4).astype(np.float16)
    low[refit] = np.minimum(low[refit], 0.0)
    zero = _rne_np(np.clip(-low / delta, -1e4, 1e4)).astype(np.int64)
    codes = np.clip(_rne_np(x / delta).astype(np.int64) + zero, 0, 15)
    x_hat = (codes - zero) * delta
    codes_w = result.codes.detach().cpu().numpy()
    q = np.zeros((result.out_features, result.in_features), dtype=np.float64)
    for j in range(result.in_features):
        byte = codes_w[:, j // 2].astype(np.int64)
        q[:, j] = byte & 0xF if j % 2 == 0 else (byte >> 4) & 0xF
    w_delta = result.delta.detach().to(torch.float32).numpy()[:, None].astype(np.float64)
    zero_w = result.zero.detach().cpu().numpy().astype(np.float64)[:, None]
    weight = (q - zero_w) * w_delta
    out = x_hat @ weight.T
    if bias is not None:
        out = out + bias.detach().cpu().to(torch.float32).double().numpy()[None, :]
    return out


def test_kernel_selection_declarations_and_tensor_rules():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.DUQUANT,
        quant_method=METHOD.DUQUANT,
        pack=True,
        in_features=256,
        out_features=128,
    )
    assert kernel is DuQuantLinear
    assert DuQuantLinear.SUPPORTS_BACKENDS == [BACKEND.DUQUANT_TORCH]
    assert DuQuantLinear.SUPPORTS_METHODS == [METHOD.DUQUANT]
    assert DuQuantLinear.SUPPORTS_FORMATS == {FORMAT.DUQUANT: 100}
    assert DuQuantLinear.SUPPORTS_BITS == [4]
    assert DuQuantLinear.SUPPORTS_DESC_ACT == [False]
    assert DuQuantLinear.SUPPORTS_SYM == [False]
    assert BACKEND.DUQUANT_TORCH.value == "duquant_torch"
    assert any(cls is DuQuantLinear for cls in iter_quant_linear_kernels())
    DuQuantLinear.verify_supports_params()

    rules = duquant_tensor_rules(
        {
            "in_features": 256,
            "out_features": 128,
            "bits": 4,
            "block_size": 128,
            "shared_rotation": True,
            "activation_bits": 4,
            "permutation_rounds": 1,
            "bias": True,
        }
    )
    assert rules["dq_codes"].shape == (
        rules["dq_codes"].shape[0],
        rules["dq_codes"].shape[1],
    )
    assert rules["dq_codes"].accepts((128, 128), torch.uint8)
    assert rules["dq_rotations"].accepts((2, 1, 128, 128), torch.float16)
    assert rules["bias"].accepts((128,), torch.float32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_forward_matches_independent_fp64_oracle(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case()
    module = _module(result, linear, dtype=dtype).to(device)
    torch.manual_seed(31)
    x = torch.randn(7, result.in_features, dtype=dtype).to(device)
    with torch.inference_mode():
        output = module(x)
    assert output.dtype == dtype
    assert output.shape == (7, result.out_features)
    expected = _oracle_forward(x, result, linear.bias)
    tolerance = 2e-2 if dtype is not torch.float32 else 2e-3
    actual = output.detach().to(torch.float32).cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_effective_and_dequantized_weight_match_oracle():
    linear, result = _case()
    module = _module(result, linear)
    decoded = module.dequantize_weight().detach().cpu().numpy()
    effective = module.effective_weight().detach().cpu().numpy()
    np.testing.assert_allclose(effective, _oracle_decoded_weight(result), rtol=1e-5, atol=1e-5)
    assert decoded.shape == (result.out_features, result.in_features)
    assert np.isfinite(decoded).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = module.effective_weight().detach().numpy()
    np.testing.assert_array_equal(under_autocast, effective)


def test_empty_input_and_forward_dtype_lock():
    linear, result = _case()
    module = _module(result, linear)
    empty = module(torch.empty(0, result.in_features))
    assert empty.shape == (0, result.out_features)
    assert empty.dtype == torch.float32
    x = torch.randn(2, result.in_features)
    with torch.inference_mode():
        module(x)
    with pytest.raises(RuntimeError):
        module(x.half())


def test_forward_tile_boundary_equivalence(monkeypatch):
    linear, result = _case(out_features=9, in_features=8)
    module = _module(result, linear)
    torch.manual_seed(37)
    x = torch.randn(6, result.in_features)
    with torch.inference_mode():
        baseline = module(x)
    monkeypatch.setattr(DuQuantLinear, "DECODE_TILE_VALUES", result.in_features * 2)
    with torch.inference_mode():
        tiled = module(x)
    torch.testing.assert_close(tiled, baseline, rtol=1e-6, atol=1e-6)


def test_pack_rejects_invalid_dtypes_shapes_and_padding():
    linear, result = _case()
    module = _module(result, linear)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad_cases = [
        replace(result, codes=result.codes.to(torch.int16)),
        replace(result, delta=result.delta.to(torch.float32)),
        replace(result, zero=result.zero.to(torch.int32)),
        replace(result, smooth_scale=result.smooth_scale.to(torch.float32)),
        replace(result, perm=result.perm.to(torch.int16)),
        replace(result, rotations=result.rotations.to(torch.float32)),
        replace(result, rotations=result.rotations[:, :, :-1, :]),
        replace(result, codes=result.codes[:, :-1]),
        replace(result, smooth_scale=torch.ones(result.in_features + 1, dtype=torch.float16)),
        replace(
            result,
            max_rotation_steps=0,
            permutation_rounds=1,
            rotations=result.rotations[:0, :1],
        ),
        replace(
            result,
            max_rotation_steps=1,
            permutation_rounds=0,
            rotations=result.rotations[:0, :1],
        ),
    ]
    for bad in bad_cases:
        with pytest.raises((ValueError, TypeError)):
            module.pack(linear=linear, duquant_result=bad)
    for name, tensor in module.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def test_checkpoint_buffers_and_no_dense_weight_retained():
    linear, result = _case()
    module = _module(result, linear)
    assert "dq_codes" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "dq_delta" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "dq_zero" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "dq_smooth_scale" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "dq_perm" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "dq_rotations" in DuQuantLinear.CHECKPOINT_REQUIRED_BUFFERS
    assert "bias" in DuQuantLinear.CHECKPOINT_EXACT_DTYPE_BUFFERS
    assert DuQuantLinear.MODEL_DTYPE_BUFFERS == ()
    assert DuQuantLinear.MODEL_FRAME_WEIGHT_SUPPORTED is True
    assert DuQuantLinear.MODEL_FRAME_WEIGHT_LAYOUT == "out_in"

    x = torch.randn(5, result.in_features)
    with torch.inference_mode():
        y = module(x)
        again = module(x)
    assert torch.equal(y, again)
    state = module.state_dict()
    assert set(state) == {
        "dq_codes",
        "dq_delta",
        "dq_zero",
        "dq_smooth_scale",
        "dq_perm",
        "dq_rotations",
        "bias",
    }
    assert not any(tensor.numel() == module.in_features * module.out_features for tensor in state.values())
    for value in vars(module).values():
        if isinstance(value, torch.Tensor):
            assert value.numel() != module.in_features * module.out_features
    for value in module.buffers():
        assert value.numel() != module.in_features * module.out_features
    assert module.clear_weight_cache() is None


def test_validate_rejects_block_size_not_dividing_in_features():
    ok, err = DuQuantLinear.validate(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        in_features=12,
        out_features=4,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        block_size=8,
    )
    assert ok is False
    assert "divide" in str(err)


def test_shared_rotation_and_no_transform_paths():
    linear, result = _case(shared_rotation=True)
    module = _module(result, linear)
    x = torch.randn(3, result.in_features)
    with torch.inference_mode():
        out = module(x)
    expected = _oracle_forward(x, result, linear.bias)
    np.testing.assert_allclose(out.numpy(), expected, rtol=2e-3, atol=2e-3)

    torch.manual_seed(5)
    weight = torch.randn(4, 8)
    acts = torch.randn(12, 8)
    rtn = fit_duquant(
        weight,
        acts,
        block_size=4,
        shared_rotation=False,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
        rotation_seed=0,
    )
    linear2 = torch.nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        linear2.weight.copy_(weight)
    mod2 = _module(rtn, linear2)
    assert mod2.dq_rotations.numel() == 0
    assert mod2.dq_perm.tolist() == list(range(8))
    x2 = torch.randn(3, 8)
    with torch.inference_mode():
        out2 = mod2(x2)
    np.testing.assert_allclose(out2.numpy(), _oracle_forward(x2, rtn, None), rtol=2e-3, atol=2e-3)


def test_transform_free_linear_allows_non_divisible_block_size():
    torch.manual_seed(9)
    weight = torch.randn(8, 10)
    activations = torch.randn(12, 10)
    result = fit_duquant(
        weight,
        activations,
        block_size=4,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    linear = torch.nn.Linear(10, 8, bias=False)
    with torch.no_grad():
        linear.weight.copy_(weight)
    module = DuQuantLinear(
        bits=4,
        in_features=10,
        out_features=8,
        bias=False,
        block_size=4,
        shared_rotation=False,
        activation_bits=4,
        clip_ratio_activation=0.9,
        layout_version="duquant-v1",
        rotation_groups=0,
        dtype=torch.float32,
    )
    module.pack(linear=linear, duquant_result=result)
    assert module.dq_rotations.shape == (0, 1, 4, 4)
    x = torch.randn(3, 10)
    with torch.inference_mode():
        out = module(x)
    assert out.shape == (3, 8)
    np.testing.assert_allclose(out.numpy(), _oracle_forward(x, result, None), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("groups", [0, 1])
def test_disabled_permutation_requires_identity_on_pack_and_reload(groups):
    linear, result = _case()
    identity = torch.arange(result.in_features, dtype=torch.int32)
    result = replace(
        result,
        permutation_rounds=0,
        max_rotation_steps=groups,
        rotations=result.rotations[:1] if groups else result.rotations[:0, :1],
        perm=identity,
    )
    module = _module(result, linear)
    module.validate_decode_range()
    swapped = identity.flip(0)
    with pytest.raises(ValueError, match="identity"):
        module.pack(linear=linear, duquant_result=replace(result, perm=swapped))
    assert torch.equal(module.dq_perm, identity)
    module.load_state_dict({**module.state_dict(), "dq_perm": swapped})
    with pytest.raises(ValueError, match="identity"):
        module.validate_decode_range()
