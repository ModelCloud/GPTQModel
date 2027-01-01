# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuantLinear packing, forward, dtype and storage contract tests."""

from __future__ import annotations

import weakref
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import duquant_tensor_rules
from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.duquant import (
    DuQuantResult,
    duquant_effective_weight,
    fit_duquant,
)
from gptqmodel.quantization.duquant_codec import LAYOUT_VERSION
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


class _CatAndScalarProbe(TorchDispatchMode):
    """Count concatenations and device-to-host scalar reads during one call."""

    def __init__(self):
        super().__init__()
        self.cats = 0
        self.scalar_reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.cat.default:
            self.cats += 1
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_reads += 1
        return func(*args, **(kwargs or {}))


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
    assert DuQuantLinear.CONSTRAINTS.backends == (BACKEND.DUQUANT_TORCH,)
    assert DuQuantLinear.CONSTRAINTS.methods == (METHOD.DUQUANT,)
    assert DuQuantLinear.CONSTRAINTS.formats == {FORMAT.DUQUANT: 100}
    assert DuQuantLinear.CONSTRAINTS.bits == (4,)
    assert DuQuantLinear.CONSTRAINTS.desc_act == (False,)
    assert DuQuantLinear.CONSTRAINTS.sym == (False,)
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shared_rotation", [False, True])
def test_tiled_forward_matches_oracle_and_single_tile(dtype, device, shared_rotation):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(
        in_features=8,
        out_features=9,
        block_size=4,
        shared_rotation=shared_rotation,
    )
    module = _module(result, linear, dtype=dtype).to(device)
    torch.manual_seed(41)
    x = torch.randn(7, result.in_features, dtype=dtype, device=device)

    module.DECODE_TILE_VALUES = 1 << 20
    with torch.inference_mode():
        single = module(x)

    # Two output rows per tile produce five tiles and a one-row tail.
    module.DECODE_TILE_VALUES = 2 * result.in_features
    with torch.inference_mode():
        tiled = module(x)

    assert tiled.dtype == dtype
    torch.testing.assert_close(tiled, single, rtol=1e-6, atol=1e-6)
    expected = _oracle_forward(x, result, linear.bias)
    tolerance = 2e-2 if dtype is not torch.float32 else 2e-3
    np.testing.assert_allclose(
        tiled.detach().to(torch.float32).cpu().numpy(),
        expected,
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_tiled_forward_stages_output_without_concatenation(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(in_features=16, out_features=64)
    module = _module(result, linear, dtype=torch.float16).to(device)
    module.DECODE_TILE_VALUES = 2 * result.in_features
    torch.manual_seed(43)
    x = torch.randn(8, result.in_features, dtype=torch.float16, device=device)
    with torch.inference_mode(), _CatAndScalarProbe() as probe:
        out = module(x)
    assert out.shape == (8, 64)
    assert out.dtype == torch.float16
    assert probe.cats == 0
    assert probe.scalar_reads == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_tiled_forward_live_output_assembly_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(in_features=128, out_features=512, block_size=16)
    module = _module(result, linear, dtype=torch.bfloat16).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(64, module.in_features, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            out = module(x)
    assert out.shape == (64, 512)
    assert out.dtype == torch.bfloat16
    # Retaining every FP32 tile and concatenating a full FP32 output held
    # about 340 KiB live here. Staging directly into the output stays below
    # 192 KiB.
    assert probe.peak < 192 * 1024, f"DuQuant forward held {probe.peak / 1024:.1f} KiB of live tensors"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_single_tile_bias_addition_does_not_duplicate_fp32_tile(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(in_features=16, out_features=512, block_size=4)
    module = _module(result, linear, dtype=torch.bfloat16).to(device)
    assert module.out_features <= module.DECODE_TILE_VALUES // module.in_features
    x = torch.randn(256, module.in_features, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            out = module(x)
    assert out.shape == (256, 512)
    # Adding the bias out-of-place duplicates the full FP32 tile alongside the
    # output and activations; the in-place epilogue stays below 1 MiB.
    assert probe.peak < 1024 * 1024, f"DuQuant forward held {probe.peak / 1024:.1f} KiB of live tensors"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tiled_forward_cancels_bias_before_output_rounding(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(in_features=8, out_features=9, block_size=4)
    module = _module(result, linear, dtype=dtype).to(device)
    module.DECODE_TILE_VALUES = 2 * result.in_features
    torch.manual_seed(47)
    x = torch.randn(2, result.in_features, dtype=dtype, device=device) * 8
    without_bias = _oracle_forward(x, result, None)
    assert np.max(np.abs(without_bias[0])) > 1
    cancel = torch.tensor(-without_bias[0], dtype=torch.float32, device=device)
    with torch.no_grad():
        module.bias.copy_(cancel)
    with torch.inference_mode():
        out = module(x)
    expected = _oracle_forward(x, result, module.bias)
    tolerance = 2e-2
    np.testing.assert_allclose(
        out.detach().to(torch.float32).cpu().numpy(),
        expected,
        rtol=tolerance,
        atol=tolerance,
    )
    assert np.max(np.abs(expected[0])) < tolerance


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tiled_empty_input_returns_input_dtype_without_output_work(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case(in_features=16, out_features=64)
    module = _module(result, linear, dtype=dtype).to(device)
    module.DECODE_TILE_VALUES = 2 * result.in_features
    x = torch.empty(0, result.in_features, dtype=dtype, device=device)
    with torch.inference_mode(), _CatAndScalarProbe() as probe:
        out = module(x)
    assert out.shape == (0, 64)
    assert out.dtype == dtype
    assert probe.cats == 0
    assert probe.scalar_reads == 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
def test_tiled_forward_bounds_peak_allocation():
    device = torch.device("cuda")
    linear, result = _case(in_features=128, out_features=8192, block_size=16)
    module = _module(result, linear, dtype=torch.bfloat16).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(2048, module.in_features, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        warm = module(x)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
    assert out.shape == (2048, 8192)
    assert out.dtype == torch.bfloat16
    # Retaining every FP32 tile and concatenating a full FP32 output peaked
    # at about 129 MiB on CUDA and 145 MiB on ROCm for this shape.
    limit_mib = 135 if torch.version.hip is not None else 80
    assert peak < limit_mib << 20, f"DuQuant forward peak {peak / 2**20:.1f} MiB exceeds {limit_mib} MiB"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_forward_row_tiling_bounds_activation_scratch(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    torch.manual_seed(19)
    in_features, out_features, rows = 4096, 64, 2048
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.1
    activations = torch.randn(8, in_features, dtype=torch.float32)
    result = fit_duquant(
        weight,
        activations,
        block_size=128,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    linear = torch.nn.Linear(in_features, out_features, bias=True)
    module = _module(result, linear, dtype=torch.bfloat16).to(device)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            out = module(x)
    assert out.shape == (rows, out_features)
    assert out.dtype == torch.bfloat16
    # Full-matrix activation transforms held ~96 MiB here; bounded row tiles
    # stay below 80 MiB on both CPU and CUDA.
    assert probe.peak < 80 * 1024 * 1024, (
        f"DuQuant forward held {probe.peak / (1024 * 1024):.1f} MiB of live tensors"
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fit_duquant_bounds_weight_and_diagnostic_scratch(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    torch.manual_seed(23)
    weight = torch.randn(4096, 4096, dtype=torch.float32, device=device)
    original_weight = weight.clone()
    activations = torch.randn(64, 4096, dtype=torch.float32, device=device)
    with _LiveBytesProbe(ignore=(weight, activations)) as probe:
        result = fit_duquant(
            weight,
            activations,
            block_size=128,
            max_rotation_steps=0,
            permutation_rounds=0,
            smoothing=False,
        )
    assert result.codes.shape == (4096, 2048)
    assert bool(torch.isfinite(result.delta).all())
    assert result.perm.tolist() == list(range(4096))
    assert torch.equal(weight, original_weight)
    # The full scaled weight plane and unchunked diagnostics held ~97 MiB
    # here; streaming weight encoding and in-place diagnostics stay below
    # 72 MiB.
    assert probe.peak < 72 * 1024 * 1024, (
        f"DuQuant fit held {probe.peak / (1024 * 1024):.1f} MiB of live tensors"
    )


def _manual_result(device, rows=4096, columns=4096, block_size=128):
    generator = torch.Generator(device="cpu").manual_seed(67)
    codes = torch.randint(
        0, 256, (rows, (columns + 1) // 2), generator=generator, dtype=torch.uint8
    )
    delta = (torch.rand(rows, generator=generator) * 0.1 + 0.01).to(torch.float16)
    zero = torch.randint(-8, 8, (rows,), generator=generator, dtype=torch.int16)
    return DuQuantResult(
        codes=codes.to(device),
        delta=delta.to(device),
        zero=zero.to(device),
        smooth_scale=torch.ones(columns, dtype=torch.float16, device=device),
        perm=torch.arange(columns, dtype=torch.int32, device=device),
        rotations=torch.empty(
            (0, 1, block_size, block_size), dtype=torch.float16, device=device
        ),
        in_features=columns,
        out_features=rows,
        bits=4,
        activation_bits=4,
        block_size=block_size,
        shared_rotation=False,
        layout_version=LAYOUT_VERSION,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
        max_rotation_steps=0,
        permutation_rounds=0,
        rotation_seed=0,
        smoothing=False,
        stats={},
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_effective_weight_fp16_scratch_is_chunked(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    result = _manual_result(device)
    linear = torch.nn.Linear(result.in_features, result.out_features, bias=False, dtype=torch.float16)
    module = _module(result, linear, dtype=torch.float16).to(device)
    resident = tuple(
        tensor for tensor in module.buffers() if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
    )
    with _LiveBytesProbe(ignore=resident) as probe:
        effective = module.effective_weight(torch.float16)
    assert effective.shape == (result.out_features, result.in_features)
    assert effective.dtype == torch.float16
    expected = module.dequantize_weight(torch.float32).to(torch.float16)
    assert torch.equal(effective, expected)
    # The full FP32 decoded plane plus the FP16 destination held ~96 MiB;
    # chunked decode and inverse staging stay below 80 MiB.
    assert probe.peak < 80 * 1024 * 1024, (
        f"DuQuant effective_weight held {probe.peak / (1024 * 1024):.1f} MiB of live tensors"
    )
    with _LiveBytesProbe(ignore=resident + result_tensors(result)) as free_probe:
        free_effective = duquant_effective_weight(result, torch.float16)
    assert torch.equal(free_effective, expected)
    assert free_probe.peak < 80 * 1024 * 1024, (
        f"duquant_effective_weight held {free_probe.peak / (1024 * 1024):.1f} MiB of live tensors"
    )


def result_tensors(result):
    return (
        result.codes,
        result.delta,
        result.zero,
        result.smooth_scale,
        result.perm,
        result.rotations,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_forced_row_chunk_boundaries_match_oracle_and_reject_nonfinite(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    linear, result = _case()
    module = _module(result, linear, dtype=torch.float32).to(device)
    # Two-row row tiles and two-row activation chunks leave a one-row tail.
    monkeypatch.setattr(DuQuantLinear, "ROW_TILE_VALUES", 2 * result.in_features, raising=False)
    monkeypatch.setattr(DuQuantLinear, "ACTIVATION_CHUNK_VALUES", 2 * result.in_features, raising=False)
    torch.manual_seed(53)
    x = torch.randn(7, result.in_features, dtype=torch.float32, device=device)
    with torch.inference_mode():
        out = module(x)
    assert out.shape == (7, result.out_features)
    expected = _oracle_forward(x, result, linear.bias)
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=2e-3, atol=2e-3)

    bad = x.clone()
    bad[3, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        module(bad)
    empty = module(torch.empty(0, result.in_features, dtype=torch.float32, device=device))
    assert empty.shape == (0, result.out_features)
    assert empty.dtype == torch.float32
