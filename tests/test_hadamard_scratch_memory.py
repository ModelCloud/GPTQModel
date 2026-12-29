# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch and bitwise parity for the rotation/Hadamard helpers."""

import math
import warnings

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.rotation import hadamard_utils as had
from gptqmodel.quantization.rotation.rotation import fuse_ln_linear
from tests.accelerator_gates import requires_nvidia_cuda


def _cpu_peak_extra_mb(fn, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            out = fn()
        path = tmp_path / "memory.json"
        prof.export_memory_timeline(str(path), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return out, (max(totals) - totals[0]) / 2**20


def _cuda_peak_extra_mb(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return out, (peak - baseline) / 2**20


def _reference_torch_hadamard(x, scale):
    """The full-plane cat formulation the bounded butterfly replaces."""
    n = x.shape[-1]
    original_shape = x.shape
    original_dtype = x.dtype
    compute_dtype = (
        torch.float32
        if original_dtype in (torch.float16, torch.bfloat16)
        else original_dtype
    )
    result = x.to(compute_dtype).contiguous()
    stride = 1
    while stride < n:
        pairs = result.reshape(*original_shape[:-1], -1, 2, stride)
        left = pairs[..., 0, :]
        right = pairs[..., 1, :]
        result = torch.cat((left + right, left - right), dim=-1).reshape(original_shape)
        stride *= 2
    scale_tensor = torch.as_tensor(scale, device=x.device, dtype=compute_dtype)
    return (result * scale_tensor).to(original_dtype)


def _reference_matmul_hadU(X, transpose=False):
    n = X.shape[-1]
    hadK, K = had.get_hadK(n, transpose)
    input = X.clone().view(-1, n, 1)
    output = input.clone()
    while input.shape[1] > K:
        input = input.view(input.shape[0], input.shape[1] // 2, 2, input.shape[2])
        output = output.view(input.shape)
        output[:, :, 0, :] = input[:, :, 0, :] + input[:, :, 1, :]
        output[:, :, 1, :] = input[:, :, 0, :] - input[:, :, 1, :]
        output = output.view(input.shape[0], input.shape[1], -1)
        (input, output) = (output, input)
    del output
    if K > 1:
        input = hadK.view(1, K, K).to(input) @ input
    return input.view(X.shape) / torch.tensor(n).sqrt()


def _reference_apply_exact_had_to_linear(module, had_dim=-1, output=False):
    in_features, out_features = module.in_features, module.out_features
    W_ = module.weight.data
    dtype = W_.dtype
    dev = W_.device
    init_shape = W_.shape
    W_ = W_.float().to(dev)
    bias = module.bias if output else None
    if bias is not None:
        b_ = bias.data
        b_dtype = b_.dtype
        b_init_shape = b_.shape
        b_ = b_.unsqueeze(0) if len(b_init_shape) == 1 else b_
        b_ = b_.float().to(dev)
    if had_dim == -1:
        if output:
            had_K, K = had.get_hadK(out_features)
            W_ = had.matmul_hadU_cuda(W_.t(), had_K, K).t()
            if bias is not None:
                b_ = had.matmul_hadU_cuda(b_, had_K, K).reshape(b_init_shape)
        else:
            had_K, K = had.get_hadK(in_features)
            W_ = had.matmul_hadU_cuda(W_, had_K, K)
    elif output:
        W_ = W_.t()
        transposed_shape = W_.shape
        W_ = (
            had._hadamard_with_grad(
                W_.reshape(-1, transposed_shape[-1] // had_dim, had_dim),
                1 / math.sqrt(had_dim),
            )
            .reshape(transposed_shape)
            .t()
            .contiguous()
        )
        if bias is not None:
            b_ = (
                had._hadamard_with_grad(
                    b_.reshape(-1, b_.shape[-1] // had_dim, had_dim),
                    1 / math.sqrt(had_dim),
                )
                .reshape(b_init_shape)
                .contiguous()
            )
    else:
        W_ = had._hadamard_with_grad(
            W_.reshape(-1, init_shape[1] // had_dim, had_dim),
            1 / math.sqrt(had_dim),
        ).reshape(init_shape)
    module.weight.data = W_.to(device=dev, dtype=dtype)
    if bias is not None:
        bias.data = b_.to(device=dev, dtype=b_dtype)


def _reference_fuse_ln_linear(layernorm, linear_layers):
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
        if getattr(layernorm, "bias", None) is not None:
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(
                    torch.zeros(linear.out_features, dtype=torch.float64, device=W_.device)
                )
            linear.bias.data = linear.bias.data.double() + torch.matmul(
                W_, layernorm.bias.double()
            )
            linear.bias.data = linear.bias.data.to(linear_dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(4, 8), (3, 2, 16), (2, 64), (1, 1)])
def test_torch_hadamard_matches_cat_reference_bitwise(dtype, shape):
    torch.manual_seed(19)
    x = torch.randn(shape, dtype=torch.float64).to(dtype)
    scale = 1.0 / math.sqrt(shape[-1])
    actual = had._TorchHadamardTransform.hadamard_transform(x, scale)
    expected = _reference_torch_hadamard(x, scale)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_torch_hadamard_peak_is_bounded(tmp_path, dtype):
    x = torch.randn(1024, 1024, dtype=dtype)
    _, peak = _cpu_peak_extra_mb(
        lambda: had._TorchHadamardTransform.hadamard_transform(x, 1 / 32),
        tmp_path,
    )
    assert peak <= 9.0, f"torch Hadamard transient peak {peak:.1f} MiB exceeds bound"


def test_torch_hadamard_keeps_gradients():
    x = torch.randn(2, 4, requires_grad=True)
    had._TorchHadamardTransform.hadamard_transform(x, 0.5).sum().backward()
    assert x.grad is not None
    expected = torch.zeros(2, 4)
    expected[:, 0] = 2.0
    torch.testing.assert_close(x.grad, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(3, 48), (2, 768), (4, 64), (2, 3, 64)])
@pytest.mark.parametrize("transpose", [False, True])
def test_matmul_hadU_matches_clone_reference_bitwise(dtype, shape, transpose):
    torch.manual_seed(23)
    x = torch.randn(shape, dtype=torch.float64).to(dtype)
    actual = had.matmul_hadU(x, transpose=transpose)
    expected = _reference_matmul_hadU(x, transpose=transpose)
    assert torch.equal(actual, expected)


def test_matmul_hadU_peak_is_bounded(tmp_path):
    x = torch.randn(512, 4096, dtype=torch.float32)
    _, peak = _cpu_peak_extra_mb(lambda: had.matmul_hadU(x), tmp_path)
    assert peak <= 16.0, f"matmul_hadU transient peak {peak:.1f} MiB exceeds bound"


def test_matmul_hadU_keeps_gradients():
    x = torch.randn(2, 8, requires_grad=True)
    had.matmul_hadU(x).sum().backward()
    assert x.grad is not None
    expected = torch.zeros(2, 8)
    expected[:, 0] = math.sqrt(8)
    torch.testing.assert_close(x.grad, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize(("in_features", "out_features", "had_dim"), [
    (256, 64, -1),
    (768, 48, -1),
    (768, 64, 32),
    (768, 48, 16),
])
@pytest.mark.parametrize(("dtype", "output"), [
    (torch.float16, False),
    (torch.float16, True),
    (torch.bfloat16, False),
    (torch.bfloat16, True),
    (torch.float32, False),
    (torch.float32, True),
])
def test_apply_exact_had_matches_full_reference_bitwise(
    device, in_features, out_features, had_dim, dtype, output
):
    if had_dim != -1 and out_features % had_dim:
        pytest.skip("output-side block Hadamard requires an exact group multiple")
    torch.manual_seed(31)
    expected = torch.nn.Linear(in_features, out_features, bias=output, dtype=dtype, device=device)
    actual = torch.nn.Linear(in_features, out_features, bias=output, dtype=dtype, device=device)
    actual.weight.data.copy_(expected.weight.data)
    if output:
        actual.bias.data.copy_(expected.bias.data)
    _reference_apply_exact_had_to_linear(expected, had_dim=had_dim, output=output)
    had.apply_exact_had_to_linear(actual, had_dim=had_dim, output=output)
    assert torch.equal(actual.weight.data, expected.weight.data)
    if output:
        assert torch.equal(actual.bias.data, expected.bias.data)


def test_apply_exact_had_cpu_peak_is_bounded(tmp_path):
    linear = torch.nn.Linear(4096, 2048, bias=False, dtype=torch.float16)
    _, peak = _cpu_peak_extra_mb(
        lambda: had.apply_exact_had_to_linear(linear, had_dim=-1, output=False),
        tmp_path,
    )
    assert peak <= 96.0, f"apply_exact_had CPU peak {peak:.1f} MiB exceeds bound"


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not requires_nvidia_cuda(), reason="requires NVIDIA CUDA"
    )),
])
@pytest.mark.parametrize("output", [False, True])
def test_apply_exact_had_chunked_large_weight_matches_full_reference(device, output):
    in_features, out_features = 11008, 1024
    torch.manual_seed(43)
    expected = torch.nn.Linear(
        in_features, out_features, bias=output, dtype=torch.float16, device=device
    )
    actual = torch.nn.Linear(
        in_features, out_features, bias=output, dtype=torch.float16, device=device
    )
    actual.weight.data.copy_(expected.weight.data)
    if output:
        actual.bias.data.copy_(expected.bias.data)
    _reference_apply_exact_had_to_linear(expected, had_dim=-1, output=output)
    had.apply_exact_had_to_linear(actual, had_dim=-1, output=output)
    assert torch.equal(actual.weight.data, expected.weight.data)
    if output:
        assert torch.equal(actual.bias.data, expected.bias.data)


@pytest.mark.parametrize("output", [False, True])
def test_apply_exact_had_block_chunked_matches_full_reference(monkeypatch, output):
    monkeypatch.setattr(had, "_WEIGHT_TILE_BYTES", 16 * 1024, raising=False)
    torch.manual_seed(47)
    expected = torch.nn.Linear(256, 64, bias=output, dtype=torch.float32)
    actual = torch.nn.Linear(256, 64, bias=output, dtype=torch.float32)
    actual.weight.data.copy_(expected.weight.data)
    if output:
        actual.bias.data.copy_(expected.bias.data)
    _reference_apply_exact_had_to_linear(expected, had_dim=32, output=output)
    had.apply_exact_had_to_linear(actual, had_dim=32, output=output)
    assert torch.equal(actual.weight.data, expected.weight.data)
    if output:
        assert torch.equal(actual.bias.data, expected.bias.data)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_apply_exact_had_cuda_peak_is_bounded():
    linear = torch.nn.Linear(11008, 4096, bias=False, dtype=torch.float16, device="cuda")
    _, peak = _cuda_peak_extra_mb(
        lambda: had.apply_exact_had_to_linear(linear, had_dim=-1, output=False)
    )
    assert peak <= 260.0, f"apply_exact_had CUDA peak {peak:.1f} MiB exceeds bound"


@pytest.mark.parametrize(("dtype", "with_bias"), [
    (torch.float16, False),
    (torch.float16, True),
    (torch.bfloat16, True),
    (torch.float32, True),
    (torch.float64, True),
])
@pytest.mark.parametrize("with_norm_bias", [False, True])
def test_fuse_ln_linear_matches_reference_bitwise(dtype, with_bias, with_norm_bias):
    torch.manual_seed(37)
    norm = torch.nn.LayerNorm(11008, dtype=dtype, bias=with_norm_bias)
    expected = torch.nn.Linear(11008, 512, bias=with_bias, dtype=dtype)
    actual = torch.nn.Linear(11008, 512, bias=with_bias, dtype=dtype)
    actual.weight.data.copy_(expected.weight.data)
    if with_bias:
        actual.bias.data.copy_(expected.bias.data)
    _reference_fuse_ln_linear(norm, [expected])
    fuse_ln_linear(norm, [actual])
    assert torch.equal(actual.weight.data, expected.weight.data)
    assert (actual.bias is None) == (expected.bias is None)
    if expected.bias is not None:
        assert torch.equal(actual.bias.data, expected.bias.data)


def test_fuse_ln_linear_cpu_peak_is_bounded(tmp_path):
    norm = torch.nn.LayerNorm(4096, dtype=torch.float16)
    linear = torch.nn.Linear(4096, 2048, bias=True, dtype=torch.float16)
    _, peak = _cpu_peak_extra_mb(
        lambda: fuse_ln_linear(norm, [linear]),
        tmp_path,
    )
    assert peak <= 80.0, f"fuse_ln_linear CPU peak {peak:.1f} MiB exceeds bound"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_fuse_ln_linear_cuda_peak_is_bounded():
    norm = torch.nn.LayerNorm(11008, dtype=torch.float16, device="cuda")
    linear = torch.nn.Linear(11008, 4096, bias=True, dtype=torch.float16, device="cuda")
    _, peak = _cuda_peak_extra_mb(lambda: fuse_ln_linear(norm, [linear]))
    assert peak <= 250.0, f"fuse_ln_linear CUDA peak {peak:.1f} MiB exceeds bound"


def test_cached_hadamard_factors_are_read_only():
    first = had.get_hadK(11008)[0]
    second = had.get_hadK(11008)[0]
    assert second is first
    snapshot = first.clone()
    x = torch.randn(2, 11008)
    had.matmul_hadU(x)
    assert torch.equal(first, snapshot)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [256, 512])
def test_triton_hadamard_fallback_matches_portable_transform(dtype, width):
    pytest.importorskip("torchao.prototype.attention.quantization.triton_hadamard_utils")
    torch.manual_seed(41)
    x = torch.randn(2, width, dtype=dtype, device="cuda")
    scale = 1.0 / math.sqrt(width)
    actual = had._TritonHadamardTransform.hadamard_transform(x, scale)
    expected = had._TorchHadamardTransform.hadamard_transform(x, scale)
    assert actual.dtype == dtype
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
