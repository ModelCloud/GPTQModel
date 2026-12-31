# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ dense fallback bounds weight and FP32-product scratch.

The dense fallback used to materialize the full ``K x N`` decoded weight and
the full ``M x N`` FP32 product on every call.  Above the tiling thresholds it
now decodes one output-column tile at a time and accumulates one bounded row
chunk into the preallocated output.  These tests pin the tile policy, column
decode parity, oracle parity across bits/pack dtypes, autograd, graph capture
and the peak-allocation ceilings.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.triton_utils import dequant as dequant_module
from gptqmodel.nn_modules.triton_utils.dequant import dequant
from gptqmodel.quantization import FORMAT
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024**2

requires_cuda = pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="NVIDIA CUDA required"
)

_PACK_CASES = (
    (2, torch.int8),
    (2, torch.int16),
    (2, torch.int32),
    (4, torch.int16),
    (4, torch.int32),
    (8, torch.int32),
)


def _dense(module, x):
    return dequant_module.QuantLinearFunction.apply(
        x, module.qweight, module.scales, module.qzeros, module.g_idx,
        module.bits, module.pack_dtype_bits, module.maxq, module.bias,
    )


def _module(
    in_features,
    out_features,
    *,
    dtype=torch.float16,
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    pack_dtype=torch.int32,
    bias=False,
    bias_dtype=None,
    seed=0,
):
    torch.manual_seed(seed)
    module = TorchLinear(
        bits=bits,
        group_size=group_size,
        sym=sym,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=pack_dtype,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    ).to(device="cuda", dtype=dtype).eval()
    module.qzero_format(format=2)
    word_bits = pack_dtype.itemsize * 8
    low, high = -(1 << (word_bits - 1)), (1 << (word_bits - 1)) - 1
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(
                low, high + 1, module.qweight.shape,
                device="cuda", dtype=pack_dtype,
            )
        )
        module.qzeros.copy_(
            torch.randint(
                low, high + 1, module.qzeros.shape,
                device="cuda", dtype=pack_dtype,
            )
        )
        module.scales.uniform_(0.001, 0.02)
        if desc_act:
            module.g_idx.copy_(module.g_idx[torch.randperm(in_features, device="cuda")])
            module.g_idx[0] = -1
        if bias:
            module.bias.uniform_(-0.05, 0.05)
            if bias_dtype is not None and bias_dtype != module.bias.dtype:
                module.bias = torch.nn.Parameter(
                    module.bias.to(dtype=bias_dtype), requires_grad=False
                )
    module.post_init()
    return module


def _force_tiling(monkeypatch, columns=128):
    for name in (
        "_DENSE_WEIGHT_TILE_THRESHOLD_BYTES",
        "_DENSE_FP32_PRODUCT_TILE_THRESHOLD_BYTES",
        "_DENSE_HUGE_WEIGHT_THRESHOLD_BYTES",
    ):
        monkeypatch.setattr(dequant_module, name, 0)
    for name in (
        "_DENSE_WEIGHT_TILE_BYTES_NARROW_K",
        "_DENSE_WEIGHT_TILE_BYTES_SMALL_ROWS",
    ):
        monkeypatch.setattr(dequant_module, name, 64 * 1024)
    for name in (
        "_DENSE_MIN_COLUMNS",
        "_DENSE_MID_COLUMNS",
        "_DENSE_PREFILL_COLUMNS",
    ):
        monkeypatch.setattr(dequant_module, name, columns)


def _spy_tiled(monkeypatch):
    calls = []
    original = dequant_module._tiled_quant_matmul

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(dequant_module, "_tiled_quant_matmul", spy)
    return calls


def _oracle_weight(module):
    """Independent integer decode on the CPU; never calls the GPTQ kernel."""
    bits = module.bits
    maxq = (1 << bits) - 1
    word_bits = module.qweight.element_size() * 8
    pack_scale = word_bits // bits
    word_mask = (1 << word_bits) - 1
    shifts = torch.arange(pack_scale, dtype=torch.int64) * bits

    qweight = module.qweight.detach().cpu().to(torch.int64) & word_mask
    qzeros = module.qzeros.detach().cpu().to(torch.int64) & word_mask
    scales = module.scales.detach().cpu().to(torch.float64)
    groups = module.g_idx.detach().cpu().to(torch.int64)
    groups = torch.where(groups < 0, groups + scales.shape[0], groups)

    codes = (qweight.unsqueeze(1) >> shifts[None, :, None]) & maxq
    codes = codes.reshape(-1, qweight.shape[1])[: module.in_features].to(torch.float64)
    zeros = (qzeros.unsqueeze(-1) >> shifts[None, None, :]) & maxq
    zeros = zeros.reshape(qzeros.shape[0], -1)[:, : module.out_features].to(torch.float64)
    return (codes - zeros[groups]) * scales[groups]


def _oracle_output(x, module):
    # The GPTQ decoder stores its decoded weight in the activation dtype,
    # so the independent oracle rounds the decoded weight once before the
    # FP64 reduction, matching test_tritonv2_dispatch.
    weight = _oracle_weight(module).to(device=x.device, dtype=x.dtype).double()
    flat_x = x.detach().double().reshape(-1, x.shape[-1])
    out = flat_x @ weight
    if module.bias is not None:
        out = out + module.bias.detach().double()
    return out


def _assert_oracle_close(actual, reference):
    eps = torch.finfo(actual.dtype).eps
    reference = reference.reshape(actual.shape)
    torch.testing.assert_close(
        actual.detach().double(),
        reference,
        rtol=2 * eps,
        atol=2e-3,
    )


def _dense_weight_candidates(module):
    expected = (module.in_features, module.out_features)
    found = []
    for name, value in vars(module).items():
        if torch.is_tensor(value) and value.is_floating_point() and value.dim() == 2:
            if tuple(value.shape) in (expected, expected[::-1]):
                found.append(name)
    for name, value in module.named_buffers():
        if value.is_floating_point() and value.dim() == 2:
            if tuple(value.shape) in (expected, expected[::-1]):
                found.append(f"buffer:{name}")
    for name, value in module.named_parameters():
        if value.is_floating_point() and value.dim() == 2:
            if tuple(value.shape) in (expected, expected[::-1]):
                found.append(f"param:{name}")
    return found


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def test_gptq_dense_tile_policy():
    _dense_tile_columns = getattr(dequant_module, "_dense_tile_columns")
    assert _dense_tile_columns(4096, 4096, 1, torch.float16) is None
    assert _dense_tile_columns(2048, 8192, 1, torch.float16) is None
    assert _dense_tile_columns(4096, 11008, 1, torch.float16) == (8192, 1)
    assert _dense_tile_columns(4096, 11008, 512, torch.float16) == (4096, 512)
    assert _dense_tile_columns(8192, 28672, 1, torch.float16) == (2048, 1)
    assert _dense_tile_columns(28672, 8192, 1, torch.float16) == (1024, 1)
    assert _dense_tile_columns(8192, 8192, 512, torch.float16) == (4096, 512)
    assert _dense_tile_columns(11008, 4096, 512, torch.float16) is None
    assert _dense_tile_columns(14336, 4096, 512, torch.float16) is None
    assert _dense_tile_columns(4096, 4096, 512, torch.float16) is None
    # Prefill tiles use 1024-column strips and skip narrow-K wide outputs.
    assert _dense_tile_columns(4096, 11008, 2048, torch.float16) == (1024, 2048)
    assert _dense_tile_columns(4096, 14336, 2048, torch.float16) is None
    assert _dense_tile_columns(4096, 28672, 2048, torch.float16) is None
    assert _dense_tile_columns(8192, 28672, 2048, torch.float16) == (1024, 2048)
    assert _dense_tile_columns(4096, 4096, 2048, torch.float16) == (1024, 2048)
    assert _dense_tile_columns(4096, 4096, 4096, torch.float16) == (1024, 4096)
    assert _dense_tile_columns(8192, 28672, 1024, torch.float16) == (4096, 1024)
    assert _dense_tile_columns(4096, 14336, 1024, torch.float16) is None
    assert _dense_tile_columns(5120, 13824, 2048, torch.float16) == (1024, 2048)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("bits,pack_dtype", _PACK_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("desc_act", [False, True])
def test_gptq_dequant_column_tiles_bitwise_match_full(
    bits, pack_dtype, dtype, desc_act,
):
    module = _module(
        256, 512, dtype=dtype, bits=bits, pack_dtype=pack_dtype,
        desc_act=desc_act, seed=bits,
    )
    full = dequant(
        dtype, module.qweight, module.scales, module.qzeros, module.g_idx,
        module.bits, module.pack_dtype_bits, module.maxq,
    )
    for start, end in ((0, 128), (128, 256), (256, 512), (64, 448), (0, 512)):
        tile = dequant(
            dtype, module.qweight, module.scales, module.qzeros, module.g_idx,
            module.bits, module.pack_dtype_bits, module.maxq,
            columns=(start, end),
        )
        assert tile.shape == (module.in_features, end - start)
        assert tile.dtype == dtype
        assert torch.equal(tile, full[:, start:end])


@requires_cuda
@pytest.mark.cuda
def test_gptq_dequant_column_tiles_reject_unaligned_ranges():
    module = _module(256, 512, seed=3)
    arguments = (
        torch.float16, module.qweight, module.scales, module.qzeros,
        module.g_idx, module.bits, module.pack_dtype_bits, module.maxq,
    )
    for columns in ((-32, 64), (1, 64), (32, 32), (32, 544), (32, 60)):
        with pytest.raises(ValueError, match="Column tiles"):
            dequant(*arguments, columns=columns)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("bits,pack_dtype", _PACK_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.float32])
def test_gptq_tiled_dense_matches_fp64_oracle(
    monkeypatch, bits, pack_dtype, dtype, bias_dtype,
):
    _force_tiling(monkeypatch, columns=128)
    calls = _spy_tiled(monkeypatch)
    has_bias = bias_dtype is not None
    module = _module(
        256, 512, dtype=dtype, bits=bits, pack_dtype=pack_dtype,
        desc_act=bits == 8, bias=has_bias, bias_dtype=bias_dtype,
        seed=bits + 10,
    )
    x = torch.randn(2, 32, 256, device="cuda", dtype=dtype)
    with torch.inference_mode():
        actual = _dense(module, x)
    assert calls, "the dense fallback did not enter the tiled path"
    assert actual.shape == (2, 32, 512)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    _assert_oracle_close(actual, _oracle_output(x, module))


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_tiled_dense_matches_untiled_under_oracle_gate(
    monkeypatch, dtype,
):
    module = _module(256, 512, dtype=dtype, bias=True, seed=15)
    x = torch.randn(2, 32, 256, device="cuda", dtype=dtype)
    with torch.inference_mode():
        untiled = _dense(module, x)
        _force_tiling(monkeypatch, columns=128)
        tiled = _dense(module, x)
    assert tiled.shape == untiled.shape
    assert tiled.dtype == untiled.dtype
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(
        tiled.double(), untiled.double(), rtol=2 * eps, atol=2e-3,
    )


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_tiled_dense_output_contract_and_no_cache(monkeypatch, dtype):
    _force_tiling(monkeypatch, columns=128)
    calls = _spy_tiled(monkeypatch)
    module = _module(256, 512, dtype=dtype, bias=True, seed=11)
    x = torch.randn(3, 5, 256, device="cuda", dtype=dtype)
    with torch.inference_mode():
        first = _dense(module, x)
        second = _dense(module, x)
    assert len(calls) == 2
    assert first.shape == (3, 5, 512)
    assert first.dtype == dtype
    assert torch.equal(first, second)
    assert _dense_weight_candidates(module) == []


@requires_cuda
@pytest.mark.cuda
def test_gptq_tiled_dense_autograd_matches_oracle(monkeypatch):
    _force_tiling(monkeypatch, columns=128)
    calls = _spy_tiled(monkeypatch)
    module = _module(256, 256, bias=True, seed=12)
    module.bias.requires_grad_(True)
    x = torch.randn(2, 3, 256, device="cuda", dtype=torch.float16) * 0.125
    x.requires_grad_(True)
    actual = _dense(module, x)
    assert calls, "the dense fallback did not enter the tiled path"
    weight = _oracle_weight(module).to(device="cuda", dtype=torch.float64)
    expected = x.detach().double().reshape(-1, 256) @ weight + module.bias.detach().double()
    torch.testing.assert_close(
        actual.double(), expected.reshape(actual.shape), rtol=2e-3, atol=2e-3,
    )

    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected_x_grad = (grad.double().reshape(-1, 256) @ weight.t()).to(x.dtype)
    eps = torch.finfo(x.dtype).eps
    torch.testing.assert_close(
        x.grad.double().reshape(-1, 256),
        expected_x_grad.double(),
        rtol=2 * eps,
        atol=2e-3,
    )
    expected_bias_grad = (
        grad.float().reshape(-1, 256).sum(0).to(module.bias.dtype)
    )
    torch.testing.assert_close(module.bias.grad, expected_bias_grad, rtol=0, atol=0)
    assert _dense_weight_candidates(module) == []


@requires_cuda
@pytest.mark.cuda
def test_gptq_tiled_dense_cuda_graph_capture(monkeypatch):
    _force_tiling(monkeypatch, columns=128)
    module = _module(256, 512, bias=False, seed=13)
    x = torch.randn(64, 256, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        _dense(module, x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _dense(module, x)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        eager = _dense(module, x)
    assert torch.equal(captured, eager)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("in_features", "out_features", "rows", "limit_mib"),
    [
        (4096, 11008, 1, 82),
        (11008, 4096, 16, 64),
        (8192, 28672, 1, 64),
        (4096, 4096, 2048, 56),
        (4096, 11008, 2048, 104),
        (8192, 28672, 2048, 200),
    ],
)
def test_gptq_dense_peak_is_bounded(
    in_features, out_features, rows, limit_mib,
):
    module = _module(in_features, out_features, seed=14)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        peak = _peak_delta(lambda: _dense(module, x))
    assert peak <= limit_mib * MIB, (
        f"{in_features}x{out_features} rows={rows} peaked "
        f"{peak / MIB:.1f} MiB, above the {limit_mib} MiB bound"
    )
