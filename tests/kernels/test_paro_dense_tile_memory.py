# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro dense-fallback output-channel tiling and transient memory bounds.

import pytest
import torch

from gptqmodel.nn_modules.qlinear import paro as paro_module
from gptqmodel.nn_modules.qlinear._numerics import (
    _wants_fp32_reduce,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.paro import (
    ParoLinear,
)
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    AWQ_ORDER,
    pack_awq_columns,
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024**2

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA Paro path required",
)


def _packed_buffers(bits, in_features, out_features, group_size, *, seed=0):
    torch.manual_seed(seed)
    groups = in_features // group_size
    codes = torch.randint(0, 1 << bits, (in_features, out_features), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (groups, out_features), dtype=torch.int32)
    qweight = pack_awq_columns(codes, bits, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, bits, order=AWQ_ORDER)
    scales = torch.rand(groups, out_features, dtype=torch.float32) * 0.5 + 0.25
    return qweight, qzeros, scales


def _module(
    cls,
    in_features,
    out_features,
    *,
    device,
    dtype=torch.float16,
    scale_dtype=torch.float16,
    group_size=128,
    packed=False,
    bias=True,
    seed=0,
):
    module = cls(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=dtype)
    if packed:
        qweight, qzeros, scales = _packed_buffers(4, in_features, out_features, group_size, seed=seed)
    else:
        torch.manual_seed(seed)
        qweight = torch.randint(-(2**31), 2**31 - 1, module.qweight.shape, dtype=torch.int32)
        qzeros = torch.randint(-(2**31), 2**31 - 1, module.qzeros.shape, dtype=torch.int32)
        scales = torch.rand(module.scales.shape, dtype=torch.float32) * 0.5 + 0.25
    module.qweight.copy_(qweight.to(device=device))
    module.qzeros.copy_(qzeros.to(device=device))
    module.scales = scales.to(device=device, dtype=scale_dtype)
    if bias and module.bias is not None:
        module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=group_size,
        krot=8,
        dtype=dtype,
        device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def _oracle_weight_fp64(qweight, qzeros, scales, bits, group_size):
    qweight = qweight.cpu()
    qzeros = qzeros.cpu()
    scales = scales.cpu()
    iweight, izeros = unpack_awq(qweight, qzeros, bits)
    iweight, izeros = reverse_awq_order(iweight, izeros, bits)
    mask = (1 << bits) - 1
    iweight = torch.bitwise_and(iweight, mask).double()
    izeros = torch.bitwise_and(izeros, mask).double()
    group_index = torch.arange(iweight.shape[0]) // group_size
    scales64 = scales.double()[group_index]
    return (iweight - izeros[group_index]) * scales64


def _oracle_dense(x, qweight, qzeros, scales, bias, bits, group_size):
    weight = _oracle_weight_fp64(qweight, qzeros, scales, bits, group_size)
    flat_x = x.cpu().reshape(-1, x.shape[-1]).double()
    out = flat_x @ weight
    if bias is not None:
        out = out + bias.cpu().double()
    return out.reshape(x.shape[:-1] + (weight.shape[-1],)).to(x.dtype)


def _assert_dtype_parity(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    expected = expected.to(device=actual.device)
    eps = torch.finfo(actual.dtype).eps
    scale = max(1.0, expected.float().abs().max().item())
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=max(1e-3, 4 * eps),
        atol=max(1e-3, 4 * eps * scale),
    )


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def test_paro_tile_column_policy():
    from gptqmodel.nn_modules.qlinear.paro import (
        paro_dense_batch_tile_columns,
        paro_dense_fallback_tile_columns,
        paro_dense_tile_columns,
        paro_reconstructed_weight_bytes,
        paro_triton_dense_tile_columns,
        paro_triton_dense_tile_policy,
    )

    assert paro_reconstructed_weight_bytes(4096, 14336, torch.float32) == 4096 * 14336 * 4
    # Below the threshold the full weight stays.
    assert paro_dense_tile_columns(2048, 8192, torch.float16) == 8192
    # Small batches use a 64 MiB reconstructed tile; large batches follow
    # activation-dtype budgets.
    assert (
        paro_dense_fallback_tile_columns(
            4096,
            14336,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=1,
        )
        == 4096
    )
    assert (
        paro_dense_fallback_tile_columns(
            4096,
            14336,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=256,
        )
        == 14336
    )
    assert (
        paro_dense_fallback_tile_columns(
            4096,
            14336,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=512,
        )
        == 8192
    )
    assert (
        paro_dense_fallback_tile_columns(
            4096,
            14336,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=1024,
        )
        == 4096
    )
    assert (
        paro_dense_fallback_tile_columns(
            8192,
            8192,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=2048,
        )
        == 2048
    )
    # Mid-band tiling only applies to outputs wider than 8192 columns.
    assert (
        paro_dense_fallback_tile_columns(
            8192,
            8192,
            activation_dtype=torch.float16,
            compute_dtype=torch.float32,
            rows=512,
        )
        == 8192
    )
    # The Triton path keeps the 64 MiB decode budget through 64 rows, keeps the
    # full weight through 511 rows, and uses 32 MiB prefill tiles from 512 rows.
    assert paro_triton_dense_tile_policy(0) is None
    assert paro_triton_dense_tile_policy(1) == (64 * MIB, 8192, 8)
    assert paro_triton_dense_tile_policy(64) == (64 * MIB, 8192, 8)
    assert paro_triton_dense_tile_policy(65) is None
    assert paro_triton_dense_tile_policy(256) is None
    assert paro_triton_dense_tile_policy(511) is None
    assert paro_triton_dense_tile_policy(512) == (32 * MIB, 8192, 16)
    assert paro_triton_dense_tile_policy(2048) == (32 * MIB, 8192, 16)
    assert paro_triton_dense_tile_columns(4096, 14336, torch.float16, rows=1) == 8192
    assert paro_triton_dense_tile_columns(4096, 14336, torch.float16, rows=512) == 8192
    assert (
        paro_triton_dense_tile_columns(
            4096, 14336, torch.float16, rows=512,
            target_bytes=32 * MIB, max_tiles=16,
        )
        == 4096
    )
    assert (
        paro_triton_dense_tile_columns(
            8192, 28672, torch.float16, rows=2048,
            target_bytes=32 * MIB, max_tiles=16,
        )
        == 2048
    )
    assert (
        paro_triton_dense_tile_columns(
            8192, 28672, torch.float16, rows=1,
            target_bytes=64 * MIB, max_tiles=8,
        )
        == 4096
    )
    # The activation-dtype batch fallback caps tiles at 4096 columns and
    # only tiles tiny or prefill batches.
    assert paro_dense_batch_tile_columns(4096, 14336, activation_dtype=torch.float16, rows=1) == 4096
    assert paro_dense_batch_tile_columns(4096, 14336, activation_dtype=torch.float16, rows=256) == 14336
    assert paro_dense_batch_tile_columns(4096, 14336, activation_dtype=torch.float16, rows=512) == 4096
    assert paro_dense_batch_tile_columns(8192, 28672, activation_dtype=torch.float16, rows=2048) == 4096
    assert paro_dense_batch_tile_columns(8192, 8192, activation_dtype=torch.float16, rows=1) == 4096
    assert paro_dense_batch_tile_columns(8192, 8192, activation_dtype=torch.float16, rows=2048) == 8192


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dequantize_fallback_tile_spanning_groups(monkeypatch):
    from gptqmodel.quantization.paro.modules import dequant

    pytest.importorskip("triton")
    monkeypatch.setattr(dequant, "driver", None)
    weight = torch.full((96, 5), 0x22222222, dtype=torch.int32, device="cuda")
    scales = torch.arange(1, 121, dtype=torch.float16, device="cuda").reshape(3, 40)
    zeros = torch.full((3, 5), 0x11111111, dtype=torch.int32, device="cuda")
    expected = scales.repeat_interleave(32, dim=0)[:, 8:32]
    actual = dequant.paro_dequantize(weight, scales, zeros, block_size_y=64, col_start=8, col_stop=32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("group_size", [32, 64, 128, "per_channel"])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_paro_dequantize_column_range_matches_full(group_size, out_dtype):
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    in_features = 256
    out_features = 256
    if group_size == "per_channel":
        group_size = in_features
    qweight, qzeros, scales = _packed_buffers(4, in_features, out_features, group_size, seed=5)
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda()
    full = paro_dequantize(qweight, scales, qzeros)
    for start, stop in (
        (0, 0),
        (0, 8),
        (0, 24),
        (24, 136),
        (64, 192),
        (248, 256),
        (0, 256),
    ):
        tile = paro_dequantize(qweight, scales, qzeros, col_start=start, col_stop=stop)
        assert tile.dtype == scales.dtype
        assert tile.shape == (in_features, stop - start)
        assert torch.equal(tile, full[:, start:stop])
        direct = paro_dequantize(
            qweight,
            scales,
            qzeros,
            dtype=out_dtype,
            col_start=start,
            col_stop=stop,
        )
        assert direct.dtype == out_dtype
        assert torch.equal(direct, full[:, start:stop].to(out_dtype))


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dequantize_column_range_rejects_invalid():
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    qweight, qzeros, scales = _packed_buffers(4, 128, 128, 32, seed=7)
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda()
    for start, stop in (
        (-8, 64),
        (0, 132),
        (0, 5),
        (5, 64),
        (64, 32),
    ):
        with pytest.raises(AssertionError):
            paro_dequantize(qweight, scales, qzeros, col_start=start, col_stop=stop)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_paro_fp16_scale_direct_decode_rounds_like_source(
    monkeypatch, fallback, out_dtype
):
    """Direct FP16-scale decode must round the product in FP16 first.

    The chosen scale produces an FP32 product (23.3203125) whose FP16 rounding
    (23.3125) changes the BF16 result from 23.375 to 23.25.  A direct decoder
    that skipped the intermediate FP16 rounding would therefore fail this test
    on both the native kernel and the shared Triton fallback.
    """

    from gptqmodel.quantization.paro.modules import dequant as paro_dequant

    if fallback:
        pytest.importorskip("triton")
        monkeypatch.setattr(paro_dequant, "driver", None)
    elif (
        paro_dequant.driver is None
        or torch.version.hip is not None
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("requires native SM80+ decoder")

    in_features, out_features, group_size = 64, 16, 32
    codes = torch.zeros((in_features, out_features), dtype=torch.int32)
    zeros = torch.full((in_features // group_size, out_features), 15, dtype=torch.int32)
    qweight = pack_awq_columns(codes, 4, order=AWQ_ORDER).cuda()
    qzeros = pack_awq_columns(zeros, 4, order=AWQ_ORDER).cuda()
    scales = torch.full(
        (in_features // group_size, out_features),
        -1.5546875,
        dtype=torch.float16,
        device="cuda",
    )
    product_fp16 = (
        torch.tensor(-15.0, dtype=torch.float32)
        * torch.tensor(-1.5546875, dtype=torch.float16).float()
    ).to(torch.float16)
    expected_value = product_fp16.to(out_dtype).item()
    unrounded_value = (
        torch.tensor(-15.0, dtype=torch.float32)
        * torch.tensor(-1.5546875, dtype=torch.float16).float()
    ).to(out_dtype).item()
    if out_dtype != torch.float16:
        assert expected_value != unrounded_value

    source = paro_dequant.paro_dequantize(qweight, scales, qzeros)
    assert source.dtype == torch.float16
    direct = paro_dequant.paro_dequantize(
        qweight, scales, qzeros, dtype=out_dtype
    )
    assert direct.dtype == out_dtype
    assert torch.equal(direct, source.to(out_dtype))
    assert torch.equal(
        direct,
        torch.full_like(direct, expected_value),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.float32])
def test_paro_dense_tiled_matmul_matches_fp64_oracle(dtype, bias_dtype):
    in_features = 64
    out_features = 64
    group_size = 16
    module = _module(
        ParoLinear,
        in_features,
        out_features,
        device="cpu",
        dtype=dtype,
        group_size=group_size,
        packed=True,
        seed=11,
    )
    if bias_dtype is None:
        module.bias = None
    else:
        module.bias = torch.randn(out_features, dtype=bias_dtype)
    x = torch.randn(3, in_features, dtype=dtype)
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        actual = module._dense_matmul_tiled(x, torch.float32, bias, 16)
    expected = _oracle_dense(
        x,
        module.qweight,
        module.qzeros,
        module.scales,
        module.bias,
        4,
        group_size,
    )
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    _assert_dtype_parity(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_paro_dense_tiled_matmul_cuda_matches_oracle(dtype, bias_dtype):
    in_features = 128
    out_features = 256
    group_size = 128
    module = _module(
        ParoLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=dtype,
        group_size=group_size,
        packed=True,
        seed=12,
    )
    module.bias = torch.randn(out_features, dtype=bias_dtype, device="cuda")
    x = torch.randn(8, in_features, dtype=dtype, device="cuda")
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        actual = module._dense_matmul_tiled(x, torch.float32, bias, 64)
    expected = _oracle_dense(
        x,
        module.qweight,
        module.qzeros,
        module.scales,
        module.bias,
        4,
        group_size,
    )
    _assert_dtype_parity(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.float32])
def test_paro_dense_tiled_batch_matches_fp64_oracle(dtype, bias_dtype):
    in_features = 64
    out_features = 64
    group_size = 16
    module = _module(
        ParoLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=dtype,
        group_size=group_size,
        packed=True,
        seed=13,
    )
    if bias_dtype is None:
        module.bias = None
    else:
        module.bias = torch.randn(out_features, dtype=bias_dtype, device="cuda")
    x = torch.randn(7, in_features, dtype=dtype, device="cuda")
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        actual = module._forward_dense_batch_tiled(x, bias, 16)
        full = module._forward_dense_batch(x)
    expected = _oracle_dense(
        x,
        module.qweight,
        module.qzeros,
        module.scales,
        module.bias,
        4,
        group_size,
    )
    _assert_dtype_parity(actual, expected)
    _assert_dtype_parity(full, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paro_dense_tiled_paths_keep_autograd(dtype, monkeypatch):
    in_features = 64
    out_features = 64
    module = _module(
        ParoLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=dtype,
        group_size=16,
        packed=True,
        seed=14,
    )

    def fail(*args, **kwargs):
        raise AssertionError("tiled inference path used with grad")

    monkeypatch.setattr(module, "_dense_matmul_tiled", fail)
    monkeypatch.setattr(module, "_forward_dense_batch_tiled", fail)
    x = torch.randn(4, in_features, dtype=dtype, device="cuda", requires_grad=True)
    out = module._dense_matmul_for_dtype(x, torch.float32)
    assert out.requires_grad
    assert out.dtype == dtype
    out.float().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    x_batch = x.detach().clone().requires_grad_(True)
    out_batch = module._forward_dense_batch(x_batch)
    assert out_batch.requires_grad
    assert out_batch.dtype == dtype


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dense_mid_batch_keeps_full_weight(monkeypatch):
    in_features = 4096
    out_features = 14336
    module = _module(
        ParoLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=torch.float16,
        seed=15,
    )
    x = torch.randn(256, in_features, dtype=torch.float16, device="cuda")

    def fail(*args, **kwargs):
        raise AssertionError("mid-batch dense fallback must not tile")

    monkeypatch.setattr(module, "_dense_matmul_tiled", fail)
    monkeypatch.setattr(module, "_forward_dense_batch_tiled", fail)
    with torch.inference_mode():
        out_matmul = module._dense_matmul_for_dtype(x, torch.float32)
        out_batch = module._forward_dense_batch(x)
    assert out_matmul.shape == (256, out_features)
    assert out_batch.shape == (256, out_features)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("rows", [1, 16, 64, 128, 256, 512, 2048])
def test_paro_triton_tiled_dense_matches_fp64_oracle(
    dtype, scale_dtype, rows, monkeypatch
):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module

    in_features = 128
    out_features = 256
    group_size = 128
    module = _module(
        ParoTritonLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=dtype,
        scale_dtype=scale_dtype,
        group_size=group_size,
        packed=True,
        seed=16,
    )
    monkeypatch.setattr(paro_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(paro_triton_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    with torch.inference_mode():
        actual = module._forward_triton_dense(x)
    expected = _oracle_dense(
        x,
        module.qweight,
        module.qzeros,
        module.scales,
        module.bias,
        4,
        group_size,
    )
    assert actual.dtype == dtype
    _assert_dtype_parity(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_prefill_dense_dispatches_tiled(monkeypatch):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module

    module = _module(
        ParoTritonLinear,
        128,
        256,
        device="cuda",
        dtype=torch.float16,
        scale_dtype=torch.float32,
        group_size=128,
        packed=True,
        seed=17,
    )
    monkeypatch.setattr(paro_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(paro_triton_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    calls = []
    original = module._forward_triton_dense_tiled

    def wrapped(rotated, tile_columns, direct_dtype):
        calls.append((tuple(rotated.shape), tile_columns, direct_dtype))
        return original(rotated, tile_columns, direct_dtype)

    monkeypatch.setattr(module, "_forward_triton_dense_tiled", wrapped)
    x = torch.randn(512, 128, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        module._forward_triton_dense(x)
    assert calls == [((512, 128), 128, True)]


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_tiled_prefill_row_chunks_match_fp64_oracle(monkeypatch):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module

    in_features = 128
    out_features = 256
    group_size = 128
    module = _module(
        ParoTritonLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=torch.float16,
        scale_dtype=torch.float32,
        group_size=group_size,
        packed=True,
        seed=24,
    )
    monkeypatch.setattr(paro_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(paro_triton_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    # Force the wide row-chunk path inside the tiled epilogue on a small layer.
    monkeypatch.setattr(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_BYTES", 64 * 1024)
    monkeypatch.setattr(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_MIN_TOTAL_ROWS", 64)
    monkeypatch.setattr(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_MIN_OUTPUT_BYTES", 1)
    x = torch.randn(512, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        actual = module._forward_triton_dense(x)
    expected = _oracle_dense(
        x,
        module.qweight,
        module.qzeros,
        module.scales,
        module.bias,
        4,
        group_size,
    )
    assert actual.dtype == torch.float16
    _assert_dtype_parity(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "bias_dtype",
    [None, torch.float16, torch.bfloat16, torch.float32],
)
@pytest.mark.parametrize("shape", ["2d", "3d"])
def test_paro_triton_wide_matmul_matches_matmul_fp32_reduce(dtype, bias_dtype, shape):
    module = _module(
        ParoTritonLinear,
        128,
        128,
        device="cuda",
        dtype=dtype,
        group_size=128,
        packed=True,
        seed=20,
    )
    torch.manual_seed(21)
    weight = torch.randn(128, 128, dtype=dtype, device="cuda")
    if shape == "2d":
        x = torch.randn(4, 128, dtype=dtype, device="cuda")
    else:
        x = torch.randn(2, 3, 128, dtype=dtype, device="cuda")
    bias = None if bias_dtype is None else torch.randn(128, dtype=bias_dtype, device="cuda")
    module.bias = bias
    with torch.inference_mode():
        assert module._can_release_weight_before_cast(x, bias)
        actual = module._wide_matmul(x, weight, bias).to(dtype=dtype)
        expected = matmul_fp32_reduce(x, weight, bias)
    shape_out = x.shape[:-1] + (128,)
    if actual.shape != shape_out:
        actual = actual.reshape(shape_out)
    assert torch.equal(actual, expected)
    assert actual.dtype == dtype


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_streamed_cast_matches_full_decode_cast():
    pytest.importorskip("triton")
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    module = _module(
        ParoTritonLinear,
        2048,
        8192,
        device="cuda",
        dtype=torch.bfloat16,
        scale_dtype=torch.float16,
        seed=22,
    )
    x = torch.empty(1, 2048, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        streamed = module._dequantize_triton_cast_streamed(x)
        full = paro_dequantize(module.qweight, module.scales, module.qzeros).to(torch.bfloat16)
    assert streamed.dtype == torch.bfloat16
    assert streamed.shape == full.shape
    assert torch.equal(streamed, full)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("fallback", [False, True])
def test_paro_triton_mismatch_dense_matches_full_decode(monkeypatch, fallback):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module
    from gptqmodel.quantization.paro.modules import dequant as paro_dequant_module
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    if fallback:
        monkeypatch.setattr(paro_dequant_module, "driver", None)
    elif (
        paro_dequant_module.driver is None
        or torch.version.hip is not None
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("requires native SM80+ decoder")

    in_features = 128
    out_features = 256
    module = _module(
        ParoTritonLinear,
        in_features,
        out_features,
        device="cuda",
        dtype=torch.bfloat16,
        scale_dtype=torch.float16,
        group_size=128,
        packed=True,
        seed=23,
    )
    monkeypatch.setattr(paro_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(paro_triton_module, "PARO_DENSE_TILE_THRESHOLD_BYTES", 0)
    x = torch.randn(128, in_features, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        actual = module._forward_triton_dense(x)
        weight = paro_dequantize(module.qweight, module.scales, module.qzeros).to(
            device=x.device, dtype=x.dtype
        )
        bias = module.bias
        if bias is not None:
            bias_dtype = bias.dtype if _wants_fp32_reduce(x) else x.dtype
            bias = bias.to(device=x.device, dtype=bias_dtype)
        expected = matmul_fp32_reduce(x, weight, bias)
    assert torch.equal(actual, expected)
    assert actual.dtype == x.dtype


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("rows,limit_mib", [(1, 150), (2048, 300)])
def test_paro_dense_matmul_tile_peak(rows, limit_mib):
    module = _module(
        ParoLinear,
        4096,
        14336,
        device="cuda",
        dtype=torch.float16,
        seed=30,
    )
    x = torch.randn(rows, 4096, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta(lambda: module._dense_matmul_for_dtype(x, torch.float32))
    assert peak < limit_mib * MIB, f"dense matmul peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("rows,limit_mib", [(1, 90), (2048, 200)])
def test_paro_dense_batch_tile_peak(rows, limit_mib):
    module = _module(
        ParoLinear,
        4096,
        14336,
        device="cuda",
        dtype=torch.float16,
        seed=31,
    )
    x = torch.randn(rows, 4096, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta(lambda: module._forward_dense_batch(x))
    assert peak < limit_mib * MIB, f"dense batch peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    "rows,limit_mib",
    [(1, 80), (64, 80), (256, 150), (512, 80), (2048, 150)],
)
def test_paro_triton_dense_tile_peak(rows, limit_mib):
    pytest.importorskip("triton")
    module = _module(
        ParoTritonLinear,
        4096,
        14336,
        device="cuda",
        dtype=torch.float16,
        scale_dtype=torch.float32,
        seed=32,
    )
    x = torch.randn(rows, 4096, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta(lambda: module._forward_triton_dense(x))
    assert peak < limit_mib * MIB, f"triton dense peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    "rows,limit_mib",
    [(1, 100), (16, 100), (64, 100), (256, 140), (512, 80), (2048, 150)],
)
def test_paro_triton_mismatch_peak(rows, limit_mib):
    pytest.importorskip("triton")
    module = _module(
        ParoTritonLinear,
        4096,
        14336,
        device="cuda",
        dtype=torch.bfloat16,
        scale_dtype=torch.float16,
        seed=33,
    )
    x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta(lambda: module._forward_triton_dense(x))
    assert peak < limit_mib * MIB, f"triton mismatch peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype,scale_dtype,limit_mib",
    [(torch.float16, torch.float32, 100), (torch.bfloat16, torch.float16, 100)],
)
def test_paro_triton_wide_prefill_peak(dtype, scale_dtype, limit_mib):
    pytest.importorskip("triton")
    module = _module(
        ParoTritonLinear,
        8192,
        28672,
        device="cuda",
        dtype=dtype,
        scale_dtype=scale_dtype,
        seed=34,
    )
    x = torch.randn(512, 8192, dtype=dtype, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta(lambda: module._forward_triton_dense(x))
    assert peak < limit_mib * MIB, f"triton wide prefill peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("fallback", [False, True])
def test_paro_dequantize_negative_tile_peak(monkeypatch, fallback):
    from gptqmodel.quantization.paro.modules import dequant

    if fallback:
        pytest.importorskip("triton")
        monkeypatch.setattr(dequant, "driver", None)
    weight = torch._neg_view(torch.ones((4096, 2048), dtype=torch.int32, device="cuda"))
    scales = torch._neg_view(torch.ones((128, 16384), dtype=torch.float16, device="cuda"))
    zeros = torch._neg_view(torch.ones((128, 2048), dtype=torch.int32, device="cuda"))
    peak = _peak_delta(lambda: dequant.paro_dequantize(weight, scales, zeros, col_start=8, col_stop=72))
    # The output is 512 KiB. Even copying just the packed zeros would add 1 MiB.
    assert peak <= MIB
