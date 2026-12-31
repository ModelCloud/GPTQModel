# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SINQ quantizer, packing, kernel, checkpoint, and HF-alias coverage."""

from __future__ import annotations

import copy
import json
import time
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel._quant_methods import (
    REFUSED_HF_QUANT_METHODS,
    SINQ_EXPORT_QUANT_METHOD,
)
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.writer import hf_compat_warnings
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import dequantize_model
from gptqmodel.quantization import (
    FORMAT,
    METHOD,
    SINQ_SUPPORTED_GROUP_SIZES,
    QuantizeConfig,
    RTNConfig,
    SINQConfig,
)
from gptqmodel.quantization.rtn import RTN
from gptqmodel.quantization.sinq import (
    NF3_CODEBOOK,
    NF4_CODEBOOK,
    SINQ,
    _kurtosis,
    _kurtosis_tiles,
    _sinkhorn_scales,
    apply_sinq_scale,
    normalize_sinq_codebook,
)
from gptqmodel.quantization.sinq_awq import (
    _awq_weight_mean,
    _candidate_step_error,
    _target_linears,
    _top_candidates,
    awq_scale_candidates,
    capture_linear_inputs,
    compute_sinq_awq_scale,
    compute_sinq_awq_scales,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear
from gptqmodel.utils.model_dequant import dequantize_model as dequantize_checkpoint
from gptqmodel.utils.packing import hf_pack_layer


pytestmark = [pytest.mark.cpu]

_FLOOR = 2.0**-24


def _oracle_sinkhorn(matrix: torch.Tensor, iters: int = 16, dtype=torch.float64):
    """Independent scalar-tile Sinkhorn oracle.

    The published algorithm evaluates the walk in FP32.  The best-multiplier
    gate is precision-sensitive, so an FP64 replay can legitimately freeze on
    a different iteration; callers that compare the exact trajectory must use
    the implementation's precision.
    """

    m = matrix.to(dtype)
    rows, columns = m.shape

    def std(value, dim):
        return torch.std(value, dim=dim)

    def imbalance(value):
        row_std, col_std = std(value, 1), std(value, 0)
        smallest = torch.minimum(row_std.min(), col_std.min()).clamp_min(1e-12)
        largest = torch.maximum(row_std.max(), col_std.max())
        return largest / smallest

    target = (
        torch.minimum(
            m.std(1).clamp(1e-3, 1e3).min(),
            m.std(0).clamp(1e-3, 1e3).min(),
        )
        + 1e-6
    )
    log_mu_col = torch.zeros(columns, dtype=dtype)
    log_mu_row = torch.zeros(rows, 1, dtype=dtype)
    best = imbalance(m)
    best_mu_col = torch.ones(columns, dtype=dtype)
    best_mu_row = torch.ones(rows, 1, dtype=dtype)
    for _ in range(iters):
        current = m / log_mu_col.exp() / log_mu_row.exp()
        std_row = std(current, 1).clamp(1e-3, 1e3)
        std_col = std(current, 0).clamp(1e-3, 1e3)
        log_mu_col = (log_mu_col + (std_col / target).clamp(0.7, 2.0).log()).clip(-0.3, 10.0)
        log_mu_row = (log_mu_row + (std_row[:, None] / target).clamp(0.7, 2.0).log()).clip(-0.3, 10.0)
        mu_col = log_mu_col.exp()
        mu_row = log_mu_row.exp()
        value = imbalance(m / mu_col / mu_row)
        if not bool(value <= best):
            break
        best, best_mu_row, best_mu_col = value, mu_row, mu_col

    return m / best_mu_col / best_mu_row, best_mu_row, best_mu_col


def _oracle_sinkhorn_batched(blocks: torch.Tensor, iters: int = 16, dtype=torch.float64):
    normalized = []
    row_scales = []
    col_scales = []
    for block in blocks:
        norm, row, col = _oracle_sinkhorn(block, iters, dtype=dtype)
        normalized.append(norm)
        row_scales.append(row)
        col_scales.append(col)
    return (
        torch.stack(normalized),
        torch.stack(row_scales),
        torch.stack(col_scales).unsqueeze(1),
    )


def _oracle_affine(normalized: torch.Tensor, row_scale: torch.Tensor, bits: int):
    """Independent affine fit using the project's zero-inclusive grid."""

    maxq = (1 << bits) - 1
    value = normalized.to(torch.float64)
    zero_like = torch.zeros_like(value)
    xmin = torch.minimum(value.amin(dim=2, keepdim=True), zero_like.amin(dim=2, keepdim=True))
    xmax = torch.maximum(value.amax(dim=2, keepdim=True), zero_like.amax(dim=2, keepdim=True))
    both_zero = (xmin == 0) & (xmax == 0)
    xmin = torch.where(both_zero, xmin - 1, xmin)
    xmax = torch.where(both_zero, xmax + 1, xmax)
    scale = (xmax - xmin) / maxq
    scale = torch.where(scale < _FLOOR, torch.full_like(scale, _FLOOR), scale)
    zero = torch.round(-xmin / scale)
    codes = torch.clamp(torch.round(value / scale + zero), 0, maxq)
    dequant = (codes - zero) * scale * row_scale.to(torch.float64)
    stored_scale = scale * row_scale.to(torch.float64)
    return dequant, stored_scale, zero


def _oracle_nf(
    normalized: torch.Tensor,
    row_scale: torch.Tensor,
    codebook,
):
    """Independent mean-shifted nearest-codebook fit for NF4/NF3."""

    levels = torch.tensor(codebook, dtype=torch.float64)
    value = normalized.to(torch.float64)
    row_scale = row_scale.to(torch.float64)
    absmax = value.abs().amax(dim=2, keepdim=True)
    safe_limit = torch.finfo(torch.float32).max / (4.0 * max(value.shape[2], 1))
    unit = torch.where(absmax > safe_limit, absmax, torch.ones_like(absmax))
    scaled = value / unit
    mean = scaled.mean(dim=2, keepdim=True)
    centered = scaled - mean
    step_floor = torch.maximum(
        (absmax / unit) * torch.finfo(torch.float32).eps,
        torch.tensor(_FLOOR, dtype=torch.float64) / (unit * row_scale),
    )
    step = torch.maximum(centered.abs().amax(dim=2, keepdim=True), step_floor)
    zero = -mean / step
    codes = (centered / step).unsqueeze(-1).sub(levels).abs().argmin(dim=-1)
    dequant = (levels[codes] - zero) * step * unit * row_scale
    return dequant, step * unit * row_scale, zero


def _make_linear(
    in_features=64,
    out_features=32,
    *,
    dtype=torch.bfloat16,
    device="cpu",
    bias=False,
):
    torch.manual_seed(1234)
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=dtype, device=device)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn(out_features, in_features, dtype=dtype, device=device) * 0.02
        )
        if bias:
            # Keep a wide bias: the epilogue must add it in FP32 before the
            # single rounding to the activation dtype.
            linear.bias = nn.Parameter(
                torch.randn(out_features, dtype=torch.float32, device=device) * 0.5
            )
    return linear


def _quantize_and_pack(
    *,
    in_features=64,
    out_features=32,
    group_size=32,
    bits=4,
    codebook="uniform",
    dtype=torch.bfloat16,
    device="cpu",
    kurtosis_threshold=5.0,
    tiling_mode="1d",
    bias=False,
):
    source = _make_linear(
        in_features, out_features, dtype=dtype, device=device, bias=bias
    )
    qcfg = SINQConfig(
        bits=bits,
        group_size=group_size,
        kurtosis_threshold=kurtosis_threshold,
        codebook=codebook,
        tiling_mode=tiling_mode,
    )
    task = SINQ(source, qcfg)
    replay, scales, zeros, g_idx, *_ = task.quantize()

    pack_source = nn.Linear(
        in_features,
        out_features,
        bias=bias,
        dtype=torch.float32 if codebook != "uniform" else dtype,
        device=device,
    )
    with torch.no_grad():
        pack_source.weight.copy_(getattr(task, "pack_weight", replay))
        if bias:
            pack_source.bias = nn.Parameter(source.bias.detach().clone())

    module = SinqLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=False,
        dtype=dtype,
        compile=False,
        codebook=codebook,
        tiling_mode=tiling_mode,
    ).to(device)
    module.pack(
        pack_source,
        scales,
        zeros,
        g_idx,
        s_extra=task.sinq_scale,
    )
    module.post_init()
    return source, task, module


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sinq_one_iteration_scores_its_proposed_update(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(1)
    weights = (
        torch.randn((32, 64))
        * torch.logspace(-0.5, 0.6, 64)
        * torch.logspace(-0.2, 0.4, 32).unsqueeze(1)
    )
    reference = weights.double()
    row_std, col_std = reference.std(1), reference.std(0)
    target = torch.minimum(row_std.min(), col_std.min()).clamp(1e-3, 1e3) + 1e-6
    row_factor = (row_std.clamp(1e-3, 1e3) / target).clamp(0.7, 2.0).log().clamp(-0.3, 10.0).exp()
    col_factor = (col_std.clamp(1e-3, 1e3) / target).clamp(0.7, 2.0).log().clamp(-0.3, 10.0).exp()
    candidate = reference / col_factor / row_factor.unsqueeze(1)
    original_std = torch.cat((row_std, col_std))
    candidate_std = torch.cat((candidate.std(0), candidate.std(1)))
    assert candidate_std.max() / candidate_std.min() < original_std.max() / original_std.min()

    linear = nn.Linear(64, 32, bias=False, device=device)
    with torch.no_grad():
        linear.weight.copy_(weights)
    task = SINQ(linear, SINQConfig(
        bits=4, group_size=64, kurtosis_threshold=None, sinkhorn_iters=1, offload=OffloadConfig(enabled=False),
    ))
    task.quantize()

    assert task.sinkhorn_stats["applied"]
    torch.testing.assert_close(task.sinq_scale.cpu().double(), col_factor, rtol=1e-6, atol=0)


def test_sinkhorn_matches_scalar_fp32_oracle():
    torch.manual_seed(17)
    blocks = torch.randn(4, 16, 32, dtype=torch.float32) * 0.03
    actual_norm, actual_row, actual_col = _sinkhorn_scales(blocks, 16)
    expected_norm, expected_row, expected_col = _oracle_sinkhorn_batched(
        blocks, 16, dtype=torch.float32
    )

    torch.testing.assert_close(
        actual_norm.double(), expected_norm.double(), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        actual_row.double(), expected_row.double(), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        actual_col.double(), expected_col.double(), rtol=1e-6, atol=1e-8
    )


def test_sinkhorn_walk_uses_unclipped_initial_imbalance():
    tile = 1e-4 * torch.tensor(
        [[1, -1, 2, -2], [5, -3, -4, -6], [25, -20, 20, -15], [10, 1, -10, -2]],
        dtype=torch.float32,
    )
    initial_std = torch.cat((tile.std(dim=1), tile.std(dim=0)))
    assert initial_std.min() < 1e-3 < initial_std.max()

    result = _sinkhorn_scales(tile.unsqueeze(0), 16)
    normalized, _, col_scale = result
    normalized_std = torch.cat((normalized[0].std(dim=1), normalized[0].std(dim=0)))
    assert normalized_std.max() / normalized_std.min() < initial_std.max() / initial_std.min()
    assert not torch.equal(col_scale, torch.ones_like(col_scale))

    expected = _oracle_sinkhorn_batched(tile.unsqueeze(0), dtype=torch.float32)
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-8)


def test_sinkhorn_degenerate_tiles_are_finite():
    blocks = torch.zeros(3, 8, 16, dtype=torch.float32)
    blocks[0, :, :] = 3.0
    blocks[1, :, :] = -2.0
    blocks[2, :, 0] = 1.0
    blocks[2, :, 1] = -1.0
    normalized, row_scale, col_scale = _sinkhorn_scales(blocks, 8)

    assert torch.isfinite(normalized).all()
    assert torch.isfinite(row_scale).all()
    assert torch.isfinite(col_scale).all()
    assert (row_scale > 0).all()
    assert (col_scale > 0).all()


def test_affine_fit_matches_fp64_oracle():
    torch.manual_seed(23)
    blocks = torch.randn(3, 16, 32, dtype=torch.float32) * 0.04
    normalized, row_scale, col_scale = _sinkhorn_scales(blocks, 16)
    expected_dequant, expected_scale, expected_zero = _oracle_affine(
        normalized, row_scale, bits=4
    )

    source = _make_linear(32, 16, dtype=torch.float32)
    task = SINQ(source, SINQConfig(bits=4, group_size=32))
    dequant, stored_scale, zero, actual_col = task._fit_tiles(
        blocks,
        apply=True,
        iters=16,
        weight_dtype=torch.float32,
    )

    torch.testing.assert_close(dequant.double(), expected_dequant, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(stored_scale.double(), expected_scale, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(zero.double(), expected_zero, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_col.double(), col_scale.double(), rtol=1e-6, atol=1e-8
    )


def test_sinq_codebooks_match_published_semantics():
    nf4 = torch.tensor(NF4_CODEBOOK, dtype=torch.float32)
    nf3 = torch.tensor(NF3_CODEBOOK, dtype=torch.float32)

    assert nf4.shape == (16,)
    assert nf3.shape == (8,)
    for levels in (nf4, nf3):
        assert torch.equal(levels, levels.sort().values)
        assert levels[0].item() == -1.0
        assert levels[-1].item() == 1.0
        assert bool((levels == 0).any())

    # Derive NF4 independently from the published asymmetric normal quantiles
    # (QLoRA's NormalFloat4 construction) instead of trusting the literal table.
    normal = torch.distributions.Normal(0.0, 1.0)
    offset = 0.9677083
    negative = normal.icdf(torch.linspace(offset, 0.5, 9)[:-1]).tolist()
    positive = (-normal.icdf(torch.linspace(offset, 0.5, 8)[:-1])).tolist()
    expected = torch.tensor(negative + [0.0] + positive, dtype=torch.float32)
    expected = (expected / expected.abs().max()).sort().values
    torch.testing.assert_close(nf4, expected, rtol=1e-6, atol=1e-7)

    assert normalize_sinq_codebook(" NF3 ") == "nf3"
    with pytest.raises(ValueError, match="codebook"):
        normalize_sinq_codebook("fp4")


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_fit_matches_fp64_oracle(codebook, bits):
    torch.manual_seed(29)
    blocks = torch.randn(3, 16, 32, dtype=torch.float32) * 0.04
    source = _make_linear(32, 16, dtype=torch.float32)
    task = SINQ(
        source,
        SINQConfig(bits=bits, group_size=32, codebook=codebook),
    )
    normalized, row_scale, _ = _sinkhorn_scales(blocks, 16)
    levels = NF4_CODEBOOK if codebook == "nf4" else NF3_CODEBOOK
    expected_dequant, expected_scale, expected_zero = _oracle_nf(
        normalized, row_scale, levels
    )
    dequant, stored_scale, zero, _ = task._fit_tiles(
        blocks,
        apply=True,
        iters=16,
        weight_dtype=torch.float32,
    )

    torch.testing.assert_close(
        dequant.double(), expected_dequant, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        stored_scale.double(), expected_scale, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(zero.double(), expected_zero, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("codebook", "bits", "max_abs_error"),
    [("nf4", 4, 2.0e-6), ("nf3", 3, 3.0e-6)],
)
def test_sinq_nf_small_tile_keeps_relative_step(codebook, bits, max_abs_error):
    values = torch.linspace(1e-5, 3e-5, 64, dtype=torch.float32).reshape(1, 1, 64)
    row_scale = torch.ones((1, 1), dtype=torch.float32)
    dequant, stored_scale, zero = SINQ._fit_codebook_tiles(
        None, values, row_scale, codebook
    )

    expected_step = (values - values.mean(dim=2, keepdim=True)).abs().amax()
    assert float(stored_scale.reshape(-1)[0]) == pytest.approx(
        float(expected_step), rel=1e-6
    )
    assert float(stored_scale.reshape(-1)[0]) < 1e-4
    assert float(zero.reshape(-1)[0]) == pytest.approx(-2.0, rel=1e-6)
    assert float((dequant - values).abs().max()) < max_abs_error


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
@pytest.mark.parametrize("value", [0.0, 1e-5, 1e-3, 3.0])
def test_sinq_nf_constant_tiles_keep_storable_step(codebook, bits, value):
    values = torch.full((1, 1, 64), value, dtype=torch.float32)
    row_scale = torch.ones((1, 1), dtype=torch.float32)
    dequant, stored_scale, zero = SINQ._fit_codebook_tiles(
        None, values, row_scale, codebook
    )

    for name, tensor in (
        ("dequant", dequant),
        ("stored_scale", stored_scale),
        ("zero", zero),
    ):
        assert torch.isfinite(tensor).all(), name
    torch.testing.assert_close(dequant, values, rtol=1e-7, atol=0)
    stored = stored_scale.to(torch.float16)
    assert torch.isfinite(stored).all()
    assert bool((stored > 0).all())


@pytest.mark.parametrize(
    ("codebook", "bits", "max_relative_error"),
    [("nf4", 4, 0.10), ("nf3", 3, 0.20)],
)
def test_sinq_nf_small_weight_layer_quantizes_and_packs(
    codebook, bits, max_relative_error
):
    torch.manual_seed(41)
    weight = torch.empty(32, 64, dtype=torch.float32).uniform_(1e-5, 3e-5)
    source = nn.Linear(64, 32, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight)
    task = SINQ(
        source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            kurtosis_threshold=None,
            offload=OffloadConfig(enabled=False),
        ),
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()
    relative_error = (replay - weight).abs().max() / weight.abs().max()
    assert float(relative_error) < max_relative_error

    pack_source = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        pack_source.weight.copy_(task.pack_weight)
    module = SinqLinear(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook=codebook,
    )
    module.pack(pack_source, scales, zeros, g_idx, s_extra=task.sinq_scale)
    module.post_init()

    x = torch.randn(3, 64, dtype=torch.bfloat16)
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.T.double(),
    ).to(x.dtype)
    torch.testing.assert_close(module(x), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
@pytest.mark.parametrize("layout", ["constant", "alternating"])
@pytest.mark.parametrize("magnitude", [1.0e35, 3.0e38])
def test_sinq_nf_fit_extreme_tiles_stay_finite(codebook, bits, layout, magnitude):
    source = _make_linear(64, 1, dtype=torch.float32)
    task = SINQ(
        source,
        SINQConfig(bits=bits, group_size=64, codebook=codebook),
    )
    blocks = torch.empty((1, 1, 64), dtype=torch.float32)
    if layout == "constant":
        blocks.fill_(magnitude)
    else:
        blocks[0, 0, 0::2] = magnitude
        blocks[0, 0, 1::2] = -magnitude

    dequant, stored_scale, zero, col_scale = task._fit_tiles(
        blocks,
        apply=False,
        iters=0,
        weight_dtype=torch.float32,
    )

    for name, value in (
        ("dequant", dequant),
        ("stored_scale", stored_scale),
        ("zero", zero),
        ("col_scale", col_scale),
    ):
        assert torch.isfinite(value).all(), name

    if layout == "constant":
        torch.testing.assert_close(
            dequant, torch.full_like(dequant, magnitude), rtol=1e-6, atol=0
        )
    else:
        assert bool((dequant > 0).any())
        assert bool((dequant < 0).any())
        torch.testing.assert_close(
            dequant.abs().amax(), torch.tensor(magnitude), rtol=1e-5, atol=0
        )


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_extreme_weight_quantize_is_finite_and_pack_rejects(codebook, bits):
    source = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.fill_(3.0e38)
    task = SINQ(
        source,
        SINQConfig(bits=bits, group_size=32, codebook=codebook),
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()
    for name, value in (
        ("replay", replay),
        ("scales", scales),
        ("zeros", zeros),
        ("sinq_scale", task.sinq_scale),
    ):
        assert torch.isfinite(value).all(), name

    pack_source = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        pack_source.weight.copy_(task.pack_weight)
    module = SinqLinear(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook=codebook,
    )
    # The quantizer no longer emits NaN, but this magnitude cannot be stored
    # in the checkpoint's FP16 scale layout. The packer must reject it
    # explicitly instead of writing a NaN scale.
    with pytest.raises(ValueError, match=r"source nonfinite=0"):
        module.pack(pack_source, scales, zeros, g_idx, s_extra=task.sinq_scale)


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_fit_rejects_unrepresentable_extreme_tile(codebook, bits):
    source = _make_linear(64, 1, dtype=torch.float32)
    task = SINQ(
        source,
        SINQConfig(bits=bits, group_size=64, codebook=codebook),
    )
    blocks = torch.full((1, 1, 64), 3.0e38)
    blocks[0, 0, -1] = -3.0e38

    with pytest.raises(ValueError, match="exceeds the FP32 storage range"):
        task._fit_tiles(
            blocks,
            apply=False,
            iters=0,
            weight_dtype=torch.float32,
        )


@pytest.mark.parametrize(
    "values",
    [
        torch.zeros(8, 32),
        torch.full((8, 32), 3.0),
        torch.full((8, 32), -3.0),
        torch.full((8, 32), 1e20),
        torch.full((8, 32), 1e-20),
    ],
)
def test_affine_fit_boundary_values_stay_finite(values):
    source = _make_linear(32, 8, dtype=torch.float32)
    task = SINQ(source, SINQConfig(bits=4, group_size=32))
    dequant, stored_scale, zero, col_scale = task._fit_tiles(
        values.unsqueeze(0),
        apply=False,
        iters=1,
        weight_dtype=torch.float32,
    )
    maxq = 15

    assert torch.isfinite(dequant).all()
    assert torch.isfinite(stored_scale).all()
    assert torch.isfinite(zero).all()
    assert torch.isfinite(col_scale).all()
    assert (zero >= 0).all() and (zero <= maxq).all()


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_weight_only_clones_convert_to_owned_fp32_once(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    source = torch.randn((29, 128), generator=torch.Generator().manual_seed(8964)).to(device, dtype=dtype)
    linear = nn.Linear(128, 29, device=device, dtype=dtype, bias=False)
    with torch.no_grad():
        linear.weight.copy_(source)
    for kind, config in ((RTN, RTNConfig(bits=4, group_size=64)), (SINQ, SINQConfig(bits=4, group_size=64))):
        quantizer = kind(linear, config)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
            owned = quantizer.clone_module()
        torch.testing.assert_close(owned, source.float(), rtol=0, atol=0)
        assert owned.data_ptr() != linear.weight.data_ptr()
        owned.zero_()
        torch.testing.assert_close(linear.weight, source, rtol=0, atol=0)
        conversions = sum(
            event.count for event in profile.key_averages(group_by_input_shape=True)
            if event.key == "aten::_to_copy" and event.input_shapes[0] == [29, 128]
        )
        assert conversions == 1


def test_kurtosis_gate_falls_back_to_rtn_exactly():
    linear = _make_linear(128, 64, dtype=torch.bfloat16)
    rtn = RTN(
        linear,
        RTNConfig(bits=4, group_size=32, sym=False, desc_act=False),
    )
    expected = rtn.quantize()

    task = SINQ(
        linear,
        SINQConfig(bits=4, group_size=32, kurtosis_threshold=0.001),
    )
    actual = task.quantize()

    assert task.sinkhorn_stats["applied"] is False
    for expected_tensor, actual_tensor in zip(expected[:4], actual[:4]):
        assert torch.equal(expected_tensor, actual_tensor)
    assert torch.equal(task.sinq_scale, torch.ones_like(task.sinq_scale))


def test_kurtosis_gate_is_invariant_to_weight_magnitude():
    linear = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.linspace(-0.08, 0.08, 32).reshape(4, 8))
        linear.weight[0, 0] = 1.0
    qcfg = SINQConfig(bits=4, group_size=8, offload=OffloadConfig(enabled=False))
    rtn_config = RTNConfig(bits=4, group_size=8, sym=False, offload=OffloadConfig(enabled=False))
    centered = linear.weight.detach().double() - linear.weight.detach().double().mean()
    expected_kurtosis = (centered.pow(4).mean() / centered.square().mean().square()).item()
    assert expected_kurtosis > qcfg.kurtosis_threshold

    for factor in (1.0, 2.0**-12):
        source = nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            source.weight.copy_(linear.weight * factor)
        task = SINQ(source, qcfg)
        actual = task.quantize()
        assert task.sinkhorn_stats["applied"] is False
        assert task.sinkhorn_stats["kurtosis"] == pytest.approx(expected_kurtosis, rel=1e-6)
        expected = RTN(source, rtn_config).quantize()
        for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


@pytest.mark.parametrize(
    "values",
    [
        torch.randn(4, 8, 16),
        torch.zeros(4, 8, 16),
        torch.full((4, 8, 16), -3.0),
        torch.cat(
            (
                torch.linspace(-0.1, 0.1, 64).reshape(1, 8, 8),
                torch.cat(
                    (
                        torch.full((1, 7, 8), 0.01),
                        torch.full((1, 1, 8), 10.0),
                    ),
                    dim=1,
                ),
            ),
            dim=2,
        ),
    ],
)
def test_kurtosis_tiles_match_scalar_kurtosis(values):
    expected = torch.tensor(
        [_kurtosis(tile) for tile in values], dtype=torch.float32
    )
    actual = _kurtosis_tiles(values)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def _mixed_tile_linear() -> nn.Linear:
    linear = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, :8].copy_(torch.linspace(-0.1, 0.1, 64).reshape(8, 8))
        # One heavy outlier makes the module-level kurtosis far above the
        # threshold while the other tile stays well below it.
        linear.weight[0, 8] = 10.0
    return linear


def test_group_gate_applies_only_low_kurtosis_tiles():
    linear = _mixed_tile_linear()
    common = {"bits": 4, "group_size": 8}

    module_task = SINQ(
        linear,
        SINQConfig(**common, kurtosis_threshold=5.0, gate_scope="module"),
    )
    module_out = module_task.quantize()
    assert module_task.sinkhorn_stats["applied"] is False
    assert module_task.sinkhorn_stats["applied_tiles"] == 0
    assert module_task.sinkhorn_stats["tiles"] == 2

    all_task = SINQ(
        linear,
        SINQConfig(**common, kurtosis_threshold=None, gate_scope="module"),
    )
    all_out = all_task.quantize()

    group_task = SINQ(
        linear,
        SINQConfig(**common, kurtosis_threshold=5.0, gate_scope="group"),
    )
    group_out = group_task.quantize()
    stats = group_task.sinkhorn_stats
    assert stats["gate_scope"] == "group"
    assert stats["applied"] is False
    assert stats["applied_tiles"] == 1
    assert stats["tiles"] == 2

    # The low-kurtosis first tile follows the fully normalized fit, while the
    # heavy-tailed second tile is bit-identical to the module-level RTN path.
    assert torch.equal(group_out[0][:, :8], all_out[0][:, :8])
    assert torch.equal(group_out[1][:, :1], all_out[1][:, :1])
    assert torch.equal(group_out[2][:, :1], all_out[2][:, :1])
    assert torch.equal(group_task.sinq_scale[:8], all_task.sinq_scale[:8])

    assert torch.equal(group_out[0][:, 8:], module_out[0][:, 8:])
    assert torch.equal(group_out[1][:, 1:], module_out[1][:, 1:])
    assert torch.equal(group_out[2][:, 1:], module_out[2][:, 1:])
    assert torch.equal(group_out[3], module_out[3])
    assert torch.equal(
        group_task.sinq_scale[8:], torch.ones_like(group_task.sinq_scale[8:])
    )


def test_group_gate_rejects_mismatched_tile_mask():
    linear = _mixed_tile_linear()
    task = SINQ(linear, SINQConfig(bits=4, group_size=8, gate_scope="group"))
    blocks = linear.weight.detach().reshape(8, 2, 8).permute(1, 0, 2)

    with pytest.raises(ValueError, match="one entry per tile"):
        task._fit_tiles(
            blocks,
            apply=torch.tensor([True]),
            iters=1,
            weight_dtype=torch.float32,
        )


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("mask", ((True, True, True), (False, False, False), (True, False, True)))
def test_group_gate_routes_tiles_with_one_mask_reduction(device, mask):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(8785)
    blocks = torch.randn((3, 8, 8), generator=generator).to(device)
    task = SINQ(nn.Linear(8, 8, bias=False, device=device), SINQConfig(bits=4, group_size=8))
    options = {"iters": 2, "weight_dtype": torch.float32}
    expected_parts = [task._fit_tiles(block.unsqueeze(0), apply=apply, **options) for block, apply in zip(blocks, mask)]
    tensor_mask = torch.tensor(mask, device=device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        actual = task._fit_tiles(blocks, apply=tensor_mask, **options)

    for result, parts in zip(actual, zip(*expected_parts), strict=True):
        torch.testing.assert_close(result, torch.cat(parts), rtol=0, atol=0)
    reductions = sum(
        event.count for event in profile.key_averages(group_by_input_shape=True)
        if event.key in ("aten::sum", "aten::all", "aten::any") and event.input_shapes[0] == [len(mask)]
    )
    assert reductions == 1


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize(("tiling_mode", "group"), (("1d", 64), ("2d", 64), ("2d", 512)))
def test_quantize_loss_folds_replay_in_bounded_panels(monkeypatch, device, tiling_mode, group):
    from gptqmodel.quantization import sinq

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weight = torch.randn((513, 129), generator=torch.Generator().manual_seed(8915)).bfloat16().to(device)
    linear = nn.Linear(129, 513, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    config = SINQConfig(bits=4, group_size=group, tiling_mode=tiling_mode, offload=OffloadConfig(enabled=False))
    task = SINQ(linear, config)
    original = sinq.apply_sinq_scale
    calls = []

    def record(replay, scale, rows):
        calls.append(replay.shape[0])
        return original(replay, scale, rows)

    monkeypatch.setattr(sinq, "apply_sinq_scale", record)
    replay, _, _, _, _, loss, _, _ = task.quantize()
    column_scales = task.sinq_scale
    if tiling_mode == "2d":
        row_scales = column_scales[torch.arange(weight.shape[0], device=device) // group]
        expected = (replay.float() * row_scales).bfloat16()
    else:
        expected = replay.float() * column_scales
    error = (weight.float() - expected).abs().mean().item()
    assert loss == f"sinq: {error:.7f}"
    assert sum(calls) == weight.shape[0]
    assert max(calls) <= 256


def test_group_gate_rescues_only_inside_gated_modules():
    linear = nn.Linear(32, 8, bias=False)
    base = torch.linspace(-0.1, 0.1, 64).reshape(8, 8)
    with torch.no_grad():
        linear.weight.zero_()
        for index in range(3):
            linear.weight[:, index * 8 : (index + 1) * 8].copy_(base)
        outlier_tile = base * 0.1
        outlier_tile[0, 0] = 0.2
        linear.weight[:, 24:32].copy_(outlier_tile)

    common = {"bits": 4, "group_size": 8, "kurtosis_threshold": 5.0}
    module_task = SINQ(linear, SINQConfig(**common, gate_scope="module"))
    module_out = module_task.quantize()
    assert module_task.sinkhorn_stats["applied"] is True

    # The module kurtosis passes, so the high-kurtosis fourth tile is not
    # gated: per-tile refinement only runs after the module gate fails.
    group_task = SINQ(linear, SINQConfig(**common, gate_scope="group"))
    group_out = group_task.quantize()
    assert group_task.sinkhorn_stats["applied"] is True
    assert group_task.sinkhorn_stats["applied_tiles"] == 4
    assert group_task.sinkhorn_stats["tiles"] == 4
    for actual, expected in zip(group_out[:4], module_out[:4]):
        assert torch.equal(actual, expected)


def test_sinq_quantizer_returns_gptq_shaped_tensors():
    linear = _make_linear(64, 32, dtype=torch.bfloat16)
    task = SINQ(linear, SINQConfig(bits=4, group_size=32))
    replay, scales, zeros, g_idx, duration, loss, damp, samples = task.quantize()

    assert replay.shape == linear.weight.shape
    assert replay.dtype == linear.weight.dtype
    assert scales.shape == (32, 2)
    assert zeros.shape == (32, 2)
    assert g_idx.shape == (64,)
    assert g_idx.dtype == torch.int32
    assert task.sinq_scale.shape == (64,)
    assert task.sinkhorn_stats["applied"] is True
    assert duration >= 0
    assert loss.startswith("sinq: ")
    assert damp == 0.0
    assert samples == 0
    assert torch.isfinite(replay).all()
    assert torch.isfinite(scales).all()
    assert torch.isfinite(zeros).all()
    assert torch.all(task.sinq_scale > 0)

    effective = replay.double() * task.sinq_scale.double().unsqueeze(0)
    error = (effective - linear.weight.detach().double()).abs().mean().item()
    assert error < 0.02
    assert float(loss.removeprefix("sinq: ")) == pytest.approx(error, abs=5e-8)


def test_sinq_2d_quantizer_places_per_tile_scales():
    linear = _make_linear(24, 40, dtype=torch.float32)
    task = SINQ(
        linear,
        SINQConfig(
            bits=4,
            group_size=16,
            tiling_mode="2d",
            kurtosis_threshold=None,
        ),
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()

    assert task.sinq_scale.shape == (3, 24)
    assert scales.shape == (40, 2)
    assert zeros.shape == (40, 2)
    assert g_idx.shape == (24,)
    assert task.sinkhorn_stats["tiling_mode"] == "2d"
    assert task.sinkhorn_stats["row_tiles"] == 3
    assert task.sinkhorn_stats["tiles"] == 6

    # Independent per-tile reference: each square tile must equal the scalar
    # tile fit that the 1D path already exercises, including partial edges.
    oracle = SINQ(
        linear,
        SINQConfig(
            bits=4,
            group_size=16,
            tiling_mode="2d",
            kurtosis_threshold=None,
        ),
    )
    for row_tile in range(3):
        row_start = row_tile * 16
        row_stop = min(row_start + 16, 40)
        for col_tile in range(2):
            col_start = col_tile * 16
            col_stop = min(col_start + 16, 24)
            block = linear.weight.detach()[
                row_start:row_stop, col_start:col_stop
            ].unsqueeze(0)
            dequant, stored_scale, zero, col_scale = oracle._fit_tiles(
                block.float(),
                apply=True,
                iters=16,
                weight_dtype=torch.float32,
            )
            torch.testing.assert_close(
                replay[row_start:row_stop, col_start:col_stop],
                dequant.squeeze(0),
                rtol=1e-6,
                atol=1e-7,
            )
            torch.testing.assert_close(
                scales[row_start:row_stop, col_tile],
                stored_scale.squeeze(0).squeeze(-1),
                rtol=1e-6,
                atol=1e-7,
            )
            torch.testing.assert_close(
                zeros[row_start:row_stop, col_tile],
                zero.squeeze(0).squeeze(-1),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                task.sinq_scale[row_tile, col_start:col_stop],
                col_scale.reshape(-1),
                rtol=1e-6,
                atol=1e-8,
            )


def test_sinq_2d_chunking_does_not_change_results(monkeypatch):
    linear = _make_linear(48, 40, dtype=torch.float32)
    qcfg = SINQConfig(
        bits=4,
        group_size=16,
        tiling_mode="2d",
        kurtosis_threshold=None,
    )
    expected = SINQ(linear, qcfg).quantize()

    monkeypatch.setattr(
        "gptqmodel.quantization.sinq._SINKHORN_CHUNK_ELEMENTS", 1
    )
    actual = SINQ(linear, qcfg).quantize()

    for expected_tensor, actual_tensor in zip(expected[:4], actual[:4]):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_sinq_2d_full_tiles_batch_across_output_row_blocks(monkeypatch):
    """A chunk spans several output-row tiles and still matches per-tile fits."""

    linear = _make_linear(80, 96, dtype=torch.float32)
    qcfg = SINQConfig(
        bits=4,
        group_size=16,
        tiling_mode="2d",
        kurtosis_threshold=None,
    )
    task = SINQ(linear, qcfg)
    batch_sizes = []
    fit_batch = task._fit_tile_batch

    def recording_fit(blocks, **kwargs):
        batch_sizes.append(int(blocks.shape[0]))
        return fit_batch(blocks, **kwargs)

    monkeypatch.setattr(task, "_fit_tile_batch", recording_fit)
    expected = task.quantize()

    # 96x80 at group 16 is a 6x5 grid of full tiles. The default chunk budget
    # fits the whole grid, so the old one-row-block-at-a-time loop is what the
    # assertion rules out; every tile is still fitted exactly once.
    assert max(batch_sizes) > 80 // 16
    assert sum(batch_sizes) == (96 // 16) * (80 // 16)

    monkeypatch.setattr("gptqmodel.quantization.sinq._SINKHORN_CHUNK_ELEMENTS", 1)
    actual = SINQ(linear, qcfg).quantize()
    for expected_tensor, actual_tensor in zip(expected[:4], actual[:4]):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


@pytest.mark.parametrize("activation_aware", [False, True])
def test_sinq_2d_partial_edges_respect_chunk_budget(monkeypatch, activation_aware):
    tile = 16
    budget = 2 * tile * tile
    width, height = 5 * tile + 15, 7 * tile + 13
    linear = _make_linear(width, height, dtype=torch.float32)
    qcfg = SINQConfig(bits=4, group_size=tile, tiling_mode="2d", kurtosis_threshold=None)
    awq_scale = torch.linspace(0.5, 2.0, width) if activation_aware else None

    monkeypatch.setattr("gptqmodel.quantization.sinq._SINKHORN_CHUNK_ELEMENTS", 1)
    oracle = SINQ(linear, qcfg, awq_scale=awq_scale)
    expected = oracle.quantize()

    monkeypatch.setattr("gptqmodel.quantization.sinq._SINKHORN_CHUNK_ELEMENTS", budget)
    task = SINQ(linear, qcfg, awq_scale=awq_scale)
    fit_batch = task._fit_tile_batch
    batches = []

    def recording_fit(blocks, **kwargs):
        storage_elements = blocks.untyped_storage().nbytes() // blocks.element_size()
        batches.append((blocks.shape, storage_elements))
        return fit_batch(blocks, **kwargs)

    monkeypatch.setattr(task, "_fit_tile_batch", recording_fit)
    actual = task.quantize()

    assert sum(shape[0] for shape, _ in batches) == 8 * 6
    assert any(shape == (2, tile, tile) for shape, _ in batches)
    # The partial row uses packed scratch. Each batch must materialize only
    # its own tiles, even when the complete edge is wider than the budget.
    row_edge_storage = [
        size for shape, size in batches if shape[1:] == (13, tile)
    ]
    assert len(row_edge_storage) > 1
    largest_fit = max(shape.numel() for shape, _ in batches)
    largest_row_copy = max(row_edge_storage)
    assert max(largest_fit, largest_row_copy) <= budget, (largest_fit, largest_row_copy)
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    torch.testing.assert_close(task.sinq_scale, oracle.sinq_scale, rtol=0, atol=0)
    assert task.sinkhorn_stats == oracle.sinkhorn_stats


def test_sinq_2d_releases_replay_scratch_before_next_fit(monkeypatch):
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq._SINKHORN_CHUNK_ELEMENTS", 2 * 16 * 16
    )
    linear = _make_linear(64, 32, dtype=torch.float32)
    task = SINQ(linear, SINQConfig(bits=4, group_size=16, tiling_mode="2d"))
    fit_batch = task._fit_tile_batch
    replay_refs = []

    def recording_fit(blocks, **kwargs):
        assert all(ref() is None for ref in replay_refs)
        result = fit_batch(blocks, **kwargs)
        replay_refs.append(weakref.ref(result[0]))
        return result

    monkeypatch.setattr(task, "_fit_tile_batch", recording_fit)
    task.quantize()
    assert len(replay_refs) == 4


@pytest.mark.parametrize(("codebook", "bits", "levels"), [("nf3", 3, 8), ("nf4", 4, 16)])
def test_sinq_2d_bounds_codebook_distance_workspace(monkeypatch, codebook, bits, levels):
    linear = _make_linear(64, 32, dtype=torch.float32)
    # A zero-mean row with unit peak makes the midpoint between zero and
    # the first positive level an exact distance tie. Its neighbors split.
    first_positive = NF3_CODEBOOK[4] if codebook == "nf3" else NF4_CODEBOOK[8]
    midpoint = torch.tensor(first_positive) / 2
    below = torch.nextafter(midpoint, torch.tensor(0.0))
    above = torch.nextafter(midpoint, torch.tensor(1.0))
    with torch.no_grad():
        linear.weight[0, :16].zero_()
        linear.weight[0, :6] = torch.stack((below, -below, midpoint, -midpoint, above, -above))
        linear.weight[0, 6:8] = torch.tensor([1.0, -1.0])
    config = SINQConfig(
        bits=bits, group_size=16, tiling_mode="2d", codebook=codebook,
        kurtosis_threshold=0.1, gate_scope="module",
    )
    oracle = SINQ(linear, config)
    expected = oracle.quantize()
    task = SINQ(linear, config)
    budget = 512
    # raising=False lets the test replay against the previous unbounded fit.
    monkeypatch.setattr("gptqmodel.quantization.sinq._CODEBOOK_CHUNK_ELEMENTS", budget, raising=False)

    class RecordDistances(TorchDispatchMode):
        def __init__(self):
            self.sizes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.argmin.default, torch.ops.aten.argmin.out):
                distances = args[0]
                if distances.shape[-1] == levels:
                    self.sizes.append(distances.numel())
            return func(*args, **(kwargs or {}))

    with RecordDistances() as distances:
        actual = task.quantize()

    assert sum(distances.sizes) == linear.weight.numel() * levels
    assert max(distances.sizes) <= budget
    assert task.sinkhorn_stats["applied_tiles"] == 0
    torch.testing.assert_close(
        actual[0][0, [0, 2, 4]], torch.tensor([0.0, 0.0, first_positive]),
        rtol=0, atol=0,
    )
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    torch.testing.assert_close(task.sinq_scale, oracle.sinq_scale, rtol=0, atol=0)


def test_sinq_2d_group_gate_applies_only_low_kurtosis_tiles():
    linear = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        linear.weight.zero_()
        base = torch.linspace(-0.1, 0.1, 64).reshape(8, 8)
        linear.weight[:8, :8].copy_(base)
        linear.weight[:8, 8:].copy_(base * 0.1)
        linear.weight[0, 8] = 10.0
        linear.weight[8:, :8].copy_(base * 0.5)
        linear.weight[8:, 8:].copy_(base * 0.2)

    common = {"bits": 4, "group_size": 8, "tiling_mode": "2d"}
    module_task = SINQ(
        linear, SINQConfig(**common, kurtosis_threshold=5.0, gate_scope="module")
    )
    module_out = module_task.quantize()
    assert module_task.sinkhorn_stats["applied"] is False
    assert module_task.sinkhorn_stats["applied_tiles"] == 0
    assert module_task.sinkhorn_stats["tiles"] == 4

    all_task = SINQ(
        linear, SINQConfig(**common, kurtosis_threshold=None, gate_scope="module")
    )
    all_out = all_task.quantize()

    group_task = SINQ(
        linear, SINQConfig(**common, kurtosis_threshold=5.0, gate_scope="group")
    )
    group_out = group_task.quantize()
    stats = group_task.sinkhorn_stats
    assert stats["gate_scope"] == "group"
    assert stats["applied"] is False
    assert stats["applied_tiles"] == 3
    assert stats["tiles"] == 4

    # The heavy top-right tile is gated and must stay bit-identical to the
    # module-level RTN path, including a unit column scale.
    assert torch.equal(group_out[0][:8, 8:], module_out[0][:8, 8:])
    assert torch.equal(group_out[1][:8, 1:], module_out[1][:8, 1:])
    assert torch.equal(group_out[2][:8, 1:], module_out[2][:8, 1:])
    assert torch.equal(
        group_task.sinq_scale[0, 8:],
        torch.ones_like(group_task.sinq_scale[0, 8:]),
    )

    # The low-kurtosis tiles follow the fully normalized fit.
    assert torch.equal(group_out[0][:8, :8], all_out[0][:8, :8])
    assert torch.equal(group_out[1][:8, :1], all_out[1][:8, :1])
    assert torch.equal(group_out[2][:8, :1], all_out[2][:8, :1])
    assert torch.equal(group_task.sinq_scale[0, :8], all_task.sinq_scale[0, :8])
    assert torch.equal(group_out[0][8:, :8], all_out[0][8:, :8])
    assert torch.equal(group_out[0][8:, 8:], all_out[0][8:, 8:])
    assert torch.equal(group_out[1][8:, 0], all_out[1][8:, 0])
    assert torch.equal(group_out[1][8:, 1], all_out[1][8:, 1])
    assert torch.equal(group_out[2][8:, 0], all_out[2][8:, 0])
    assert torch.equal(group_out[2][8:, 1], all_out[2][8:, 1])
    assert torch.equal(group_task.sinq_scale[1, :8], all_task.sinq_scale[1, :8])
    assert torch.equal(group_task.sinq_scale[1, 8:], all_task.sinq_scale[1, 8:])


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size"),
    [
        (24, 40, 16),
        (33, 33, 16),
        (10, 8, 8),
        (8, 33, 8),
        (64, 32, 32),
        (32, 33, -1),
    ],
)
def test_sinq_2d_pack_and_forward_match_effective_weight(
    in_features, out_features, group_size
):
    _, task, module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        tiling_mode="2d",
    )
    tile = module.sinq_tile_rows
    assert task.sinq_scale.shape == (
        (out_features + tile - 1) // tile,
        in_features,
    )
    assert module.sinq_scale.shape == task.sinq_scale.shape

    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expanded = raw_weight.double().clone()
    expanded32 = raw_weight.clone()
    for row_tile in range(module.sinq_scale.shape[0]):
        start = row_tile * tile
        stop = min(start + tile, out_features)
        expanded[:, start:stop] *= module.sinq_scale[row_tile].double().unsqueeze(-1)
        expanded32[:, start:stop] *= module.sinq_scale[row_tile].float().unsqueeze(-1)

    x = torch.randn(3, in_features, dtype=torch.bfloat16)
    expected = F.linear(x.double(), expanded.T).to(x.dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype
    torch.testing.assert_close(module.effective_weight(), expanded32, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("out_features", "tile_rows"),
    [(64, 16), (70, 16), (64, 24), (70, 24)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sinq_apply_scale_2d_matches_per_tile_reference(out_features, tile_rows, dtype):
    """The vectorized 2D fold is exact for complete and partial row tiles."""

    replay = torch.randn(out_features, 24, dtype=dtype)
    scale = torch.rand(
        (out_features + tile_rows - 1) // tile_rows, 24, dtype=torch.float32
    ) + 0.5
    expected = torch.empty_like(replay)
    for row_tile in range(scale.shape[0]):
        start = row_tile * tile_rows
        stop = min(start + tile_rows, out_features)
        expected[start:stop] = replay[start:stop] * scale[row_tile]

    actual = apply_sinq_scale(replay, scale, tile_rows)

    assert actual.dtype == replay.dtype
    if dtype is torch.float32:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sinq_apply_scale_partial_tile_does_not_expand_scales(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    replay = (torch.arange(257 * 64, device=device).reshape(257, 64) % 71 - 35).to(torch.bfloat16)
    scale = torch.linspace(0.25, 1.75, 5 * 64, device=device).reshape(5, 64)
    expected = torch.vstack(
        [(replay[start : start + 64].float() * scale[start // 64]).bfloat16()
         for start in range(0, len(replay), 64)]
    )

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = apply_sinq_scale(replay, scale, 64)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "aten::repeat_interleave" not in {event.key for event in profile.key_averages()}


@pytest.mark.parametrize(
    ("start", "stop"),
    [(0, 8), (3, 19), (3, 40), (7, 9), (16, 40), (0, 40)],
)
def test_sinq_apply_column_scale_2d_matches_per_block_reference(start, stop):
    """A decoded column tile crosses one, two or many output-row blocks."""

    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=8,
        out_features=40,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        tiling_mode="2d",
    )
    module.sinq_scale = (
        torch.arange(1, 6, dtype=torch.float32).reshape(5, 1).repeat(1, 8) + 0.5
    )
    weight = torch.randn(8, stop - start)
    expected = weight.clone()
    pos = start
    while pos < stop:
        block = pos // 8
        end = min((block + 1) * 8, stop)
        expected[:, pos - start : end - start] *= module.sinq_scale[block].unsqueeze(-1)
        pos = end

    actual = module._apply_column_scale(weight.clone(), start, stop)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sinq_2d_post_init_rejects_mismatched_scale_layout():
    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=8,
        out_features=16,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        tiling_mode="2d",
    )
    module.sinq_scale = torch.ones(8)
    with pytest.raises(ValueError, match="must be 2D"):
        module.post_init()

    module.sinq_scale = torch.ones(2, 8)
    module.tiling_mode = "1d"
    with pytest.raises(ValueError, match="must be 1D"):
        module.post_init()


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_2d_codebook_pack_and_forward_match_effective_weight(codebook, bits):
    in_features, out_features, group_size = 32, 64, 16
    _, task, module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bits=bits,
        codebook=codebook,
        tiling_mode="2d",
    )
    tile = module.sinq_tile_rows
    assert module.codebook == codebook
    assert task.sinq_scale.shape == (
        (out_features + tile - 1) // tile,
        in_features,
    )
    assert module.sinq_scale.shape == task.sinq_scale.shape

    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expanded = raw_weight.double().clone()
    for row_tile in range(module.sinq_scale.shape[0]):
        start = row_tile * tile
        stop = min(start + tile, out_features)
        expanded[:, start:stop] *= module.sinq_scale[row_tile].double().unsqueeze(-1)

    x = torch.randn(3, in_features, dtype=torch.bfloat16)
    expected = F.linear(x.double(), expanded.T).to(x.dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype


def _dense_wide_reference(module, x):
    """The pre-fix dense path: full-layer decode, wide reduction, one rounding."""

    from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias

    return linear_wide_bias(
        x,
        module.effective_weight().T.to(device=x.device),
        module.bias,
    ).reshape(x.shape[:-1] + (module.out_features,))


@pytest.mark.parametrize(
    ("codebook", "bits", "tiling_mode", "bias", "in_features", "out_features"),
    [
        ("uniform", 4, "2d", False, 40, 33),
        ("uniform", 4, "2d", True, 40, 33),
        ("nf4", 4, "2d", False, 40, 33),
        # 3-bit packing needs both axes 32-aligned.
        ("nf3", 3, "2d", False, 64, 64),
        ("nf4", 4, "1d", False, 40, 33),
        ("nf3", 3, "1d", True, 64, 64),
    ],
)
def test_sinq_tiled_forward_matches_dense_wide_path(
    codebook, bits, tiling_mode, bias, in_features, out_features
):
    """The tiled decode must reproduce the previous full-layer wide reduction."""

    # One activation dtype per module: compare the wide and narrow runs on
    # separately packed copies of the same layer.
    _, _, wide_module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=8,
        bits=bits,
        codebook=codebook,
        tiling_mode=tiling_mode,
        bias=bias,
    )
    _, _, narrow_module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=8,
        bits=bits,
        codebook=codebook,
        tiling_mode=tiling_mode,
        bias=bias,
    )

    # Force narrow tiles so the parity run crosses 2D row-block boundaries and
    # ends on a partial tile.
    for module in (wide_module, narrow_module):
        module.DECODE_TILE_VALUES = 7 * module.in_features

    torch.manual_seed(7)
    x = torch.randn(2, 5, in_features, dtype=torch.float32)
    expected = _dense_wide_reference(wide_module, x)
    torch.testing.assert_close(wide_module(x), expected, rtol=1e-5, atol=1e-5)

    narrow = x.to(torch.bfloat16)
    narrow_expected = _dense_wide_reference(narrow_module, narrow)
    actual = narrow_module(narrow)
    assert actual.dtype == narrow.dtype
    torch.testing.assert_close(actual, narrow_expected, rtol=2e-2, atol=2e-2)


def test_sinq_tiled_forward_decodes_bounded_columns():
    """The forward decodes tiles instead of rebuilding the full-layer weight."""

    _, _, module = _quantize_and_pack(
        in_features=32,
        out_features=37,
        group_size=16,
        bits=4,
        tiling_mode="2d",
    )
    torch.manual_seed(11)
    x = torch.randn(3, 32, dtype=torch.float32)
    expected = _dense_wide_reference(module, x)

    module.DECODE_TILE_VALUES = 3 * module.in_features
    seen = []
    unpack = module._unpack_weight_codes

    def record(columns=None):
        seen.append(columns)
        return unpack(columns=columns)

    def fail(*_args, **_kwargs):
        raise AssertionError("the tiled forward must not build the full-layer weight")

    module._unpack_weight_codes = record
    module.effective_weight = fail
    module.dequantize_weight = fail

    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert seen
    assert all(value is not None for value in seen)
    widths = [stop - start for start, stop in seen]
    assert max(widths) <= 3
    assert sum(widths) == module.out_features
    covered = []
    for start, stop in seen:
        covered.extend(range(start, stop))
    assert covered == list(range(module.out_features))


def test_sinq_tiled_forward_tracks_input_gradient():
    _, _, module = _quantize_and_pack(
        in_features=32,
        out_features=33,
        group_size=8,
        bits=4,
        tiling_mode="2d",
    )
    torch.manual_seed(19)
    x = torch.randn(2, 32, dtype=torch.float32, requires_grad=True)
    module(x).sum().backward()
    actual = x.grad

    reference_x = x.detach().clone().requires_grad_(True)
    _dense_wide_reference(module, reference_x).sum().backward()
    assert actual is not None
    torch.testing.assert_close(actual, reference_x.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("codebook", "in_features"), [("uniform", 32), ("nf4", 40)])
def test_sinq_tiled_forward_tracks_sinq_scale_gradient(codebook, in_features):
    """Three or more 2D row tiles must not mutate a view saved for autograd."""

    _, _, module = _quantize_and_pack(
        in_features=in_features,
        out_features=33,
        group_size=8,
        bits=4,
        codebook=codebook,
        tiling_mode="2d",
    )
    module.sinq_scale.requires_grad_(True)
    torch.manual_seed(19)
    x = torch.randn(2, in_features, dtype=torch.float32)
    module(x).sum().backward()
    actual = module.sinq_scale.grad
    assert actual is not None

    module.sinq_scale.grad = None
    _dense_wide_reference(module, x).sum().backward()
    assert module.sinq_scale.grad is not None
    torch.testing.assert_close(actual, module.sinq_scale.grad, rtol=1e-5, atol=1e-5)


def test_sinq_tiled_forward_keeps_wide_precision_for_fp64_input():
    _, _, module = _quantize_and_pack(
        in_features=32,
        out_features=33,
        group_size=8,
        bits=4,
        codebook="nf4",
        tiling_mode="2d",
    )
    torch.manual_seed(13)
    x = torch.randn(2, 32, dtype=torch.float64)
    expected = _dense_wide_reference(module, x)
    actual = module(x)
    assert actual.dtype is torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-9)


def test_sinq_2d_conv1d_pack_and_forward_match_effective_weight():
    from transformers import Conv1D

    torch.manual_seed(1234)
    # ``Conv1D(nf=out_features, nx=in_features)`` stores ``[in, out]``.
    source = Conv1D(nf=20, nx=8)
    with torch.no_grad():
        source.weight.copy_(torch.randn(8, 20) * 0.02)
        source.bias.zero_()

    task = SINQ(
        source,
        SINQConfig(
            bits=4,
            group_size=8,
            tiling_mode="2d",
            kurtosis_threshold=None,
        ),
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()
    assert task.sinq_scale.shape == (3, 8)

    pack_source = Conv1D(nf=20, nx=8)
    with torch.no_grad():
        pack_source.weight.copy_(replay)
        pack_source.bias.copy_(source.bias)
    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=8,
        out_features=20,
        bias=True,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        tiling_mode="2d",
    )
    module.pack(pack_source, scales, zeros, g_idx, s_extra=task.sinq_scale)
    module.post_init()

    x = torch.randn(3, 8, dtype=torch.bfloat16)
    expected = F.linear(
        x.float(), module.effective_weight().T, module.bias.float()
    ).to(x.dtype)
    torch.testing.assert_close(module(x), expected, rtol=2e-3, atol=2e-3)


def test_sinq_pack_and_forward_match_effective_weight():
    source, task, module = _quantize_and_pack()

    assert isinstance(module, SinqLinear)
    assert module.sinq_scale.shape == (64,)
    assert module.checkpoint_required_buffers() == (
        "qweight",
        "scales",
        "qzeros",
        "sinq_scale",
    )
    state = module.state_dict()
    assert {"qweight", "qzeros", "scales", "g_idx", "sinq_scale"} <= set(state)

    x = torch.randn(3, 64, dtype=torch.bfloat16)
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(x.double() * module.sinq_scale.double(), raw_weight.T.double()).to(x.dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype

    # The effective weight folds the scales into the decoded weight in FP32.
    torch.testing.assert_close(
        module.effective_weight(),
        raw_weight * module.sinq_scale.unsqueeze(-1),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_pack_recovers_exact_codes_and_forwards(codebook, bits):
    source, task, module = _quantize_and_pack(bits=bits, codebook=codebook)

    assert module.codebook == codebook
    assert module.checkpoint_required_buffers() == (
        "qweight",
        "scales",
        "qzeros",
        "sinq_scale",
        "sinq_zero",
    )
    state = module.state_dict()
    assert {"qweight", "qzeros", "scales", "g_idx", "sinq_scale", "sinq_zero"} <= set(
        state
    )
    assert state["sinq_zero"].dtype is torch.float32

    levels = torch.tensor(
        NF4_CODEBOOK if codebook == "nf4" else NF3_CODEBOOK,
        dtype=torch.float32,
    )
    replay, q_scales, q_zeros, g_idx, *_ = task.quantize()
    del replay
    normalized = (
        task.pack_weight / q_scales[:, g_idx.long()]
        + q_zeros[:, g_idx.long()]
    )
    expected_codes = (
        normalized.unsqueeze(-1).sub(levels).abs().argmin(dim=-1).to(torch.int32)
    )
    actual_codes = module._unpack_weight_codes().T.to(torch.int32)
    torch.testing.assert_close(actual_codes, expected_codes, rtol=0, atol=0)

    x = torch.randn(3, 64, dtype=torch.bfloat16)
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.T.double(),
    ).to(x.dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype


@pytest.mark.parametrize(
    ("codebook", "bits", "out_features", "in_features"),
    [("nf3", 3, 32, 64), ("nf4", 4, 32, 64), ("nf4", 4, 24, 40)],
)
def test_sinq_codebook_pack_does_not_advance_rng(codebook, bits, out_features, in_features):
    group_size = 8
    source = torch.nn.Linear(in_features, out_features, dtype=torch.float32)
    with torch.no_grad():
        source.bias.copy_(1 + torch.arange(out_features) * 2.0**-17)
    module = SinqLinear(
        bits=bits, group_size=group_size, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        register_buffers=False, codebook=codebook,
    )
    max_code = (1 << bits) - 1
    codes = (torch.arange(out_features * in_features).reshape(out_features, in_features) & max_code).byte()
    scales = torch.ones(out_features, in_features // group_size)
    zeros = torch.zeros_like(scales)
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size

    rng = torch.random.get_rng_state()
    module.pack(source, scales, zeros, g_idx, s_extra=torch.ones(in_features), codes=codes)
    assert torch.equal(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(module.bias, source.bias, rtol=0, atol=0)

    # Reassemble the LSB-first stream independently, including 3-bit
    # indices that straddle packed words.
    for packed, expected in zip(module.qweight.T.tolist(), codes.tolist(), strict=True):
        stream = sum((word & 0xFFFFFFFF) << (i * 32) for i, word in enumerate(packed))
        assert [(stream >> (i * bits)) & max_code for i in range(in_features)] == expected


def test_sinq_nf4_pack_handles_non_32_aligned_widths():
    """NF4 uses the legacy packer for shapes the shared packer rejects."""

    _, task, module = _quantize_and_pack(
        in_features=40,
        out_features=24,
        group_size=8,
        bits=4,
        codebook="nf4",
    )
    assert module.sinq_zero.shape == (5, 24)

    levels = torch.tensor(NF4_CODEBOOK, dtype=torch.float32)
    _, q_scales, q_zeros, g_idx, *_ = task.quantize()
    normalized = (
        task.pack_weight / q_scales[:, g_idx.long()]
        + q_zeros[:, g_idx.long()]
    )
    expected_codes = (
        normalized.unsqueeze(-1).sub(levels).abs().argmin(dim=-1).to(torch.int32)
    )
    actual_codes = module._unpack_weight_codes()[:40].T.to(torch.int32)
    torch.testing.assert_close(actual_codes, expected_codes, rtol=0, atol=0)

    x = torch.randn(2, 40, dtype=torch.bfloat16)
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.T.double(),
    ).to(x.dtype)
    torch.testing.assert_close(module(x), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_hf_pack_layer_matches_pack(codebook, bits):
    source, task, module = _quantize_and_pack(bits=bits, codebook=codebook)
    replay, scales, zeros, g_idx, *_ = task.quantize()
    del replay

    target = SinqLinear(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook=codebook,
    )
    pack_source = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        pack_source.weight.copy_(task.pack_weight)
    hf_pack_layer(
        target,
        pack_source,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        scales_extra=task.sinq_scale,
        checkpoint_format=FORMAT.SINQ,
    )
    target.post_init()

    for key in ("qweight", "qzeros", "scales", "g_idx", "sinq_scale", "sinq_zero"):
        torch.testing.assert_close(
            getattr(target, key), getattr(module, key), rtol=0, atol=0
        )
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(target(x), module(x), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_sinq_all_advertised_bits_pack_and_forward(bits):
    _, _, module = _quantize_and_pack(bits=bits)
    x = torch.randn(3, 64, dtype=torch.bfloat16)

    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(x.double() * module.sinq_scale.double(), raw_weight.T.double()).to(x.dtype)
    actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size"),
    [
        (64, 33, 32),
        (33, 32, 32),
        (96, 32, 64),
        (33, 33, -1),
        (33, 32, -1),
    ],
)
def test_sinq_pack_handles_non_32_aligned_widths(
    in_features, out_features, group_size
):
    _, _, module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    x = torch.randn(3, in_features, dtype=torch.bfloat16)

    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(x.double() * module.sinq_scale.double(), raw_weight.T.double()).to(x.dtype)
    actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.shape == (3, out_features)


def test_sinq_3bit_rejects_non_32_aligned_layout():
    with pytest.raises(NotImplementedError, match="out_features"):
        _quantize_and_pack(in_features=64, out_features=33, group_size=32, bits=3)

    with pytest.raises(NotImplementedError, match="in_features"):
        _quantize_and_pack(in_features=33, out_features=32, group_size=-1, bits=3)


def test_sinq_pack_rejects_missing_or_invalid_scale():
    source, task, module = _quantize_and_pack()
    replay, scales, zeros, g_idx, *_ = task.quantize()
    with pytest.raises(ValueError, match="s_extra"):
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
        )

    with pytest.raises(ValueError, match="finite and positive"):
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
            s_extra=torch.zeros(64),
        )

    source_2d = _make_linear(8, 16)
    module_2d = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=8,
        out_features=16,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        tiling_mode="2d",
    )
    with pytest.raises(ValueError, match="2D tiling"):
        module_2d.pack(
            source_2d,
            torch.ones(16, 1),
            torch.full((16, 1), 8.0),
            torch.zeros(8, dtype=torch.int32),
            s_extra=torch.ones(8),
        )


def test_sinq_pack_none_g_idx_normalizes_raw_per_channel_sentinel():
    source = _make_linear(64, 32)
    task = SINQ(source, SINQConfig(bits=4, group_size=-1, kurtosis_threshold=None))
    _, scales, zeros, *_ = task.quantize()

    def pack(g_idx, *, raw_sentinel):
        module = SinqLinear(
            bits=4,
            group_size=-1,
            desc_act=False,
            sym=False,
            in_features=64,
            out_features=32,
            bias=False,
            register_buffers=False,
            dtype=torch.bfloat16,
            compile=False,
        )
        if raw_sentinel:
            # The base constructor normalizes -1 to in_features. Restore the
            # raw sentinel to exercise `pack`'s own normalization.
            module.group_size = -1
        module.pack(source, scales, zeros, g_idx, s_extra=task.sinq_scale)
        module.eval()
        module.post_init()
        return module

    implicit = pack(None, raw_sentinel=True)
    public = pack(None, raw_sentinel=False)
    explicit = pack(torch.zeros(64, dtype=torch.int32), raw_sentinel=False)

    assert implicit.group_size == 64
    assert implicit.requested_group_size == -1
    assert public.group_size == 64
    assert torch.equal(implicit.g_idx, torch.zeros(64, dtype=torch.int32))
    assert torch.equal(public.g_idx, explicit.g_idx)
    for key in ("qweight", "qzeros", "scales", "g_idx", "sinq_scale"):
        torch.testing.assert_close(
            getattr(implicit, key), getattr(explicit, key), rtol=0, atol=0
        )
        torch.testing.assert_close(
            getattr(public, key), getattr(explicit, key), rtol=0, atol=0
        )
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(implicit(x), explicit(x), rtol=0, atol=0)
    torch.testing.assert_close(public(x), explicit(x), rtol=0, atol=0)


def _pack_known_sinq_weight(weight, bias, column_scale, *, dtype=torch.float16, hf_pack=False):
    out_features, in_features = weight.shape
    source = nn.Linear(in_features, out_features, bias=bias is not None, dtype=weight.dtype)
    with torch.no_grad():
        source.weight.copy_(weight)
        if bias is not None:
            source.bias.copy_(bias)
    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        register_buffers=False,
        dtype=dtype,
        compile=False,
    )
    row_step = weight.abs().max().float() / 4
    scales = row_step.expand(out_features, 1)
    zeros = torch.full((out_features, 1), 8.0)
    g_idx = torch.zeros(in_features, dtype=torch.int32)
    if hf_pack:
        kwargs = {"scales": scales, "zeros": zeros, "scales_extra": column_scale}
        with pytest.raises(ValueError, match="SINQ checkpoint format"):
            hf_pack_layer(module, source, checkpoint_format=FORMAT.GPTQ, **kwargs)
        hf_pack_layer(module, source, **kwargs)
    else:
        module.pack(source, scales, zeros, g_idx, s_extra=column_scale)
    module.eval()
    module.post_init()
    return module


@pytest.mark.parametrize(
    ("dtype", "value", "raw_weight", "bias"),
    [
        (torch.float16, 40000.0, 0.5, -32000.0),
        (torch.bfloat16, torch.finfo(torch.bfloat16).max, 2.0**-12, 0.0),
    ],
)
def test_sinq_forward_widens_column_scaling_and_bias(dtype, value, raw_weight, bias):
    weight = torch.zeros(3, 8, dtype=torch.float32)
    weight[:, 0] = raw_weight
    bias = torch.full((3,), bias, dtype=torch.float32)
    column_scale = torch.ones(8)
    column_scale[0] = 2.0
    module = _pack_known_sinq_weight(weight, bias, column_scale, dtype=dtype)
    x = torch.zeros(2, 8, dtype=dtype)
    x[:, 0] = value
    x[1, 0] /= 2
    expected = F.linear(x.double(), weight.double() * column_scale.double(), bias.double()).to(dtype)
    assert torch.isinf((x * column_scale.to(dtype))[0, 0])
    assert torch.isfinite(expected).all()

    for autocast in (False, True):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=autocast):
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(module.bias, bias, rtol=0, atol=0)
    assert not any(tensor.shape == weight.T.shape for tensor in module.list_buffers())


def test_sinq_scaled_decode_range_gate_rejects_activation_overflow():
    weight = torch.full((3, 8), 0.5, dtype=torch.float16)
    column_scale = torch.ones(8)
    column_scale[0] = 200_000.0
    module = _pack_known_sinq_weight(weight, None, column_scale, dtype=torch.float16)

    # The unscaled decode fits FP16, but the Sinkhorn column multiplier pushes
    # the effective weight past the dtype's finite range. The fused/streaming
    # gates must reject that tile and keep the wide dense reduction.
    assert module._decoded_weight_fits(torch.float32)
    assert not module._decoded_weight_fits(torch.float16)


@pytest.mark.parametrize(
    ("factor", "fits"),
    [
        (0.25, False),
        (0.5, False),
        (0.5 + 2.0**-24, False),
        (1.0, False),
        (512 - 2.0**-15, False),
        (512.0, True),
    ],
)
def test_sinq_batch_path_at_fp16_scaled_weight_floor(factor, fits):
    """Cover half the smallest subnormal and the conservative dispatch floor."""

    in_features = out_features = 2048
    group_size = 128
    stored_scale = 2.0**-24
    source = nn.Linear(
        in_features, out_features, bias=False, dtype=torch.float32
    )
    with torch.no_grad():
        source.weight.fill_(stored_scale)
    scales = torch.full(
        (out_features, in_features // group_size), stored_scale
    )
    zeros = torch.full(
        (out_features, in_features // group_size), 8, dtype=torch.int32
    )
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    column_scale = torch.full((in_features,), factor)
    module = SinqLinear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        register_buffers=False,
        dtype=torch.float16,
        compile=False,
    )
    hf_pack_layer(
        module,
        source,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        scales_extra=column_scale,
    )
    module.eval()
    module.post_init()

    # 2**-25 is the round-to-zero boundary. The range gate uses 2**-15
    # to also limit the relative error when rounding a nonzero subnormal.
    assert module._scaled_decode_fits(torch.float32)
    assert module._decoded_weight_fits(torch.float16) is fits

    row = torch.full((1, in_features), 512, dtype=torch.float16)
    expected_value = (source.weight[0, :].double() * factor).sum() * 512
    expected = torch.full(
        (1, out_features), expected_value.item(), dtype=torch.float16
    )
    for batch in (1, 2, 8):
        actual = module(row.repeat(batch, 1))
        torch.testing.assert_close(
            actual, expected.expand(batch, out_features), rtol=0, atol=0
        )


@pytest.mark.parametrize("streaming", [False, True], ids=["dense", "streaming-tile"])
@pytest.mark.parametrize(
    ("affine_weight", "factor"),
    [
        pytest.param(2.0**-22, 2.0**16, id="column-overflow"),
        pytest.param(2.0**13, 2.0**-26, id="column-underflow"),
    ],
)
def test_sinq_folds_column_scale_before_fp16_cast(affine_weight, factor, streaming):
    weight = torch.zeros(3, 8)
    weight[:, 0] = affine_weight
    column_scale = torch.full((8,), factor)
    module = _pack_known_sinq_weight(weight, None, column_scale)
    x = torch.eye(8, dtype=torch.float16)
    expected = F.linear(x.double(), weight.double() * column_scale.double()).half()

    assert module._decoded_weight_fits(x.dtype)
    if streaming:
        tile = torch.empty_like(expected)
        module._stream_dequantize_tile(
            tile, module._stream_decode_qzeros(), module._stream_g_idx_long(),
            0, module.out_features, x.dtype, input_scale=module.sinq_scale,
        )
        actual = tile
    else:
        actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("affine_weight", "factor", "activation"),
    [
        pytest.param(16.0, 2.0**126, 2.0**-10, id="folded-overflow"),
        pytest.param(2.0**-22, 2.0**-128, 2.0**40, id="folded-underflow"),
    ],
)
def test_sinq_dense_fallback_keeps_folded_weight_outside_fp32_range(
    affine_weight, factor, activation
):
    weight = torch.zeros(3, 8)
    weight[:, 0] = affine_weight
    column_scale = torch.full((8,), factor)
    module = _pack_known_sinq_weight(weight, None, column_scale, dtype=torch.bfloat16)
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([activation, -activation])
    expected = F.linear(x.double(), weight.double() * column_scale.double()).to(x.dtype)

    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
    assert not module._decoded_weight_fits(torch.float32)
    torch.testing.assert_close(module.dequantize_weight(dtype=torch.float32), weight.T)


def test_sinq_dense_fallback_casts_folded_weight_to_activation_dtype(monkeypatch):
    _, _, module = _quantize_and_pack(dtype=torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    raw_weight = type(module).dequantize_weight(module, dtype=torch.float64)
    folded = (raw_weight * module.sinq_scale.double().unsqueeze(1)).to(x.dtype)
    expected = F.linear(x.double(), folded.double().T).to(x.dtype)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    actual = module(x)

    assert module._decoded_weight_fits(x.dtype)
    assert calls == [torch.float32]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sinq_dense_fallback_keeps_wide_decode_when_scaled_weight_overflows(monkeypatch):
    weight = torch.zeros(3, 8, dtype=torch.float16)
    weight[:, 0] = 40000.0
    bias = torch.full((3,), -40000.0, dtype=torch.float32)
    column_scale = torch.ones(8)
    column_scale[0] = 2.0
    module = _pack_known_sinq_weight(weight, bias, column_scale, dtype=torch.float16)
    assert not module._decoded_weight_fits(torch.float16)

    x = torch.zeros(2, 8, dtype=torch.float16)
    x[:, 0] = 1.0
    expected = F.linear(
        x.double(),
        weight.double() * column_scale.double(),
        bias.double(),
    ).to(x.dtype)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    actual = module(x)

    # The folded weight is outside FP16's finite range even though the final
    # bias-cancelled output is representable. Keep the wide decode.
    assert calls == [torch.float32]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sinq_markerless_load_then_state_dict_copy_preserves_logical_zeros():
    weight = torch.tensor([[0.5, -0.25] * 4], dtype=torch.float16)
    column_scale = torch.tensor([1.0, 2.0] * 4)
    packed = _pack_known_sinq_weight(weight, None, column_scale)
    checkpoint = {key: value for key, value in packed.state_dict().items() if key != "qzeros_format"}

    def fresh():
        return SinqLinear(
            bits=4, group_size=8, desc_act=False, sym=False, in_features=8, out_features=1,
            dtype=torch.float16, compile=False,
        ).eval()

    first = fresh()
    first.load_state_dict(checkpoint)
    first.post_init()
    x = torch.eye(8, dtype=torch.float16)
    expected = (weight * column_scale).T.to(x.dtype)
    torch.testing.assert_close(first(x), expected, rtol=0, atol=0)

    second = fresh()
    second.load_state_dict(first.state_dict())
    second.post_init()
    torch.testing.assert_close(second(x), expected, rtol=0, atol=0)
    assert torch.equal(second.qzeros, packed.qzeros)
    assert int(first.state_dict()["qzeros_format"]) == 2


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_sinq_checkpoint_rejects_invalid_column_scale(bad_scale):
    packed = _pack_known_sinq_weight(torch.ones(1, 8), None, torch.ones(8))
    state = packed.state_dict()
    state["sinq_scale"] = torch.ones(8)
    state["sinq_scale"][3] = bad_scale
    fresh = SinqLinear(
        bits=4, group_size=8, desc_act=False, sym=False, in_features=8, out_features=1,
        dtype=torch.float16, compile=False,
    )
    with pytest.raises(ValueError, match="sinq_scale"):
        fresh.load_state_dict(state)
        fresh.post_init()


def test_sinq_fp32_export_preserves_checkpoint_column_scale():
    weight = torch.full((3, 8), 0.5, dtype=torch.float16)
    column_scale = torch.tensor([1e-12, 1e6, 1 + 2.0**-12, 1.0, 1.0, 1.0, 1.0, 1.0])
    expected = weight.float() * column_scale
    packed = _pack_known_sinq_weight(weight, None, column_scale)

    column_scale.fill_(2)
    model = nn.Sequential(packed)
    model.config = SimpleNamespace(quantization_config={})
    dequantize_model(model, dtype=torch.float32)
    torch.testing.assert_close(model[0].weight, expected, rtol=0, atol=0)


def test_sinq_hf_pack_keeps_logical_zero_points():
    weight = torch.full((3, 8), 0.5, dtype=torch.float32)
    module = _pack_known_sinq_weight(weight, None, torch.ones(8), hf_pack=True)

    x = torch.ones(1, 8, dtype=torch.float16)
    expected = F.linear(x.float(), weight).to(x.dtype)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
    assert module.qzero_format() == 2
    assert module.qzeros.item() == 0x888


def test_sinq_forward_rejects_broadcast_input():
    _, _, module = _quantize_and_pack()
    with pytest.raises(ValueError, match="input features"):
        module(torch.randn(3, 1, dtype=torch.bfloat16))


def test_sinq_forward_dtype_contract():
    _, _, module = _quantize_and_pack(dtype=torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    first = module(x)
    second = module(x)
    assert torch.equal(first, second)

    with pytest.raises(RuntimeError):
        module(x.to(torch.float16))


def test_sinq_config_round_trip_and_alias():
    config = SINQConfig(
        bits=4,
        group_size=64,
        sinkhorn_iters=8,
        kurtosis_threshold=4.5,
        gate_scope="group",
        tiling_mode="1d",
    )
    payload = config.to_dict()

    assert payload["method"] is METHOD.SINQ
    assert payload["quant_method"] == SINQ_EXPORT_QUANT_METHOD
    assert payload["format"] is FORMAT.SINQ
    assert payload["sinkhorn_iters"] == 8
    assert payload["kurtosis_threshold"] == pytest.approx(4.5)
    assert payload["gate_scope"] == "group"
    assert payload["tiling_mode"] == "1d"
    assert payload["meta"]["weight_only"]["method"] == "sinq"
    assert payload["gptqmodel"] == {
        "load_with": "GPTQModel.load",
        "hf_compatible": False,
    }

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SINQConfig)
    assert reloaded.method is METHOD.SINQ
    assert reloaded.format is FORMAT.SINQ
    assert reloaded.sinkhorn_iters == 8
    assert reloaded.kurtosis_threshold == pytest.approx(4.5)
    assert reloaded.gate_scope == "group"
    assert reloaded.tiling_mode == "1d"
    assert reloaded.to_dict()["gptqmodel"] == payload["gptqmodel"]

    alias_only = {
        "quant_method": SINQ_EXPORT_QUANT_METHOD,
        "bits": 4,
        "group_size": 64,
        "format": "sinq",
    }
    assert QuantizeConfig.from_quant_config(alias_only).method is METHOD.SINQ

    legacy_only = {
        "quant_method": "sinq",
        "bits": 4,
        "group_size": 64,
        "format": "sinq",
    }
    assert QuantizeConfig.from_quant_config(legacy_only).method is METHOD.SINQ


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_config_round_trip(codebook, bits):
    config = SINQConfig(bits=bits, group_size=32, codebook=codebook)
    payload = config.to_dict()

    assert payload["codebook"] == codebook
    assert payload["meta"]["weight_only"]["codebook"] == codebook
    assert config.quant_linear_init_kwargs()["codebook"] == codebook

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SINQConfig)
    assert reloaded.codebook == codebook
    assert reloaded.bits == bits

    legacy = {
        "quant_method": SINQ_EXPORT_QUANT_METHOD,
        "bits": bits,
        "group_size": 32,
        "format": "sinq",
        "meta": {"weight_only": {"method": "sinq", "codebook": codebook}},
    }
    assert QuantizeConfig.from_quant_config(legacy).codebook == codebook


def test_sinq_nf_config_rejects_incompatible_widths():
    with pytest.raises(ValueError, match="nf4.*bits=4"):
        SINQConfig(bits=3, group_size=32, codebook="nf4")
    with pytest.raises(ValueError, match="nf3.*bits=3"):
        SINQConfig(bits=4, group_size=32, codebook="nf3")
    with pytest.raises(ValueError, match="codebook"):
        SINQConfig(bits=4, group_size=32, codebook="fp4")
    with pytest.raises(ValueError, match="codebook"):
        SINQConfig(bits=3, group_size=32, dynamic={"+:proj": {"codebook": "nf3"}})


def test_sinq_config_warns_for_2bit(monkeypatch):
    import gptqmodel.quantization.config as config_module

    messages = []
    monkeypatch.setattr(
        config_module.log,
        "warn",
        lambda msg, *args, **kwargs: messages.append(str(msg)),
    )

    SINQConfig(bits=2, group_size=64)
    assert any("2-bit" in message and "experimental" in message for message in messages)

    messages.clear()
    SINQConfig(bits=4, group_size=64)
    assert not messages


def test_sinq_config_rejects_unsupported_options():
    with pytest.raises(ValueError):
        SINQConfig(bits=5)
    with pytest.raises(ValueError):
        SINQConfig(group_size=7)
    with pytest.raises(ValueError, match="group_size"):
        SINQConfig(dynamic={"+:proj": {"group_size": 24}})
    with pytest.raises(ValueError):
        SINQConfig(pack_dtype=torch.int16)
    with pytest.raises(ValueError, match="tiling_mode"):
        SINQConfig(tiling_mode="3d")
    with pytest.raises(ValueError):
        SINQConfig(gate_scope="tile")
    with pytest.raises(ValueError):
        SINQConfig(sinkhorn_iters=0)
    with pytest.raises(ValueError, match="awq"):
        SINQConfig(dynamic={"+:proj": {"awq": False}})
    with pytest.raises((TypeError, ValueError)):
        SINQConfig(kurtosis_threshold="high")
    with pytest.raises(ValueError, match="gate_scope"):
        SINQConfig(dynamic={"+:proj": {"gate_scope": "group"}})


def test_sinq_config_defaults_and_gate_scope_normalization():
    config = SINQConfig()
    assert config.kurtosis_threshold == pytest.approx(10.0)
    assert config.gate_scope == "group"
    assert config.tiling_mode == "1d"
    assert SINQConfig(gate_scope=" GROUP ").gate_scope == "group"
    assert SINQConfig(tiling_mode=" 2D ").tiling_mode == "2d"


def test_sinq_config_2d_round_trip():
    config = SINQConfig(bits=4, group_size=64, tiling_mode="2d")
    payload = config.to_dict()

    assert payload["tiling_mode"] == "2d"
    assert payload["meta"]["weight_only"]["tiling_mode"] == "2d"
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SINQConfig)
    assert reloaded.tiling_mode == "2d"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), {"norm": float("-inf")}])
def test_sinq_config_rejects_non_finite_mse_before_forcing_it_off(bad):
    """SINQ forces ``mse`` off, but must still reject a non-finite value (#6362)."""

    with pytest.raises(ValueError, match="norm"):
        SINQConfig(offload=OffloadConfig(enabled=False), mse=bad)


def test_sinq_config_still_forces_a_finite_mse_off():
    config = SINQConfig(offload=OffloadConfig(enabled=False), mse=2.0)

    assert config.mse.norm == 0.0
    assert not config.mse


def test_sinq_config_group_sizes_match_kernel_declaration():
    assert tuple(SinqLinear.CONSTRAINTS.group_sizes) == SINQ_SUPPORTED_GROUP_SIZES
    for group_size in SINQ_SUPPORTED_GROUP_SIZES:
        assert SINQConfig(group_size=group_size).group_size == group_size
    with pytest.raises(ValueError):
        SINQConfig(group_size=24)


def test_sinq_kernel_selection_and_hf_warning():
    kernel = select_quant_linear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=False,
        device="cpu",
        backend=BACKEND.AUTO,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )
    assert kernel is SinqLinear

    warnings = hf_compat_warnings(SINQConfig(), FORMAT.SINQ)
    assert len(warnings) == 1
    assert SINQ_EXPORT_QUANT_METHOD in warnings[0]
    assert "SinqHfQuantizer" in warnings[0]
    assert "GPTQModel.load" in warnings[0]
    assert "random-initializes" in warnings[0]
    assert REFUSED_HF_QUANT_METHODS[SINQ_EXPORT_QUANT_METHOD] == "SINQ"


@pytest.mark.parametrize("group_size", [-1, 8, 16, 1024])
def test_sinq_kernel_selection_supports_advertised_group_sizes(group_size):
    kernel = select_quant_linear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=False,
        device="cpu",
        backend=BACKEND.AUTO,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )
    assert kernel is SinqLinear


def test_sinq_checkpoint_tensor_rules():
    rules = SinqLinear.checkpoint_tensor_rules(
        {
            "in_features": 64,
            "out_features": 32,
            "bits": 4,
            "group_size": 32,
            "pack_dtype": "int32",
            "bias": False,
        }
    )
    assert set(rules) == {"qweight", "qzeros", "scales", "g_idx", "qzeros_format", "sinq_scale"}
    assert rules["sinq_scale"].accepts((64,), torch.bfloat16)
    assert rules["sinq_scale"].accepts((64,), torch.float16)
    assert rules["sinq_scale"].accepts((64,), torch.float32)
    assert not rules["sinq_scale"].accepts((32,), torch.bfloat16)

    nf3_rules = SinqLinear.checkpoint_tensor_rules(
        {
            "in_features": 64,
            "out_features": 32,
            "bits": 3,
            "group_size": 32,
            "pack_dtype": "int32",
            "bias": False,
            "options": {"codebook": "nf3"},
        }
    )
    assert "sinq_zero" in nf3_rules
    assert nf3_rules["sinq_zero"].accepts((2, 32), torch.float32)
    assert nf3_rules["sinq_zero"].accepts((2, 32), torch.float16)
    assert not nf3_rules["sinq_zero"].accepts((2, 31), torch.float32)
    rules_2d = SinqLinear.checkpoint_tensor_rules(
        {
            "in_features": 64,
            "out_features": 40,
            "bits": 4,
            "group_size": 16,
            "pack_dtype": "int32",
            "bias": False,
            "options": {"tiling_mode": "2d"},
        }
    )
    assert rules_2d["sinq_scale"].accepts((3, 64), torch.bfloat16)
    assert rules_2d["sinq_scale"].accepts((3, 64), torch.float32)
    assert not rules_2d["sinq_scale"].accepts((64,), torch.bfloat16)
    assert not rules_2d["sinq_scale"].accepts((2, 64), torch.bfloat16)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class _TinyBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = _TinyMLP(hidden_size)


class _TinyBackbone(nn.Module):
    def __init__(self, hidden_size: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(hidden_size) for _ in range(layers)])


class _TinyModel(nn.Module):
    def __init__(self, hidden_size: int = 32, layers: int = 2):
        super().__init__()
        self.model = _TinyBackbone(hidden_size=hidden_size, layers=layers)
        self.config = SimpleNamespace(
            use_cache=False,
            tie_word_embeddings=False,
            model_type="tiny_sinq_test",
        )


class _TinyQModel(BaseQModel):
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "mlp": ("up_proj:0", "down_proj:1"),
        },
    ]


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("width", [32, 40])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_sinq_nf4_pipeline_preserves_codes_in_near_constant_rows(tiling_mode, width, device):
    native = _TinyModel(hidden_size=width, layers=1).eval()
    source = native.model.layers[0].mlp.up_proj
    row = 1.0 + (torch.arange(width) % 6) * 2.0**-23
    with torch.no_grad():
        source.weight.copy_(row.expand_as(source.weight))
    config = SINQConfig(
        bits=4,
        group_size=32,
        codebook="nf4",
        tiling_mode=tiling_mode,
        kurtosis_threshold=0.1,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device, compute_device_filter=lambda devices: [d for d in devices if str(d) == device]),
    )
    model = _TinyQModel(model=native, quantized=False, quantization=config, tokenizer=None)
    model.quantize(backend=BACKEND.TORCH)

    packed = native.model.layers[0].mlp.up_proj.qweight
    levels = torch.tensor(NF4_CODEBOOK, dtype=torch.float32).double()
    codes = []
    for weights in row.split(32):
        centered = weights - weights.mean()
        coordinates = centered.double() / centered.abs().amax().double()
        codes.append((coordinates[:, None] - levels).abs().argmin(dim=1))
    expected_codes = torch.cat(codes)
    assert expected_codes[:6].tolist() == [1, 4, 7, 11, 14, 15]
    expected_words = (expected_codes.reshape(-1, 8) << torch.arange(0, 32, 4)).sum(dim=1)
    torch.testing.assert_close(packed, expected_words.to(torch.int32)[:, None].expand_as(packed))


def test_baseqmodel_weight_only_sinq_pipeline():
    torch.manual_seed(123)
    native = _TinyModel(hidden_size=32, layers=2).to(dtype=torch.bfloat16).eval()
    original = copy.deepcopy(native.state_dict())
    config = SINQConfig(
        bits=4,
        group_size=32,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = _TinyQModel(
        model=native,
        quantized=False,
        quantization=config,
        tokenizer=None,
    )

    result = model.quantize(backend=BACKEND.TORCH)

    assert "weight_only_sinq" in result
    assert model.quantized is True
    assert model.qlinear_kernel is SinqLinear
    qmodules = [
        module
        for _, module in model.model.named_modules()
        if isinstance(module, SinqLinear)
    ]
    assert len(qmodules) == 4
    for module in qmodules:
        assert module.qweight.device.type == "cpu"
        assert module.qzeros.device.type == "cpu"
        assert module.scales.device.type == "cpu"
        assert module.sinq_scale.device.type == "cpu"
        assert torch.isfinite(module.effective_weight()).all()

    first_name = "model.layers.0.mlp.up_proj"
    qmodule = model.model.get_submodule(first_name)
    original_weight = original[f"{first_name}.weight"]
    effective = qmodule.effective_weight().T.to(dtype=torch.float32)
    error = (effective - original_weight.to(dtype=torch.float32)).abs().mean()
    assert error < 0.02


@pytest.mark.parametrize(
    ("bits", "codebook", "tiling_mode"),
    [
        (4, "uniform", "1d"),
        (8, "uniform", "1d"),
        (4, "nf4", "1d"),
        (3, "nf3", "1d"),
        (4, "uniform", "2d"),
        (8, "uniform", "2d"),
    ],
)
def test_sinq_quantize_save_reload_round_trip(
    tmp_path, bits, codebook, tiling_mode
):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)

    qcfg = SINQConfig(
        bits=bits,
        group_size=32,
        codebook=codebook,
        tiling_mode=tiling_mode,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(None)

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["quant_method"] == SINQ_EXPORT_QUANT_METHOD
    assert quantization["method"] == "sinq"
    assert quantization["format"] == "sinq"
    assert quantization["sinkhorn_iters"] == 16
    assert quantization["codebook"] == codebook
    assert quantization["meta"]["weight_only"]["codebook"] == codebook
    assert quantization["tiling_mode"] == tiling_mode
    assert quantization["gptqmodel"] == {
        "load_with": "GPTQModel.load",
        "hf_compatible": False,
    }
    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["gptqmodel"] == quantization["gptqmodel"]

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    reloaded_modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, SinqLinear)
    }
    assert reloaded_modules
    assert all(module.codebook == codebook for module in reloaded_modules.values())
    checkpoint_keys = ["qweight", "qzeros", "scales", "g_idx", "sinq_scale"]
    if codebook != "uniform":
        checkpoint_keys.append("sinq_zero")
    with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        for name, module in reloaded_modules.items():
            for key in checkpoint_keys:
                torch.testing.assert_close(
                    getattr(module, key), checkpoint.get_tensor(f"{name}.{key}"), rtol=0, atol=0,
                )
    assert all(module.qzero_format() == 2 for module in reloaded_modules.values())
    assert all(module.sinq_scale.dtype is torch.float32 for module in reloaded_modules.values())
    if codebook != "uniform":
        assert all(module.sinq_zero.dtype is torch.float32 for module in reloaded_modules.values())
    if tiling_mode == "2d":
        assert any(module.sinq_scale.ndim == 2 for module in reloaded_modules.values())
        assert all(
            module.sinq_scale.shape
            == (
                (module.out_features + module.sinq_tile_rows - 1)
                // module.sinq_tile_rows,
                module.in_features,
            )
            for module in reloaded_modules.values()
        )
    else:
        assert all(module.sinq_scale.ndim == 1 for module in reloaded_modules.values())
    assert any(
        not torch.equal(module.sinq_scale, module.sinq_scale.bfloat16().float())
        for module in reloaded_modules.values()
    )

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)

    checkpoint_path = output_dir / "model.safetensors"
    tensors = load_file(checkpoint_path)
    scale_key = f"{next(iter(reloaded_modules))}.sinq_scale"
    tensors[scale_key] = tensors[scale_key].clone()
    tensors[scale_key][0] = float("nan")
    malformed_path = tmp_path / "malformed.safetensors"
    save_file(tensors, malformed_path, metadata=metadata)
    malformed_path.replace(checkpoint_path)
    with pytest.raises(ValueError, match="sinq_scale"):
        GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))


@pytest.mark.parametrize(
    ("affine_scale", "column_scale", "expected"),
    [(4.0, 2.0**126, 2.0**130), (2.0**-24, 2.0**-128, 2.0**-150)],
)
def test_sinq_dense_fp64_export_preserves_scale_product(tmp_path, affine_scale, column_scale, expected):
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    source.mkdir()
    config = {
        "model_type": "qwen2",
        "quantization_config": {"quant_method": SINQ_EXPORT_QUANT_METHOD, "bits": 4, "group_size": 8},
    }
    (source / "config.json").write_text(json.dumps(config))
    # Independent 4-bit words: code 12 in the first input and 8 elsewhere.
    word = torch.tensor(0x8888888C, dtype=torch.int64).to(torch.int32)
    packed = {
        "proj.qweight": word.repeat(1, 3),
        "proj.qzeros": torch.full((1, 1), 0x888, dtype=torch.int32),
        "proj.qzeros_format": torch.tensor(2),
        "proj.scales": torch.full((1, 3), affine_scale, dtype=torch.float32),
        "proj.g_idx": torch.zeros(8, dtype=torch.int32),
        "proj.sinq_scale": torch.tensor([column_scale] + [1.0] * 7, dtype=torch.float32),
    }
    save_file(packed, source / "model.safetensors")

    output = tmp_path / "dense"
    dequantize_checkpoint(src=source, dst=output, dtype=torch.float64)
    weight = load_file(output / "model.safetensors")["proj.weight"]
    reference = torch.zeros(3, 8, dtype=torch.float64)
    reference[:, 0] = expected
    torch.testing.assert_close(weight, reference, rtol=0, atol=0)


@pytest.mark.parametrize("sharded", [False, True])
def test_sinq_dense_checkpoint_export_folds_column_scale(tmp_path, sharded):
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    source.mkdir()
    config = {
        "model_type": "qwen2",
        "quantization_config": {"quant_method": SINQ_EXPORT_QUANT_METHOD, "bits": 4, "group_size": 8},
    }
    (source / "config.json").write_text(json.dumps(config))
    # Each 4-bit field is LSB-first. 8 represents zero; the ninth input
    # uses a different group and fills only the first lane of the final word.
    packed = {
        "proj.qweight": torch.tensor(
            [[0x8888888C, 0x88888888, 0x88888884], [4, 12, 8]], dtype=torch.int64,
        ).to(torch.int32),
        "proj.qzeros": torch.full((2, 1), 0x888, dtype=torch.int32),
        "proj.qzeros_format": torch.tensor(2),
        "proj.scales": torch.tensor([[0.125] * 3, [0.25] * 3], dtype=torch.float16),
        "proj.g_idx": torch.tensor([0] * 8 + [1], dtype=torch.int32),
        "proj.sinq_scale": torch.tensor([2.0] + [1.0] * 7 + [1.25]),
    }

    if sharded:
        column_key = "proj.sinq_scale"
        column_shard = "model-00001-of-00002.safetensors"
        packed_shard = "model-00002-of-00002.safetensors"
        save_file({column_key: packed[column_key]}, source / column_shard)
        save_file({key: value for key, value in packed.items() if key != column_key}, source / packed_shard)
        index = {
            "weight_map": {key: column_shard if key == column_key else packed_shard for key in packed},
        }
        (source / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        save_file(packed, source / "model.safetensors")

    output = tmp_path / "dense"
    dequantize_checkpoint(src=source, dst=output, dtype=torch.float32)
    weights = {}
    for shard in output.glob("*.safetensors"):
        weights.update(load_file(shard))
    assert set(weights) == {"proj.weight"}
    expected = torch.zeros(3, 9)
    expected[:, 0] = torch.tensor([1.0, 0.0, -1.0])
    expected[:, -1] = torch.tensor([-1.25, 1.25, 0.0])
    torch.testing.assert_close(weights["proj.weight"], expected, rtol=0, atol=0)

    # Emulate an older resume manifest and an export that omitted the scale.
    manifest_path = output / "gptqmodel_dequant_resume.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("format", None)
    weight_file = output / (packed_shard if sharded else "model.safetensors")
    save_file({"proj.weight": torch.zeros_like(expected)}, weight_file)
    if sharded:
        save_file({column_key: packed[column_key]}, output / column_shard)
        manifest["completed"].append(column_shard)
    manifest_path.write_text(json.dumps(manifest))
    dequantize_checkpoint(src=source, dst=output, dtype=torch.float32, resume=True)
    torch.testing.assert_close(load_file(weight_file)["proj.weight"], expected, rtol=0, atol=0)
    if sharded:
        assert not (output / column_shard).exists()

    # Without the column payload the packed shard is still recognizably SINQ.
    # A missing scale must raise instead of producing a GPTQ reconstruction.
    if sharded:
        del index["weight_map"][column_key]
        (source / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        del packed["proj.sinq_scale"]
        save_file(packed, source / "model.safetensors")
    with pytest.raises(KeyError, match="sinq_scale"):
        dequantize_checkpoint(src=source, dst=tmp_path / "incomplete", dtype=torch.float32)


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
def test_sinq_nf_dense_checkpoint_export_matches_effective_weight(
    tmp_path, codebook, bits
):
    from safetensors.torch import load_file, save_file

    _, _, module = _quantize_and_pack(bits=bits, codebook=codebook)
    source = tmp_path / "source"
    source.mkdir()
    config = {
        "model_type": "qwen2",
        "quantization_config": {
            "quant_method": SINQ_EXPORT_QUANT_METHOD,
            "bits": bits,
            "group_size": 32,
            "format": "sinq",
            "codebook": codebook,
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    tensors = {
        f"proj.{key}": value
        for key, value in module.state_dict().items()
        if key != "qzeros_format"
    }
    save_file(tensors, source / "model.safetensors")

    output = tmp_path / "dense"
    dequantize_checkpoint(src=source, dst=output, dtype=torch.float32)
    weight = load_file(output / "model.safetensors")["proj.weight"]
    expected = module.effective_weight().T.float()
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


def test_sinq_dense_checkpoint_export_applies_2d_row_blocks(tmp_path):
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    source.mkdir()
    config = {
        "model_type": "qwen2",
        "quantization_config": {
            "quant_method": SINQ_EXPORT_QUANT_METHOD,
            "bits": 4,
            "group_size": 8,
            "tiling_mode": "2d",
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    # Input channel 0 is the only nonzero code (9 against zero 8); the 2D
    # column scale then gives output rows 0-7 a factor of 2 and rows 8-9 a
    # factor of 3.
    packed = {
        "proj.qweight": torch.tensor(
            [[0x88888889] * 10, [0x00000008] * 10], dtype=torch.int64
        ).to(torch.int32),
        "proj.qzeros": torch.full(
            (2, 2), 0x88888888, dtype=torch.int64
        ).to(torch.int32),
        "proj.qzeros_format": torch.tensor(2),
        "proj.scales": torch.ones((2, 10), dtype=torch.float16),
        "proj.g_idx": torch.tensor([0] * 8 + [1], dtype=torch.int32),
        "proj.sinq_scale": torch.tensor(
            [[2.0] * 9, [3.0] * 9], dtype=torch.float32
        ),
    }
    save_file(packed, source / "model.safetensors")

    output = tmp_path / "dense"
    dequantize_checkpoint(src=source, dst=output, dtype=torch.float32)
    weight = load_file(output / "model.safetensors")["proj.weight"]

    expected = torch.zeros((10, 9), dtype=torch.float32)
    expected[:8, 0] = 2.0
    expected[8:, 0] = 3.0
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


def test_sinq_benchmark_loads_checkpoint_on_evaluation_device(monkeypatch, tmp_path):
    from scripts import benchmark_sinq_ppl

    device = torch.device("cuda:1")
    model = SimpleNamespace(model=object())
    observed = {}

    def load(path, **kwargs):
        observed["load"] = (path, kwargs)
        return model

    def perplexity(evaluated_model, chunks, evaluation_device):
        assert evaluated_model is model.model
        assert evaluation_device == device
        return 7.0

    monkeypatch.setattr(benchmark_sinq_ppl.GPTQModel, "load", load)
    monkeypatch.setattr(benchmark_sinq_ppl, "perplexity", perplexity)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert benchmark_sinq_ppl.evaluate(tmp_path, SimpleNamespace(device=device), []) == 7.0
    assert observed["load"] == (str(tmp_path), {"dtype": torch.float16, "device": device})


def test_sinq_benchmark_dense_load_does_not_require_accelerate(monkeypatch):
    from scripts import benchmark_sinq_ppl

    device = torch.device("cuda:1")
    observed = {}

    class DenseModel:
        def eval(self):
            observed["eval"] = True
            return self

    class FakeGPTQModel:
        @staticmethod
        def load(model_id, **kwargs):
            observed["load"] = (model_id, kwargs)
            return SimpleNamespace(model=DenseModel())

    monkeypatch.setattr(benchmark_sinq_ppl, "GPTQModel", FakeGPTQModel)
    model = benchmark_sinq_ppl.load_dense("tiny/model", device)
    assert isinstance(model, DenseModel)
    assert observed["load"] == ("tiny/model", {"device": device, "dtype": torch.float16})
    assert observed["eval"] is True


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_awq_identity_scale_matches_plain_affine_fit(tiling_mode):
    linear = _make_linear(64, 32, dtype=torch.bfloat16)
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        tiling_mode=tiling_mode,
        kurtosis_threshold=1e-9,
        offload=OffloadConfig(enabled=False),
    )

    plain = SINQ(linear, qcfg)
    plain_out = plain.quantize()
    identity = SINQ(linear, qcfg, awq_scale=torch.ones(64))
    identity_out = identity.quantize()

    for expected, actual in zip(plain_out[:4], identity_out[:4]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(identity.sinq_scale, plain.sinq_scale, rtol=0, atol=0)
    assert identity.sinkhorn_stats["awq"] is True
    assert identity.sinkhorn_stats["tiling_mode"] == tiling_mode


@pytest.mark.parametrize("out_features", [32, 3], ids=["block", "original"])
def test_sinq_pack_preserves_row_scale_before_column_scaling(out_features):
    linear = nn.Linear(32, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, :2] = torch.tensor([32752.0, 2184.0])

    cfg = SINQConfig(bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False))
    task = SINQ(linear, cfg, awq_scale=torch.full((32,), 2.0))
    replay, scales, zeros, g_idx, *_ = task.quantize()
    with torch.no_grad():
        linear.weight.copy_(replay)
    module = SinqLinear(
        bits=4, group_size=32, desc_act=False, sym=False, in_features=32,
        out_features=out_features, bias=False, compile=False,
    )
    hf_pack_layer(module, linear, scales, zeros, g_idx, scales_extra=task.sinq_scale)
    module.post_init()

    # The row scale rounds to 4368. The largest affine value (15 * 4368)
    # only narrows after applying the 0.5 column scale.
    actual = module(torch.eye(2, 32, dtype=torch.float16))
    expected = torch.tensor([[32768.0], [2184.0]], dtype=torch.float16).expand_as(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert (module.scales == 4368).all()


def test_sinq_awq_scale_rejects_invalid_values():
    linear = _make_linear(64, 32, dtype=torch.float32)
    qcfg = SINQConfig(bits=4, group_size=32, offload=OffloadConfig(enabled=False))

    with pytest.raises(ValueError, match="one value per input channel"):
        SINQ(linear, qcfg, awq_scale=torch.ones(63))
    with pytest.raises(ValueError, match="finite and positive"):
        SINQ(linear, qcfg, awq_scale=torch.zeros(64))


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("codebook", ["uniform", "nf4"])
def test_sinq_awq_scale_rejects_unrepresentable_fold(tiling_mode, codebook):
    linear = _make_linear(64, 32, dtype=torch.float32)
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        tiling_mode=tiling_mode,
        codebook=codebook,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )
    task = SINQ(linear, qcfg, awq_scale=torch.full((64,), 1e-40))
    with pytest.raises(ValueError, match="representable range"):
        task.quantize()


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_awq_scale_rejects_folded_weight_overflow(tiling_mode):
    linear = _make_linear(64, 32, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(1e20)
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        tiling_mode=tiling_mode,
        offload=OffloadConfig(enabled=False),
    )
    task = SINQ(linear, qcfg, awq_scale=torch.full((64,), 1e30))
    with pytest.raises(ValueError, match="representable range"):
        task.quantize()


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_awq_scale_accepts_representable_extremes(tiling_mode):
    linear = _make_linear(64, 32, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.mul_(1e-20)
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        tiling_mode=tiling_mode,
        offload=OffloadConfig(enabled=False),
    )
    task = SINQ(linear, qcfg, awq_scale=torch.full((64,), 1e20))
    output = task.quantize()
    loss = output[5]
    assert torch.isfinite(output[0]).all()
    assert torch.isfinite(task.sinq_scale).all()
    assert (task.sinq_scale > 0).all()
    assert "nan" not in loss and "inf" not in loss


def test_sinq_awq_folds_scale_before_the_affine_fit():
    linear = _make_linear(64, 32, dtype=torch.float32)
    # A-SINQ is configured with the walk enabled so the test also proves the
    # calibrated scale replaces it instead of stacking on top.
    asinq_qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )
    reference_qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=1e-9,
        offload=OffloadConfig(enabled=False),
    )
    scale = torch.linspace(0.5, 2.0, 64)

    # Plain SINQ fitted on the already-folded weight is the definition of the
    # A-SINQ order; the calibrated variant must reproduce it exactly.
    folded = _make_linear(64, 32, dtype=torch.float32)
    with torch.no_grad():
        folded.weight.copy_(linear.weight * scale)
    reference = SINQ(folded, reference_qcfg)
    reference_out = reference.quantize()

    asinq = SINQ(linear, asinq_qcfg, awq_scale=scale)
    asinq_out = asinq.quantize()

    for expected, actual in zip(reference_out[:4], asinq_out[:4]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    torch.testing.assert_close(
        asinq.sinq_scale * scale, reference.sinq_scale, rtol=1e-6, atol=1e-7
    )


def test_sinq_awq_scale_candidates_match_awq_grid():
    x_mean = torch.tensor([0.5, 2.0, 8.0, 1.0])
    w_mean = torch.tensor([0.1, 0.2, 0.4, 0.8])

    wide_x = x_mean.to(torch.float64)
    wide_w = w_mean.to(torch.float64)
    for index, actual in enumerate(awq_scale_candidates(x_mean, w_mean, n_grid=5)):
        ratio = index / 5
        expected = (wide_x.pow(ratio) / (wide_w.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
        expected = expected / (expected.max() * expected.min()).sqrt()
        expected = expected.to(x_mean.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sinq_awq_skips_the_sinkhorn_column_estimate():
    linear = _make_linear(64, 32, dtype=torch.float32)
    qcfg = SINQConfig(
        bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False)
    )

    plain = SINQ(linear, qcfg)
    plain.quantize()
    assert plain.sinkhorn_stats["applied"] is True

    asinq = SINQ(linear, qcfg, awq_scale=torch.linspace(0.5, 2.0, 64))
    asinq.quantize()
    assert asinq.sinkhorn_stats["awq"] is True
    assert asinq.sinkhorn_stats["applied"] is False


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("search", ["full", "two-stage"])
def test_sinq_awq_score_keeps_finite_calibration_mse(device, search):
    from gptqmodel.quantization.sinq_awq import _awq_weight_mean

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    generator = torch.Generator().manual_seed(8655)
    linear = nn.Linear(64, 32, device=device, dtype=torch.float32, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64, generator=generator))
    activations = torch.randn(128, 64, generator=generator).to(device)
    activations *= torch.logspace(-1, 1, 64, device=device) * 2.0**85
    config = SINQConfig(bits=4, group_size=32, kurtosis_threshold=0.001, offload=OffloadConfig(enabled=False))
    weight = linear.weight.detach()
    x_mean = activations.abs().mean(0)
    candidates = list(awq_scale_candidates(x_mean, _awq_weight_mean(weight, 32), n_grid=8))
    if search == "two-stage":
        # Compute the proxy independently from the group ranges in FP64.
        proxies = []
        for candidate in candidates:
            folded = (weight.double() * candidate.double()).view(32, 2, 32)
            step = ((folded.amax(-1) - folded.amin(-1)) / 15).repeat_interleave(32, dim=1)
            proxies.append(float((step / candidate.double() * x_mean.double()).square().mean()))
        retained = sorted(sorted(range(len(candidates)), key=proxies.__getitem__)[:4])
        candidates = [candidates[index] for index in retained]
    candidates.insert(0, None)
    task = SINQ(linear, config)
    target = activations.double() @ weight.double().T
    losses = []
    for candidate in candidates:
        tiles = task._quantize_tensor(weight, weight.dtype, awq_scale=candidate)
        effective = apply_sinq_scale(tiles.replay, tiles.sinq_scale, tiles.group_size)
        prediction = activations.double() @ effective.double().T
        assert prediction.float().isfinite().all()
        losses.append(float((prediction - target).square().mean()))

    winner = min(range(len(losses)), key=losses.__getitem__)
    assert winner > 0
    scale, loss = compute_sinq_awq_scale(linear, activations, config, grid=8, search=search)
    assert scale is not None
    torch.testing.assert_close(scale, candidates[winner].cpu(), rtol=0, atol=0)
    assert loss == pytest.approx(losses[winner], rel=1e-5)


def test_sinq_awq_search_keeps_plain_sinq_when_no_candidate_wins(monkeypatch):
    linear = _make_linear(64, 32, dtype=torch.float32)
    activations = torch.randn(128, 64)
    qcfg = SINQConfig(
        bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False)
    )
    # One enormous column destroys the group it belongs to, so the only
    # candidate cannot beat the calibration-free path.
    bad_scale = torch.ones(64)
    bad_scale[0] = 1e6
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq.awq_scale_candidates",
        lambda *args, **kwargs: iter([bad_scale]),
    )

    scale, _loss = compute_sinq_awq_scale(linear, activations, qcfg, grid=2)

    assert scale is None


def test_sinq_awq_uniform_search_skips_fp16_unrepresentable_scale():
    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 1e4)
        linear.weight[:, :8] *= 10.0
        linear.weight[:, 8:16] *= 0.1
    activations = torch.randn(128, 64)
    activations[:, :8] *= 10.0
    activations[:, 8:16] *= 0.1
    qcfg = SINQConfig(
        bits=4,
        group_size=64,
        codebook="uniform",
        awq=True,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    scale, _loss = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8, search="full"
    )

    assert scale is not None
    task = SINQ(linear, qcfg, awq_scale=scale)
    replay, scales, zeros, g_idx, *_ = task.quantize()
    stored = scales.to(torch.float16)
    assert torch.isfinite(stored).all()
    assert (stored > 0).all()

    module = SinqLinear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook="uniform",
    )
    source = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        source.weight.copy_(replay)
    module.pack(source, scales, zeros, g_idx, s_extra=task.sinq_scale)
    module.post_init()


def test_sinq_awq_uniform_search_falls_back_when_candidate_scale_overflows(
    monkeypatch,
):
    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 1e4)
        linear.weight[:, :8] *= 10.0
        linear.weight[:, 8:16] *= 0.1
    activations = torch.randn(128, 64)
    activations[:, :8] *= 10.0
    activations[:, 8:16] *= 0.1
    qcfg = SINQConfig(
        bits=4,
        group_size=64,
        codebook="uniform",
        awq=True,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )
    weight = linear.weight.detach().float()
    bad_scale = list(
        awq_scale_candidates(
            activations.abs().mean(dim=0),
            _awq_weight_mean(weight, 64),
            n_grid=8,
        )
    )[-1]
    task = SINQ(linear, qcfg)
    bad_tiles = task._quantize_tensor(
        weight,
        linear.weight.dtype,
        awq_scale=bad_scale,
        group_size=64,
        validate=False,
    )
    bad_stored = bad_tiles.scale.to(torch.float16)
    assert not bool(
        (torch.isfinite(bad_stored) & (bad_stored > 0)).all()
    ), "fixture must produce an FP16-unrepresentable scale"
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq.awq_scale_candidates",
        lambda *args, **kwargs: iter([bad_scale]),
    )

    scale, _loss = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8, search="full"
    )

    assert scale is None


def test_sinq_awq_search_reduces_reconstruction_error():
    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 0.05)
        linear.weight[:, :8] *= 8.0
    activations = torch.randn(512, 64)
    activations[:, :8] *= 25.0

    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )
    plain = SINQ(linear, qcfg)
    plain_replay = plain.quantize()[0]
    plain_effective = plain_replay * plain.sinq_scale

    scale, search_loss = compute_sinq_awq_scale(linear, activations, qcfg, grid=8)
    assert scale is not None
    asinq = SINQ(linear, qcfg, awq_scale=scale)
    asinq_replay = asinq.quantize()[0]
    asinq_effective = asinq_replay * asinq.sinq_scale

    reference = activations @ linear.weight.T
    plain_mse = (activations @ plain_effective.T - reference).square().mean().item()
    asinq_mse = (activations @ asinq_effective.T - reference).square().mean().item()

    assert asinq_mse < plain_mse * 0.85
    assert search_loss == pytest.approx(asinq_mse, rel=1e-5, abs=1e-8)
    assert torch.isfinite(scale).all()
    assert torch.all(scale > 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_asinq_nf4_candidates_are_scored_as_packed(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(188)
    linear = nn.Linear(32, 8, bias=False)
    activations = torch.randn(13, 32) * torch.logspace(-0.2, 0.7, 32)
    linear = linear.to(device)
    activations = activations.to(device)
    source = linear.weight.detach()
    config = SINQConfig(
        bits=4, group_size=32, codebook="nf4", awq=True,
        kurtosis_threshold=None, offload=OffloadConfig(enabled=False),
    )
    reference = activations.cpu().double() @ source.cpu().T.double()
    candidates = [None, *awq_scale_candidates(
        activations.abs().mean(dim=0), _awq_weight_mean(source, 32), n_grid=7,
    )]
    errors = []
    for factor in candidates:
        task = SINQ(linear, config, awq_scale=factor)
        _, scales, zeros, g_idx, *_ = task.quantize()
        packed = SinqLinear(
            bits=4, group_size=32, desc_act=False, sym=False, in_features=32, out_features=8,
            bias=False, register_buffers=False, dtype=torch.bfloat16, compile=False, codebook="nf4",
        )
        packed.pack(linear, scales, zeros, g_idx, codes=task.pack_codes, s_extra=task.sinq_scale)
        packed.post_init()
        prediction = activations.cpu().double() @ packed.effective_weight(dtype=torch.float64)
        errors.append((prediction - reference).square().mean().item())

    winner = min(range(len(errors)), key=errors.__getitem__)
    assert winner != 0
    selected, score = compute_sinq_awq_scale(linear, activations, config, grid=7, search="full")
    torch.testing.assert_close(selected, candidates[winner].cpu(), rtol=0, atol=0)
    assert score == pytest.approx(errors[winner], rel=5e-6)


@pytest.mark.parametrize("out_features", [64, 80])
def test_sinq_awq_search_folds_2d_scale_per_output_row_tile(out_features):
    """2D tiling stores one column scale per output tile, not per output row.

    ``out_features=64`` covers two complete tiles and ``out_features=80``
    covers two complete tiles plus a partial final tile.  The expected loss
    folds each tile's scale independently; the search must not broadcast the
    ``[row_tiles, in_features]`` scale against the full replay weight.
    """

    torch.manual_seed(0)
    linear = _make_linear(64, out_features, dtype=torch.float32)
    with torch.no_grad():
        linear.weight[:, :8] *= 8.0
    activations = torch.randn(256, 64)
    activations[:, :8] *= 25.0
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        tiling_mode="2d",
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    def fold(replay, column_scale):
        if column_scale.ndim == 1:
            return replay * column_scale
        tiles = []
        for row_tile in range(column_scale.shape[0]):
            start = row_tile * qcfg.group_size
            stop = min(start + qcfg.group_size, replay.shape[0])
            tiles.append(replay[start:stop] * column_scale[row_tile])
        return torch.cat(tiles, dim=0)

    reference = activations @ linear.weight.T

    def replay_mse(scale):
        task = SINQ(linear, qcfg, awq_scale=scale)
        replay = task.quantize()[0]
        effective = fold(replay, task.sinq_scale)
        return (activations @ effective.T - reference).square().mean().item()

    plain_mse = replay_mse(None)
    candidates = list(
        awq_scale_candidates(
            activations.abs().mean(dim=0),
            _awq_weight_mean(linear.weight.detach().float(), qcfg.group_size),
            n_grid=4,
        )
    )
    expected_scale = None
    expected_loss = plain_mse
    for candidate in candidates:
        candidate_mse = replay_mse(candidate)
        if candidate_mse < expected_loss:
            expected_scale = candidate
            expected_loss = candidate_mse

    scale, search_loss = compute_sinq_awq_scale(linear, activations, qcfg, grid=4)

    assert search_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-8)
    if expected_scale is None:
        assert scale is None
    else:
        torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("width", (128, 137))
def test_asinq_step_proxy_reuses_folded_weight_storage(device, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    rng = torch.Generator().manual_seed(8809)
    weight = torch.randn((width, 96), generator=rng).to(device).T
    scale = torch.rand(width, generator=rng).to(device) + 0.125
    activation = torch.rand(width, generator=rng).to(device) + 0.125
    group = 64
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = _candidate_step_error(weight, activation, scale, group, 15)

    losses = []
    for block, step_scale, step_activation in zip(
        weight.double().split(group, dim=1), scale.double().split(group), activation.double().split(group), strict=True
    ):
        folded = block * step_scale
        step = (folded.amax(dim=1, keepdim=True) - folded.amin(dim=1, keepdim=True)) / 15
        losses.append((step / step_scale * step_activation).square())
    assert actual == pytest.approx(torch.cat(losses, dim=1).mean().item() / 12, rel=1e-6)
    assert all(event.key != "aten::repeat_interleave" for event in profile.key_averages())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [19, 32, 43])
def test_asinq_proxy_matches_expanded_weighted_steps(device, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    from gptqmodel.quantization.sinq_awq import _candidate_step_error

    generator = torch.Generator().manual_seed(123)
    weight = torch.randn((9, width), generator=generator).to(device)
    activation = torch.linspace(0.1, 1.0, width, device=device)
    scale = torch.linspace(0.5, 2.0, width, device=device)
    group_size = 32
    folded = weight.cpu().double() * scale.cpu().double()
    steps = []
    for group in torch.split(folded, group_size, dim=1):
        steps.append(((group.amax(1) - group.amin(1)) / 15).unsqueeze(1).expand_as(group))
    expanded = torch.cat(steps, dim=1)
    expected = ((expanded / scale.cpu().double()).square() * activation.cpu().double().square()).mean() / 12

    assert _candidate_step_error(weight, activation, scale, group_size, 15) == pytest.approx(
        expected.item(), rel=1e-6,
    )


def test_asinq_candidate_proxy_uses_compact_group_workspace():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    from gptqmodel.quantization.sinq_awq import _candidate_step_error

    device = torch.device("cuda", torch.cuda.current_device())
    weight = torch.randn((1024, 4096), device=device)
    activation = torch.linspace(0.1, 1.0, weight.shape[1], device=device)
    scale = torch.linspace(0.5, 2.0, weight.shape[1], device=device)
    _candidate_step_error(weight, activation, scale, 128, 15)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    score = _candidate_step_error(weight, activation, scale, 128, 15)
    peak = torch.cuda.max_memory_allocated(device) - before

    assert 0 < score < float("inf")
    assert peak < 3 * weight.nbytes
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        _candidate_step_error(weight, activation, scale, 128, 15)
    assert not any(
        event.name in ("aten::square_", "aten::mul_") and event.input_shapes[0] == list(weight.shape)
        for event in profile.events()
    )


def test_sinq_awq_two_stage_matches_full_grid(monkeypatch):
    """The proxy's top four candidates contain the full-grid winner."""

    torch.manual_seed(0)
    linear = nn.Linear(256, 256, bias=False)
    activations = torch.randn(64, 256)
    qcfg = SINQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False))

    mode = {"name": "full"}
    counts = {"full": 0, "two-stage": 0}
    original = SINQ._quantize_tensor

    def counted(self, *args, **kwargs):
        counts[mode["name"]] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SINQ, "_quantize_tensor", counted)

    started = time.perf_counter()
    full_scale, full_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=20, search="full"
    )
    full_seconds = time.perf_counter() - started

    mode["name"] = "two-stage"
    started = time.perf_counter()
    two_scale, two_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=20, search="two-stage", topk=4
    )
    two_seconds = time.perf_counter() - started

    print(
        f"full={full_seconds:.3f}s ({counts['full']} fits), "
        f"two-stage={two_seconds:.3f}s ({counts['two-stage']} fits)"
    )
    assert counts["full"] == 21
    assert counts["two-stage"] == 5
    assert abs(two_error - full_error) < 1e-5
    assert (two_scale is None) == (full_scale is None)
    if two_scale is not None:
        assert torch.equal(two_scale, full_scale)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("search", ["full", "two-stage"])
def test_sinq_awq_search_scalar_reads_do_not_scale_with_grid(device, search):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, device=device, dtype=torch.float32)
    activations = torch.randn(32, 64, device=device)
    qcfg = SINQConfig(
        bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False)
    )

    def scalar_reads(grid):
        compute_sinq_awq_scale(
            linear, activations, qcfg, grid=grid, search=search, topk=2
        )
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            compute_sinq_awq_scale(
                linear, activations, qcfg, grid=grid, search=search, topk=2
            )
        return sum(
            event.count
            for event in profile.key_averages()
            if event.key in ("aten::item", "aten::_local_scalar_dense")
        )

    small_grid = scalar_reads(4)
    large_grid = scalar_reads(8)

    assert small_grid > 0
    assert large_grid == small_grid


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sinq_awq_top_candidates_tie_breaks_by_index(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    generator = torch.Generator().manual_seed(123)
    weight = torch.randn((9, 64), generator=generator).to(device)
    x_mean = torch.linspace(0.1, 1.0, 64, device=device)
    scale = torch.linspace(0.5, 2.0, 64, device=device)
    candidates = [scale.clone() for _ in range(6)]

    assert _top_candidates(weight, x_mean, candidates, 32, 15, 3) == [0, 1, 2]
    assert _top_candidates(weight, x_mean, candidates, 32, 15, 8) == [0, 1, 2, 3, 4, 5]


def test_sinq_awq_search_rejects_unrepresentable_candidate(monkeypatch):
    linear = _make_linear(64, 32, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(1e20)
    activations = torch.ones(8, 64)
    qcfg = SINQConfig(
        bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False)
    )
    bad = torch.full((64,), 1e30)
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq.awq_scale_candidates",
        lambda *args, **kwargs: iter([bad]),
    )

    with pytest.raises(ValueError, match="representable range"):
        compute_sinq_awq_scale(linear, activations, qcfg, grid=2)


def test_sinq_awq_two_stage_keeps_structured_gain():
    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 0.05)
        linear.weight[:, :8] *= 8.0
    activations = torch.randn(512, 64)
    activations[:, :8] *= 25.0
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    plain = SINQ(linear, qcfg)
    plain_replay = plain.quantize()[0]
    plain_effective = plain_replay * plain.sinq_scale
    reference = activations @ linear.weight.T
    plain_mse = (activations @ plain_effective.T - reference).square().mean().item()

    full_scale, full_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8, search="full"
    )
    two_scale, two_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8, search="two-stage", topk=4
    )

    assert abs(two_error - full_error) < 1e-5
    assert two_scale is not None
    assert torch.equal(two_scale, full_scale)
    assert two_error < plain_mse * 0.85


@pytest.mark.parametrize(
    ("tiling_mode", "codebook", "bits"),
    [("2d", "uniform", 4), ("1d", "nf4", 4)],
)
def test_sinq_awq_two_stage_falls_back_to_full_grid(tiling_mode, codebook, bits):
    """The step proxy only ranks 1D uniform SINQ; other layouts keep the full grid."""

    linear = _make_linear(64, 32, dtype=torch.float32)
    activations = torch.randn(128, 64)
    qcfg = SINQConfig(
        bits=bits,
        group_size=32,
        tiling_mode=tiling_mode,
        codebook=codebook,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    full_scale, full_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=4, search="full"
    )
    two_scale, two_error = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=4, search="two-stage", topk=2
    )

    assert two_error == full_error
    assert (two_scale is None) == (full_scale is None)
    if two_scale is not None:
        assert torch.equal(two_scale, full_scale)


class _TinyCaptureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.first = nn.Linear(8, 8, bias=False)
        self.second = nn.Linear(8, 8, bias=False)

    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        return self.second(self.first(hidden))


def test_sinq_awq_capture_linear_inputs_uses_native_rows():
    model = _TinyCaptureModel()
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    single_first = model.embed(input_ids).reshape(-1, 8)
    expected_first = torch.cat((single_first, single_first), dim=0)
    expected_second = torch.cat(
        (model.first(single_first), model.first(single_first)), dim=0
    )

    features, samples, tokens = capture_linear_inputs(
        model,
        [{"input_ids": input_ids}, {"input_ids": input_ids}],
        {"first": model.first, "second": model.second},
        device=torch.device("cpu"),
        max_samples=2,
    )

    assert samples == 2
    assert tokens == 16
    torch.testing.assert_close(features["first"], expected_first)
    torch.testing.assert_close(features["second"], expected_second)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_sinq_awq_capture_shares_identical_rows_and_preserves_mutation(device):
    class Projections(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(8, 4, device=device)
            self.k = nn.Linear(8, 4, device=device)
            self.v = nn.Linear(8, 4, device=device)

        def forward(self, activations, mutate):
            rows = activations.clone()
            self.q(rows)
            self.k(rows)
            if mutate:
                rows.add_(1)
            self.v(rows)

    model = Projections().eval()
    rows = torch.arange(8, dtype=torch.float32, device=device).view(1, 1, 8)
    batches = [{"activations": rows, "mutate": False}, {"activations": rows, "mutate": True}]
    features, _, _ = capture_linear_inputs(
        model, batches, dict(model.named_children()), device=torch.device(device), max_samples=2,
    )
    expected = rows.cpu().reshape(-1, 8)
    torch.testing.assert_close(features["q"], expected.repeat(2, 1))
    torch.testing.assert_close(features["k"], features["q"])
    torch.testing.assert_close(features["v"], torch.cat([expected, expected + 1]))
    assert features["q"] is features["k"]
    assert features["q"] is not features["v"]


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("routed", [False, True])
def test_sinq_awq_capture_drops_left_and_right_padding(flatten, routed):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 4)

        def forward(self, input_ids, attention_mask):
            rows = self.embed(input_ids)
            return self.proj(rows.flatten(0, 1) if flatten else rows)

    model = Model().eval()
    ids = torch.tensor([[0, 1, 2], [3, 0, 0]])
    mask = ids.ne(0)
    test_rows = ids.masked_select(mask)
    features, samples, tokens = capture_linear_inputs(
        model, [{"input_ids": ids, "attention_mask": mask}], {"proj": model.proj},
        device=torch.device("cpu"), max_samples=1,
        is_routed=lambda _name: routed,
    )
    assert samples == 1
    assert tokens == 3
    torch.testing.assert_close(features["proj"], model.embed(ids.flatten() if routed else test_rows))


def test_sinq_awq_capture_chunks_bound_resident_inputs(monkeypatch):
    import gptqmodel.quantization.sinq_awq as sinq_awq

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.first = nn.Linear(8, 8, bias=False)
            self.second = nn.Linear(8, 8, bias=False)
            self.third = nn.Linear(8, 8, bias=False)

        def forward(self, input_ids):
            hidden = self.embed(input_ids)
            return self.third(self.second(self.first(hidden)))

    torch.manual_seed(0)
    model = TinyModel().eval()
    batch_list = [
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        {"input_ids": torch.tensor([[5, 6, 7, 8]])},
    ]
    qcfg = SINQConfig(
        bits=4,
        group_size=8,
        awq=True,
        awq_samples=2,
        awq_grid=2,
        awq_search="full",
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    # 8 captured rows times 8 input channels times FP32 bytes: 256 per target.
    # A 300-byte budget fits one target at a time.
    budget = 300
    monkeypatch.setattr(sinq_awq, "_CAPTURE_BUDGET_BYTES", budget, raising=False)
    original_capture = sinq_awq.capture_linear_inputs
    calls = []

    def recording_capture(*args, **kwargs):
        features, samples, tokens = original_capture(*args, **kwargs)
        unique = {id(tensor): tensor for tensor in features.values()}
        live = sum(tensor.numel() * tensor.element_size() for tensor in unique.values())
        calls.append((tuple(features), live))
        return features, samples, tokens

    monkeypatch.setattr(sinq_awq, "capture_linear_inputs", recording_capture)

    result = compute_sinq_awq_scales(
        model,
        iter(batch_list),
        qcfg,
        device=torch.device("cpu"),
        max_samples=2,
        grid=2,
    )

    assert len(calls) == 3
    assert [names for names, _ in calls] == [
        ("first",),
        ("second",),
        ("third",),
    ]
    assert max(live for _, live in calls) <= budget
    assert result.samples == 2
    assert result.tokens == 8

    ids = torch.cat([batch["input_ids"] for batch in batch_list], dim=0)
    with torch.no_grad():
        first_input = model.embed(ids).reshape(-1, 8)
        second_input = model.first(first_input)
        third_input = model.second(second_input)
    expected = {}
    for name, module, activations in (
        ("first", model.first, first_input),
        ("second", model.second, second_input),
        ("third", model.third, third_input),
    ):
        expected[name], _ = compute_sinq_awq_scale(
            module, activations, qcfg, grid=2, search="full"
        )
    assert not result.skipped
    assert set(result.scales) | set(result.plain) == set(expected)
    for name, scale in expected.items():
        if scale is None:
            assert name in result.plain
            assert name not in result.scales
        else:
            assert name in result.scales
            torch.testing.assert_close(result.scales[name], scale, rtol=0, atol=0)


def test_sinq_awq_capture_executes_requested_native_lm_head():
    from gptqmodel.models.ports.nanbeige.configuration_nanbeige import NanbeigeConfig
    from gptqmodel.models.ports.nanbeige.modeling_nanbeige import NanbeigeForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = NanbeigeForCausalLM(NanbeigeConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=4, head_dim=16, num_loops=1,
            max_position_embeddings=64, tie_word_embeddings=False,
        )).eval()
    row = {"input_ids": torch.arange(32).unsqueeze(0)}
    with torch.inference_mode():
        native = model.get_decoder()(**row).last_hidden_state
    qcfg = SINQConfig(bits=4, group_size=32, awq=True, lm_head=True, offload=OffloadConfig(enabled=False))
    expected, _ = compute_sinq_awq_scale(model.lm_head, native, qcfg, grid=4)
    assert expected is not None
    result = compute_sinq_awq_scales(
        model, [row], qcfg, device=torch.device("cpu"), max_samples=1, grid=4,
    )
    assert "lm_head" not in result.skipped
    torch.testing.assert_close(result.scales["lm_head"], expected, rtol=0, atol=0)

    for disabled in (
        SINQConfig(bits=4, group_size=32, awq=True, lm_head=False, offload=OffloadConfig(enabled=False)),
        SINQConfig(bits=4, group_size=32, awq=True, lm_head=True, offload=OffloadConfig(enabled=False),
                   dynamic={"-:lm_head": {}}),
    ):
        captures = []
        hook = model.lm_head.register_forward_hook(lambda *_args: captures.append(True))
        try:
            result = compute_sinq_awq_scales(
                model, [row], disabled, device=torch.device("cpu"), max_samples=1, grid=4,
            )
        finally:
            hook.remove()
        assert not captures
        assert not any("lm_head" in names for names in (result.scales, result.plain, result.skipped))


def test_sinq_awq_target_linears_excludes_resolved_output_head():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Linear(32, 32)
            self.output_projection = nn.Linear(32, 64)

        def get_output_embeddings(self):
            return self.output_projection

    qcfg = SINQConfig(bits=4, group_size=32, awq=True, offload=OffloadConfig(enabled=False))
    model = Model()

    assert "output_projection" in _target_linears(model, lm_head=True, qcfg=qcfg)
    assert "output_projection" not in _target_linears(model, lm_head=False, qcfg=qcfg)
    assert "output_projection" not in _target_linears(
        model, lm_head=False, qcfg=qcfg, lm_head_name="output_projection"
    )

    class PropertyHeadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Linear(32, 32)
            self.output_projection = nn.Linear(32, 64)

        @property
        def lm_head(self):
            return self.output_projection

    assert "output_projection" not in _target_linears(
        PropertyHeadModel(), lm_head=False, qcfg=qcfg
    )

    class NestedHeadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.layers = nn.Linear(32, 32)
            self.language_model.lm_head = nn.Linear(32, 64)

    nested = NestedHeadModel()
    assert "language_model.lm_head" not in _target_linears(
        nested, lm_head=False, qcfg=qcfg, lm_head_name="language_model.lm_head"
    )


class _TinyHeadMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden):
        return self.down_proj(self.up_proj(hidden))


class _TinyHeadBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = _TinyHeadMLP(hidden_size)

    def forward(self, hidden):
        return self.mlp(hidden)


class _TinyHeadModel(nn.Module):
    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(64, hidden_size)
        self.model.layers = nn.ModuleList([_TinyHeadBlock(hidden_size)])
        self.output_projection = nn.Linear(hidden_size, 64, bias=False)
        self.config = SimpleNamespace(
            use_cache=False,
            tie_word_embeddings=False,
            model_type="tiny_sinq_head_test",
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.model.embed(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return self.output_projection(hidden)


class _TinyHeadQModel(BaseQModel):
    lm_head = "output_projection"
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "mlp": ("up_proj:0", "down_proj:1"),
        },
    ]


@pytest.mark.parametrize("lm_head", [False, True])
def test_sinq_awq_wrapper_uses_definition_output_head_name(lm_head):
    torch.manual_seed(0)
    native = _TinyHeadModel().eval()
    qcfg = SINQConfig(
        bits=4,
        group_size=16,
        awq=True,
        awq_samples=1,
        awq_grid=2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
        lm_head=lm_head,
    )
    wrapper = _TinyHeadQModel(
        model=native,
        quantized=False,
        quantization=qcfg,
        tokenizer=None,
    )
    wrapper.quantize(
        CalibrationConfig(dataset=[[1, 2, 3, 4]], batch_size=1, min_length=0),
        backend=BACKEND.TORCH,
    )

    stats = wrapper.sinq_awq_stats
    names = set(stats.scales) | set(stats.plain) | set(stats.skipped)
    expected = {
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    }
    if lm_head:
        assert names == expected | {"output_projection"}
        assert isinstance(wrapper.model.output_projection, SinqLinear)
    else:
        assert names == expected
        assert isinstance(wrapper.model.output_projection, nn.Linear)


def test_sinq_awq_scales_use_model_relative_module_names(monkeypatch):
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 8, bias=False)

        def forward(self, input_ids):
            return self.proj(self.embed(input_ids))

    observed = {}

    def fake_search(linear, activations, qcfg, *, grid=20, search="full", topk=4):
        observed["in_features"] = linear.in_features
        observed["rows"] = activations.shape[0]
        observed["grid"] = grid
        observed["search"] = search
        observed["topk"] = topk
        return torch.ones(linear.in_features), 0.0

    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq.compute_sinq_awq_scale", fake_search
    )
    model = TinyModel()
    result = compute_sinq_awq_scales(
        model,
        [{"input_ids": torch.tensor([[1, 2, 3, 4]])}],
        SINQConfig(bits=4, group_size=8, awq=True, awq_samples=1, awq_grid=4),
        device=torch.device("cpu"),
        max_samples=1,
        grid=4,
    )

    assert set(result.scales) == {"proj"}
    torch.testing.assert_close(result.scales["proj"], torch.ones(8))
    assert observed == {
        "in_features": 8,
        "rows": 4,
        "grid": 4,
        "search": "two-stage",
        "topk": 4,
    }
    assert result.samples == 1
    assert result.tokens == 4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("widths", [(8,), (7, 8, 7), (7, 0, 7)])
def test_sinq_awq_layout_mismatch_is_skipped(device, widths):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    class MismatchLinear(nn.Linear):
        def __init__(self):
            super().__init__(7, 8, bias=False)

        def forward(self, x):
            return x

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.valid = nn.Linear(8, 8, bias=False)
            self.proj = MismatchLinear()

        def forward(self, input_ids, width):
            hidden = self.embed(input_ids)
            return self.valid(hidden), self.proj(hidden if width == 8 else hidden[..., :width])

    qcfg = SINQConfig(
        bits=4, group_size=8, awq=True, offload=OffloadConfig(enabled=False),
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    result = compute_sinq_awq_scales(
        TinyModel().to(device),
        [{"input_ids": ids, "width": width} for width in widths],
        qcfg,
        device=torch.device(device),
        max_samples=len(widths),
        grid=4,
    )

    assert result.skipped == ["proj"]
    assert set(result.scales) | set(result.plain) == {"valid"}
    assert result.samples == len(widths)
    assert result.tokens == ids.numel() * len(widths)


def test_sinq_awq_numerical_failure_propagates():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.proj.weight[0, 0] = float("nan")

        def forward(self, input_ids):
            return self.proj(self.embed(input_ids))

    qcfg = SINQConfig(
        bits=4, group_size=8, awq=True, awq_samples=1, awq_grid=4,
        offload=OffloadConfig(enabled=False),
    )
    with pytest.raises(ValueError, match="SINQ fit produced non-finite values"):
        compute_sinq_awq_scales(
            TinyModel(),
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}],
            qcfg,
            device=torch.device("cpu"),
            max_samples=1,
            grid=4,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_sinq_awq_nonfinite_score_propagates(device, bad_value):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    model = _TinyCaptureModel().to(device)
    ids = torch.tensor([[1, 2, 3, 4]])
    qcfg = SINQConfig(bits=4, group_size=8, awq=True, awq_topk=2, offload=OffloadConfig(enabled=False))
    options = {"device": torch.device(device), "max_samples": 1, "grid": 4}
    clean = compute_sinq_awq_scales(model, [{"input_ids": ids}], qcfg, **options)
    assert set(clean.scales) | set(clean.plain) == {"first", "second"}
    assert not clean.skipped

    with torch.no_grad():
        model.embed.weight[1, 0] = bad_value
    with pytest.raises(ValueError, match="A-SINQ search produced a non-finite loss"):
        compute_sinq_awq_scales(model, [{"input_ids": ids}], qcfg, **options)


def test_sinq_awq_search_rejects_when_no_candidate_can_be_stored():
    linear = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1e10)
        linear.weight[:, ::2].neg_()
    qcfg = SINQConfig(bits=4, group_size=8, kurtosis_threshold=None, offload=OffloadConfig(enabled=False))

    with pytest.raises(ValueError, match="no candidate with finite positive FP16 row scales"):
        compute_sinq_awq_scale(linear, torch.ones(4, 8), qcfg, grid=4)


def test_sinq_awq_width_mismatch_raises_layout_error():
    from gptqmodel.quantization.sinq_awq import SinqAwqLayoutError

    linear = nn.Linear(8, 8, bias=False)
    activations = torch.zeros(4, 7)
    qcfg = SINQConfig(bits=4, group_size=8, offload=OffloadConfig(enabled=False))

    with pytest.raises(SinqAwqLayoutError, match="activation width 7"):
        compute_sinq_awq_scale(linear, activations, qcfg, grid=4)


def test_sinq_awq_targets_include_conv1d():
    from transformers import Conv1D

    class ConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Conv1D(16, 8)
            self.head = nn.Linear(16, 4, bias=False)

        def forward(self, x):
            return self.head(self.proj(x))

    targets = _target_linears(
        ConvModel(),
        lm_head=False,
        qcfg=SINQConfig(bits=4, group_size=8, awq=True, offload=OffloadConfig(enabled=False)),
    )

    assert set(targets) == {"proj", "head"}
    assert isinstance(targets["proj"], Conv1D)
    assert isinstance(targets["head"], nn.Linear)


def test_sinq_awq_conv1d_search_matches_transposed_linear():
    from transformers import Conv1D

    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 0.05)
        linear.weight[:, :8] *= 8.0
    conv = Conv1D(nf=32, nx=64)
    with torch.no_grad():
        conv.weight.copy_(linear.weight.t())
        conv.bias.zero_()

    activations = torch.randn(512, 64)
    activations[:, :8] *= 25.0
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )

    conv_scale, conv_loss = compute_sinq_awq_scale(conv, activations, qcfg, grid=8)
    linear_scale, linear_loss = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8
    )

    assert conv_scale is not None
    torch.testing.assert_close(conv_scale, linear_scale, rtol=0, atol=0)
    assert conv_loss == pytest.approx(linear_loss, rel=1e-6, abs=1e-8)

    # Conv1D stores ``[in, out]``, so the fitted column scale multiplies rows
    # and the replay must reconstruct ``x @ weight``, not its transpose.
    task = SINQ(conv, qcfg, awq_scale=conv_scale)
    replay = task.quantize()[0]
    effective = replay.t() * task.sinq_scale
    reference = activations @ conv.weight
    mse = (activations @ effective.t() - reference).square().mean().item()
    assert mse == pytest.approx(conv_loss, rel=1e-5, abs=1e-8)


def test_sinq_awq_owned_and_structural_conv1d_targets_and_scale():
    from gptqmodel_torch.conv1d import Conv1D as OwnedConv1D

    class Conv1D(nn.Module):
        def __init__(self, nf, nx):
            super().__init__()
            self.nf = nf
            self.nx = nx
            self.weight = nn.Parameter(torch.empty(nx, nf))
            self.bias = nn.Parameter(torch.zeros(nf))

        def forward(self, x):
            return x @ self.weight + self.bias

    class ConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.owned = OwnedConv1D(16, 8)
            self.external = Conv1D(12, 8)
            self.head = nn.Linear(12, 4, bias=False)
            self.bad_conv = nn.Conv1d(8, 12, kernel_size=1)

            class WrongNfConv1D(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.nf = 4
                    self.weight = nn.Parameter(torch.randn(8, 12))

            self.bad_named = WrongNfConv1D()

    targets = _target_linears(
        ConvModel(),
        lm_head=False,
        qcfg=SINQConfig(bits=4, group_size=8, awq=True, offload=OffloadConfig(enabled=False)),
    )
    assert set(targets) == {"owned", "external", "head"}
    assert isinstance(targets["owned"], OwnedConv1D)
    assert isinstance(targets["external"], Conv1D)
    assert isinstance(targets["head"], nn.Linear)

    torch.manual_seed(0)
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(32, 64) * 0.05)
        linear.weight[:, :8] *= 8.0
    activations = torch.randn(512, 64)
    activations[:, :8] *= 25.0
    qcfg = SINQConfig(
        bits=4,
        group_size=32,
        kurtosis_threshold=None,
        offload=OffloadConfig(enabled=False),
    )
    linear_scale, linear_loss = compute_sinq_awq_scale(
        linear, activations, qcfg, grid=8
    )

    for conv in (OwnedConv1D(32, 64), Conv1D(32, 64)):
        with torch.no_grad():
            conv.weight.copy_(linear.weight.t())
            conv.bias.zero_()
        conv_scale, conv_loss = compute_sinq_awq_scale(
            conv, activations, qcfg, grid=8
        )
        assert conv_scale is not None
        torch.testing.assert_close(conv_scale, linear_scale, rtol=0, atol=0)
        assert conv_loss == pytest.approx(linear_loss, rel=1e-6, abs=1e-8)

        task = SINQ(conv, qcfg, awq_scale=conv_scale)
        replay = task.quantize()[0]
        effective = replay.t() * task.sinq_scale
        reference = activations @ conv.weight
        mse = (activations @ effective.t() - reference).square().mean().item()
        assert mse == pytest.approx(conv_loss, rel=1e-5, abs=1e-8)

    with pytest.raises(TypeError, match="nn.Linear or transformers.Conv1D"):
        compute_sinq_awq_scale(
            torch.nn.Conv1d(64, 32, kernel_size=1, bias=False),
            activations,
            qcfg,
            grid=8,
        )


def test_sinq_awq_warns_when_no_target_layers():
    class EmbeddingOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)

        def forward(self, input_ids):
            return self.embed(input_ids)

    messages = []

    class Logger:
        def warn(self, message):
            messages.append(message)

    result = compute_sinq_awq_scales(
        EmbeddingOnly(),
        [{"input_ids": torch.tensor([[1, 2]])}],
        SINQConfig(
            bits=4,
            group_size=8,
            awq=True,
            awq_samples=1,
            awq_grid=2,
            offload=OffloadConfig(enabled=False),
        ),
        device=torch.device("cpu"),
        max_samples=1,
        logger=Logger(),
    )

    assert result.scales == {}
    assert any(
        "transformers.Conv1D" in message and "plain SINQ" in message
        for message in messages
    )


@pytest.mark.slow
@pytest.mark.parametrize("external", [False, True], ids=["owned", "external"])
def test_sinq_awq_conv1d_tiny_model_calibrates_and_quantizes(tmp_path, external):
    from transformers import GPT2Config, GPT2LMHeadModel
    from transformers.pytorch_utils import Conv1D as ExternalConv1D

    from gptqmodel.models.ports.runtime import Conv1D
    from tests.tiny_tokenizer import write_tiny_tokenizer

    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=1,
        n_head=2,
        n_embd=32,
        n_positions=64,
        vocab_size=64,
        bos_token_id=0,
        eos_token_id=2,
        pad_token_id=0,
    )
    source = GPT2LMHeadModel(config)
    source.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)

    qcfg = SINQConfig(
        bits=4,
        group_size=16,
        awq=True,
        awq_samples=1,
        awq_grid=2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    name = "transformer.h.0.self_attn.fused_qkv"
    if external:
        model.model.set_submodule(name, source.transformer.h[0].attn.c_attn)
    dense_targets = {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, (nn.Linear, Conv1D, ExternalConv1D)) and name != "lm_head"
    }
    conv_names = {
        name
        for name, module in dense_targets.items()
        if isinstance(module, (Conv1D, ExternalConv1D))
    }
    assert len(conv_names) == 4
    conv_shapes = {name: dense_targets[name].weight.shape for name in conv_names}

    text = "the quick brown fox jumps over the lazy dog " * 4
    model.quantize(CalibrationConfig(dataset=[text], batch_size=1, min_length=0))

    stats = model.sinq_awq_stats
    assert stats is not None
    assert stats.samples == 1
    assert len(stats.scales) + len(stats.plain) + len(stats.skipped) == len(
        dense_targets
    )
    assert conv_names <= set(stats.scales) | set(stats.plain)
    assert stats.scales
    for target, shape in conv_shapes.items():
        packed = model.model.get_submodule(target)
        assert isinstance(packed, SinqLinear), target
        assert (packed.in_features, packed.out_features) == shape


def test_sinq_awq_config_round_trip_and_validation():
    config = SINQConfig(
        bits=4,
        group_size=64,
        awq=True,
        awq_samples=8,
        awq_grid=12,
        awq_search="full",
        awq_topk=3,
        offload=OffloadConfig(enabled=False),
    )
    payload = config.to_dict()

    assert payload["awq"] is True
    assert payload["awq_samples"] == 8
    assert payload["awq_grid"] == 12
    assert payload["awq_search"] == "full"
    assert payload["awq_topk"] == 3
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SINQConfig)
    assert reloaded.awq is True
    assert reloaded.awq_samples == 8
    assert reloaded.awq_grid == 12
    assert reloaded.awq_search == "full"
    assert reloaded.awq_topk == 3

    defaults = SINQConfig(bits=4, group_size=64, awq=True)
    assert defaults.awq_search == "two-stage"
    assert defaults.awq_topk == 4

    with pytest.raises(ValueError, match="awq_samples"):
        SINQConfig(awq_samples=0)
    with pytest.raises(ValueError, match="awq_grid"):
        SINQConfig(awq_grid=1)
    with pytest.raises(ValueError, match="awq_search"):
        SINQConfig(awq_search="probe")
    with pytest.raises(ValueError, match="awq_topk"):
        SINQConfig(awq_topk=0)
    with pytest.raises(TypeError, match="awq"):
        SINQConfig(awq="yes")


def test_sinq_awq_forces_a_materialized_model_load():
    """A-SINQ calibrates the dense model, so the meta offload shell cannot be used.

    ``offload_to_disk`` defaults to True for weight-only methods; leaving it on
    builds a meta shell and ``_calibrate_sinq_awq`` then fails with
    "the model is still on the meta device".
    """

    assert SINQConfig(bits=4, group_size=64, awq=True).offload.enabled is False
    # Plain SINQ keeps the streaming default.
    assert SINQConfig(bits=4, group_size=64).offload.enabled is True


@pytest.mark.slow
def test_sinq_awq_tiny_model_requires_and_uses_calibration(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_tokenizer import write_tiny_tokenizer

    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen2ForCausalLM(config).save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)

    qcfg = SINQConfig(
        bits=4,
        group_size=16,
        awq=True,
        awq_samples=1,
        awq_grid=2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    with pytest.raises(ValueError, match="requires CalibrationConfig.dataset"):
        model.quantize()

    text = "the quick brown fox jumps over the lazy dog " * 4
    model.quantize(
        CalibrationConfig(dataset=[text], batch_size=1, min_length=0)
    )

    stats = model.sinq_awq_stats
    assert stats is not None
    assert stats.samples == 1
    assert stats.scales
    # Every target linear is either calibrated, kept on plain SINQ, or skipped;
    # which side of the search a random tiny layer lands on is data-dependent.
    assert len(stats.scales) + len(stats.plain) + len(stats.skipped) == 7
    calibrated = next(iter(stats.scales))
    assert calibrated.startswith("model.layers.0.")
    linear = model.model.get_submodule(calibrated)
    assert isinstance(linear, SinqLinear)
    assert bool((linear.sinq_scale != 1).any())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_sinq_awq_search_keeps_scale_selection_under_autocast(device):
    gen = torch.Generator().manual_seed(7)
    linear = nn.Linear(64, 32, bias=False)
    # Account for the initial linear's random draws without mutating global RNG.
    torch.rand(linear.weight.shape, generator=gen)
    with torch.no_grad():
        linear.weight.copy_(torch.randn((32, 64), generator=gen) * 0.05)
        linear.weight[:, :8].mul_(3)
    linear = linear.to(device)
    rows = torch.randn(64, 64, generator=gen).to(device)
    rows[:, :8].mul_(7)
    config = SINQConfig(bits=4, group_size=32, kurtosis_threshold=None, offload=OffloadConfig(enabled=False))
    ordinary, loss = compute_sinq_awq_scale(linear, rows, config, grid=8)
    with torch.autocast(device, dtype=torch.bfloat16):
        selected, cast_loss = compute_sinq_awq_scale(linear, rows, config, grid=8)
    assert ordinary is not None and selected is not None
    torch.testing.assert_close(selected, ordinary, rtol=0, atol=0)
    assert cast_loss == loss


def test_sinq_awq_normalizes_partial_group_against_its_own_range():
    w = torch.tensor([[0.5, 1.0, 0.002, 0.001], [2.0, 1.0, 0.006, 0.001]])
    groups = w.double().abs().split(3, dim=1)
    expected = torch.cat([(group / (group.amax(1, keepdim=True) + 1e-6)).mean(0)
                          for group in groups]).float()
    torch.testing.assert_close(_awq_weight_mean(w, 3), expected, rtol=1e-6, atol=1e-6)


def test_sinq_awq_calibrates_the_dynamic_weight_grid():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        embed = nn.Embedding(64, 32)
        proj = nn.Linear(32, 16, bias=False)
    model = nn.Sequential(embed, proj).eval()
    with torch.no_grad():
        embed.weight[:, :8].mul_(5)
        proj.weight[:, :8].mul_(3)
    ids = torch.arange(64)[None]
    rows = embed(ids).detach().reshape(-1, 32).double()
    weight = proj.weight.detach().double()
    config = SINQConfig(bits=4, group_size=16, awq=True, awq_search="full",
                        offload=OffloadConfig(enabled=False), dynamic={"+:1": {"bits": 2, "group_size": 8}})
    actual_grid = SINQConfig(bits=2, group_size=8, awq=True, awq_search="full", offload=OffloadConfig(enabled=False))
    result = compute_sinq_awq_scales(model, [{"input": ids}], config,
                                     device=torch.device("cpu"), max_samples=1, grid=8)
    expected_scale, _ = compute_sinq_awq_scale(proj, rows.float(), actual_grid, grid=8, search="full")
    assert expected_scale is not None
    selected = result.scales["1"]
    torch.testing.assert_close(selected, expected_scale, rtol=0, atol=0)

    def mse(scale):
        task = SINQ(proj, actual_grid, awq_scale=scale)
        replay = task.quantize()[0]
        effective = apply_sinq_scale(replay.double(), task.sinq_scale.double(), 8)
        return float((rows @ (effective - weight).T).square().mean())

    assert mse(selected) < mse(None)


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_group_gate_diagnostics_reuse_fit_chunk_count(device, tiling_mode, monkeypatch):
    from gptqmodel.quantization import sinq as sinq_module
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    class CountIntegerReads(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default and args[0].dtype == torch.int64:
                self.count += 1
            return func(*args, **(kwargs or {}))

    module = nn.Linear(32, 16, bias=False, device=device)
    generator = torch.Generator().manual_seed(9114)
    weight = torch.randn(module.weight.shape, generator=generator).to(device)
    weight[0, 8] = 80.0
    config = SINQConfig(bits=4, group_size=8, tiling_mode=tiling_mode, gate_scope="group",
                        sinkhorn_iters=2, kurtosis_threshold=5.0)
    task = SINQ(module, config)
    expected = task._quantize_tensor(weight, weight.dtype, kurtosis=100.0, apply_sinkhorn=False)
    with monkeypatch.context() as patch:
        patch.setattr(sinq_module, "_SINKHORN_CHUNK_ELEMENTS", 128)
        with CountIntegerReads() as reads:
            actual = task._quantize_tensor(weight, weight.dtype, kurtosis=100.0, apply_sinkhorn=False)

    assert reads.count == 4
    assert actual.applied_tiles == expected.applied_tiles == actual.total_tiles - 1
    for name in ("replay", "scale", "zero", "g_idx", "sinq_scale"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
