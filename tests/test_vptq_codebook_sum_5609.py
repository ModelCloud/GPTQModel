# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ must round the codebook sum once, not back to the FP16 codebook dtype.

Both selected centroids are finite FP16 values (32768), so their sum (65536)
is finite in FP32 and representable in BF16 but not in FP16. ``dequantize``
used to narrow the FP32 reduction to the codebook storage dtype before the
forward widened it to the activation dtype: the weight became FP16 inf and the
BF16 forward then returned NaN on the zero entries of the activation. The
reconstruction is now requested in the activation dtype and rounded once.

#5754 covers the other half: an FP16 *activation* cannot consume that 65536
either. The forward now keeps the decode and the product wide when the cached
codebook bound does not fit FP16, so a zero activation lane is no longer
``0 * inf = NaN``.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear._numerics import codebook_rounding_dtype
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _build(centroid: float, *, enable_norm: bool = False, bias: bool = False) -> VPTQLinear:
    module = VPTQLinear(
        bits=4,
        in_features=32,
        out_features=8,
        bias=bias,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.float16,
        group_size=-1,
        enable_norm=enable_norm,
    )
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(centroid)
        module.res_centroids.weight.fill_(centroid)
    return module


def test_vptq_bf16_forward_survives_a_finite_fp16_codebook_sum():
    """The exact #5609 repro: 32768 + 32768 must decode to 65536 in BF16."""

    module = _build(32768.0)
    with torch.no_grad():
        x = torch.zeros(1, 32, dtype=torch.bfloat16)
        x[:, 0] = 0.25

        weight = module.dequantize(dtype=torch.bfloat16)
        assert weight.dtype is torch.bfloat16
        assert torch.isfinite(weight).all()
        assert torch.equal(weight, torch.full_like(weight, 65536.0))

        out = module(x)
        assert out.dtype is torch.bfloat16
        assert torch.isfinite(out).all()
        assert out[0, 0].item() == 16384.0
        assert torch.equal(out, torch.full_like(out, 16384.0))


@pytest.mark.parametrize(
    ("centroid", "expected"),
    [(32752.0, 65504.0), (32768.0, 65536.0)],
)
def test_vptq_codebook_sum_boundary_is_rounded_once(centroid, expected):
    """65504 is the largest FP16 sum; the next step already needs the wide dtype."""

    module = _build(centroid)
    fp16_weight = module.dequantize()
    assert fp16_weight.dtype is torch.float16
    if expected <= torch.finfo(torch.float16).max:
        assert fp16_weight[0, 0].item() == expected
    else:
        # The codebook storage dtype cannot hold the sum, so a BF16 forward
        # must not consume this narrowed tensor.
        assert not torch.isfinite(fp16_weight).all()

    weight = module.dequantize(dtype=torch.bfloat16)
    assert torch.isfinite(weight).all()
    assert torch.equal(weight, torch.full_like(weight, expected))


def test_vptq_bf16_normalization_product_keeps_the_wide_range():
    """The norm epilogue multiplies the sum before the single rounding."""

    module = _build(32768.0, enable_norm=True)
    with torch.no_grad():
        module.weight_scale.fill_(2.0)
        module.weight_bias.zero_()
        x = torch.zeros(1, 32, dtype=torch.bfloat16)
        x[:, 0] = 0.25

        weight = module.dequantize(dtype=torch.bfloat16)
        assert torch.isfinite(weight).all()
        assert torch.equal(weight, torch.full_like(weight, 131072.0))

        out = module(x)
        assert torch.isfinite(out).all()
        assert out[0, 0].item() == 32768.0
        assert torch.equal(out, torch.full_like(out, 32768.0))


@pytest.mark.parametrize(
    ("activation", "codebook", "expected"),
    [
        (torch.float16, torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        # The activation dtype holds every codebook value: keep the historical
        # codebook-dtype rounding so FP32/FP64 numerics stay bitwise identical.
        (torch.float32, torch.float16, torch.float16),
        (torch.float64, torch.float16, torch.float16),
        (torch.float32, torch.bfloat16, torch.bfloat16),
        # BF16 has FP16's range beat but a coarser mantissa: rounding to FP16
        # first can overflow, so round once to the activation dtype.
        (torch.bfloat16, torch.float16, torch.bfloat16),
        # FP16 cannot hold BF16's range; the codebook dtype stays the target.
        (torch.float16, torch.bfloat16, torch.bfloat16),
    ],
)
def test_codebook_rounding_dtype_policy(activation, codebook, expected):
    assert codebook_rounding_dtype(activation, codebook) is expected


def test_vptq_fp32_forward_keeps_the_codebook_dtype_rounding():
    """The fix must not silently change the established FP32 numerics."""

    module = _build(1000.0)
    with torch.no_grad():
        module.res_centroids.weight.fill_(0.125)
        x = torch.zeros(1, 32, dtype=torch.float32)
        x[:, 0] = 0.25
        out = module(x)

    # 1000.125 rounds to 1000 in FP16 before the FP32 dot product.
    assert torch.equal(out, torch.full_like(out, 250.0))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("offset", [15.98, 15.9912109375])
def test_vptq_range_bound_rounds_each_fp32_decode_stage(device, offset):
    module = VPTQLinear(
        bits=4,
        in_features=32,
        out_features=8,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.float32,
        group_size=-1,
        enable_norm=True,
    ).to(device)
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(65504.00390625)
        module.res_centroids.weight.fill_(0.001953125)
        module.weight_scale.fill_(1.0)
        module.weight_bias.fill_(offset)
        module.post_init()
        x = torch.zeros(2, 32, dtype=torch.float16, device=device)
        x[0, 0] = 0.375

        # At the upper offset, rounding the centroid sum first pushes the
        # affine result to 65520, the FP16 overflow midpoint.
        if offset == 15.9912109375:
            decoded = 65504.00390625 + 0.001953125 + offset
        else:
            decoded = 65504.0
        expected = torch.zeros_like(x[:, :8])
        expected[0, :] = decoded * 0.375
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("centroid", [1000.0, 32768.0])
def test_vptq_mps_forward_handles_codebook_range_and_bias(dtype, centroid):
    module = _build(centroid, bias=True).to("mps")
    with torch.no_grad():
        module.bias.fill_(0.375)
        module.post_init()
        x = torch.zeros(2, 32, dtype=dtype, device="mps")
        x[0, 0] = 0.25
        expected = torch.full_like(x[:, :8], 0.375)
        expected[0, :] = centroid * 0.5 + 0.375
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("centroid", "expected"),
    [(32752.0, 2096128.0), (32768.0, 2097152.0)],
)
def test_vptq_fp32_forward_keeps_a_finite_fp16_codebook_sum(device, centroid, expected):
    """An FP32 activation can hold a 65536 decode even when FP16 cannot."""

    module = _build(centroid).to(device)
    with torch.no_grad():
        x = torch.ones(1, 32, dtype=torch.float32, device=device)
        out = module(x)

    assert out.dtype is torch.float32
    assert torch.isfinite(out).all()
    assert out[0, 0].item() == expected
    assert torch.equal(out, torch.full_like(out, expected))


@pytest.mark.parametrize("device", DEVICES)
def test_vptq_bf16_forward_keeps_a_finite_fp32_codebook_sum(device):
    """A BF16 activation must not narrow a finite FP32 codebook sum to inf."""

    module = VPTQLinear(
        bits=4,
        in_features=32,
        out_features=8,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.float32,
        group_size=-1,
    ).to(device)
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(1.7e38)
        module.res_centroids.weight.fill_(1.7e38)

        stored = float(module.centroids.weight[0, 0].item())
        x = torch.zeros(2, 32, dtype=torch.bfloat16, device=device)
        x[0, 0] = 2.0**-120
        weight = torch.full((8, 32), 2 * stored, dtype=torch.float64, device=device)
        expected = (x.double() @ weight.T).to(x.dtype)
        actual = module(x)

    assert actual.dtype is torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_vptq_fp16_forward_survives_a_finite_fp16_codebook_sum():
    """The exact #5754 repro: FP16 must see 16384, not NaN, for a 65536 decode."""

    module = _build(32768.0)
    with torch.no_grad():
        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25

        out = module(x)

    assert out.dtype is torch.float16
    assert torch.isfinite(out).all()
    assert out[0, 0].item() == 16384.0
    assert torch.equal(out, torch.full_like(out, 16384.0))


@pytest.mark.parametrize(
    ("centroid", "expected"),
    [(32752.0, 16376.0), (32768.0, 16384.0)],
)
def test_vptq_fp16_codebook_sum_boundary_is_rounded_once(centroid, expected):
    """65504 fits FP16; 65536 widens the decode and rounds the product once."""

    module = _build(centroid)
    with torch.no_grad():
        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25
        out = module(x)

    assert out.dtype is torch.float16
    assert torch.isfinite(out).all()
    assert out[0, 0].item() == expected
    assert torch.equal(out, torch.full_like(out, expected))


def test_vptq_fp16_normalization_product_keeps_the_wide_range():
    """The norm epilogue can push a finite codebook sum past the FP16 range."""

    module = _build(32768.0, enable_norm=True)
    with torch.no_grad():
        module.weight_scale.fill_(2.0)
        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25

        out = module(x)

    assert out.dtype is torch.float16
    assert torch.isfinite(out).all()
    assert out[0, 0].item() == 32768.0
    assert torch.equal(out, torch.full_like(out, 32768.0))


def test_vptq_fp16_gate_tracks_an_in_place_codebook_change():
    """A live codebook edit must refresh the cached range answer."""

    module = _build(32752.0)
    with torch.no_grad():
        assert module._codebook_range_fits_dtype(torch.float16)
        module.centroids.weight.fill_(32768.0)
        module.res_centroids.weight.fill_(32768.0)
        # The in-place write bumps the version counter in the cache key.
        assert not module._codebook_range_fits_dtype(torch.float16)

        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25
        out = module(x)

    assert torch.equal(out, torch.full_like(out, 16384.0))


def test_vptq_fp16_outlier_codebook_overflow_still_widens():
    """Outlier columns replace base+residual columns, so compare their bound."""

    module = VPTQLinear(
        bits=4,
        in_features=32,
        out_features=8,
        bias=False,
        vector_lens=(4, 4),
        num_centroids=(4, 16),
        num_res_centroids=(-1, 2),
        npercent=25.0,
        dtype=torch.bfloat16,
        group_size=-1,
        enable_norm=False,
    ).eval()
    with torch.no_grad():
        module.indices.zero_()
        module.outlier_indices.zero_()
        module.centroids.weight.fill_(1.0)
        module.res_centroids.weight.fill_(1.0)
        module.outlier_centroids.weight.fill_(100000.0)
        assert not module._codebook_range_fits_dtype(torch.float16)

        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25
        expected = (x.double() @ module.dequantize(dtype=torch.float32).double().t()).to(
            torch.float16
        )
        out = module(x)

    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)


def test_vptq_fp16_bf16_codebook_rounds_wide_before_the_activation_cast():
    """A BF16 intermediate can round a sub-65504 sum up to 65536."""

    module = VPTQLinear(
        bits=4,
        in_features=32,
        out_features=8,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.bfloat16,
        group_size=-1,
        enable_norm=True,
    ).eval()
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(16384.0)
        module.res_centroids.weight.fill_(40.0)
        # (16384 + 40) * 3.984375 = 65439.375 <= FP16 max, but BF16 rounds
        # the product up to 65536, which is inf once cast to FP16.
        module.weight_scale.fill_(3.984375)
        module.weight_bias.zero_()
        assert not module._codebook_range_fits_dtype(torch.float16)

        x = torch.zeros(1, 32, dtype=torch.float16)
        x[:, 0] = 0.25
        expected = (x.double() @ module.dequantize(dtype=torch.float32).double().t()).to(
            torch.float16
        )
        out = module(x)

    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("centroid", [2.0 ** 124, 2.0 ** 127])
def test_cpu_bf16_dot_widens_fp32_codebook_reconstruction_when_needed(centroid):
    layer = VPTQLinear(
        bits=4, in_features=32, out_features=8, bias=False,
        vector_lens=(-1, 4), num_centroids=(-1, 16), num_res_centroids=(-1, 2),
        dtype=torch.float32, group_size=-1,
    ).eval()
    with torch.no_grad():
        layer.indices.zero_()
        layer.centroids.weight.fill_(centroid)
        layer.res_centroids.weight.fill_(centroid)
    layer.post_init()
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[0, 0] = 2.0 ** -120
    weight = torch.full((32, 8), 2 * centroid, dtype=torch.float64)
    expected = (x.double() @ weight).to(x.dtype)
    with torch.inference_mode():
        actual = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("centroid", [1.69e38, 1.7e38])
def test_cpu_vptq_bf16_dot_keeps_finite_fp32_reconstruction_wide(centroid):
    layer = VPTQLinear(
        bits=4, in_features=32, out_features=8, bias=False, vector_lens=(-1, 4),
        num_centroids=(-1, 16), num_res_centroids=(-1, 2), dtype=torch.float32,
        group_size=-1,
    ).eval()
    with torch.no_grad():
        layer.indices.zero_()
        layer.centroids.weight.fill_(centroid)
        layer.res_centroids.weight.fill_(centroid)
    layer.post_init()
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[0, 0] = 2.0 ** -120
    stored = float(layer.centroids.weight[0, 0])
    weight = torch.full((8, 32), 2 * stored, dtype=torch.float64)
    expected = (x.double() @ weight.T).to(x.dtype)
    with torch.inference_mode():
        decoded = layer.dequantize(torch.float32)
        actual = layer(x)
    assert torch.isfinite(decoded).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
