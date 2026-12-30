# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent mathematical checks for the SpQR two-level solver."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization.spqr import _loo_outlier_mask, fit_spqr_weight
from gptqmodel.quantization.spqr_codec import decode_spqr_weight


def _decode_oracle(result):
    out_features, in_features = result.out_features, result.in_features
    codes = torch.empty((out_features, in_features), dtype=torch.int64)
    for r in range(out_features):
        # Independent bit loop, deliberately not using the production unpacker.
        packed = result.qweight[r].tolist()
        for c in range(in_features):
            pos = c * 3
            value = 0
            for bit in range(3):
                p = pos + bit
                value |= ((packed[p // 8] >> (p % 8)) & 1) << bit
            codes[r, c] = value
    out = torch.empty((out_features, in_features), dtype=torch.float64)
    for r in range(out_features):
        rb = r // 16
        for c in range(in_features):
            g = c // 16
            # read group pair bits independently
            p = (g * 2) * 3
            packed = result.group_codes[r].tolist()
            s_code = 0
            z_code = 0
            for bit in range(3):
                q = p + bit
                s_code |= ((packed[q // 8] >> (q % 8)) & 1) << bit
                q2 = p + 3 + bit
                z_code |= ((packed[q2 // 8] >> (q2 % 8)) & 1) << bit
            scale = float(result.ss[rb, g]) * (s_code - float(result.zs[rb, g]))
            zero = float(result.sz[rb, g]) * (z_code - float(result.zz[rb, g]))
            out[r, c] = scale * (int(codes[r, c]) - zero)
    for row in range(out_features):
        for idx in range(int(result.rows[row]), int(result.rows[row + 1])):
            out[row, int(result.cols[idx])] = float(result.vals[idx])
    return out


@pytest.mark.parametrize("out_features", [1, 4, 17])
def test_exact_affine_representation_and_decode_oracle(out_features):
    pattern = torch.arange(16, dtype=torch.float32) % 8
    weight = pattern.repeat(out_features, 1)
    result = fit_spqr_weight(
        weight,
        hessian=None,
        group_size=16,
        row_group_size=16,
        outlier_relative_threshold=float("inf"),
        simplified_outliers=True,
    )
    assert result.nnz == 0
    decoded = _decode_oracle(result)
    torch.testing.assert_close(
        result.quantized_weight.double(),
        decoded,
        rtol=0,
        atol=1e-6,
    )
    torch.testing.assert_close(decoded, weight.double(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("constant", [0.0, 5.0, -5.0])
def test_constant_rows_are_exactly_representable(constant):
    weight = torch.full((16, 16), constant, dtype=torch.float32)
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=float("inf"),
        simplified_outliers=True,
    )
    decoded = _decode_oracle(result)
    torch.testing.assert_close(
        decoded, torch.full_like(decoded, constant), rtol=0, atol=1e-5
    )


@pytest.fixture(params=["cpu", "cuda"])
def solve_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("SpQR accelerator solver requires CUDA or ROCm")
    return torch.device(request.param)


@pytest.mark.parametrize("sign", [1, -1])
def test_narrow_one_sided_group_survives_second_level_storage(solve_device, sign):
    weight = (sign * (0.25 + torch.arange(16) * 1e-6)).repeat(2, 1).to(solve_device)
    result = fit_spqr_weight(weight, outlier_relative_threshold=float("inf"))

    decoded = _decode_oracle(result)
    assert result.nnz == 0
    torch.testing.assert_close(decoded, weight.cpu().double(), rtol=0, atol=1e-4)


def test_nearly_equal_scales_fit_through_fp16_second_level(solve_device):
    pattern = torch.arange(16, dtype=torch.float32) % 8 / 8
    larger = 1 + torch.finfo(torch.float32).eps
    weight = torch.stack((pattern, pattern * larger)).to(solve_device)
    result = fit_spqr_weight(weight, outlier_relative_threshold=float("inf"))

    assert result.nnz == 0
    torch.testing.assert_close(_decode_oracle(result), weight.cpu().double(), rtol=0, atol=3e-4)


def test_zero_row_does_not_set_scale_range_for_live_rows(solve_device):
    pattern = (torch.arange(16, device=solve_device) % 8).float() / 128
    live = torch.stack((pattern, 4 * pattern))
    weight = torch.cat((live, torch.zeros_like(live[:1])))
    control = fit_spqr_weight(live, outlier_relative_threshold=float("inf"))
    result = fit_spqr_weight(weight, outlier_relative_threshold=float("inf"))

    decoded = _decode_oracle(result)
    torch.testing.assert_close(decoded[:2], _decode_oracle(control), rtol=0, atol=0)
    assert torch.count_nonzero(decoded[2]) == 0


def test_zero_row_stays_zero_between_mixed_offset_grids(solve_device):
    pattern = (torch.arange(16, device=solve_device) % 8).float() / 128
    weight = torch.stack((pattern - 3 / 128, pattern + 1 / 128, torch.zeros_like(pattern)))
    result = fit_spqr_weight(weight, outlier_relative_threshold=float("inf"))

    decoded = _decode_oracle(result)
    assert torch.count_nonzero(decoded[2]) == 0
    torch.testing.assert_close(decoded[:2], weight[:2].cpu().double(), rtol=0, atol=2e-3)


def test_zero_hessian_falls_back_without_zeroing_weights(solve_device):
    weight = (torch.arange(16, device=solve_device) % 8).float().repeat(2, 1) / 16
    result = fit_spqr_weight(weight, torch.zeros(16, 16, device=solve_device))

    assert result.stats["fallback"]
    assert result.nnz == 0
    torch.testing.assert_close(_decode_oracle(result), weight.cpu().double(), rtol=0, atol=0)


def test_autocast_preserves_spqr_feedback(solve_device):
    generator = torch.Generator().manual_seed(4)
    weight = (torch.randn((17, 33), generator=generator) * 0.2).to(solve_device)
    activations = torch.randn((48, 33), generator=generator)
    hessian = (activations.T @ activations).to(solve_device)
    expected = fit_spqr_weight(weight, hessian, outlier_relative_threshold=float("inf"))
    with torch.autocast(solve_device.type, dtype=torch.bfloat16):
        autocast = fit_spqr_weight(weight, hessian, outlier_relative_threshold=float("inf"))
        assert torch.is_autocast_enabled(solve_device.type)

    assert torch.equal(autocast.qweight, expected.qweight)
    assert torch.equal(autocast.group_codes, expected.group_codes)
    torch.testing.assert_close(
        autocast.quantized_weight, expected.quantized_weight, rtol=0, atol=0,
    )


def test_spqr_propagates_fp16_outlier_rounding_into_next_group(solve_device):
    weight = torch.full((1, 17), 0.1, device=solve_device)
    weight[0, 16] = 1.00048
    hessian = torch.eye(17, device=solve_device)
    hessian[0, 16] = hessian[16, 0] = 0.5
    result = fit_spqr_weight(
        weight, hessian, damp_percent=0, outlier_relative_threshold=0, simplified_outliers=True,
    )

    decoded = _decode_oracle(result)
    source = weight.cpu().double()
    rounded_outlier = source[0, 0].half().double()
    # For the 2x2 Gram block, the column update adds H[0,16] times the residual.
    expected = (source[0, 16] + 0.5 * (source[0, 0] - rounded_outlier)).half().double()
    assert expected != source[0, 16].half()
    assert decoded[0, 0] == rounded_outlier
    assert decoded[0, 16] == expected


def test_sparse_outlier_is_stored_exactly_and_replaced_in_dense_decode():
    weight = torch.full((2, 16), 0.1, dtype=torch.float32)
    weight[0, 3] = 5.0
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=1e-7,
        simplified_outliers=True,
    )
    assert result.nnz >= 1
    positions = {
        (int(r), int(c)): float(v)
        for r, c, v in zip(
            torch.repeat_interleave(
                torch.arange(result.out_features), result.rows[1:] - result.rows[:-1]
            ),
            result.cols,
            result.vals,
        )
    }
    assert (0, 3) in positions
    assert positions[(0, 3)] == pytest.approx(5.0)
    assert float(result.quantized_weight[0, 3]) == pytest.approx(5.0)
    decoded = _decode_oracle(result)
    torch.testing.assert_close(
        decoded, result.quantized_weight.double(), rtol=0, atol=1e-6
    )


def test_sparse_outlier_replay_matches_fp16_checkpoint_value():
    weight = torch.full((2, 16), 0.1, dtype=torch.float32)
    weight[0, 3] = 5.0001
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=1e-7,
        simplified_outliers=True,
    )
    assert result.nnz >= 1
    assert result.vals.dtype == torch.float16
    assert float(result.vals[0]) == 5.0
    decoded = decode_spqr_weight(
        result.qweight,
        result.group_codes,
        result.ss,
        result.zs,
        result.sz,
        result.zz,
        result.rows,
        result.cols,
        result.vals,
        out_features=2,
        in_features=16,
        dtype=torch.float32,
    )
    assert torch.equal(result.quantized_weight, decoded)
    assert float(result.quantized_weight[0, 3]) == 5.0


def test_replay_weight_matches_codec_decode_for_dense_and_sparse_payloads():
    generator = torch.Generator().manual_seed(2)
    weight = torch.randn((17, 33), generator=generator, dtype=torch.float32) * 0.2
    for threshold in (float("inf"), 0.2):
        result = fit_spqr_weight(
            weight,
            hessian=None,
            outlier_relative_threshold=threshold,
            simplified_outliers=True,
        )
        decoded = decode_spqr_weight(
            result.qweight,
            result.group_codes,
            result.ss,
            result.zs,
            result.sz,
            result.zz,
            result.rows,
            result.cols,
            result.vals,
            out_features=17,
            in_features=33,
            dtype=torch.float32,
        )
        assert torch.equal(result.quantized_weight, decoded)


def test_leave_one_out_path_is_finite_and_deterministic():
    generator = torch.Generator().manual_seed(11)
    weight = torch.randn((17, 33), generator=generator, dtype=torch.float32) * 0.2
    weight[3, 5] = 8.0
    first = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=False,
    )
    second = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=False,
    )
    assert first.nnz >= 1
    assert torch.isfinite(first.quantized_weight).all()
    for name in (
        "qweight",
        "group_codes",
        "ss",
        "zs",
        "sz",
        "zz",
        "rows",
        "cols",
        "vals",
        "quantized_weight",
    ):
        assert torch.equal(getattr(first, name), getattr(second, name))


def test_leave_one_out_weights_error_by_inverse_hessian_diagonal():
    group_values = torch.tensor([[0.0, 0.3, 0.6, 1.0]], dtype=torch.float32)
    inverse_diag = torch.tensor([1.0, 1.0, 10.0, 1.0], dtype=torch.float32)
    mask = _loo_outlier_mask(group_values, inverse_diag, threshold=1e-4)
    assert mask.tolist() == [[True, True, False, False]]


def test_zero_variance_rows_do_not_turn_all_errors_into_outliers():
    single_row = torch.randn(
        (1, 16), generator=torch.Generator().manual_seed(1), dtype=torch.float32
    )
    first = fit_spqr_weight(
        single_row,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    assert first.nnz < 4

    repeated = single_row.repeat(2, 1)
    second = fit_spqr_weight(
        repeated,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    assert second.nnz < 4


def test_fp16_source_overflow_and_sparse_outlier_underflow_fail_explicitly():
    extreme = torch.zeros((1, 16), dtype=torch.float16)
    extreme[0, 0] = -65504.0
    extreme[0, 1] = 65504.0
    with pytest.raises(ValueError, match="overflow"):
        fit_spqr_weight(
            extreme,
            hessian=None,
            outlier_relative_threshold=float("inf"),
            simplified_outliers=True,
        )

    tiny = torch.ones((1, 16), dtype=torch.float32)
    tiny[0, 0] = 1e-8
    with pytest.raises(ValueError, match="underflow"):
        fit_spqr_weight(
            tiny,
            hessian=None,
            outlier_relative_threshold=0.0,
            simplified_outliers=True,
        )


def test_rejects_degenerate_first_level_grid():
    weight = torch.zeros((1, 16), dtype=torch.float32)
    weight[0, 0] = 1.4e-45
    weight[0, 1] = 2.8e-45
    with pytest.raises(ValueError):
        fit_spqr_weight(
            weight,
            hessian=None,
            outlier_relative_threshold=float("inf"),
            simplified_outliers=True,
        )


def test_hessian_path_is_finite_and_changes_feedback_result():
    torch.manual_seed(19)
    weight = torch.randn(4, 16, dtype=torch.float32) * 0.3
    identity = torch.eye(16, dtype=torch.float32)
    base = fit_spqr_weight(
        weight,
        hessian=identity,
        outlier_relative_threshold=float("inf"),
        simplified_outliers=True,
    )
    correlated = identity.clone()
    for i in range(15):
        correlated[i, i + 1] = correlated[i + 1, i] = 0.35
    fed = fit_spqr_weight(
        weight,
        hessian=correlated,
        outlier_relative_threshold=float("inf"),
        simplified_outliers=True,
    )
    assert torch.isfinite(fed.quantized_weight).all()
    assert fed.stats["damp"] >= 0.0
    # Cross-column feedback changes at least one decoded weight.
    assert not torch.equal(fed.quantized_weight, base.quantized_weight)


def test_reported_mse_is_measured_against_source_weight():
    generator = torch.Generator().manual_seed(29)
    weight = torch.randn((4, 16), generator=generator, dtype=torch.float32) * 0.3
    hessian = torch.eye(16, dtype=torch.float32)
    for i in range(15):
        hessian[i, i + 1] = hessian[i + 1, i] = 0.35
    result = fit_spqr_weight(
        weight,
        hessian=hessian,
        outlier_relative_threshold=float("inf"),
        simplified_outliers=True,
    )
    expected = (
        (result.quantized_weight.double() - weight.double())
        .square()
        .mean()
        .item()
    )
    assert result.stats["mse"] == pytest.approx(expected, rel=1e-7, abs=1e-12)


def test_rejects_nonfinite_weight_and_bad_threshold():
    with pytest.raises(ValueError):
        fit_spqr_weight(torch.full((2, 16), float("nan")))
    with pytest.raises(ValueError):
        fit_spqr_weight(
            torch.zeros((2, 16)), outlier_relative_threshold=-1.0
        )
