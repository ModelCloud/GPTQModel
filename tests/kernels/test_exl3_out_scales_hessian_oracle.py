# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression and Torch FP64 oracle tests for EXL3 output-channel scales, the
D_u-conjugated search-space Hessian and the weight-space proxy error.
"""

from __future__ import annotations

import math
import struct

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_quantize
from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import (
    EXL3_OUT_SCALE_MIN,
    EXL3_UNDAMPED_CANCEL_REL_TOL,
    _chunked_frobenius_sq,
    _resolve_hessian_proxy_metrics,
    finalize_capture_H,
    prepare_capture_H,
    regularize,
    regularize_and_transform_hessian_,
)


_FP16_MIN_NORMAL = float(torch.finfo(torch.float16).tiny)


def _independent_hadamard_fp64(size: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < size:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return h / math.sqrt(size)


def _independent_codebook_lut(codebook: str) -> torch.Tensor:
    states = torch.arange(65536, dtype=torch.int64)
    if codebook == "mul1":
        raw = (states * 0x83DCD12D) & 0xFFFFFFFF
        byte_sum = sum((raw >> shift) & 255 for shift in (0, 8, 16, 24))
        acc = (byte_sum + 0x6400).to(torch.int16).view(torch.float16).double()
        scale = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
        bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
        return (acc * scale + bias).half().double()
    if codebook == "mcg":
        raw = (states * 0xCBAC1FED) & 0xFFFFFFFF
        raw = (raw & 0x8FFF8FFF) ^ 0x3B603B60
        halves = torch.stack((raw & 65535, (raw >> 16) & 65535), dim=-1)
        return halves.to(torch.int16).view(torch.float16).double().sum(-1).half().double()
    raise ValueError(f"unsupported codebook: {codebook}")


def _independent_unpack_trellis_codes(trellis: torch.Tensor, bits: int) -> torch.Tensor:
    """Pure-Torch bit unpacker for packed EXL3 trellis tiles (independent of C++/CUDA).

    Reverses pack.cu: adjacent uint16 pair swap (SWAP16), MSB-first K-bit symbol
    stream per 16-weight span, and tail-biting 16-bit shift-register state replay.
    """
    tiles_k, tiles_n, packed_words = trellis.shape
    assert packed_words == 256 * bits // 16
    # Undo SWAP16 on adjacent uint16 words
    words = (
        trellis.cpu()
        .to(torch.int64)
        .bitwise_and(0xFFFF)
        .reshape(tiles_k, tiles_n, packed_words // 2, 2)
        .flip(-1)
        .reshape(tiles_k, tiles_n, packed_words)
    )
    # Extract MSB-first bit stream across each 16-bit word
    msb_shifts = torch.arange(15, -1, -1, dtype=torch.int64)
    bits_flat = ((words.unsqueeze(-1) >> msb_shifts) & 1).reshape(tiles_k, tiles_n, 256, bits)
    sym_weights = 1 << torch.arange(bits - 1, -1, -1, dtype=torch.int64)
    symbols = (bits_flat * sym_weights).sum(dim=-1)  # [tiles_k, tiles_n, 256]

    # Reconstruct tail-biting 16-bit trellis states
    mask = 0xFFFF
    warmup = (16 + bits - 1) // bits - 1
    state = torch.zeros((tiles_k, tiles_n), dtype=torch.int64)
    for idx in range(256 - warmup, 256):
        state = ((state << bits) | symbols[:, :, idx]) & mask

    states = torch.empty_like(symbols)
    for idx in range(256):
        state = ((state << bits) | symbols[:, :, idx]) & mask
        states[:, :, idx] = state
    return states


def _independent_dequant_fp64(out_tensors: dict[str, torch.Tensor], codebook: str) -> torch.Tensor:
    """Independent Torch FP64 EXL3 dequantizer from serialized trellis/suh/svh."""
    trellis = out_tensors["trellis"].cpu()
    suh = out_tensors["suh"].cpu().to(torch.float64)
    svh = out_tensors["svh"].cpu().to(torch.float64)
    bits = trellis.shape[-1] // 16
    tiles_k, tiles_n, _ = trellis.shape
    rows, cols = tiles_k * 16, tiles_n * 16

    states = _independent_unpack_trellis_codes(trellis, bits)
    lut = _independent_codebook_lut(codebook)
    tiles_val = lut[states]  # [tiles_k, tiles_n, 256]

    # Undo tensor-core tile permutation (inverse of tile_core_permute)
    raw = (
        tiles_val.reshape(tiles_k, tiles_n, 8, 4, 2, 2, 2)
        .permute(0, 5, 3, 6, 1, 4, 2)
        .reshape(rows, cols)
    )

    q_k = _independent_hadamard_fp64(128)
    q_n = _independent_hadamard_fp64(128)
    # Left block-128 Hadamard, then suh
    w = (q_k @ raw.reshape(rows // 128, 128, cols)).reshape(rows, cols)
    w = w * suh.unsqueeze(1)
    # Right block-128 Hadamard, then svh
    w = (w.reshape(rows, cols // 128, 128) @ q_n).reshape(rows, cols)
    w = w * svh.unsqueeze(0)
    return w


# ---------------------------------------------------------------------------
# CPU Unit & Oracle Tests
# ---------------------------------------------------------------------------


def test_energy_skew_factor_distinguishes_flat_from_single_channel_spike():
    """Energy-based skew_factor (H_diag without sqrt) turns out_scales OFF on
    single-channel spikes where sqrt(H_diag) was blind, while keeping it ON for
    genuinely flat inputs and preserving explicit overrides."""
    torch.manual_seed(11)
    k, n = 512, 128
    base_weight = torch.randn(k, n, dtype=torch.float32)

    def run_reg(h_diag: torch.Tensor, apply_out_scales):
        su = torch.ones((k, 1), dtype=torch.float32)
        sv = torch.ones((1, n), dtype=torch.float32)
        args = {"apply_out_scales": apply_out_scales}
        applied, _, _, _, _, out_sv = regularize(
            base_weight.clone(),
            su,
            sv,
            args,
            verbose=False,
            H_diag=h_diag,
            pb=None,
            skip_g_scale=True,
            q_fallback=False,
        )
        return applied, out_sv

    # 1. Flat uniform H_diag -> top 2% energy share ~2% < 15% -> auto ON
    flat_h = torch.ones(k, dtype=torch.float32)
    applied_flat, _ = run_reg(flat_h, None)
    assert applied_flat is True

    # 2. Single-channel 52.4% energy spike (like Ergo L56 E167 coord 3230).
    # Under sqrt(H_diag) on k=8192 this compressed to ~3.1% < 15% (false ON).
    k_big = 8192
    spike_h = torch.full((k_big,), (1.0 - 0.5237) / (k_big - 1), dtype=torch.float32)
    spike_h[3230] = 0.5237
    su_big = torch.ones((k_big, 1), dtype=torch.float32)
    sv_big = torch.ones((1, n), dtype=torch.float32)
    applied_spike, _, _, _, _, _ = regularize(
        torch.randn(k_big, n, dtype=torch.float32),
        su_big,
        sv_big,
        {"apply_out_scales": None},
        verbose=False,
        H_diag=spike_h,
        pb=None,
        skip_g_scale=True,
        q_fallback=False,
    )
    assert applied_spike is False

    # 3. Exact threshold boundaries: top-2% energy share just below/above 0.15
    cutoff = max(1, k // 50)
    below = torch.full((k,), (1.0 - 0.145) / (k - cutoff), dtype=torch.float32)
    below[:cutoff] = 0.145 / cutoff
    above = torch.full((k,), (1.0 - 0.155) / (k - cutoff), dtype=torch.float32)
    above[:cutoff] = 0.155 / cutoff
    assert run_reg(below, None)[0] is True
    assert run_reg(above, None)[0] is False

    # 4. Explicit overrides still work cleanly
    assert run_reg(flat_h, False)[0] is False
    assert run_reg(above, True)[0] is True


@pytest.mark.parametrize("dead_fraction", [0.38, 0.85])
def test_out_channel_scales_dead_columns_floor_and_live_mean_normalization(dead_fraction: float):
    """Dead ReLU^2 columns and exact-zero columns must neither inflate live sv
    nor produce FP16 subnormals or row-norm blowups when apply_out_scales=True."""
    torch.manual_seed(29)
    k, n = 512, 256
    n_dead = int(n * dead_fraction)
    n_zero = 16
    n_live = n - n_dead - n_zero

    w = torch.randn(k, n, dtype=torch.float32) * 0.015
    # Dead ReLU^2 columns with coherent positive bias on row 30 (like Ergo row 3230)
    w[:, :n_dead] *= 4e-4  # ~6e-6 rms (FP16 subnormal regime without floor)
    w[30, :n_dead] = w[:, :n_dead].abs().mean(dim=0) * 18.0
    # Exact-zero output columns (like zero-padded projections)
    w[:, n_dead : n_dead + n_zero] = 0.0

    su = torch.ones((k, 1), dtype=torch.float32)
    sv = torch.ones((1, n), dtype=torch.float32)
    args = {"apply_out_scales": True}

    applied, _, _, _, out_su, out_sv = regularize(
        w.clone(),
        su,
        sv,
        args,
        verbose=False,
        H_diag=torch.ones(k, dtype=torch.float32),
        pb=None,
        skip_g_scale=True,
        q_fallback=False,
    )
    assert applied is True

    sv_flat = out_sv.flatten()
    svh = sv_flat.to(dtype=torch.float16)

    # Exact-zero columns must remain exactly zero
    assert torch.count_nonzero(sv_flat[n_dead : n_dead + n_zero]) == 0
    assert torch.count_nonzero(svh[n_dead : n_dead + n_zero]) == 0

    # Non-zero columns must respect the >= EXL3_OUT_SCALE_MIN floor and have zero FP16 subnormals
    nonzero_mask = sv_flat != 0
    assert float(sv_flat[nonzero_mask].abs().min().item()) >= EXL3_OUT_SCALE_MIN - 1e-6
    subnormals = (svh.abs() > 0) & (svh.abs() < _FP16_MIN_NORMAL)
    assert int(subnormals.sum().item()) == 0

    # Live columns must normalize around 1.0 (uninflated by dead/zero columns)
    live_sv = sv_flat[n_dead + n_zero :].abs()
    assert live_sv.shape[0] == n_live
    assert live_sv.mean().item() == pytest.approx(1.0, rel=1e-2)

    # Row 30 input scale must NOT blow up (was >10x median before fix)
    su_abs = out_su.flatten().abs()
    row30_ratio = (su_abs[30] / su_abs.median()).item()
    assert row30_ratio < 1.5, f"row 30 input scale blew up to {row30_ratio:.3f}x median"


def test_regularize_all_zero_weight_produces_finite_scales_and_zero_svh():
    k, n = 128, 128
    args = {"apply_out_scales": True}
    applied, weight_r, _, _, su, sv = regularize(
        torch.zeros((k, n), dtype=torch.float32),
        torch.ones((k, 1), dtype=torch.float32),
        torch.ones((1, n), dtype=torch.float32),
        args,
        verbose=False,
        H_diag=torch.ones(k, dtype=torch.float32),
        pb=None,
        skip_g_scale=True,
        q_fallback=False,
    )
    assert applied is True
    assert args["zeros"] is True
    assert torch.isfinite(weight_r).all()
    assert torch.isfinite(su).all()
    assert torch.count_nonzero(sv) == 0


def test_regularize_and_transform_hessian_with_du_scales_matches_fp64_oracle_and_stays_spd():
    """Conjugating H with D_u scales spanning 700,000x (like Ergo down_proj dead
    input rows) must match an independent Torch FP64 oracle within 1e-6 and stay
    strictly positive definite for FP32 Cholesky."""
    torch.manual_seed(43)
    k = 256
    # Half dead input rows (~1.4e-7), half live rows (~1.0)
    su_mag = torch.empty(k, dtype=torch.float32)
    su_mag[: k // 2] = 1.4e-7
    su_mag[k // 2 :] = torch.rand(k // 2, dtype=torch.float32) * 0.9 + 0.1
    signs = torch.where(torch.arange(k) % 2 == 0, 1.0, -1.0)
    su_raw = (signs * su_mag).unsqueeze(1)
    su_norm = (su_raw.double() / su_raw.double().square().mean().sqrt()).float()

    # Rank-deficient ReLU^2-like H_mean (zero on dead rows, correlated on live rows)
    x = torch.randn(192, k, dtype=torch.float32)
    x[:, : k // 2] = 0.0
    h_mean = (x.T @ x) / float(x.shape[0])
    h_actual = h_mean.clone()

    eff_diag_mean = (
        h_mean.diagonal().double() * su_norm.squeeze(1).double().square()
    ).mean()
    sigma_reg = 0.025
    quant_args = {"sigma_reg": sigma_reg}

    regularize_and_transform_hessian_(
        h_actual,
        su=su_norm,
        diag_mean=eff_diag_mean,
        quant_args=quant_args,
    )

    # Independent Torch FP64 oracle
    q_block = _independent_hadamard_fp64(128)
    q_full = torch.block_diag(*([q_block] * (k // 128)))
    su_d = su_norm.squeeze(1).double()
    h_eff = h_mean.double() * su_d.unsqueeze(1) * su_d.unsqueeze(0)
    reg = sigma_reg * float(h_eff.diagonal().mean().item())
    h_eff = h_eff + torch.eye(k, dtype=torch.float64) * reg
    h_oracle = q_full @ h_eff @ q_full
    h_oracle = 0.5 * (h_oracle + h_oracle.T)

    rel_err = (h_actual.double() - h_oracle).norm() / h_oracle.norm()
    assert torch.isfinite(h_actual).all()
    assert torch.equal(h_actual, h_actual.T)
    assert rel_err.item() < 1e-6, f"FP64 oracle mismatch: {rel_err.item():.3e}"

    # Must remain strictly SPD in FP32 after Hadamard congruence
    _, info = torch.linalg.cholesky_ex(h_actual, check_errors=False)
    assert info.item() == 0


@pytest.mark.parametrize("rows", [0, 17, 1024, 2305])
def test_chunked_frobenius_sq_matches_fp64_reference_across_block_boundaries(rows: int):
    torch.manual_seed(13 + rows)
    tensor = torch.randn((rows, 64), dtype=torch.float32) * 0.25
    actual = _chunked_frobenius_sq(tensor, block_rows=1024)
    expected = tensor.to(dtype=torch.float64).square().sum()
    assert actual.dtype == torch.float64
    assert actual.item() == pytest.approx(expected.item(), rel=1e-7, abs=1e-12)


def test_resolve_hessian_proxy_metrics_fails_closed_on_cancellation_and_negative_numerator():
    # 1. Healthy undamped trace -> ok + dequantized_weight_space
    status, domain, h_num, h_den, h_ratio, proxy = _resolve_hessian_proxy_metrics(
        num_reg_val=10.5,
        den_reg_val=1000.0,
        reg_addend=0.025,
        hessian_uses_su_scale=True,
        su_rms=2.0,
        e_sq_val=20.0,
        w_sq_val=1000.0,
    )
    assert status == "ok"
    assert domain == "dequantized_weight_space"
    assert h_num == pytest.approx((10.5 - 0.5) * 4.0)
    assert h_den == pytest.approx((1000.0 - 25.0) * 4.0)
    assert h_ratio == pytest.approx(10.0 / 975.0)
    assert proxy == pytest.approx(h_ratio)

    # 2. Exact zero quantization error with healthy denominator -> ok + 0.0
    status, domain, h_num, h_den, h_ratio, proxy = _resolve_hessian_proxy_metrics(
        num_reg_val=0.0,
        den_reg_val=100.0,
        reg_addend=0.025,
        hessian_uses_su_scale=True,
        su_rms=1.0,
        e_sq_val=0.0,
        w_sq_val=100.0,
    )
    assert status == "ok"
    assert domain == "dequantized_weight_space"
    assert h_num == 0.0 and h_den == pytest.approx(97.5) and h_ratio == 0.0 and proxy == 0.0

    # 3. Denominator cancellation (exact zero, negative, or <= rel tol noise) -> regularized_fallback
    for den_unreg_target in (0.0, -1e-4, 0.5 * EXL3_UNDAMPED_CANCEL_REL_TOL * 100.0):
        w_sq = (100.0 - den_unreg_target) / 0.025
        status, domain, h_num, h_den, h_ratio, proxy = _resolve_hessian_proxy_metrics(
            num_reg_val=2.0,
            den_reg_val=100.0,
            reg_addend=0.025,
            hessian_uses_su_scale=True,
            su_rms=3.0,
            e_sq_val=10.0,
            w_sq_val=w_sq,
        )
        assert status == "regularized_fallback"
        assert domain == "regularized_dequantized_weight_space"
        assert h_num == pytest.approx(2.0 * 9.0)
        assert h_den == pytest.approx(100.0 * 9.0)
        assert h_ratio == pytest.approx(0.02)
        assert proxy == pytest.approx(0.02)

    # 4. Negative undamped numerator (tiny or material) must NEVER clamp to 0 under ok
    for e_sq in ((1.0 + 1e-8) / 0.025, 2.0 / 0.025):
        status, domain, h_num, h_den, h_ratio, proxy = _resolve_hessian_proxy_metrics(
            num_reg_val=1.0,
            den_reg_val=100.0,
            reg_addend=0.025,
            hessian_uses_su_scale=True,
            su_rms=1.0,
            e_sq_val=e_sq,
            w_sq_val=100.0,
        )
        assert status == "regularized_fallback"
        assert domain == "regularized_dequantized_weight_space"
        assert h_ratio == pytest.approx(0.01)

    # 5. Zero/negative/nonfinite regularized trace -> unreliable_trace fail-closed
    for num_r, den_r in ((0.0, 0.0), (-0.1, 10.0), (1.0, float("nan")), (float("inf"), 10.0)):
        status, domain, h_num, h_den, h_ratio, proxy = _resolve_hessian_proxy_metrics(
            num_reg_val=num_r,
            den_reg_val=den_r,
            reg_addend=0.025,
            hessian_uses_su_scale=True,
            su_rms=1.0,
            e_sq_val=1.0,
            w_sq_val=1.0,
        )
        assert status == "unreliable_trace"
        assert domain == "regularized_dequantized_weight_space"
        assert h_num is None and h_den is None and h_ratio is None and proxy == -1.0


# ---------------------------------------------------------------------------
# CUDA GPU Oracle & End-to-End Numerical Tests
# ---------------------------------------------------------------------------


def _require_cuda_quantizer():
    if not torch.cuda.is_available():
        pytest.skip("EXL3 GPU oracle tests require CUDA/HIP.")
    try:
        from gptqmodel.exllamav3.ext import exllamav3_runtime_available
        if not exllamav3_runtime_available():
            pytest.skip("EXL3 native extension unavailable.")
    except Exception as exc:
        pytest.skip(f"EXL3 native extension unavailable: {exc}")
    return exl3_quantize.quantize_exl3


@pytest.mark.parametrize("apply_out_scales_arg", [None, False, True])
def test_quantize_exl3_dead_relu2_and_massive_spike_matches_fp64_direct_gemm_oracle(
    apply_out_scales_arg,
):
    """On an Ergo-like matrix (38% dead ReLU^2 output columns + 52% single-channel
    activation energy spike), quantize_exl3 must:
      1. auto-disable out_scales when apply_out_scales=None,
      2. stay accurate with zero FP16 svh subnormals even when apply_out_scales=True,
      3. report an internal proxy matching independent FP64 direct-GEMM NMSE within 5%."""
    quantize_exl3 = _require_cuda_quantizer()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(192)

    k, n = 1024, 512
    n_samples = 2048
    n_dead = int(n * 0.38)
    spike_row = 320

    # Weight with 38% dead ReLU^2 columns + coherent positive bias on spike_row
    w_cpu = torch.randn((k, n), generator=gen, dtype=torch.float32) * 0.015
    w_cpu[:, :n_dead] *= 5e-4  # ~7.5e-6 rms
    w_cpu[spike_row, :n_dead] = w_cpu[:, :n_dead].abs().mean(dim=0) * 18.0
    # Cast through BF16 like a native checkpoint
    w_cpu = w_cpu.bfloat16().float()

    # Activations X with channel `spike_row` carrying ~52% of total activation energy
    x_cpu = torch.randn((n_samples, k), generator=gen, dtype=torch.float32) * 0.7
    base_energy = float(x_cpu.double().square().sum().item())
    target_spike_energy = base_energy * (0.524 / (1.0 - 0.524))
    spike_rms = math.sqrt(target_spike_energy / n_samples)
    x_cpu[:, spike_row] = -spike_rms + torch.randn(n_samples, generator=gen) * (spike_rms * 0.15)
    x_cpu = x_cpu.bfloat16().float()

    h_fp64 = x_cpu.double().T @ x_cpu.double()
    h_raw = h_fp64.float().to(device)

    quant_args = {
        "K": 4,
        "devices": [device],
        "apply_out_scales": apply_out_scales_arg,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }
    _, proxy_err, out_tensors = quantize_exl3(
        weight=w_cpu.to(device),
        H_data={"H": h_raw, "count": n_samples, "finalized": False, "single_use": True},
        quant_args=quant_args,
        return_weight_q=False,
    )

    metrics = quant_args["error_metrics"]
    assert metrics["hessian_metric_status"] == "ok"
    assert metrics["hessian_domain"] == "dequantized_weight_space"
    assert metrics["hessian_proxy_precision"] == "fp32_pre_fp16_cast"

    if apply_out_scales_arg is None:
        assert quant_args["apply_out_scales"] is False
    else:
        assert quant_args["apply_out_scales"] is apply_out_scales_arg

    # Zero FP16 subnormals in serialized svh
    svh = out_tensors["svh"].cpu()
    assert int(((svh.abs() > 0) & (svh.abs() < _FP16_MIN_NORMAL)).sum().item()) == 0

    # Independent FP64 dequantization + direct FP64 GEMM NMSE
    w_q_fp64 = _independent_dequant_fp64(out_tensors, "mul1")
    x_d = x_cpu.double()
    y_ref = x_d @ w_cpu.double()
    y_err = x_d @ (w_cpu.double() - w_q_fp64)
    direct_nmse = float(y_err.square().sum().item() / y_ref.square().sum().item())

    assert direct_nmse < 0.01, f"Direct FP64 GEMM NMSE too high: {direct_nmse:.6f}"
    ratio = proxy_err / direct_nmse
    assert 0.95 <= ratio <= 1.05, (
        f"Proxy/direct-GEMM mismatch for apply_out_scales={apply_out_scales_arg}: "
        f"proxy={proxy_err:.6e}, direct={direct_nmse:.6e}, ratio={ratio:.4f}x"
    )


def test_quantize_exl3_dead_input_rows_and_reused_h_data_match_fp64_oracle():
    """A down_proj-like matrix with 40% dead input rows (700,000x |su| range) and a
    second projection reusing the same H_data must both factor cleanly without
    Cholesky failure and report true-space proxy matching FP64 direct GEMM."""
    quantize_exl3 = _require_cuda_quantizer()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(271)

    k, n = 512, 512
    n_samples = 1024
    n_dead_in = int(k * 0.40)

    w1 = torch.randn((k, n), generator=gen, dtype=torch.float32) * 0.02
    w1[:n_dead_in, :] *= 1e-5  # ~2e-7 rms dead input rows
    w2 = torch.randn((k, n), generator=gen, dtype=torch.float32) * 0.02
    w2[n_dead_in : 2 * n_dead_in, :] *= 0.25  # distinct D_u profile for reused H_data

    x = torch.randn((n_samples, k), generator=gen, dtype=torch.float32)
    x[:, :n_dead_in] = 0.0  # ReLU^2 dead neurons have zero activations
    h_raw = (x.double().T @ x.double()).float().to(device)
    h_data = {"H": h_raw, "count": n_samples, "finalized": False, "single_use": False}

    for idx, w in enumerate((w1, w2)):
        quant_args = {
            "K": 4,
            "devices": [device],
            "apply_out_scales": None,
            "sigma_reg": 0.025,
            "seed": 787,
            "mul1": True,
        }
        _, proxy_err, out_tensors = quantize_exl3(
            weight=w.to(device),
            H_data=h_data,
            quant_args=quant_args,
            return_weight_q=False,
        )
        assert quant_args["q_fallback"] is False
        assert quant_args["error_metrics"]["hessian_metric_status"] == "ok"

        w_q_fp64 = _independent_dequant_fp64(out_tensors, "mul1")
        x_d = x.double()
        direct_nmse = float(
            (x_d @ (w.double() - w_q_fp64)).square().sum().item()
            / (x_d @ w.double()).square().sum().item()
        )
        ratio = proxy_err / direct_nmse
        assert 0.95 <= ratio <= 1.05, (
            f"Reused H_data projection {idx} proxy mismatch: "
            f"proxy={proxy_err:.6e}, direct={direct_nmse:.6e}, ratio={ratio:.4f}x"
        )


def test_quantize_exl3_nullspace_cancellation_never_reports_ok():
    """When W lies strictly in null(H_mean) (X @ W == 0), undamped trace
    subtraction suffers total cancellation and must NEVER report status='ok'
    or domain='dequantized_weight_space'."""
    quantize_exl3 = _require_cuda_quantizer()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(313)

    k, n = 256, 128
    # Active covariance strictly on rows [0, k//2), zero on [k//2, k)
    h_raw = torch.zeros((k, k), dtype=torch.float32)
    h_raw[: k // 2, : k // 2] = torch.eye(k // 2, dtype=torch.float32) * float(k)

    # Weight strictly in nullspace of H_mean: zero on [0, k//2), nonzero on [k//2, k)
    w_cpu = torch.zeros((k, n), dtype=torch.float32)
    w_cpu[k // 2 :, :] = torch.randn((k // 2, n), generator=gen, dtype=torch.float32) * 0.05

    quant_args = {
        "K": 4,
        "devices": [device],
        "apply_out_scales": False,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }
    _, proxy_err, _ = quantize_exl3(
        weight=w_cpu.to(device),
        H_data={"H": h_raw.to(device), "count": k, "finalized": False, "single_use": True},
        quant_args=quant_args,
        return_weight_q=False,
    )
    metrics = quant_args["error_metrics"]
    assert quant_args["q_fallback"] is False
    assert metrics["hessian_metric_status"] == "regularized_fallback"
    assert metrics["hessian_domain"] == "regularized_dequantized_weight_space"
    assert metrics["reported_metric_kind"] == "regularized_hessian_weighted_relative_error"
    assert metrics["hessian_proxy_precision"] == "fp32_pre_fp16_cast"
    assert math.isfinite(proxy_err) and proxy_err >= 0.0


def test_quantize_exl3_low_effective_energy_first_projection_does_not_poison_shared_h_data():
    """A first projection whose D_u zeroes active rows (triggering per-projection
    eff_diag_mean < 1e-20 fallback) must NOT mutate raw_q_fallback or poison a
    subsequent valid projection sharing the same H_data."""
    quantize_exl3 = _require_cuda_quantizer()
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(419)

    k, n = 256, 128
    n_samples = 512
    # Flat nonzero activations on first half of input channels, zero on second half
    x = torch.zeros((n_samples, k), dtype=torch.float32)
    x[:, : k // 2] = torch.randn((n_samples, k // 2), generator=gen, dtype=torch.float32)
    h_raw_cpu = (x.double().T @ x.double()).float()
    h_data = {
        "H": h_raw_cpu.to(device),
        "count": n_samples,
        "finalized": False,
        "single_use": False,
    }

    # Projection 1: tiny weights on active rows [0, k//2) and large weights on
    # dead rows [k//2, k) so su_norm[:k//2] ~ 1e-12 even with regularize's +1e-10
    # bias, driving eff_diag_mean ~ 1e-24 < 1e-20 while raw diag_mean ~ 0.5.
    w1 = torch.randn((k, n), generator=gen, dtype=torch.float32)
    w1[: k // 2, :] *= 1e-12
    w1[k // 2 :, :] *= 100.0
    args1 = {
        "K": 4,
        "devices": [device],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }
    quantize_exl3(
        weight=w1.to(device),
        H_data=h_data,
        quant_args=args1,
        return_weight_q=False,
    )
    assert args1["q_fallback"] is True
    assert args1["error_metrics"]["quantizer_path"] == "fallback"
    assert args1["error_metrics"]["hessian_metric_status"] == "not_applicable_fallback"
    assert h_data["raw_q_fallback"] is False
    assert h_data["q_fallback"] is False

    # Projection 2: healthy weights sharing the SAME h_data must get full LDLQ,
    # unpoisoned out_scales auto-enable, exact FP64 oracle parity, and bit-exact
    # equivalence to a fresh unshared H_data.
    w2 = torch.randn((k, n), generator=gen, dtype=torch.float32) * 0.05
    args2_shared = {
        "K": 4,
        "devices": [device],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }
    _, proxy_shared, tensors_shared = quantize_exl3(
        weight=w2.to(device),
        H_data=h_data,
        quant_args=args2_shared,
        return_weight_q=False,
    )
    assert args2_shared["q_fallback"] is False
    assert args2_shared["apply_out_scales"] is True
    assert args2_shared["error_metrics"]["quantizer_path"] == "hessian_ldlq"
    assert args2_shared["error_metrics"]["hessian_metric_status"] == "ok"
    assert args2_shared["error_metrics"]["hessian_domain"] == "dequantized_weight_space"
    assert args2_shared["error_metrics"]["hessian_proxy_precision"] == "fp32_pre_fp16_cast"

    w2_q_fp64 = _independent_dequant_fp64(tensors_shared, "mul1")
    x_d = x.double()
    direct_nmse = float(
        (x_d @ (w2.double() - w2_q_fp64)).square().sum().item()
        / (x_d @ w2.double()).square().sum().item()
    )
    ratio = proxy_shared / direct_nmse
    assert 0.95 <= ratio <= 1.05, (
        f"Shared H_data after low-eff projection mismatch: "
        f"proxy={proxy_shared:.6e}, direct={direct_nmse:.6e}, ratio={ratio:.4f}x"
    )

    # Bit-exact match against a clean pre-prepared control H_data (same su_signs
    # and generator phase as a second projection, without any prior fallback).
    h_data_ctrl = {
        "H": h_raw_cpu.to(device),
        "count": n_samples,
        "finalized": False,
        "single_use": False,
    }
    prepare_capture_H(
        h_data_ctrl,
        {"sigma_reg": 0.025, "seed": 787},
        verbose=False,
        generator=torch.Generator(device=device).manual_seed(787),
    )
    args2_ctrl = {
        "K": 4,
        "devices": [device],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }
    _, _, tensors_ctrl = quantize_exl3(
        weight=w2.to(device),
        H_data=h_data_ctrl,
        quant_args=args2_ctrl,
        return_weight_q=False,
    )
    for key in ("trellis", "suh", "svh"):
        assert torch.equal(tensors_shared[key].cpu(), tensors_ctrl[key].cpu())

    # Sign-only finalize_capture_H(su_scale=None) on the shared H_data must also stay unpoisoned
    q_fb_sign_only, _, L_sign_only, _, _ = finalize_capture_H(
        h_data,
        {"sigma_reg": 0.025, "seed": 787},
        verbose=False,
        su_scale=None,
    )
    assert q_fb_sign_only is False
    assert L_sign_only is not None
