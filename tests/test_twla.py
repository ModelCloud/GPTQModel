# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unit and kernel-oracle tests for the TWLA ternary quantizer."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.twla_processor import TwlaProcessor, _nll, apply_ila_amp
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    TWLAConfig,
)
from gptqmodel.quantization.twla import (
    TERNARY_OFFSET,
    TRITS_PER_WORD,
    TWLA,
    TWLA_MAX_ROTATION_DIM,
    _cayley,
    apply_kronecker,
    e2m_atq,
    ila_amp_dp,
    kotms_factorize,
    learn_kotms_rotation,
    pack_trits,
    quantize_activation,
    rotate_second_moment,
    trigmm_loss,
    twla_block_quantize,
    unpack_trits,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import get_kernel_for_backend


def _orthogonal(dim: int, seed: int = 0, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    factor = torch.linalg.qr(torch.randn(dim, dim, generator=generator, dtype=torch.float64))[0]
    return factor.to(dtype)


def _row_major_kronecker(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.kron(left.contiguous(), right.mT.contiguous())


def _make_kernel(
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    dtype: torch.dtype,
    bias: bool = True,
) -> TwlaTorchLinear:
    return TwlaTorchLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        group_size=group_size,
        sym=False,
        desc_act=False,
        dtype=dtype,
        bias_dtype=dtype,
        register_buffers=False,
    )


def _pack_kernel(
    kernel: TwlaTorchLinear,
    linear: nn.Linear,
    trits: torch.Tensor,
    scales: torch.Tensor,
    shifts: torch.Tensor,
    g_idx: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    kotms_enabled: bool = True,
    act_bits: int = 16,
    act_clip: float = 1.0,
) -> None:
    dim_l, dim_r = kotms_factorize(kernel.in_features)
    kernel.pack(
        linear=linear,
        qweight=pack_trits(trits),
        scales=scales,
        shifts=shifts,
        g_idx=g_idx,
        left=left,
        right=right,
        dim_l=dim_l,
        dim_r=dim_r,
        kotms_enabled=kotms_enabled,
        act_bits=act_bits,
        act_clip=act_clip,
    )


def _kernel_oracle(kernel: TwlaTorchLinear, x: torch.Tensor) -> torch.Tensor:
    """Independent reference forward built only from the public buffers."""

    in_features = kernel.in_features
    out_features = kernel.out_features
    codes = unpack_trits(kernel.qweight, in_features).to(torch.float32)
    scales = kernel.scales.to(torch.float32)
    shifts = kernel.shifts.to(torch.float32)
    g_idx = kernel.g_idx.long()
    weight = codes.t() * scales[g_idx] + shifts[g_idx]
    rows = x.numel() // in_features
    flat = x.reshape(rows, in_features).to(torch.float32)
    if bool(int(kernel.twla_enabled.item())):
        flat = apply_kronecker(
            flat,
            kernel.twla_l.to(torch.float32),
            kernel.twla_r.to(torch.float32),
        )
    act_bits = int(kernel.act_bits.item())
    if act_bits < 16:
        flat = quantize_activation(
            flat,
            act_bits,
            float(kernel.act_clip.item()),
            group_size=kernel.group_size,
        ).to(torch.float32)
    out = flat @ weight
    if kernel.bias is not None:
        out = out + kernel.bias.to(torch.float32)
    return out.reshape(*x.shape[:-1], out_features)


def _synthetic_layer(in_features: int, out_features: int, *, group_size: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    trits = torch.randint(-1, 2, (out_features, in_features), generator=generator).to(torch.int8)
    num_groups = 1 if group_size == -1 else math.ceil(in_features / group_size)
    scales = torch.randn(num_groups, out_features, generator=generator) * 0.05
    shifts = torch.randn(num_groups, out_features, generator=generator) * 0.01
    if group_size == -1:
        g_idx = torch.zeros(in_features, dtype=torch.int32)
    else:
        g_idx = (torch.arange(in_features, dtype=torch.int32) // group_size).to(torch.int32)
    linear = nn.Linear(in_features, out_features, bias=True)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, generator=generator))
        linear.bias.copy_(torch.randn(out_features, generator=generator))
    dim_l, dim_r = kotms_factorize(in_features)
    left = _orthogonal(dim_l, seed=seed + 1)
    right = _orthogonal(dim_r, seed=seed + 2)
    return trits, scales, shifts, g_idx, linear, left, right


def _trigmm_reference(
    z: torch.Tensor,
    *,
    pi0: float,
    rho: float,
    beta: float,
    sigma_min: float = 1e-6,
    sigma0_ratio: float = 0.25,
    sigma1_ratio: float = 0.25,
) -> torch.Tensor:
    """Independent FP64 reference for the symmetric TriGMM objective."""

    z64 = z.double()
    centered = z64 - z64.mean(dim=1, keepdim=True)
    c = centered.abs().mean(dim=1, keepdim=True).clamp_min(sigma_min)
    sigma0 = (sigma0_ratio * c).clamp_min(sigma_min)
    sigma1 = (sigma1_ratio * c).clamp_min(sigma_min)

    def log_density(x: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return (
            -0.5 * ((x - mean) / sigma).square()
            - torch.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
        )

    logps = torch.stack(
        (
            log_density(centered, -c, sigma1),
            log_density(centered, torch.zeros_like(c), sigma0),
            log_density(centered, c, sigma1),
        ),
        dim=-1,
    )
    log_weights = torch.log(
        torch.tensor([(1.0 - pi0) * 0.5, pi0, (1.0 - pi0) * 0.5], dtype=torch.float64)
    )
    log_mix = torch.logsumexp(logps + log_weights, dim=-1)
    nll = -log_mix.mean()
    resp = torch.softmax(logps + log_weights, dim=-1)
    target = torch.tensor([(1.0 - rho) * 0.5, rho, (1.0 - rho) * 0.5], dtype=torch.float64)
    balance = (resp.mean(dim=(0, 1)) - target).square().sum()
    return (nll + beta * balance).to(z.dtype)


# ---------------------------------------------------------------------------
# Kronecker factorization and rotation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [16, 24, 32, 96, 128, 576, 896, 1536, 4096])
def test_kotms_factorize_is_balanced(dim):
    left, right = kotms_factorize(dim)
    assert left * right == dim
    assert left >= 1 and right >= 1
    assert left >= right


def test_kotms_factorize_rejects_non_positive():
    with pytest.raises(ValueError):
        kotms_factorize(0)


def test_kotms_factorize_bounds_the_dense_rotation_factor():
    assert TWLA_MAX_ROTATION_DIM == 1024
    # 4112 = 257 * 16 stays inside the bound; the two larger examples from
    # the memory report must be rejected before a dense factor is allocated.
    assert kotms_factorize(4112) == (257, 16)
    assert kotms_factorize(1048576) == (1024, 1024)
    for width, dim_l in ((16496, 1031), (65584, 4099)):
        with pytest.raises(
            ValueError,
            match=rf"in_features={width}.*dense rotation factor {dim_l}.*maximum {TWLA_MAX_ROTATION_DIM}",
        ):
            kotms_factorize(width)


@pytest.mark.parametrize("width", [1049600, 1048592])
def test_kotms_factorize_rejects_width_above_the_product_limit(width, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("TWLA searched for factors above the maximum input width")

    monkeypatch.setattr(math, "isqrt", fail)
    with pytest.raises(
        ValueError, match=rf"in_features={width}.*maximum input width 1048576"
    ):
        kotms_factorize(width)


def test_kernel_validate_rejects_an_oversized_rotation_factor():
    ok, error = TwlaTorchLinear.validate(
        bits=2,
        in_features=1049600,
        out_features=2,
        pack_dtype=torch.int32,
        sym=False,
        desc_act=False,
    )
    assert not ok
    assert isinstance(error, NotImplementedError)
    assert "dense rotation factor" in str(error)

    ok, error = TwlaTorchLinear.validate(
        bits=2,
        in_features=1048576,
        out_features=2,
        pack_dtype=torch.int32,
        sym=False,
        desc_act=False,
    )
    assert ok, error


def test_kernel_rejects_an_oversized_rotation_before_allocating(monkeypatch):
    kernel = _make_kernel(
        in_features=4112, out_features=4, group_size=-1, dtype=torch.float16
    )
    assert (kernel.dim_l, kernel.dim_r) == (257, 16)

    def fail(*args, **kwargs):
        raise AssertionError("TwlaTorchLinear allocated a rotation buffer for a rejected width")

    monkeypatch.setattr(torch, "eye", fail)
    with pytest.raises(NotImplementedError, match="dense rotation factor"):
        TwlaTorchLinear(
            bits=2,
            in_features=1049600,
            out_features=2,
            bias=False,
            group_size=-1,
            sym=False,
            desc_act=False,
            register_buffers=True,
        )


def test_checkpoint_layout_rejects_an_oversized_rotation_factor():
    with pytest.raises(ValueError, match="dense rotation factor"):
        TwlaTorchLinear.checkpoint_tensor_rules(
            {"in_features": 1049600, "out_features": 4, "group_size": -1}
        )


def test_apply_kronecker_preserves_inner_product():
    dim_l, dim_r = 6, 4
    left = _orthogonal(dim_l, seed=3, dtype=torch.float64)
    right = _orthogonal(dim_r, seed=4, dtype=torch.float64)
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(9, dim_l * dim_r, generator=generator, dtype=torch.float64)
    weight = torch.randn(7, dim_l * dim_r, generator=generator, dtype=torch.float64)
    rotated_x = apply_kronecker(x, left, right)
    rotated_weight = apply_kronecker(weight, left, right)
    torch.testing.assert_close(rotated_x @ rotated_weight.mT, x @ weight.mT, rtol=0, atol=1e-12)


def test_rotate_second_moment_matches_explicit_kronecker():
    dim_l, dim_r = 6, 4
    left = _orthogonal(dim_l, seed=6, dtype=torch.float64)
    right = _orthogonal(dim_r, seed=7, dtype=torch.float64)
    generator = torch.Generator().manual_seed(8)
    x = torch.randn(32, dim_l * dim_r, generator=generator, dtype=torch.float64)
    second_moment = x.mT @ x
    operator = _row_major_kronecker(left, right)
    expected = operator @ second_moment @ operator.mT
    got = rotate_second_moment(second_moment, left, right, chunk=5)
    torch.testing.assert_close(got, expected, rtol=0, atol=1e-10)


def test_kotms_learns_orthogonal_factors_and_preserves_function():
    generator = torch.Generator().manual_seed(9)
    weight = torch.randn(8, 12, generator=generator)
    left, right, rotated = learn_kotms_rotation(weight, iters=8, lr=0.05)
    torch.testing.assert_close(left @ left.mT, torch.eye(left.shape[0]), rtol=0, atol=1e-5)
    torch.testing.assert_close(right @ right.mT, torch.eye(right.shape[0]), rtol=0, atol=1e-5)
    x = torch.randn(5, 12, generator=generator)
    torch.testing.assert_close(
        apply_kronecker(x, left, right) @ rotated.mT,
        x @ weight.mT,
        rtol=0,
        atol=2e-5,
    )


def test_kotms_rejects_bad_factors():
    with pytest.raises(ValueError):
        learn_kotms_rotation(torch.randn(4, 12), iters=0, factors=(5, 2))
    with pytest.raises(ValueError, match="KOTMS factors must be positive"):
        learn_kotms_rotation(torch.randn(4, 12), iters=0, factors=(-3, -4))


@pytest.mark.parametrize("factors", [None, (1031, 16), (16, 1031)])
def test_kotms_rejects_an_oversized_rotation_before_copying_weight(factors, monkeypatch):
    weight = torch.zeros((1, 16496), dtype=torch.bfloat16)

    def fail(*args, **kwargs):
        raise AssertionError("KOTMS cast the weight before checking the rotation width")

    monkeypatch.setattr(torch.Tensor, "float", fail)
    with pytest.raises(ValueError, match="dense rotation factor 1031"):
        learn_kotms_rotation(weight, iters=0, factors=factors)


def test_kotms_stops_early_when_objective_plateaus(monkeypatch):
    """A converged layer must not pay for the full ``kotms_iters`` cap."""

    calls = []

    def flat_loss(z, **_kwargs):
        calls.append(1)
        # Constant negative loss with a grad path so ``loss.backward()`` still
        # runs. The TriGMM objective is often negative, and a relative
        # threshold would never go stale on it.
        return (z * 0.0).sum() - 1.0

    monkeypatch.setattr("gptqmodel.quantization.twla.trigmm_loss", flat_loss)
    learn_kotms_rotation(
        torch.randn(8, 12, generator=torch.Generator().manual_seed(41)),
        iters=100,
        lr=0.05,
        tol=1e-4,
        patience=3,
    )
    # One improving step, then ``patience`` stale steps.
    assert len(calls) == 1 + 3


def test_kotms_tol_zero_runs_every_iteration(monkeypatch):
    """``kotms_tol=0`` keeps the exact paper schedule (all steps)."""

    calls = []

    def flat_loss(z, **_kwargs):
        calls.append(1)
        return (z * 0.0).sum() - 1.0

    monkeypatch.setattr("gptqmodel.quantization.twla.trigmm_loss", flat_loss)
    learn_kotms_rotation(
        torch.randn(8, 12, generator=torch.Generator().manual_seed(42)),
        iters=7,
        lr=0.05,
        tol=0.0,
        patience=3,
    )
    assert len(calls) == 7


def test_trigmm_loss_matches_reference_for_each_parameter_set():
    generator = torch.Generator().manual_seed(17)
    z = torch.randn(5, 9, generator=generator)
    for dtype, tolerance in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
        for pi0, rho in ((1.0 / 3.0, 1.0 / 3.0), (0.2, 0.4)):
            actual = trigmm_loss(z.to(dtype), pi0=pi0, rho=rho, beta=0.15)
            expected = _trigmm_reference(z.to(dtype), pi0=pi0, rho=rho, beta=0.15)
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_trigmm_loss_reuses_cached_constants(monkeypatch):
    created = []
    original = torch.tensor

    def counting_tensor(*args, **kwargs):
        created.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", counting_tensor)
    z = torch.randn(4, 8, generator=torch.Generator().manual_seed(18))
    trigmm_loss(z, pi0=0.21, rho=0.37)
    after_first = len(created)
    trigmm_loss(z, pi0=0.21, rho=0.37)
    assert len(created) == after_first
    # A new mixture parameter pair builds its own two constant vectors.
    trigmm_loss(z, pi0=0.22, rho=0.37)
    assert len(created) == after_first + 2


@pytest.mark.parametrize("size", [16, 64])
def test_cayley_avoids_host_synchronization(size):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    from torch.profiler import ProfilerActivity, profile

    generator = torch.Generator().manual_seed(21)
    raw = torch.randn(size, size, generator=generator).cuda() * 0.1
    skew = raw - raw.mT
    skew.requires_grad_(True)
    reference = raw - raw.mT
    reference.requires_grad_(True)
    eye = torch.eye(size, device="cuda", dtype=raw.dtype)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        actual = _cayley(skew)
        actual.square().sum().backward()
        with torch.no_grad():
            _cayley(skew.detach())

    syncs = sum(
        event.count
        for event in prof.key_averages()
        if event.key in ("cudaStreamSynchronize", "hipStreamSynchronize")
    )
    reads = sum(
        event.count
        for event in prof.key_averages()
        if event.key == "aten::_local_scalar_dense"
    )
    assert syncs == 0
    assert reads == 0

    expected = torch.linalg.solve(eye + reference, eye - reference)
    expected.square().sum().backward()
    torch.testing.assert_close(actual.detach(), expected.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(skew.grad, reference.grad, rtol=1e-5, atol=1e-6)


def test_kotms_early_stop_limits_host_synchronization(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    from torch.profiler import ProfilerActivity, profile

    calls = []

    def flat_loss(z, **_kwargs):
        calls.append(1)
        return (z * 0.0).sum() - 1.0

    monkeypatch.setattr("gptqmodel.quantization.twla.trigmm_loss", flat_loss)
    weight = torch.randn(8, 12, generator=torch.Generator().manual_seed(43)).cuda()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        learn_kotms_rotation(weight, iters=10, lr=0.05, tol=1e-4, patience=3)

    syncs = sum(
        event.count
        for event in prof.key_averages()
        if event.key in ("cudaStreamSynchronize", "hipStreamSynchronize")
    )
    # One improving step plus three stale steps; the stop state is checked
    # every second step instead of synchronizing on every iteration.
    assert len(calls) == 4
    assert syncs <= 4


# ---------------------------------------------------------------------------
# E2M-ATQ
# ---------------------------------------------------------------------------


def test_e2m_stage_one_objective_is_monotone():
    generator = torch.Generator().manual_seed(12)
    weight = torch.randn(6, 64, generator=generator)
    losses = []
    for iters in range(0, 9):
        trits, alpha, mu, recon = e2m_atq(weight, None, iters=iters)
        assert bool(((trits == -1) | (trits == 0) | (trits == 1)).all())
        assert torch.isfinite(alpha).all() and torch.isfinite(mu).all()
        losses.append(float((weight - recon).square().sum()))
    # Algorithm 3's ``mu -> alpha -> T`` order is a coordinate descent when
    # the ternary step is the element-wise argmin of ``(w - mu - alpha * t)^2``
    # (appendix B.1).  Every extra iteration must therefore be non-increasing.
    for previous, current in zip(losses, losses[1:]):
        assert current <= previous + 1e-6 * max(1.0, previous)


def test_e2m_stage_two_matches_fp64_normal_equations():
    generator = torch.Generator().manual_seed(13)
    weight = torch.randn(5, 32, generator=generator)
    samples = torch.randn(64, 32, generator=generator)
    second_moment = samples.mT @ samples
    trits, alpha, mu, recon = e2m_atq(weight, second_moment, iters=7)

    s64 = second_moment.double()
    w64 = weight.double()
    t64 = trits.double()
    for row in range(weight.shape[0]):
        t = t64[row]
        one = torch.ones_like(t)
        system = torch.stack(
            (
                torch.stack((t @ s64 @ t, t @ s64 @ one)),
                torch.stack((one @ s64 @ t, one @ s64 @ one)),
            )
        )
        rhs = torch.stack((t @ s64 @ w64[row], one @ s64 @ w64[row]))
        if abs(float(torch.linalg.det(system))) <= 1e-10:
            continue
        solution = torch.linalg.solve(system, rhs)
        torch.testing.assert_close(alpha[row].double(), solution[0], rtol=0, atol=2e-4)
        torch.testing.assert_close(mu[row].double(), solution[1], rtol=0, atol=2e-4)
        torch.testing.assert_close(
            recon[row].double(),
            solution[0] * t + solution[1],
            rtol=0,
            atol=2e-4,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_e2m_stage_two_ridge_keeps_only_the_owned_metric(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(9164)
    weight = torch.randn(5, 32, generator=generator).to(device)
    samples = torch.randn(13, 32, generator=generator).double().to(device)
    moment = samples.mT @ samples
    original = moment.clone()
    ridge = 0.05
    expected_metric = moment + ridge * torch.diag(moment).mean() * torch.eye(32, device=device, dtype=torch.float64)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        trits, alpha, mu, replay = e2m_atq(weight, moment, ridge=ridge, iters=3)

    for t, w, a, m, reconstructed in zip(trits, weight, alpha, mu, replay, strict=True):
        design = torch.stack((t.double(), torch.ones_like(t, dtype=torch.float64)), dim=1)
        normal = design.mT @ expected_metric
        expected = torch.linalg.solve(normal @ design, normal @ w.double())
        torch.testing.assert_close(torch.stack((a, m)).double(), expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reconstructed.double(), design @ expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(moment, original)
    assert not any(event.key == "aten::eye" for event in profile.key_averages())


def test_e2m_handles_zero_weight():
    weight = torch.zeros(2, 16)
    trits, alpha, mu, recon = e2m_atq(weight, None, iters=3)
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(mu).all()
    torch.testing.assert_close(recon, torch.zeros_like(recon))


def test_e2m_handles_bf16_max_rows():
    """A finite BF16 row at the dtype limit must not overflow the row mean."""

    weight = torch.full((2, 32), 3.0e38, dtype=torch.bfloat16)
    trits, alpha, mu, recon = e2m_atq(weight, None, iters=15)
    expected = weight[:, 0].float()
    assert torch.equal(trits, torch.zeros_like(trits))
    assert torch.equal(alpha, torch.zeros_like(alpha))
    torch.testing.assert_close(mu, expected, rtol=0, atol=0)
    torch.testing.assert_close(recon, weight.float(), rtol=0, atol=0)


def test_e2m_handles_bf16_symmetric_extremes():
    """Opposite finite BF16 extrema fit because the row scale stays in range."""

    weight = torch.cat(
        (torch.full((1, 16), 3.0e38), torch.full((1, 16), -3.0e38)), dim=1
    ).to(torch.bfloat16)
    trits, alpha, mu, recon = e2m_atq(weight, None, iters=15)
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(mu).all()
    assert torch.isfinite(recon).all()
    assert int((trits != 0).sum()) == 32
    torch.testing.assert_close(recon, weight.float(), rtol=0, atol=0)


def test_e2m_rejects_unrepresentable_row_scale():
    """A row whose FP64 scale exceeds FP32 must fail instead of returning inf."""

    weight = torch.full((1, 32), 3.0e38, dtype=torch.bfloat16)
    weight[0, 0] = -3.0e38
    with pytest.raises(ValueError, match="non-finite row scale or shift"):
        e2m_atq(weight, None, iters=15)


def test_e2m_rejects_non_finite_weights():
    weight = torch.zeros((1, 16))
    weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite weights"):
        e2m_atq(weight, None, iters=1)


def test_twla_block_quantize_handles_bf16_max_rows():
    """The block entry point stays finite without metadata and rejects FP16."""

    weight = torch.full((2, 32), 3.0e38, dtype=torch.bfloat16)
    result = twla_block_quantize(
        weight,
        None,
        None,
        group_size=32,
        blocksize=32,
        e2m_iters=15,
    )
    assert torch.isfinite(result["reconstruction"]).all()
    assert torch.isfinite(result["scales"]).all()
    assert torch.isfinite(result["shifts"]).all()
    torch.testing.assert_close(result["reconstruction"], weight.float(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="overflowed the metadata dtype"):
        twla_block_quantize(
            weight,
            None,
            None,
            group_size=32,
            blocksize=32,
            e2m_iters=15,
            metadata_dtype=torch.float16,
        )


def test_twla_block_quantize_rounds_metadata_before_reconstruction():
    generator = torch.Generator(device="cpu").manual_seed(14)
    weight = torch.randn(4, 32, generator=generator)
    result = twla_block_quantize(
        weight,
        None,
        None,
        group_size=16,
        blocksize=16,
        e2m_iters=4,
        metadata_dtype=torch.float16,
    )
    codes = result["trits"].float()
    g_idx = result["g_idx"].long()
    scales = result["scales"].float().t().contiguous()
    shifts = result["shifts"].float().t().contiguous()
    rebuilt = (codes.t() * scales[g_idx] + shifts[g_idx]).t()
    torch.testing.assert_close(rebuilt, result["reconstruction"], rtol=0, atol=0)
    assert torch.equal(scales, scales.half().float())
    assert torch.equal(shifts, shifts.half().float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA scalar-read profiling")
def test_twla_feedback_reads_diagonal_validity_in_bulk():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(8440)
    columns = 132
    weight = torch.randn(8, columns, device=device, generator=generator)
    inverse = torch.eye(columns, device=device)
    for column, invalid in ((0, 0.0), (40, float("nan")), (128, float("inf"))):
        inverse[column, column] = invalid
        inverse[column, column + 1:] = 1.0

    def run(factor):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            result = twla_block_quantize(
                weight, None, factor, group_size=64, blocksize=64, e2m_iters=2,
            )
        reads = sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense")
        return result, reads

    reference, reference_reads = run(None)
    with_feedback, feedback_reads = run(inverse)
    for key in reference:
        torch.testing.assert_close(with_feedback[key], reference[key], rtol=0, atol=0)
    assert feedback_reads <= reference_reads + 1


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_blocks_read_rounded_metadata_status_once(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weight = torch.randn((32, 64), generator=torch.Generator().manual_seed(9087)).to(device)

    def run(metadata_dtype):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            result = twla_block_quantize(
                weight,
                None,
                None,
                group_size=16,
                blocksize=16,
                e2m_iters=3,
                metadata_dtype=metadata_dtype,
            )
        reads = sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense")
        return result, reads

    _, reference_reads = run(None)
    result, rounded_reads = run(torch.float16)

    groups = torch.arange(weight.shape[1], device=device) // 16
    expected = result["trits"].float() * result["scales"][:, groups] + result["shifts"][:, groups]
    torch.testing.assert_close(result["reconstruction"], expected, rtol=0, atol=0)
    assert rounded_reads - reference_reads == 1


def test_twla_block_quantize_rejects_metadata_underflow():
    """A nonzero scale/shift must not silently become zero in the metadata dtype.

    Row 0 has a nonzero ternary scale and a zero shift; row 1 has a zero
    ternary support and a nonzero shift.  Both metadata values are below the
    smallest FP16 subnormal, so narrowing them destroys the whole tile.
    """

    alternating = torch.tensor([1.0e-8, -1.0e-8] * 16, dtype=torch.float32)
    constant = torch.full((32,), 1.0e-8, dtype=torch.float32)
    weight = torch.stack((alternating, constant))

    full = twla_block_quantize(
        weight,
        None,
        None,
        group_size=32,
        blocksize=32,
        e2m_iters=15,
    )
    assert (full["scales"] != 0).any()
    assert (full["shifts"] != 0).any()
    assert (full["scales"].to(torch.float16) == 0).all()
    assert (full["shifts"].to(torch.float16) == 0).all()
    assert (full["reconstruction"] != 0).all()

    with pytest.raises(ValueError, match="underflow"):
        twla_block_quantize(
            weight,
            None,
            None,
            group_size=32,
            blocksize=32,
            e2m_iters=15,
            metadata_dtype=torch.float16,
        )


def test_twla_block_quantize_per_channel_path():
    generator = torch.Generator(device="cpu").manual_seed(15)
    weight = torch.randn(3, 48, generator=generator)
    result = twla_block_quantize(
        weight,
        None,
        None,
        group_size=-1,
        blocksize=48,
        e2m_iters=2,
    )
    assert result["scales"].shape == (3, 1)
    assert result["shifts"].shape == (3, 1)
    assert torch.equal(result["g_idx"], torch.zeros(48, dtype=torch.int32))


def test_twla_block_quantize_rejects_blocksize_mismatch():
    with pytest.raises(ValueError):
        twla_block_quantize(torch.randn(2, 32), None, None, group_size=16, blocksize=32, e2m_iters=0)


class _OpCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += 1
        return func(*args, **(kwargs or {}))


def test_twla_feedback_does_not_dispatch_per_column():
    """The column feedback must not launch per-column tensor work in Python."""

    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is not None and not available():
        pytest.skip("TWLA native feedback extension is unavailable")

    generator = torch.Generator().manual_seed(171)
    weight = torch.randn(16, 64, generator=generator)
    columns = 64
    matrix = torch.randn(columns, columns, generator=generator)
    hessian = matrix @ matrix.t() + torch.eye(columns) * 4.0
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )

    def measure(factor):
        counter = _OpCounter()
        with counter:
            twla_block_quantize(
                weight,
                hessian,
                factor,
                group_size=32,
                blocksize=32,
                e2m_iters=2,
            )
        return counter.count

    reference = measure(None)
    feedback = measure(hinv)
    blocks = columns // 32
    # The old per-column loop adds several dispatches for every one of the
    # 64 columns. A batched or fused path adds work per block, not per column.
    assert feedback - reference <= 10 * blocks + 10


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("columns,group_size,transposed", (
    (37, 16, False), (64, 32, False), (64, 64, False), (48, 16, True),
))
def test_twla_feedback_native_path_matches_serial_reference(device, columns, group_size, transposed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")

    generator = torch.Generator().manual_seed(172)
    weight = torch.randn(9, columns, generator=generator).to(device)
    if transposed:
        weight = weight.t().contiguous().t()
    matrix = torch.randn(columns, columns, generator=generator).to(device)
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device) * 4.0
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    # Exercise the bulk-validity mask with invalid diagonals inside the
    # feedback blocks, including a partial last block.
    invalid = [0, 5, min(columns - 1, group_size + 3)]
    for column in invalid:
        hinv[column, column] = 0.0 if column % 2 == 0 else float("nan")

    def run(use_native_feedback):
        return twla_block_quantize(
            weight,
            hessian,
            hinv,
            group_size=group_size,
            blocksize=group_size,
            e2m_iters=4,
            metadata_dtype=torch.float16,
            use_native_feedback=use_native_feedback,
        )

    native = run(True)
    serial = run(False)
    for key in native:
        assert torch.equal(native[key], serial[key]), key


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_feedback_native_accepts_transposed_factor_view(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")

    generator = torch.Generator().manual_seed(173)
    weight = torch.randn(7, 48, generator=generator).to(device)
    matrix = torch.randn(48, 48, generator=generator).to(device)
    hessian = matrix @ matrix.t() + torch.eye(48, device=device) * 3.0
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    # Same values as the upper factor, but column-major strides.
    strided = hinv.t().contiguous().t()
    assert strided.stride(0) == 1 and strided.stride(1) == 48

    def run(factor, use_native_feedback):
        return twla_block_quantize(
            weight,
            hessian,
            factor,
            group_size=16,
            blocksize=16,
            e2m_iters=3,
            use_native_feedback=use_native_feedback,
        )

    native = run(strided, True)
    serial = run(strided, False)
    for key in native:
        assert torch.equal(native[key], serial[key]), key


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_feedback_native_handles_empty_rows_and_rejects_bad_bounds(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")
    ops = twla_module.twla_feedback.column_feedback_ops(torch.device(device))
    assert ops is not None

    work = torch.zeros((0, 64), device=device)
    recon = torch.zeros((0, 32), device=device)
    hinv = torch.eye(64, device=device)
    ops.column_feedback(work, recon, hinv, 0, 32)

    with pytest.raises(RuntimeError):
        ops.column_feedback(work, recon, hinv, 0, 65)
    with pytest.raises(RuntimeError):
        ops.column_feedback(work, recon, hinv, -1, 32)
    with pytest.raises(RuntimeError):
        ops.column_feedback(work, torch.zeros((0, 31), device=device), hinv, 0, 32)
    with pytest.raises(RuntimeError):
        ops.column_feedback(work.float(), recon, hinv.double(), 0, 32)
    shared = torch.zeros(2, 64, device=device)
    with pytest.raises(RuntimeError, match="separate work storage"):
        ops.column_feedback(shared, shared[:, 32:], hinv, 0, 32)
    overlapping = torch.zeros(1, 64, device=device).expand(2, -1)
    with pytest.raises(RuntimeError, match="overlapping"):
        ops.column_feedback(overlapping, torch.zeros(2, 32, device=device), hinv, 0, 32)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("columns", (1024, 1025))
def test_twla_feedback_block_width_limit_matches_serial(device, columns):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(176)
    weight = torch.randn(4, columns, generator=generator).to(device)
    matrix = torch.randn(columns, columns, generator=generator).to(device)
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device) * 4.0
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )

    def run(use_native_feedback):
        return twla_block_quantize(
            weight,
            hessian,
            hinv,
            group_size=columns,
            blocksize=columns,
            e2m_iters=0,
            use_native_feedback=use_native_feedback,
        )

    native = run(True)
    serial = run(False)
    for key in native:
        assert torch.equal(native[key], serial[key]), key


def _serial_column_feedback(work, recon, hinv, start, end):
    """Independent sequential Torch oracle for columns ``[start, end)``."""

    columns = work.shape[1]
    diagonal = hinv.diagonal()
    valid = torch.isfinite(diagonal) & (diagonal != 0)
    for column in range(start, end):
        if not valid[column]:
            continue
        error = (work[:, column] - recon[:, column - start]) / hinv[column, column]
        if column + 1 < end:
            work[:, column + 1 : end] -= (
                error[:, None] * hinv[column, column + 1 : end][None, :]
            )
        if end < columns:
            work[:, end:] -= error[:, None] * hinv[column, end:][None, :]


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("columns,end", ((2048, 1024), (2500, 2048), (4096, 2048)))
def test_twla_feedback_wide_block_matches_independent_serial(device, columns, end):
    """Blocks wider than 1024 columns stay bitwise identical to the Torch oracle."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")
    ops = twla_module.twla_feedback.column_feedback_ops(torch.device(device))
    assert ops is not None

    generator = torch.Generator().manual_seed(177)
    rows = 7
    work = torch.randn(rows, columns, generator=generator).to(device) * 0.1
    recon = torch.randn(rows, end, generator=generator).to(device) * 0.1
    matrix = torch.randn(columns, columns, generator=generator).to(device)
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device) * 4.0
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    # Exercise invalid diagonals on both sides of the 1024-column chunk edge.
    for column in (3, 1023, 1024, 1500, columns - 1):
        hinv[column, column] = 0.0 if column % 2 else float("nan")

    expected = work.clone()
    _serial_column_feedback(expected, recon, hinv, 0, end)

    actual = work.clone()
    ops.column_feedback(actual, recon, hinv, 0, end)
    # Columns inside [start, end) are consumed only; the trailing columns are
    # the observable result of the feedback pass.
    assert torch.equal(actual[:, end:], expected[:, end:])


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_block_quantize_wide_block_dispatches_native_chunks(device, monkeypatch):
    """A wide intermediate block reaches the native launcher once and skips the final block."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")
    real_ops = twla_module.twla_feedback.column_feedback_ops(torch.device(device))
    assert real_ops is not None
    calls = []

    class _RecordingOps:
        def column_feedback(self, work, recon, hinv, start, end):
            calls.append((start, end))
            return real_ops.column_feedback(work, recon, hinv, start, end)

    monkeypatch.setattr(
        twla_module.twla_feedback,
        "column_feedback_ops",
        lambda device: _RecordingOps(),
    )

    generator = torch.Generator().manual_seed(178)
    columns = 4096
    block = 2048
    rows = 9
    weight = torch.randn(rows, columns, generator=generator).to(device) * 0.1
    matrix = torch.randn(columns, columns, generator=generator).to(device) / 64.0
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device)
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    hinv[7, 7] = float("nan")

    kwargs = {
        "group_size": block,
        "blocksize": block,
        "e2m_iters": 0,
        "metadata_dtype": torch.float16,
    }
    native = twla_block_quantize(weight, None, hinv, **kwargs)
    serial = twla_block_quantize(
        weight, None, hinv, use_native_feedback=False, **kwargs
    )
    for key in native:
        assert torch.equal(native[key], serial[key]), key
    # Only the first block has trailing columns to update; the final block is
    # skipped, and the wide block stays one native call that chunks internally.
    assert calls == [(0, block)]


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_single_group_skips_feedback_entirely(device, monkeypatch):
    """One whole-row group has no later columns, so feedback is dead work."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    available = getattr(twla_module, "_column_feedback_available", None)
    if available is None or not available():
        pytest.skip("TWLA native feedback extension is unavailable")
    real_ops = twla_module.twla_feedback.column_feedback_ops(torch.device(device))
    assert real_ops is not None
    calls = []

    class _RecordingOps:
        def column_feedback(self, work, recon, hinv, start, end):
            calls.append((start, end))
            return real_ops.column_feedback(work, recon, hinv, start, end)

    monkeypatch.setattr(
        twla_module.twla_feedback,
        "column_feedback_ops",
        lambda device: _RecordingOps(),
    )

    generator = torch.Generator().manual_seed(179)
    columns = 2048
    rows = 8
    weight = torch.randn(rows, columns, generator=generator).to(device) * 0.1
    matrix = torch.randn(columns, columns, generator=generator).to(device) / 45.0
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device)
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )

    kwargs = {
        "group_size": -1,
        "blocksize": columns,
        "e2m_iters": 0,
        "metadata_dtype": torch.float16,
    }
    counter = _OpCounter()
    with counter:
        native = twla_block_quantize(weight, None, hinv, **kwargs)
    serial = twla_block_quantize(
        weight, None, hinv, use_native_feedback=False, **kwargs
    )
    for key in native:
        assert torch.equal(native[key], serial[key]), key
    assert calls == []
    # Without feedback the pass only performs the E2M and bookkeeping work; the
    # old Torch fallback dispatched several ops per column (thousands here).
    assert counter.count < 500


def test_twla_independent_groups_batch_e2m_calls(monkeypatch):
    """Calibration-free groups have no ordering dependency and share one call."""

    from gptqmodel.quantization import twla as twla_module

    calls = []
    original = twla_module.e2m_atq

    def record(weight, *args, **kwargs):
        calls.append(tuple(weight.shape))
        return original(weight, *args, **kwargs)

    monkeypatch.setattr(twla_module, "e2m_atq", record)
    weight = torch.randn(8, 64, generator=torch.Generator().manual_seed(174))
    twla_block_quantize(
        weight, None, None, group_size=16, blocksize=16, e2m_iters=2
    )
    assert calls == [(32, 16)]

    # Flattening a transposed view would change the reduction layout.
    calls.clear()
    twla_block_quantize(
        weight.t().contiguous().t(), None, None, group_size=16, blocksize=16, e2m_iters=2
    )
    assert calls == [(8, 16)] * 4


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("metadata_dtype", (None, torch.float16))
def test_twla_independent_group_chunking_preserves_outputs(device, metadata_dtype, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import twla as twla_module

    generator = torch.Generator().manual_seed(175)
    weight = torch.randn(9, 64, generator=generator).to(device)
    kwargs = {
        "group_size": 16,
        "blocksize": 16,
        "e2m_iters": 3,
        "metadata_dtype": metadata_dtype,
    }
    batched = twla_block_quantize(weight, None, None, **kwargs)
    monkeypatch.setattr(twla_module, "_GROUP_ROW_BUDGET", 1)
    per_group = twla_block_quantize(weight, None, None, **kwargs)
    for key in batched:
        assert torch.equal(batched[key], per_group[key]), key


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("calibrated", (False, True))
def test_twla_borrows_blocks_from_owned_feedback_storage(device, calibrated):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    rng = torch.Generator().manual_seed(8964)
    weight = torch.randn((43, 65), generator=rng).to(device)
    original = weight.clone()
    hessian = inverse = None
    if calibrated:
        tokens = torch.randn((137, 65), generator=rng).to(device)
        hessian = tokens.T @ tokens + torch.eye(65, device=device) * 0.25
        inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result = twla_block_quantize(
            weight, hessian, inverse, group_size=16, blocksize=16, e2m_iters=3, metadata_dtype=torch.bfloat16,
        )

    groups = torch.arange(65, device=device) // 16
    expected = result["trits"].float() * result["scales"][:, groups] + result["shifts"][:, groups]
    torch.testing.assert_close(result["reconstruction"], expected, rtol=0, atol=0)
    torch.testing.assert_close(weight, original, rtol=0, atol=0)
    assert all(
        event.key != "aten::clone" or event.input_shapes[0] != [43, 16]
        for event in profile.key_averages(group_by_input_shape=True)
    )


def test_pack_unpack_exact_roundtrip():
    generator = torch.Generator(device="cpu").manual_seed(16)
    trits = torch.randint(-1, 2, (7, 64), generator=generator).to(torch.int8)
    packed = pack_trits(trits)
    assert packed.shape == (64 // TRITS_PER_WORD, 7)
    assert packed.dtype == torch.int32
    torch.testing.assert_close(unpack_trits(packed, 64), trits, rtol=0, atol=0)


@pytest.mark.parametrize("value", [-1, 0, 1])
def test_pack_unpack_boundary_patterns(value):
    trits = torch.full((3, 32), value, dtype=torch.int8)
    packed = pack_trits(trits)
    torch.testing.assert_close(unpack_trits(packed, 32), trits, rtol=0, atol=0)
    shifts = torch.arange(TRITS_PER_WORD, dtype=torch.int64) * 2
    lanes = (packed.t().to(torch.int64).unsqueeze(-1) >> shifts) & 3
    assert int(lanes.max()) <= 2
    assert int(lanes.min()) >= 0
    if value == 1:
        assert bool((packed < 0).all())


def test_pack_rejects_non_ternary_codes():
    with pytest.raises(ValueError):
        pack_trits(torch.tensor([[2, -1, 0, 1]], dtype=torch.int8))


def test_pack_rejects_unaligned_width():
    with pytest.raises(ValueError):
        pack_trits(torch.zeros((2, 8), dtype=torch.int8))


def test_unpack_rejects_word_count_mismatch():
    with pytest.raises(ValueError):
        unpack_trits(torch.zeros((1, 2), dtype=torch.int32), 64)


def test_pack_uses_the_documented_offset():
    trits = torch.full((1, TRITS_PER_WORD), -1, dtype=torch.int8)
    assert int(pack_trits(trits)[0, 0]) == 0
    trits = torch.full((1, TRITS_PER_WORD), 1, dtype=torch.int8)
    packed = pack_trits(trits)
    assert (int(packed[0, 0]) & 3) == 1 + TERNARY_OFFSET


# ---------------------------------------------------------------------------
# Activation quantization
# ---------------------------------------------------------------------------


def test_activation_quantizer_preserves_one_sided_endpoints():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-3.0, -1.0, 0.5, 2.0]])
    out = quantize_activation(x, 4)
    step = (x[0, -1] - x[0, 0]) / 15
    torch.testing.assert_close(out[0, 0], x[0, 0], rtol=0, atol=step)
    torch.testing.assert_close(out[0, -1], x[0, -1], rtol=0, atol=step)
    assert out.dtype == x.dtype
    assert bool((out >= x.min(dim=1, keepdim=True).values - 1e-6).all())
    assert bool((out <= x.max(dim=1, keepdim=True).values + 1e-6).all())


def test_activation_quantizer_constant_row():
    x = torch.full((2, 8), 5.0)
    torch.testing.assert_close(quantize_activation(x, 4), x, rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_twla_forward_preserves_finite_tiny_activation_span(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    layer = nn.Linear(32, 1, bias=False, device=device, dtype=torch.bfloat16)
    kernel = _make_kernel(in_features=32, out_features=1, group_size=32, dtype=torch.bfloat16, bias=False)
    codes = torch.zeros((1, 32), device=device, dtype=torch.int8)
    codes[0, 0] = -1
    codes[0, 2] = 1
    left, right = kotms_factorize(32)
    _pack_kernel(
        kernel, layer, codes, torch.ones((1, 1), device=device), torch.zeros((1, 1), device=device),
        torch.zeros(32, device=device, dtype=torch.int32), torch.eye(left, device=device), torch.eye(right, device=device),
        kotms_enabled=False, act_bits=4,
    )
    kernel = kernel.to(device)
    x = torch.full((2, 32), 2.0**-40, device=device, dtype=torch.bfloat16)
    x[0, 2] = 2.0**-39
    expected = (x.double() @ codes.double().T).bfloat16()
    assert expected[0, 0] == 2.0**-40
    assert expected[1, 0] == 0
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_activation_quantizer_identity_at_16_bits():
    x = torch.randn(3, 8)
    assert quantize_activation(x, 16) is x


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_activation_quantizer_preserves_subnormal_fp32_endpoints(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    step = torch.nextafter(torch.tensor(0.0, device=device), torch.tensor(1.0, device=device))
    x = torch.stack((step, 2 * step)).reshape(1, 2)
    assert x[0, 0] > 0
    torch.testing.assert_close(quantize_activation(x, 4), x, rtol=0, atol=0)


def test_activation_quantizer_uses_per_group_ranges():
    """Each activation group must resolve its own range.

    A whole-row range would crush the small group to zero once a large group
    shares the row, which is exactly the failure the deployed grouping fixes.
    """

    x = torch.tensor([[0.0, 1.0, 100.0, 200.0]])
    grouped = quantize_activation(x, 4, group_size=2)
    torch.testing.assert_close(grouped[0, :2], x[0, :2], rtol=0, atol=1e-3)
    torch.testing.assert_close(grouped[0, 2:], x[0, 2:], rtol=0, atol=1e-3)
    whole = quantize_activation(x, 4)
    assert whole[0, 0].item() == 0.0
    assert whole[0, 1].item() == 0.0


def test_activation_quantizer_handles_a_partial_last_group():
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0, 7.0]])
    out = quantize_activation(x, 4, group_size=2)
    assert out.shape == x.shape
    torch.testing.assert_close(out[0, :4], x[0, :4], rtol=0, atol=1e-3)
    torch.testing.assert_close(out[0, 4], x[0, 4], rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_activation_tail_extrema_use_compact_storage(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    group = 32
    offsets = torch.arange(3 * group + 16, device=device, dtype=torch.float32) // group * 16
    entries = torch.arange(offsets.numel(), device=device, dtype=torch.float32).remainder(16)
    x = torch.stack((entries + offsets, -entries - offsets)).repeat(64, 1)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        out = quantize_activation(x, 4, group_size=group)
    # Every group spans 15 consecutive integer steps, with either sign.
    torch.testing.assert_close(out, x, rtol=0, atol=0)
    cat_bytes = sum(
        event.self_cpu_memory_usage + event.self_device_memory_usage
        for event in profile.key_averages() if event.key == "aten::cat"
    )
    assert cat_bytes <= 2 * x.shape[0] * 4 * x.element_size()


def test_activation_quantizer_clip_shrinks_range():
    x = torch.tensor([[-10.0, -1.0, 0.0, 10.0]])
    clipped = quantize_activation(x, 8, clip=0.5)
    assert float(clipped.abs().max()) <= 5.0 + 0.1


def test_activation_quantizer_rejects_bad_arguments():
    with pytest.raises(ValueError):
        quantize_activation(torch.randn(1, 4), 1)
    with pytest.raises((ValueError, RuntimeError)):
        quantize_activation(torch.randn(1, 4), 4, clip=0.0)


_ACTIVATION_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_activation_quantizer_keeps_dtype_extremes_finite(dtype, device):
    """A group spanning the full dtype range must reconstruct finitely.

    Two finite BF16 endpoints near ``+-finfo.max`` have a span wider than the
    FP32 working dtype, so the old ``xmax - xmin`` overflowed to ``inf`` and
    every reconstruction became ``0 * inf = NaN``.  The integer offset can
    also push an endpoint half a step past the source range, which narrows to
    ``inf`` at the dtype maximum.
    """

    limit = torch.finfo(dtype).max
    x = torch.zeros((1, 16), dtype=dtype, device=device)
    x[0, 0] = -limit
    x[0, 1] = limit
    out = quantize_activation(x, 4, group_size=16)
    assert out.dtype == dtype
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()

    step = (float(x[0, 1]) - float(x[0, 0])) / 15.0
    assert abs(float(out[0, 0]) - float(x[0, 0])) <= step
    assert abs(float(out[0, 1]) - float(x[0, 1])) <= step
    assert float(out.float().min()) >= float(x[0, 0]) - step
    assert float(out.float().max()) <= float(x[0, 1]) + step


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
def test_activation_quantizer_bf16_extreme_span_is_finite(device):
    """The reported BF16 trigger: the raw span overflows the FP32 work copy."""

    x = torch.zeros((1, 16), dtype=torch.bfloat16, device=device)
    x[0, 0] = -3.0e38
    x[0, 1] = 3.0e38
    out = quantize_activation(x, 4, group_size=16)
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
def test_activation_quantizer_saturates_infinite_endpoints(device):
    """An upstream overflow saturates to the dtype range; NaN still propagates."""

    x = torch.zeros((1, 16), dtype=torch.bfloat16, device=device)
    x[0, 0] = float("-inf")
    x[0, 1] = float("inf")
    out = quantize_activation(x, 4, group_size=16)
    assert torch.isfinite(out).all()

    x[0, 0] = float("nan")
    assert torch.isnan(quantize_activation(x, 4, group_size=16)).any()


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
@pytest.mark.parametrize("value", [1e20, 1e300, float(torch.finfo(torch.float64).max)])
def test_activation_quantizer_accepts_float64_inputs(device, value):
    """FP64 inputs use the FP32 working range without overflowing clamp bounds."""

    x = torch.tensor([[value, -value, 0.0, 1.0]], dtype=torch.float64, device=device)
    out = quantize_activation(x, 4, group_size=4)
    assert out.dtype == torch.float64
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()
    assert float(out.abs().max()) <= torch.finfo(torch.float32).max


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
def test_activation_quantizer_float64_nonfinite_boundaries(device):
    x = torch.zeros((2, 16), dtype=torch.float64, device=device)
    x[0, 0] = float("-inf")
    x[0, 1] = float("inf")
    x[1, 0] = float("nan")
    out = quantize_activation(x, 4, group_size=16)
    assert torch.isfinite(out[0]).all()
    assert torch.isnan(out[1]).any()


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_activation_saturation_uses_owned_buffers(dtype, device):
    x = torch.linspace(-2.0, 2.0, 32, device=device, dtype=dtype).reshape(2, 16)
    x[0, 0] = -torch.inf
    x[0, 1] = torch.inf
    x[1, 0] = torch.nan
    original = x.clone()

    limit = torch.finfo(dtype).max
    saturation_allocations = []

    class RecordSaturation(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.clamp.default and args[1:] == (-limit, limit):
                saturation_allocations.append(args[0].shape)
            return func(*args, **(kwargs or {}))

    with RecordSaturation():
        actual = quantize_activation(x, 4, group_size=16)

    assert torch.isfinite(actual[0]).all()
    assert torch.isnan(actual[1]).all()
    torch.testing.assert_close(x, original, rtol=0, atol=0, equal_nan=True)
    # FP32 conversion aliases the input, so its initial clamp must allocate.
    assert saturation_allocations == ([x.shape] if dtype == torch.float32 else [])


# ---------------------------------------------------------------------------
# ILA-AMP dynamic program
# ---------------------------------------------------------------------------


def _brute_force_assignment(unary, pair, candidates, budget, pair_beta):
    best = None
    for assignment in itertools.product(range(len(candidates)), repeat=unary.shape[0]):
        cost = sum(int(candidates[index]) for index in assignment)
        if cost > budget:
            continue
        objective = sum(float(unary[layer, index]) for layer, index in enumerate(assignment))
        for layer in range(1, len(assignment)):
            objective += pair_beta * float(pair[layer, assignment[layer - 1], assignment[layer]])
        if best is None or objective < best[0]:
            best = (objective, assignment, cost)
    return best


def test_ila_amp_matches_bruteforce():
    generator = torch.Generator(device="cpu").manual_seed(17)
    layers, count = 4, 3
    unary = torch.randn(layers, count, generator=generator, dtype=torch.float64)
    pair = torch.randn(layers, count, count, generator=generator, dtype=torch.float64)
    candidates = (2, 4, 8)
    budget = 16
    pair_beta = 0.7
    assignment, objective, used = ila_amp_dp(
        unary, pair, candidates, budget, pair_beta=pair_beta
    )
    expected = _brute_force_assignment(unary, pair, candidates, budget, pair_beta)
    assert expected is not None
    assert used <= budget
    chosen = [candidates.index(bits) for bits in assignment]
    actual = sum(float(unary[layer, index]) for layer, index in enumerate(chosen))
    for layer in range(1, layers):
        actual += pair_beta * float(pair[layer, chosen[layer - 1], chosen[layer]])
    assert actual == pytest.approx(objective)
    assert objective == pytest.approx(expected[0])


def test_ila_amp_skips_candidates_larger_than_budget():
    unary = torch.zeros((2, 2), dtype=torch.float64)
    pair = torch.zeros((2, 2, 2), dtype=torch.float64)
    assignment, objective, used = ila_amp_dp(unary, pair, (2, 8), budget=4)
    assert assignment == (2, 2)
    assert objective == 0.0
    assert used == 4


def test_ila_amp_rejects_impossible_budget():
    with pytest.raises(ValueError):
        ila_amp_dp(torch.zeros((2, 1)), torch.zeros((2, 1, 1)), (8,), budget=4)


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_kernel_forward_matches_oracle(dtype):
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 5, group_size=16, seed=18
    )
    kernel = _make_kernel(in_features=32, out_features=5, group_size=16, dtype=dtype)
    _pack_kernel(kernel, linear, trits, scales, shifts, g_idx, left, right)
    x = torch.randn(3, 7, 32, generator=torch.Generator().manual_seed(19))
    got = kernel(x.to(dtype))
    expected = _kernel_oracle(kernel, x.to(dtype)).to(dtype)
    assert got.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-6)
    elif dtype == torch.float16:
        torch.testing.assert_close(got.float(), expected.float(), rtol=2e-2, atol=2e-3)
    else:
        torch.testing.assert_close(got.float(), expected.float(), rtol=3e-2, atol=3e-2)


def test_kernel_forward_repeats_and_keeps_no_dense_weight():
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=20
    )
    kernel = _make_kernel(in_features=32, out_features=4, group_size=32, dtype=torch.float32)
    _pack_kernel(kernel, linear, trits, scales, shifts, g_idx, left, right)
    x = torch.randn(2, 32)
    first = kernel(x)
    second = kernel(x)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert "weight" not in kernel._buffers
    assert "weight" not in dict(kernel.named_parameters())
    codes = unpack_trits(kernel.qweight, 32).float()
    weight = codes * kernel.scales.float()[kernel.g_idx.long()].t() + kernel.shifts.float()[
        kernel.g_idx.long()
    ].t()
    torch.testing.assert_close(kernel.dequantize_weight(), weight, rtol=0, atol=0)


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
@pytest.mark.parametrize("kotms_enabled", [True, False], ids=["rotated", "identity"])
def test_kernel_effective_weight_matches_forward_with_kotms_rotation(kotms_enabled, device):
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 5, group_size=16, seed=18
    )
    kernel = _make_kernel(
        in_features=32, out_features=5, group_size=16, dtype=torch.float32, bias=False
    )
    _pack_kernel(
        kernel, linear, trits, scales, shifts, g_idx, left, right, kotms_enabled=kotms_enabled
    )
    kernel = kernel.to(device)

    groups = g_idx.long()
    stored_scales = scales.half().float()[groups].T
    stored_shifts = shifts.half().float()[groups].T
    rotated = trits.float() * stored_scales + stored_shifts
    model_frame = rotated.double()
    if kotms_enabled:
        model_frame = model_frame @ _row_major_kronecker(left.double(), right.double())
    model_frame = model_frame.to(device)

    x = torch.randn(4, 32, generator=torch.Generator().manual_seed(19)).to(device)
    effective = kernel.effective_weight()
    torch.testing.assert_close(effective, model_frame.float(), rtol=0, atol=1e-6)
    torch.testing.assert_close(kernel(x), x @ effective.T, rtol=0, atol=1e-6)
    torch.testing.assert_close(kernel.dequantize_weight(), rotated.to(device), rtol=0, atol=0)
    torch.testing.assert_close(
        kernel.effective_weight(dtype=torch.float64), model_frame, rtol=0, atol=1e-12
    )

    autocast_dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device, dtype=autocast_dtype):
        effective_autocast = kernel.effective_weight()
        explicit_dtype = kernel.effective_weight(dtype=autocast_dtype)
        assert torch.is_autocast_enabled(device)
    torch.testing.assert_close(effective_autocast, effective, rtol=0, atol=0)
    torch.testing.assert_close(explicit_dtype, effective.to(autocast_dtype), rtol=0, atol=0)


def test_kernel_bias_is_added_once():
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=21
    )
    with_bias = _make_kernel(in_features=32, out_features=4, group_size=32, dtype=torch.float32)
    without_bias = _make_kernel(
        in_features=32, out_features=4, group_size=32, dtype=torch.float32, bias=False
    )
    _pack_kernel(with_bias, linear, trits, scales, shifts, g_idx, left, right)
    _pack_kernel(without_bias, linear, trits, scales, shifts, torch.zeros(32, dtype=torch.int32), left, right)
    x = torch.randn(6, 32)
    delta = with_bias(x) - without_bias(x)
    torch.testing.assert_close(delta, with_bias.bias.float().expand_as(delta), rtol=0, atol=1e-6)


def test_kernel_activation_bits_match_oracle():
    trits, _scales, _shifts, _g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=22
    )
    g_idx = torch.zeros(32, dtype=torch.int32)
    scales = torch.randn(1, 4, generator=torch.Generator().manual_seed(23)) * 0.05
    shifts = torch.randn(1, 4, generator=torch.Generator().manual_seed(24)) * 0.01
    kernel = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float32)
    _pack_kernel(kernel, linear, trits, scales, shifts, g_idx, left, right, act_bits=4)
    x = torch.randn((3, 32))
    torch.testing.assert_close(kernel(x), _kernel_oracle(kernel, x), rtol=0, atol=1e-6)
    assert int(kernel.act_bits.item()) == 4


@pytest.mark.parametrize("device", _ACTIVATION_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kernel_forward_keeps_extreme_activation_finite(dtype, device):
    """The full act_bits=4 forward must not turn a full-range input into NaN."""

    trits, _scales, _shifts, _g_idx, linear, left, right = _synthetic_layer(
        16, 2, group_size=16, seed=31
    )
    g_idx = torch.zeros(16, dtype=torch.int32)
    # Small weight scales keep the matmul inside the output dtype even with a
    # full-range activation, so the assertion isolates the activation path.
    scales = torch.full((1, 2), 1e-3, dtype=torch.float32)
    shifts = torch.zeros((1, 2), dtype=torch.float32)
    kernel = _make_kernel(in_features=16, out_features=2, group_size=16, dtype=dtype)
    _pack_kernel(
        kernel,
        linear,
        trits,
        scales,
        shifts,
        g_idx,
        left,
        right,
        kotms_enabled=True,
        act_bits=4,
    )
    kernel = kernel.to(device)
    limit = torch.finfo(dtype).max
    x = torch.zeros((1, 16), dtype=dtype, device=device)
    x[0, 0] = -limit
    x[0, 1] = limit
    out = kernel(x)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()


def test_kernel_identity_rotation_when_kotms_disabled():
    trits, _scales, _shifts, _g_idx, linear, _left, _right = _synthetic_layer(
        32, 4, group_size=32, seed=23
    )
    g_idx = torch.zeros(32, dtype=torch.int32)
    scales = torch.randn(1, 4, generator=torch.Generator().manual_seed(25)) * 0.05
    shifts = torch.randn(1, 4, generator=torch.Generator().manual_seed(26)) * 0.01
    kernel = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float32)
    dim_l, dim_r = kotms_factorize(32)
    _pack_kernel(
        kernel,
        linear,
        trits,
        scales,
        shifts,
        g_idx,
        torch.eye(dim_l),
        torch.eye(dim_r),
        kotms_enabled=False,
    )
    x = torch.randn((3, 32))
    weight = (
        unpack_trits(kernel.qweight, 32).float().t() * kernel.scales.float()[g_idx]
        + kernel.shifts.float()[g_idx]
    )
    torch.testing.assert_close(kernel(x), x @ weight + kernel.bias.float(), rtol=0, atol=1e-6)
    assert int(kernel.twla_enabled.item()) == 0


@pytest.mark.parametrize("omitted", ["left", "right"])
def test_kernel_pack_rejects_one_sided_rotation(omitted):
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=16, seed=22
    )
    kernel = _make_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    factors = {"left": left, "right": right}
    factors[omitted] = None
    with pytest.raises(ValueError, match="requires both `left` and `right`"):
        kernel.pack(
            linear,
            qweight=pack_trits(trits),
            scales=scales,
            shifts=shifts,
            g_idx=g_idx,
            left=factors["left"],
            right=factors["right"],
        )


def test_kernel_pack_defaults_missing_rotation_pair_to_identity():
    trits, scales, shifts, g_idx, linear, _left, _right = _synthetic_layer(
        32, 4, group_size=16, seed=22
    )
    kernel = _make_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    kernel.pack(
        linear,
        qweight=pack_trits(trits),
        scales=scales,
        shifts=shifts,
        g_idx=g_idx,
        kotms_enabled=False,
    )
    torch.testing.assert_close(kernel.twla_l, torch.eye(kernel.dim_l), rtol=0, atol=0)
    torch.testing.assert_close(kernel.twla_r, torch.eye(kernel.dim_r), rtol=0, atol=0)


def test_kernel_pack_preserves_both_rotation_factors():
    trits, scales, shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=16, seed=22
    )
    kernel = _make_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    _pack_kernel(kernel, linear, trits, scales, shifts, g_idx, left, right)
    torch.testing.assert_close(kernel.twla_l, left, rtol=0, atol=0)
    torch.testing.assert_close(kernel.twla_r, right, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_kernel_fp16_rotation_preserves_finite_weighted_sum(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    in_features = 32
    group_size = 16
    kernel = _make_kernel(
        in_features=in_features, out_features=8, group_size=group_size, dtype=torch.float16, bias=False,
    )
    dim_l, dim_r = kernel.dim_l, kernel.dim_r
    left = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(dim_l)] for i in range(dim_l)],
        dtype=torch.float32,
    ) / math.sqrt(dim_l)
    right = torch.eye(dim_r)
    scale = 2.0**-10
    kernel.pack(
        nn.Linear(in_features, 8, bias=False),
        qweight=pack_trits(torch.ones(8, in_features)),
        scales=torch.full((2, 8), scale),
        shifts=torch.zeros(2, 8),
        g_idx=torch.arange(in_features, dtype=torch.int32) // group_size,
        left=left,
        right=right,
        kotms_enabled=True,
        act_bits=16,
    )
    kernel.to(device)
    x = torch.tensor([100.0, 30000.0], device=device, dtype=torch.float16)[:, None].expand(-1, in_features)
    rotation = _row_major_kronecker(left.double(), right.double()).to(device)
    expected = ((x.double() @ rotation.T).sum(-1)[:, None] * scale).expand(-1, 8).half()

    torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)


def test_kernel_checkpoint_roundtrip(tmp_path):
    from safetensors.torch import load_file, save_file

    trits, _scales, _shifts, _g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=24
    )
    g_idx = torch.zeros(32, dtype=torch.int32)
    scales = torch.randn(1, 4, generator=torch.Generator().manual_seed(27)) * 0.05
    shifts = torch.randn(1, 4, generator=torch.Generator().manual_seed(28)) * 0.01
    source = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    _pack_kernel(source, linear, trits, scales, shifts, g_idx, left, right)
    path = tmp_path / "twla.safetensors"
    save_file(
        {key: tensor.detach().cpu().contiguous() for key, tensor in source.state_dict().items()},
        str(path),
    )
    restored = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    restored._allocate_buffers(bias=True)
    restored.load_state_dict(load_file(str(path)))
    restored.post_init()
    x = torch.randn((2, 32), dtype=torch.float16)
    torch.testing.assert_close(restored(x), source(x), rtol=0, atol=0)
    for key in ("qweight", "scales", "shifts", "g_idx", "twla_l", "twla_r"):
        torch.testing.assert_close(getattr(restored, key), getattr(source, key), rtol=0, atol=0)


@pytest.mark.parametrize("boundary", ["pack", "checkpoint"])
def test_kernel_rejects_noncanonical_group_indices(boundary, tmp_path):
    from safetensors.torch import save_file

    from gptqmodel.weight_loader import safe_open

    layer = nn.Linear(48, 4, bias=False)
    groups = torch.arange(48, dtype=torch.int32) // 32
    source = _make_kernel(in_features=48, out_features=4, group_size=32, dtype=torch.float32, bias=False)
    packed = {
        "qweight": pack_trits(torch.ones(4, 48)),
        "scales": torch.stack((torch.ones(4), 2.0 * torch.ones(4))),
        "shifts": torch.zeros(2, 4),
        "g_idx": groups,
        "kotms_enabled": False,
    }
    if boundary == "pack":
        with pytest.raises(ValueError, match="canonical contiguous groups"):
            source.pack(layer, **dict(packed, g_idx=1 - groups))
        return

    source.pack(layer, **packed)
    state = dict(source.state_dict(), g_idx=1 - groups)
    path = tmp_path / "twla-group-map.safetensors"
    save_file(state, str(path))
    restored = _make_kernel(in_features=48, out_features=4, group_size=32, dtype=torch.float32, bias=False)
    restored._allocate_buffers(bias=False)
    with safe_open(str(path)) as checkpoint:
        restored.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    with pytest.raises(ValueError, match="canonical contiguous groups"):
        restored.post_init()


@pytest.mark.parametrize("buffer_name", ("scales", "shifts", "twla_l", "twla_r"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_kernel_post_init_rejects_non_finite_metadata(buffer_name, bad):
    kernel = _make_kernel(in_features=32, out_features=4, group_size=32, dtype=torch.float16)
    kernel._allocate_buffers(bias=True)
    kernel.post_init()

    getattr(kernel, buffer_name).view(-1)[0] = bad
    with pytest.raises(ValueError, match=rf"buffer `{buffer_name}`"):
        kernel.post_init()


def test_kernel_checkpoint_load_rejects_non_finite_metadata():
    trits, _scales, _shifts, _g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=29
    )
    g_idx = torch.zeros(32, dtype=torch.int32)
    scales = torch.randn(1, 4, generator=torch.Generator().manual_seed(30)) * 0.05
    shifts = torch.randn(1, 4, generator=torch.Generator().manual_seed(31)) * 0.01
    source = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    _pack_kernel(source, linear, trits, scales, shifts, g_idx, left, right)

    state = {key: value.clone() for key, value in source.state_dict().items()}
    state["shifts"][0, 0] = float("nan")
    restored = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    restored._allocate_buffers(bias=True)
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="buffer `shifts`"):
        restored.post_init()


@pytest.mark.parametrize(
    ("word", "lane"),
    (
        (3, 0),
        # 0xC0000000: code 3 in lane 15, the word's sign bit.
        (-1073741824, 15),
    ),
)
def test_kernel_checkpoint_load_rejects_unused_trit_code(word, lane):
    trits, _scales, _shifts, _g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=33
    )
    g_idx = torch.zeros(32, dtype=torch.int32)
    scales = torch.randn(1, 4, generator=torch.Generator().manual_seed(34)) * 0.05
    shifts = torch.randn(1, 4, generator=torch.Generator().manual_seed(35)) * 0.01
    source = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    _pack_kernel(source, linear, trits, scales, shifts, g_idx, left, right)

    state = {key: value.clone() for key, value in source.state_dict().items()}
    # Code 3 is unused; decoding would silently map it to 2 and inflate the
    # weight by one scale, so a checkpoint carrying it must fail at load time.
    state["qweight"][0, 0] = word
    assert ((int(state["qweight"][0, 0]) >> (2 * lane)) & 3) == 3
    restored = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    restored._allocate_buffers(bias=True)
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="unused ternary code 3"):
        restored.post_init()


def test_kernel_pack_rejects_metadata_that_overflows_fp16():
    trits, _scales, _shifts, g_idx, linear, left, right = _synthetic_layer(
        32, 4, group_size=32, seed=32
    )
    scales = torch.full((1, 4), 1.0e6, dtype=torch.float32)
    shifts = torch.zeros((1, 4), dtype=torch.float32)
    kernel = _make_kernel(in_features=32, out_features=4, group_size=-1, dtype=torch.float16)
    with pytest.raises(ValueError, match="buffer `scales`"):
        _pack_kernel(kernel, linear, trits, scales, shifts, g_idx, left, right)


def test_kernel_declares_expected_contract():
    assert TwlaTorchLinear.CONSTRAINTS.methods == (METHOD.TWLA,)
    assert TwlaTorchLinear.CONSTRAINTS.formats == {FORMAT.TWLA: 100}
    assert TwlaTorchLinear.CONSTRAINTS.backends == (BACKEND.TWLA_TORCH,)
    assert TwlaTorchLinear.CONSTRAINTS.bits == (2,)
    assert DEVICE.CPU in TwlaTorchLinear.CONSTRAINTS.devices
    assert DEVICE.CUDA in TwlaTorchLinear.CONSTRAINTS.devices
    assert DEVICE.ROCM in TwlaTorchLinear.CONSTRAINTS.devices
    assert get_kernel_for_backend(BACKEND.TWLA_TORCH, METHOD.TWLA, FORMAT.TWLA) is TwlaTorchLinear


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_defaults():
    cfg = TWLAConfig()
    assert cfg.method is METHOD.TWLA
    assert cfg.format is FORMAT.TWLA
    assert cfg.bits == 2
    assert cfg.group_size == 128
    assert cfg.sym is False
    assert cfg.desc_act is False
    assert cfg.kotms is True
    assert cfg.e2m_iters == 15
    assert cfg.act_bits == 16
    assert cfg.ila_amp is False


def test_config_drops_unused_kotms_seed_and_ignores_legacy_value():
    cfg = TWLAConfig()
    assert "kotms_seed" not in cfg.to_dict()

    legacy = cfg.to_dict()
    legacy["kotms_seed"] = 7
    restored = QuantizeConfig.from_quant_config(legacy)
    assert restored.method is METHOD.TWLA
    assert not hasattr(restored, "kotms_seed")


def test_config_factory_resolves_twla():
    assert isinstance(QuantizeConfig(method=METHOD.TWLA), TWLAConfig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sym": True},
        {"desc_act": True},
        {"bits": 4},
        {"group_size": 40},
        {"e2m_iters": -1},
        {"kotms_iters": -1},
        {"kotms_lr": 0.0},
        {"kotms_pi0": 1.0},
        {"kotms_rho": 0.0},
        {"kotms_tol": -1.0},
        {"kotms_patience": 0},
        {"act_bits": 3},
        {"act_clip": 0.0},
        {"ila_amp_candidates": (2, 3)},
        {"ila_amp_candidates": (2, 2)},
        {"ila_amp_baseline_bits": 3},
        {"ila_amp_avg_bits": 0.0},
        {"ila_amp_rows": 0},
        {"ila_amp_seq_len": 0},
        {"ila_amp": True, "act_bits": 4},
    ],
)
def test_config_rejects_unsupported_values(kwargs):
    with pytest.raises((ValueError, TypeError)):
        TWLAConfig(**kwargs)


def test_config_ila_amp_disables_disk_offload():
    assert TWLAConfig(ila_amp=True, offload=OffloadConfig(enabled=True)).offload.enabled is False


def test_config_dict_roundtrip():
    cfg = TWLAConfig(ila_amp_candidates=(2, 4, 8), e2m_iters=3)
    restored = QuantizeConfig.from_quant_config(cfg.to_dict())
    assert restored.method is METHOD.TWLA
    assert restored.ila_amp_candidates == (2, 4, 8)
    assert restored.e2m_iters == 3


# ---------------------------------------------------------------------------
# Solver without the looper
# ---------------------------------------------------------------------------


def _solver_task(*, with_hessian: bool):
    torch.manual_seed(29)
    linear = nn.Linear(32, 5, bias=True)
    named = NamedModule(
        linear,
        name="q_proj",
        full_name="model.layers.0.self_attn.q_proj",
        layer_index=0,
    )
    cfg = TWLAConfig(
        group_size=16,
        e2m_iters=3,
        kotms_iters=2,
        kotms_guard=False,
        act_bits=16,
        offload=OffloadConfig(enabled=False),
    )
    task = TWLA(module=named, qcfg=cfg)
    if with_hessian:
        generator = torch.Generator().manual_seed(30)
        samples = torch.randn(64, 32, generator=generator)
        task.H = samples.mT @ samples
        task.nsamples = samples.shape[0]
    else:
        task.nsamples = 0
    return task, named


def test_solver_rtn_fallback_produces_packed_payload():
    task, named = _solver_task(with_hessian=False)
    result = task.quantize()
    payload = task.twla_result
    assert payload["qweight"].shape == (2, 5)
    assert payload["scales"].shape == (2, 5)
    assert payload["kotms_enabled"] is True
    codes = unpack_trits(payload["qweight"], 32)
    assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert result[0].shape == (5, 32)
    assert named.state["twla_result"] is payload
    assert task.take_replay_pack().replay.shape == (5, 32)


def test_solver_guard_reuses_e2m_result_without_feedback(monkeypatch):
    """Without GPTQ feedback the final pass equals the guard's E2M pass.

    The guard scores the base and rotated candidates with ``hinv=None``; when
    the layer also has no Hessian inverse, the winning candidate's block
    result is exactly the final quantization. Reusing it removes one full E2M
    pass per layer on the calibration-free path.
    """

    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return twla_block_quantize(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.quantization.twla.twla_block_quantize", counting)

    torch.manual_seed(29)
    linear = nn.Linear(32, 5, bias=True)
    named = NamedModule(
        linear,
        name="q_proj",
        full_name="model.layers.0.self_attn.q_proj",
        layer_index=0,
    )
    cfg = TWLAConfig(
        group_size=16,
        e2m_iters=3,
        kotms_iters=2,
        kotms_guard=True,
        act_bits=16,
        offload=OffloadConfig(enabled=False),
    )
    task = TWLA(module=named, qcfg=cfg)
    task.nsamples = 0
    task.quantize()

    # base score + rotated score; the final pass reuses the winner.
    assert len(calls) == 2
    assert task.twla_result["qweight"].shape == (2, 5)
    assert set(unpack_trits(task.twla_result["qweight"], 32).unique().tolist()) <= {-1, 0, 1}


def test_solver_with_hessian_learns_rotation():
    task, _named = _solver_task(with_hessian=True)
    result = task.quantize()
    payload = task.twla_result
    assert payload["kotms_enabled"] is True
    left = payload["left"]
    right = payload["right"]
    torch.testing.assert_close(left @ left.mT, torch.eye(left.shape[0]), rtol=0, atol=1e-4)
    torch.testing.assert_close(right @ right.mT, torch.eye(right.shape[0]), rtol=0, atol=1e-4)
    assert task.H is None
    codes = unpack_trits(payload["qweight"], 32)
    assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert result[0].shape == (5, 32)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_solver_kotms_preserves_packed_codes_and_replay_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator().manual_seed(201)
    layer = nn.Linear(64, 32, bias=False, device=device)
    layer.weight.data.copy_(torch.randn(32, 64, generator=generator) * 0.08)
    inputs = torch.randn(128, 64, generator=generator)
    inputs[:, :8] += 1.3 * inputs[:, 8:16]
    cfg = TWLAConfig(
        group_size=32, kotms=True, kotms_iters=4, kotms_guard=False, offload=OffloadConfig(enabled=False),
    )

    def run(enabled):
        solver = TWLA(layer, cfg)
        solver.add_batch(inputs.to(device), None)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            replay, *_ = solver.quantize()
        return solver.twla_result, replay

    expected, reference_replay = run(False)
    actual, replay = run(True)
    for name in ("qweight", "scales", "shifts", "g_idx", "left", "right"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    torch.testing.assert_close(replay, reference_replay, rtol=0, atol=0)

    group_ids = actual["g_idx"].long()
    trits = unpack_trits(actual["qweight"], 64).double()
    rotated = trits * actual["scales"].double()[group_ids].mT + actual["shifts"].double()[group_ids].mT
    rotation = _row_major_kronecker(actual["left"].double(), actual["right"].double())
    torch.testing.assert_close(replay.cpu().double(), rotated @ rotation, rtol=2e-6, atol=1e-7)


def test_solver_rejects_metadata_underflow():
    """The production TWLA path fixes FP16 metadata; it must not zero a layer."""

    linear = nn.Linear(32, 5, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1.0e-8)
    named = NamedModule(
        linear,
        name="q_proj",
        full_name="model.layers.0.self_attn.q_proj",
        layer_index=0,
    )
    cfg = TWLAConfig(
        group_size=32,
        e2m_iters=15,
        kotms=False,
        act_bits=16,
        offload=OffloadConfig(enabled=False),
    )
    task = TWLA(module=named, qcfg=cfg)
    task.nsamples = 0

    with pytest.raises(ValueError, match="underflow"):
        task.quantize()


def test_solver_rejects_an_oversized_rotation_before_calibration():
    layer = nn.Linear(16496, 4, bias=False)
    with pytest.raises(ValueError, match=r"TWLA: .*dense rotation factor"):
        TWLA(layer, TWLAConfig(offload=OffloadConfig(enabled=False)))


def test_solver_replays_an_oversized_capture_only_projection_without_rotation(monkeypatch):
    layer = nn.Linear(16496, 4, bias=False)
    named = NamedModule(layer, name="gate", full_name="layer.gate", layer_index=0)
    named.state["capture_only"] = True
    x = torch.linspace(-1.0, 1.0, layer.in_features).unsqueeze(0)
    expected = layer(x).detach()

    def fail(*args, **kwargs):
        raise AssertionError("TWLA allocated a rotation for a capture-only projection")

    monkeypatch.setattr(torch, "eye", fail)
    task = TWLA(named, TWLAConfig(offload=OffloadConfig(enabled=False)))
    replay, *_ = task.quantize()

    assert task.take_replay_pack().replay is replay
    assert "twla_result" not in named.state
    torch.testing.assert_close(F.linear(x, replay), expected, rtol=0.0, atol=0.0)


def test_solver_replay_matches_deployed_kernel():
    """The replay weight must be the inverse rotation of the packed weight.

    Calibration replay installs ``result[0]`` into a plain ``F.linear`` and
    feeds it unrotated activations, while the deployed kernel rotates its input
    first.  A replay copy left in the rotated frame silently corrupts every
    later layer's calibration input.
    """

    task, named = _solver_task(with_hessian=True)
    result = task.quantize()
    payload = task.twla_result
    assert payload["kotms_enabled"] is True
    replay = result[0].to(torch.float32)

    kernel = _make_kernel(
        in_features=32,
        out_features=5,
        group_size=16,
        dtype=torch.float32,
        bias=True,
    )
    kernel.pack(
        linear=named.module,
        qweight=payload["qweight"],
        scales=payload["scales"],
        shifts=payload["shifts"],
        g_idx=payload["g_idx"],
        left=payload["left"],
        right=payload["right"],
        dim_l=payload["dim_l"],
        dim_r=payload["dim_r"],
        kotms_enabled=payload["kotms_enabled"],
        act_bits=payload["act_bits"],
        act_clip=payload["act_clip"],
    )
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(7, 32, generator=generator)
    torch.testing.assert_close(
        kernel(x),
        F.linear(x, replay, named.module.bias),
        rtol=1e-4,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# ILA-AMP search wiring
# ---------------------------------------------------------------------------


class _ToyLM(nn.Module):
    """Minimal decoder-shaped model for the ILA-AMP search."""

    def __init__(self, modules):
        super().__init__()
        self.layers = nn.ModuleList()
        for module in modules:
            block = nn.Module()
            block.proj = module
            self.layers.append(block)
        self.embed = nn.Embedding(16, 16)
        self.head = nn.Linear(16, 16)

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        hidden = self.embed(input_ids).mean(dim=1)
        for block in self.layers:
            hidden = hidden + block.proj(hidden)
        logits = self.head(hidden).unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss)


def _toy_twla_linear(seed: int) -> TwlaTorchLinear:
    kernel = _make_kernel(
        in_features=16,
        out_features=16,
        group_size=16,
        dtype=torch.float32,
        bias=False,
    )
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(16, 16, generator=generator) * 0.2
    trits = torch.sign(weight) * (weight.abs() > 0.1)
    kernel.pack(
        linear=nn.Linear(16, 16, bias=False),
        qweight=pack_trits(trits),
        scales=torch.full((1, 16), 0.1),
        shifts=torch.zeros((1, 16)),
        g_idx=torch.zeros(16, dtype=torch.int32),
        kotms_enabled=False,
        act_bits=16,
    )
    return kernel


def test_ila_amp_helper_assigns_bits_within_budget():
    layers = [_toy_twla_linear(41), _toy_twla_linear(42)]
    model = SimpleNamespace(model=_ToyLM(layers))
    cfg = TWLAConfig(
        ila_amp=True,
        ila_amp_candidates=(2, 4, 8),
        ila_amp_avg_bits=4.0,
        ila_amp_rows=2,
        ila_amp_seq_len=4,
        offload=OffloadConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(43)
    input_ids = torch.randint(0, 16, (2, 4), generator=generator)
    batch = (input_ids, torch.ones_like(input_ids))

    summary = apply_ila_amp(model, cfg, batch)

    assert summary is not None
    assert set(summary["bits"]) == {0, 1}
    assert summary["used_budget"] <= summary["budget"]
    for layer, module in zip(sorted(summary["bits"]), layers):
        assert module._act_bits_int == summary["bits"][layer]
    assert model.twla_activation_bits == summary["bits"]


def test_ila_amp_helper_skips_a_model_without_twla_modules():
    model = SimpleNamespace(model=_ToyLM([]))
    cfg = TWLAConfig(ila_amp=True, offload=OffloadConfig(enabled=False))
    input_ids = torch.zeros((1, 2), dtype=torch.long)
    assert apply_ila_amp(model, cfg, (input_ids, torch.ones_like(input_ids))) is None


def test_ila_amp_validation_nll_ignores_the_padding_to_first_token_transition():
    """A left-padded row scores only real-to-real next-token transitions."""

    class _FixedLossLM(nn.Module):
        def forward(self, input_ids, attention_mask, labels=None, use_cache=False):
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
            logits[:, 0, 1] = -10.0  # padding -> first real token: deliberately awful
            logits[:, 1, 2] = -1.0
            logits[:, 2, 3] = -1.0
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, 4),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            return SimpleNamespace(loss=loss)

    model = SimpleNamespace(model=_FixedLossLM())
    input_ids = torch.tensor([[0, 1, 2, 3]])
    attention_mask = torch.tensor([[0, 1, 1, 1]])

    # Hand-computed oracle: only the two real-to-real transitions count, and
    # both have the same fixed cross-entropy.
    real_transition_ce = F.cross_entropy(
        torch.tensor([[0.0, 0.0, -1.0, 0.0]]), torch.tensor([2])
    )
    expected = float(real_transition_ce)
    padding_transition_ce = F.cross_entropy(
        torch.tensor([[0.0, -10.0, 0.0, 0.0]]), torch.tensor([1])
    )

    assert float(padding_transition_ce) > 10.0
    assert _nll(model, (input_ids, attention_mask)) == pytest.approx(expected, rel=1e-6)


def test_ila_amp_validation_batch_preserves_a_one_dimensional_attention_mask():
    processor = SimpleNamespace(
        calibration_dataset=[
            {"input_ids": [1, 2, 0, 0], "attention_mask": [1, 1, 0, 0]},
        ],
        qcfg=SimpleNamespace(ila_amp_rows=1, ila_amp_seq_len=4),
    )

    input_ids, attention_mask = TwlaProcessor._validation_batch(processor)

    assert input_ids.tolist() == [[1, 2, 0, 0]]
    assert attention_mask.tolist() == [[1, 1, 0, 0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("device", ["meta", "cuda"])
def test_ila_amp_skips_misplaced_packed_buffers(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    layer = _toy_twla_linear(41).to(device)
    model = SimpleNamespace(model=_ToyLM([layer]))
    cfg = TWLAConfig(ila_amp=True, offload=OffloadConfig(enabled=False))
    ids = torch.tensor([[1, 2, 3]])

    assert apply_ila_amp(model, cfg, (ids, torch.ones_like(ids))) is None
    assert layer._act_bits_int == 16
    assert model.model.training


def test_ila_amp_scores_a_cpu_model_on_its_own_device():
    """The search must not promote a CPU-resident model to CUDA."""

    seen_devices = []

    class _RecordingToyLM(_ToyLM):
        def forward(self, *args, **kwargs):
            seen_devices.append(next(self.parameters()).device)
            return super().forward(*args, **kwargs)

    model = SimpleNamespace(
        model=_RecordingToyLM([_toy_twla_linear(41), _toy_twla_linear(42)])
    )
    cfg = TWLAConfig(
        ila_amp=True,
        ila_amp_candidates=(2, 4, 8),
        ila_amp_avg_bits=4.0,
        ila_amp_rows=2,
        ila_amp_seq_len=4,
        offload=OffloadConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(43)
    input_ids = torch.randint(0, 16, (2, 4), generator=generator)
    batch = (input_ids, torch.ones_like(input_ids))

    summary = apply_ila_amp(model, cfg, batch)

    assert summary is not None
    assert seen_devices, "the search never scored the model"
    assert all(device.type == "cpu" for device in seen_devices), seen_devices
    assert all(parameter.device.type == "cpu" for parameter in model.model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_ila_amp_does_not_stage_a_cpu_model_on_cuda():
    """A CPU model must not allocate a model-sized CUDA transient."""

    model_lm = _ToyLM([_toy_twla_linear(41), _toy_twla_linear(42)])
    # 16M FP32 parameters = 64 MiB.  The model forward does not use it, but
    # ``nn.Module.to`` would copy it to CUDA for the duration of the search.
    model_lm.extra = nn.Parameter(torch.zeros(16 * 1024 * 1024))
    model = SimpleNamespace(model=model_lm)
    cfg = TWLAConfig(
        ila_amp=True,
        ila_amp_candidates=(2, 4, 8),
        ila_amp_avg_bits=4.0,
        ila_amp_rows=2,
        ila_amp_seq_len=4,
        offload=OffloadConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(43)
    input_ids = torch.randint(0, 16, (2, 4), generator=generator)
    batch = (input_ids, torch.ones_like(input_ids))

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_bytes = torch.cuda.memory_allocated()
    summary = apply_ila_amp(model, cfg, batch)
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - base_bytes

    assert summary is not None
    assert peak_bytes <= 8 * 1024 * 1024, (
        f"ILA-AMP staged {peak_bytes / (1024 * 1024):.1f} MiB on CUDA for a CPU model"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_ila_amp_keeps_a_cuda_model_on_cuda():
    """Control: a CUDA-resident model still scores on CUDA."""

    model_lm = _ToyLM([_toy_twla_linear(41), _toy_twla_linear(42)]).to("cuda")
    model = SimpleNamespace(model=model_lm)
    cfg = TWLAConfig(
        ila_amp=True,
        ila_amp_candidates=(2, 4, 8),
        ila_amp_avg_bits=4.0,
        ila_amp_rows=2,
        ila_amp_seq_len=4,
        offload=OffloadConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(43)
    input_ids = torch.randint(0, 16, (2, 4), generator=generator)
    batch = (input_ids, torch.ones_like(input_ids))

    summary = apply_ila_amp(model, cfg, batch)

    assert summary is not None
    assert all(
        parameter.device.type == "cuda"
        for parameter in model_lm.parameters()
    )


def test_ila_amp_nll_handles_empty_and_multi_row_batches():
    """Empty batches and multi-row scoring follow the independent oracle."""

    class _LinearLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.head = nn.Linear(4, 8)

        def forward(self, input_ids, attention_mask, labels=None, use_cache=False):
            logits = self.head(self.embed(input_ids))
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            valid = (labels[:, 1:] != -100).sum()
            return SimpleNamespace(loss=loss / valid.clamp_min(1))

    generator = torch.Generator().manual_seed(47)
    lm = _LinearLM()
    with torch.no_grad():
        for parameter in lm.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    model = SimpleNamespace(model=lm)

    empty_ids = torch.empty((0, 4), dtype=torch.long)
    empty_mask = torch.empty((0, 4), dtype=torch.long)
    assert _nll(model, (empty_ids, empty_mask)) == 0.0

    input_ids = torch.randint(0, 8, (3, 5), generator=generator)
    attention_mask = torch.tensor(
        [[0, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    )
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    labels[:, 1:].masked_fill_(attention_mask[:, :-1] == 0, -100)
    with torch.no_grad():
        logits = lm.head(lm.embed(input_ids)).double()
        expected_sum = 0.0
        for row in range(input_ids.shape[0]):
            targets = labels[row, 1:]
            valid = targets != -100
            if not bool(valid.any()):
                continue
            row_logits = logits[row, :-1][valid]
            row_targets = targets[valid]
            expected_sum += float(
                F.cross_entropy(row_logits, row_targets, reduction="sum")
            )
    expected_tokens = int((labels[:, 1:] != -100).sum())
    expected = expected_sum / max(expected_tokens, 1)
    actual = _nll(model, (input_ids, attention_mask))
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_twla_plan_pins_deterministic_rocblas():
    """TWLA solves E2M Stage II against the calibration Hessian.

    On ROCm the run-level BLAS pin and the nested Hessian pin must select the
    same backend; otherwise every layer's Hessian scope waits for the other
    backend to be released. TWLA must stay in the deterministic set.
    """

    from gptqmodel.models.base import (
        _DETERMINISTIC_BLAS_PROCESSOR_STEPS,
        _needs_deterministic_hessian,
    )
    from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan

    plan = QuantizationRunPlan.build(
        TWLAConfig(),
        format_code=FORMAT.TWLA,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )

    assert ProcessorStep.TWLA in plan.processors
    assert ProcessorStep.TWLA in _DETERMINISTIC_BLAS_PROCESSOR_STEPS
    assert _needs_deterministic_hessian(plan) is True


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("compiled", [False, True])
def test_twla_cpu_cancels_cross_group_products_outside_fp32(dtype, compiled):
    kernel = TwlaTorchLinear(
        bits=2, group_size=16, in_features=32, out_features=16, bias=True,
        register_buffers=True, dtype=dtype,
    ).eval()
    kernel.qweight[0].fill_(0xAAAAAAAA - 2**32)
    kernel.qweight[1].zero_()
    kernel.g_idx.copy_(torch.arange(32) // 16)
    kernel.scales.fill_(8.0)
    kernel.shifts.zero_()
    kernel.bias.fill_(1.0)
    kernel.post_init()

    x = torch.zeros((2, 32), dtype=dtype)
    x[0, 0] = x[0, 16] = 2.0**127
    x[1, 0] = x[1, 16] = 1.0
    weight = torch.tensor([8.0] * 16 + [-8.0] * 16, dtype=torch.float64)
    expected = (x.double() @ weight + 1.0).to(dtype).unsqueeze(-1).expand(-1, 16)

    forward = torch.compile(kernel, backend="eager", fullgraph=True) if compiled else kernel
    with torch.inference_mode():
        actual = forward(x)
        ordinary = forward(x[1:].expand_as(x))
    torch.testing.assert_close(ordinary, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
