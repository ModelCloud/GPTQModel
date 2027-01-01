# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""KronQ math: BiIP transform orientation, working solver recurrence and P."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.kronq import (
    KronQConfigError,
    biip_preprocess,
    fit_kronq_grid,
    kronq_effective_weight,
    kronq_quantize_working,
)
from gptqmodel.quantization.kronq_codec import decode_affine, encode_affine
from gptqmodel.quantization.rotation.hadamard_utils import (
    get_hadK,
    matmul_hadU,
    matmul_hadUt,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


def _walsh(n):
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
        )
    return h / n**0.5


def _hadamard_matrix(n):
    h, _ = get_hadK(n)
    if h is None:
        return _walsh(n)
    # The matrix T such that matmul_hadUt(x) == x @ T.
    return matmul_hadUt(torch.eye(n, dtype=torch.float64))


def test_transform_orientation_matches_explicit_matrix():
    for n in (4, 12):
        t = _hadamard_matrix(n)
        x = torch.randn(3, n, dtype=torch.float64)
        torch.testing.assert_close(
            matmul_hadUt(x), x @ t, rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            matmul_hadU(x), x @ t.T, rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            t @ t.T, torch.eye(n, dtype=torch.float64), rtol=1e-5, atol=1e-5
        )


def test_objective_trace_identity_and_negative_controls():
    w = torch.tensor([[1.0, 2.0], [3.0, 1.0]], dtype=torch.float64)
    x = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float64)
    f = x + torch.tensor([[0.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    z = torch.tensor([[1.0, 0.0, 2.0], [0.0, 2.0, 1.0]], dtype=torch.float64)
    w_hat = w + torch.diag(torch.tensor([0.25, -0.5], dtype=torch.float64))
    e = w_hat - w
    r = e @ x - w @ (f - x)
    direct = (z.T @ r).square().sum()
    a = x @ x.T
    c = (f - x) @ x.T
    g = z @ z.T
    const = (z.T @ w @ (f - x)).square().sum()
    trace = (g @ (e @ a @ e.T - 2 * w @ c @ e.T)).trace() + const
    transposed = (g @ (e @ a @ e.T - 2 * w @ c.T @ e.T)).trace() + const
    flipped = (g @ (e @ a @ e.T + 2 * w @ c @ e.T)).trace() + const
    assert direct.item() == pytest.approx(191.0625, abs=1e-10)
    assert trace.item() == pytest.approx(191.0625, abs=1e-10)
    assert transposed.item() == pytest.approx(214.0625, abs=1e-10)
    assert flipped.item() == pytest.approx(203.0625, abs=1e-10)


def _biip_fixture(m=4, n=12, seed=3):
    torch.manual_seed(seed)
    w = torch.randn(m, n, dtype=torch.float64)
    h = torch.randn(n, n, dtype=torch.float64)

    def psd(k):
        a = torch.randn(k, k, dtype=torch.float64)

        return a @ a.T

    h = psd(n)
    g = psd(m)
    c = torch.randn(n, n, dtype=torch.float64)

    return w, h, c, g


def test_biip_matches_explicit_matrix_formula_and_roundtrips():
    m, n = 4, 12
    w, h, c, g = _biip_fixture(m=m, n=n)
    s_in = torch.ones(n, dtype=torch.float64)

    s_out = torch.ones(m, dtype=torch.float64)

    result = biip_preprocess(
        w, h, c, g, rotation="hadamard", sign_in=s_in, sign_out=s_out,
        return_gradient_cov=True,
    )
    t_n = _hadamard_matrix(n)
    t_m = _hadamard_matrix(m)

    # Explicit BiIP formulas from the paper appendix.
    h_max = h.abs().max().clamp(min=1e-12)
    h_n = h / h_max
    c_n = c / h_max
    g_max = g.abs().max().clamp(min=1e-12)
    g_n = g / g_max
    diag_h = torch.diag(h_n).clamp(min=1e-8)
    diag_w2_col = torch.diag(w.T @ w).clamp(min=1e-8)
    scale_h = (diag_h / diag_w2_col).sqrt().sqrt().clamp(min=1e-8)
    w_scaled = w * scale_h[None, :]
    h_scaled = h_n / scale_h[None, :] / scale_h[:, None]
    c_scaled = c_n / scale_h[None, :] / scale_h[:, None]
    diag_g = torch.diag(g_n).clamp(min=1e-8)
    diag_w2_row = torch.diag(w_scaled @ w_scaled.T).clamp(min=1e-8)
    scale_g = (diag_g / diag_w2_row).sqrt().sqrt().clamp(min=1e-8)
    w_scaled = w_scaled * scale_g[:, None]
    g_scaled = g_n / scale_g[None, :] / scale_g[:, None]

    expected_w = (
        t_m.T
        @ (s_out[:, None] * (s_in[None, :] * w_scaled))
        @ t_n
    )
    torch.testing.assert_close(result.weight, expected_w, rtol=1e-10, atol=1e-10)

    expected_h = t_n.T @ (s_in[:, None] * h_scaled * s_in[None, :]) @ t_n
    expected_h = (expected_h + expected_h.T) / 2
    torch.testing.assert_close(result.hessian, expected_h, rtol=1e-10, atol=1e-10)

    expected_c = t_n.T @ (s_in[:, None] * c_scaled * s_in[None, :]) @ t_n
    torch.testing.assert_close(result.drift, expected_c, rtol=1e-10, atol=1e-10)

    expected_g = t_m.T @ (s_out[:, None] * g_scaled * s_out[None, :]) @ t_m
    expected_g = (expected_g + expected_g.T) / 2
    torch.testing.assert_close(
        result.gradient_cov, expected_g, rtol=1e-10, atol=1e-10
    )

    torch.testing.assert_close(result.scale_in, scale_h, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result.scale_out, scale_g, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result.input_mul, 1.0 / scale_h, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result.output_mul, 1.0 / scale_g, rtol=1e-12, atol=1e-12)

    recovered = kronq_effective_weight(
        result.weight, result.input_mul, result.output_mul, rotation="hadamard"
    )
    # `matmul_hadU` normalizes with a float32 sqrt scalar; round-trip error is
    # bounded by that normalization precision.
    torch.testing.assert_close(recovered, w, rtol=1e-6, atol=1e-6)

    # Dead columns: zero diagonal H zeroes W/C columns and places 1 on the diagonal.
    dead = 2
    w2 = w.clone()
    h2 = h.clone()
    c2 = c.clone()
    w2[:, dead] = 3.0
    h2[dead, :] = 0.0
    h2[:, dead] = 0.0
    c2[:, dead] = 2.0
    dead_result = biip_preprocess(
        w2, h2, c2, g, rotation="none", sign_in=torch.ones(n),
        sign_out=torch.ones(m),
    )
    assert torch.all(dead_result.weight[:, dead] == 0)
    assert torch.all(dead_result.drift[:, dead] == 0)
    assert dead_result.hessian[dead, dead] == 1


def test_biip_signs_are_deterministic_and_affect_transform():
    w, h, c, g = _biip_fixture(m=4, n=12)
    s_in = torch.tensor(
        [1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1], dtype=torch.float64
    )
    s_out = torch.tensor([1, -1, 1, -1], dtype=torch.float64)

    r1 = biip_preprocess(w, h, c, g, rotation="hadamard", sign_in=s_in, sign_out=s_out)
    r2 = biip_preprocess(w, h, c, g, rotation="hadamard", sign_in=s_in, sign_out=s_out)
    torch.testing.assert_close(r1.weight, r2.weight, rtol=0, atol=0)
    torch.testing.assert_close(r1.input_mul, s_in / r1.scale_in, rtol=0, atol=0)
    torch.testing.assert_close(r1.output_mul, s_out / r1.scale_out, rtol=0, atol=0)
    recovered = kronq_effective_weight(
        r1.weight, r1.input_mul, r1.output_mul, rotation="hadamard"
    )
    torch.testing.assert_close(recovered, w, rtol=1e-6, atol=1e-6)


def test_rotation_none_is_identity_transform():
    w, h, c, g = _biip_fixture(m=4, n=12)
    result = biip_preprocess(
        w, h, c, g, rotation="none",
        sign_in=torch.ones(12, dtype=torch.float64),
        sign_out=torch.ones(4, dtype=torch.float64),
    )
    torch.testing.assert_close(
        result.weight, w, rtol=0, atol=0
    )
    torch.testing.assert_close(
        result.input_mul, torch.ones(12, dtype=torch.float64), rtol=0, atol=0
    )
    torch.testing.assert_close(
        result.output_mul, torch.ones(4, dtype=torch.float64), rtol=0, atol=0
    )
    recovered = kronq_effective_weight(
        result.weight, result.input_mul, result.output_mul, rotation="none"
    )
    torch.testing.assert_close(recovered, w, rtol=0, atol=0)


def test_biip_hadamard_return_gradient_cov_preserves_dead_channels():
    torch.manual_seed(0)
    m = n = 4
    w = torch.randn(m, n, dtype=torch.float64)
    h = torch.eye(n, dtype=torch.float64)
    g = torch.eye(m, dtype=torch.float64)
    g[1, 1] = 0.0
    t_m = _hadamard_matrix(m)

    for s_in, s_out in (
        (torch.ones(n, dtype=torch.float64), torch.ones(m, dtype=torch.float64)),
        (
            torch.tensor([1, -1, 1, -1], dtype=torch.float64),
            torch.tensor([-1, 1, 1, -1], dtype=torch.float64),
        ),
    ):
        with_cov = biip_preprocess(
            w,
            h,
            None,
            g,
            rotation="hadamard",
            sign_in=s_in,
            sign_out=s_out,
            return_gradient_cov=True,
        )
        without_cov = biip_preprocess(
            w,
            h,
            None,
            g,
            rotation="hadamard",
            sign_in=s_in,
            sign_out=s_out,
            return_gradient_cov=False,
        )
        unrotated = (
            (t_m @ with_cov.gradient_cov @ t_m.T) * s_out[:, None] * s_out[None, :]
        )
        expected = (
            (g / g.diagonal().max())
            / with_cov.scale_out[None, :]
            / with_cov.scale_out[:, None]
        )
        torch.testing.assert_close(unrotated, expected, rtol=1e-10, atol=1e-10)
        assert abs(unrotated[1, 1].item()) < 1e-12
        assert without_cov.gradient_cov is None
        torch.testing.assert_close(with_cov.weight, without_cov.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            with_cov.hessian, without_cov.hessian, rtol=0, atol=0
        )
        torch.testing.assert_close(with_cov.drift, without_cov.drift, rtol=0, atol=0)
        torch.testing.assert_close(
            with_cov.scale_in, without_cov.scale_in, rtol=0, atol=0
        )
        torch.testing.assert_close(
            with_cov.scale_out, without_cov.scale_out, rtol=0, atol=0
        )
        torch.testing.assert_close(
            with_cov.input_mul, without_cov.input_mul, rtol=0, atol=0
        )
        torch.testing.assert_close(
            with_cov.output_mul, without_cov.output_mul, rtol=0, atol=0
        )

    zero_res = biip_preprocess(
        w,
        h,
        None,
        torch.zeros((m, m), dtype=torch.float64),
        rotation="hadamard",
        sign_in=torch.ones(n, dtype=torch.float64),
        sign_out=torch.ones(m, dtype=torch.float64),
        return_gradient_cov=True,
    )
    assert bool(torch.isfinite(zero_res.scale_out).all())
    assert bool((zero_res.gradient_cov == 0).all())


def test_biip_rotation_none_return_gradient_cov():
    w, h, c, g = _biip_fixture(m=4, n=12)
    g[1, 1] = 0.0
    s_in = torch.ones(12, dtype=torch.float64)
    s_out = torch.ones(4, dtype=torch.float64)

    res = biip_preprocess(
        w,
        h,
        c,
        g,
        rotation="none",
        sign_in=s_in,
        sign_out=s_out,
        return_gradient_cov=True,
    )
    assert res.gradient_cov is not None
    assert res.gradient_cov.dtype == torch.float64
    assert res.gradient_cov.data_ptr() != g.data_ptr()
    torch.testing.assert_close(res.gradient_cov, g, rtol=0, atol=0)
    assert res.gradient_cov[1, 1].item() == 0.0

    res_none = biip_preprocess(
        w,
        h,
        c,
        g,
        rotation="none",
        sign_in=s_in,
        sign_out=s_out,
        return_gradient_cov=False,
    )
    assert res_none.gradient_cov is None

    with pytest.raises(KronQConfigError, match="gradient covariance matrix"):
        biip_preprocess(w, h, c, None, rotation="none", return_gradient_cov=True)

    with pytest.raises(KronQConfigError, match="full matrix"):
        biip_preprocess(
            w, h, c, torch.ones(4, dtype=torch.float64), rotation="none", return_gradient_cov=True
        )


def _oracle_fit(values, bits):
    """Independent row-wise affine grid fit for one group slice [rows, cols]."""
    maxq = (1 << bits) - 1
    rows = values.shape[0]
    scales = torch.empty(rows, dtype=torch.float64, device=values.device)
    zeros = torch.empty(rows, dtype=torch.float64, device=values.device)
    for r in range(rows):
        row = values[r]
        xmin = torch.minimum(
            row.min(), torch.zeros((), dtype=torch.float64, device=row.device)
        )
        xmax = torch.maximum(
            row.max(), torch.zeros((), dtype=torch.float64, device=row.device)
        )
        if xmin == 0 and xmax == 0:
            xmin = torch.tensor(-1.0, dtype=torch.float64, device=row.device)
            xmax = torch.tensor(1.0, dtype=torch.float64, device=row.device)
        best = torch.tensor(float("inf"), dtype=torch.float64, device=row.device)
        best_s = None
        best_z = None
        for i in range(80):
            p = 1.0 - i / 100.0
            s = p * (xmax - xmin) / maxq
            z = torch.round(-p * xmin / s)
            codes = torch.clamp(torch.round(row / s) + z, 0, maxq)
            q = s * (codes - z)
            err = (q - row).abs().pow(2.4).sum()
            if err < best:
                best = err
                best_s = s
                best_z = z
        scales[r] = best_s
        zeros[r] = best_z
    return scales, zeros


def _oracle_solve(w, h, c, *, bits, group_size, damp_percent, alpha, block_size, desc_act):
    """Independent FP64 KronQ loop (solver algorithm from the paper)."""
    rows, columns = w.shape
    maxq = (1 << bits) - 1
    w = w.clone()
    h = h.clone()
    c = c.clone()
    if desc_act:
        perm = torch.argsort(torch.diag(h), descending=True, stable=True)
        w = w[:, perm]
        h = h[perm][:, perm]
        c = c[perm][:, perm]
        invperm = torch.argsort(perm, stable=True)
    else:
        perm = invperm = None

    damp = damp_percent * torch.diag(h).mean()
    h_damped = h + damp * torch.eye(columns, dtype=h.dtype)
    chol = torch.linalg.cholesky(h_damped)
    h_inv = torch.cholesky_inverse(chol)
    r = torch.linalg.cholesky(h_inv, upper=True)
    if alpha > 0:
        p = alpha * ((c @ r.T).triu(1)) @ r
    else:
        p = torch.zeros_like(r)

    codes = torch.zeros((rows, columns), dtype=torch.int64)
    col_scale = torch.zeros((rows, columns), dtype=w.dtype)
    col_zero = torch.zeros((rows, columns), dtype=w.dtype)
    col_group = torch.zeros(columns, dtype=torch.int64)
    group_size = columns if group_size <= 0 else group_size
    current_scale = None
    current_zero = None
    blocks = [
        (start, min(start + block_size, group_start + group_size, columns))
        for group_start in range(0, columns, group_size)
        for start in range(group_start, min(group_start + group_size, columns), block_size)
    ]
    for i1, i2 in blocks:
        count = i2 - i1
        w1 = w[:, i1:i2].clone()
        w1_pre = (
            torch.empty_like(w1) if alpha > 0 and i2 < columns else None
        )
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = r[i1:i2, i1:i2]
        p1 = p[i1:i2, i1:i2]
        for i in range(count):
            col = i1 + i
            if col % group_size == 0:
                stop = min(col + group_size, columns)
                current_scale, current_zero = _oracle_fit(w[:, col:stop], bits)
            w_orig = w1[:, i].clone()
            if w1_pre is not None:
                w1_pre[:, i] = w_orig
            q_col = torch.clamp(
                torch.round(w_orig / current_scale) + current_zero, 0, maxq
            )
            decoded = current_scale * (q_col - current_zero)
            col_scale[:, col] = current_scale
            col_zero[:, col] = current_zero
            col_group[col] = col // group_size
            q1[:, i] = decoded
            codes[:, col] = q_col.to(torch.int64)
            d = hinv1[i, i]
            err = (w_orig - decoded) / d
            w1[:, i:] -= (
                err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)
                - w_orig.unsqueeze(1) @ p1[i, i:].unsqueeze(0)
            )
            err1[:, i] = err
        w[:, i1:i2] = q1
        if i2 < columns:
            drift_block = w1_pre if w1_pre is not None else w1
            w[:, i2:] -= err1 @ r[i1:i2, i2:] - drift_block @ p[i1:i2, i2:]

    if desc_act:
        codes = codes[:, invperm]
        col_scale = col_scale[:, invperm]
        col_zero = col_zero[:, invperm]
        col_group = col_group[invperm]
    groups = int(col_group.max().item()) + 1
    group_scale = torch.zeros((rows, groups), dtype=w.dtype)
    group_zero = torch.zeros((rows, groups), dtype=w.dtype)
    for col in range(columns):
        gid = int(col_group[col])
        group_scale[:, gid] = col_scale[:, col]
        group_zero[:, gid] = col_zero[:, col]
    return codes, group_scale, group_zero, col_group.to(torch.int32)


def test_solver_matches_independent_fp64_block_oracle():
    torch.manual_seed(17)
    m, n = 2, 256
    w = torch.randn(m, n, dtype=torch.float64) * 0.2
    h = torch.randn(n, n, dtype=torch.float64) / n**0.5
    h = h @ h.T + 0.05 * torch.eye(n, dtype=torch.float64) * n / 10
    c = torch.randn(n, n, dtype=torch.float64) * 0.05
    result = kronq_quantize_working(
        w, h, c,
        bits=4, group_size=-1, damp_percent=0.01, damp_auto_increment=0.0,
        alpha=0.25, block_size=128, desc_act=False,
    )
    codes, scale, zero, gid = _oracle_solve(
        w, h, c, bits=4, group_size=-1, damp_percent=0.01, alpha=0.25,
        block_size=128, desc_act=False,
    )
    assert torch.equal(result.codes.to(torch.int64), codes)
    torch.testing.assert_close(
        result.scale.squeeze(1), scale.squeeze(1), rtol=1e-10,
        atol=1e-10,
    )
    torch.testing.assert_close(
        result.zero.squeeze(1), zero.squeeze(1), rtol=1e-10, atol=1e-10
    )
    assert result.gid is None
    assert result.loss_sum > 0

    # The pre-update drift feedback keeps block widths equivalent when alpha > 0.
    wide = kronq_quantize_working(
        w, h, c,
        bits=4, group_size=-1, damp_percent=0.01, damp_auto_increment=0.0,
        alpha=0.25, block_size=256, desc_act=False,
    )
    assert torch.equal(result.codes, wide.codes)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_block_width_and_sequential_oracle_match_with_drift(device):
    torch.manual_seed(42)
    m, n = 4, 256
    w = torch.randn(m, n, dtype=torch.float64)
    x = torch.randn(384, n, dtype=torch.float64)
    h = x.T @ x
    c = torch.randn(384, n, dtype=torch.float64).T @ x * 0.1
    expected_codes, expected_scale, expected_zero, _ = _oracle_solve(
        w, h, c, bits=4, group_size=-1, damp_percent=0.01, alpha=0.25,
        block_size=1, desc_act=False,
    )
    w, h, c = (tensor.to(device) for tensor in (w, h, c))
    for block_size in (32, 128, 256):
        result = kronq_quantize_working(
            w, h, c, bits=4, group_size=-1, damp_percent=0.01,
            damp_auto_increment=0.0, alpha=0.25, block_size=block_size,
            desc_act=False,
        )
        assert result.codes.device == w.device
        assert torch.equal(result.codes.to(torch.int64).cpu(), expected_codes)
        torch.testing.assert_close(
            result.scale.cpu(), expected_scale,
            rtol=1e-10, atol=1e-10,
        )
        torch.testing.assert_close(
            result.zero.cpu(), expected_zero,
            rtol=1e-10, atol=1e-10,
        )

    # Control: without drift feedback the block width is already neutral.
    reference = kronq_quantize_working(
        w, h, c, bits=4, group_size=-1, damp_percent=0.01,
        damp_auto_increment=0.0, alpha=0.0, block_size=256,
        desc_act=False,
    )
    for block_size in (32, 128):
        control = kronq_quantize_working(
            w, h, c, bits=4, group_size=-1, damp_percent=0.01,
            damp_auto_increment=0.0, alpha=0.0, block_size=block_size,
            desc_act=False,
        )
        assert torch.equal(control.codes, reference.codes)
        torch.testing.assert_close(control.scale, reference.scale)
        torch.testing.assert_close(control.zero, reference.zero)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
@pytest.mark.parametrize(
    "columns, group_size, block_size",
    [
        (16, 4, 16),
        (10, 4, 7),
        (10, 4, 3),
        (11, 6, 20),
    ],
)
def test_grouped_solve_fits_from_feedback_updated_weight(columns, group_size, block_size, device):
    torch.manual_seed(53)
    rows = 3
    w = torch.randn(rows, columns, dtype=torch.float64) * 0.4
    x = torch.randn(columns, 24, dtype=torch.float64)
    h = x @ x.T + 0.1 * torch.eye(columns, dtype=torch.float64)
    c = torch.zeros_like(h)

    result = kronq_quantize_working(
        w.to(device), h.to(device), None, bits=4, group_size=group_size, damp_percent=0.01,
        damp_auto_increment=0.0, alpha=0.0, block_size=block_size,
        desc_act=False,
    )
    # The oracle applies each column's feedback before processing the next column.
    codes, scale, zero, gid = _oracle_solve(
        w, h, c, bits=4, group_size=group_size, damp_percent=0.01,
        alpha=0.0, block_size=1, desc_act=False,
    )
    assert result.codes.device.type == device
    assert torch.equal(result.codes.cpu().to(torch.int64), codes)
    assert torch.equal(result.gid.cpu(), gid)
    torch.testing.assert_close(result.scale.cpu(), scale, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result.zero.cpu(), zero, rtol=1e-10, atol=1e-10)


def test_grouped_actorder_gid_and_scale_roundtrip():
    torch.manual_seed(29)
    m, n = 3, 6
    w = torch.randn(m, n, dtype=torch.float64) * 0.3
    x = torch.randn(n, 12, dtype=torch.float64)
    h = x @ x.T
    # Distinct diagonal entries force a non-identity stable permutation.
    diag = torch.tensor([0.5, 4.0, 1.0, 3.0, 2.0, 0.1], dtype=torch.float64)
    h = h + torch.diag(diag)
    c = torch.randn(n, n, dtype=torch.float64) * 0.02
    result = kronq_quantize_working(
        w, h, c,
        bits=4, group_size=2, damp_percent=0.01, damp_auto_increment=0.0,
        alpha=0.25, block_size=4, desc_act=True,
    )
    codes, scale, zero, gid = _oracle_solve(
        w, h, c, bits=4, group_size=2, damp_percent=0.01, alpha=0.25,
        block_size=4, desc_act=True,
    )
    assert torch.equal(result.codes.to(torch.int64), codes)
    assert torch.equal(result.gid, gid)
    assert result.scale.shape == (m, 3)
    torch.testing.assert_close(result.scale, scale, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result.zero, zero, rtol=1e-10, atol=1e-10)
    perm = torch.argsort(torch.diag(h), descending=True, stable=True)
    invperm = torch.argsort(perm, stable=True)
    assert torch.equal(gid, (invperm // 2).to(torch.int32))


def test_actorder_ties_keep_original_column_order():
    torch.manual_seed(31)
    m, n = 2, 5
    w = torch.randn(m, n, dtype=torch.float64) * 0.2
    h = torch.eye(n, dtype=torch.float64) * 2.0
    c = torch.randn(n, n, dtype=torch.float64) * 0.01
    with_order = kronq_quantize_working(
        w, h, c, bits=4, group_size=-1, damp_percent=0.01,
        damp_auto_increment=0.0, alpha=0.25, block_size=4, desc_act=True,
    )
    without = kronq_quantize_working(
        w, h, c, bits=4, group_size=-1, damp_percent=0.01,
        damp_auto_increment=0.0, alpha=0.25, block_size=4, desc_act=False,
    )
    assert torch.equal(with_order.codes, without.codes)
    torch.testing.assert_close(with_order.scale, without.scale, rtol=1e-12, atol=1e-12)


def test_dead_column_is_zeroed_and_has_identity_placeholder():
    torch.manual_seed(41)
    m, n = 2, 4
    w = torch.randn(m, n, dtype=torch.float64)
    w[:, 2] = 7.0
    x = torch.randn(n, 16, dtype=torch.float64)
    h = x @ x.T
    h[2, :] = 0
    h[:, 2] = 0
    c = torch.randn(n, n, dtype=torch.float64) * 0.01
    c[:, 2] = 4.0
    pre = biip_preprocess(
        w, h, c, torch.eye(m, dtype=torch.float64),
        rotation="none", sign_in=torch.ones(n), sign_out=torch.ones(m),
    )
    assert torch.all(pre.weight[:, 2] == 0)
    assert pre.hessian[2, 2] == 1
    result = kronq_quantize_working(
        pre.weight, pre.hessian, pre.drift, bits=4, group_size=-1,
        damp_percent=0.01, damp_auto_increment=0.0, alpha=0.25,
        block_size=4, desc_act=False,
    )
    decoded = (
        result.scale[:, 0:1] * (result.codes.to(torch.float64) - result.zero[:, 0:1])
    )
    assert torch.all(decoded[:, 2] == 0)


def test_singular_hessian_raises():
    w = torch.randn(2, 4, dtype=torch.float64)
    h = torch.ones((4, 4), dtype=torch.float64)
    c = torch.zeros((4, 4), dtype=torch.float64)
    with pytest.raises(KronQConfigError, match="Hessian"):
        kronq_quantize_working(
            w, h, c, bits=4, group_size=-1, damp_percent=0.0,
            damp_auto_increment=0.0, alpha=0.25, block_size=4, desc_act=False,
        )


def test_damping_accepts_a_factor_recovered_with_a_diagonal_floor():
    w = torch.tensor([[0.4, -0.1, 0.2, -0.3]], dtype=torch.float64)
    h = torch.ones((4, 4), dtype=torch.float64)
    # An increment above the search range leaves the diagonal floor as the
    # first recovery step. The undamped matrix has rank one.
    result = kronq_quantize_working(
        w, h, None, damp_percent=0.0, damp_auto_increment=1.0, alpha=0.0,
    )
    expected = kronq_quantize_working(
        w, h + torch.eye(4, dtype=h.dtype) * 1e-6, None,
        damp_percent=0.0, damp_auto_increment=0.0, alpha=0.0,
    )
    assert torch.equal(result.codes, expected.codes)
    torch.testing.assert_close(result.scale, expected.scale)


def _grid_error(values, scale, zero, bits=4):
    maxq = (1 << bits) - 1
    v = values.to(torch.float64)
    s = scale.to(torch.float64).unsqueeze(1)
    z = zero.to(torch.float64).unsqueeze(1)
    codes = torch.clamp(torch.round(v / s) + z, 0, maxq)
    decoded = s * (codes - z)
    return (decoded - v).abs().pow(2.4).sum(dim=1)


def _assert_grid_error_matches(
    values, scale, zero, expected_scale, expected_zero, bits=4
):
    expected = _grid_error(values, expected_scale, expected_zero, bits)
    actual = _grid_error(values, scale, zero, bits)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_overflow_rows_match_fp64_oracle(device):
    values = torch.tensor(
        [[1e20, -1e20, 1e20 / 3]], dtype=torch.float32, device=device
    )
    expected_scale, expected_zero = _oracle_fit(values.to(torch.float64), 4)
    scale, zero = fit_kronq_grid(values, 4)
    assert scale.dtype == values.dtype and zero.dtype == values.dtype
    assert bool(torch.isfinite(scale).all())
    assert bool((scale > 0).all())
    assert bool(torch.isfinite(zero).all())
    torch.testing.assert_close(
        scale, expected_scale.to(scale.dtype), rtol=1e-5, atol=0
    )
    _assert_grid_error_matches(values, scale, zero, expected_scale, expected_zero)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_mixed_rows_isolate_overflow(device):
    values = torch.tensor(
        [[0.5, -1.0, 2.0], [1e20, -1e20, 1e20 / 3]],
        dtype=torch.float32,
        device=device,
    )
    expected_scale, expected_zero = _oracle_fit(values.to(torch.float64), 4)
    scale, zero = fit_kronq_grid(values, 4)
    torch.testing.assert_close(
        scale, expected_scale.to(scale.dtype), rtol=1e-5, atol=0
    )
    _assert_grid_error_matches(values, scale, zero, expected_scale, expected_zero)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_rejects_span_overflow(device):
    values = torch.tensor([[-3e38, 3e38]], dtype=torch.float32, device=device)
    with pytest.raises(KronQConfigError, match="span"):
        fit_kronq_grid(values, 4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("bits", [2, 4])
def test_grid_fit_skips_out_of_range_zero_points(device, dtype, bits):
    maxq = (1 << bits) - 1
    unit = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    peak = (maxq + 1) * unit
    values = torch.tensor([[-peak, 0], [0, peak]], dtype=dtype, device=device)

    scale, zero = fit_kronq_grid(values, bits)

    # The first scale rounds to one subnormal unit and would require maxq + 1
    # as the negative row's zero point. The best legal grid clips both peaks.
    torch.testing.assert_close(scale, torch.full_like(scale, unit), rtol=0, atol=0)
    torch.testing.assert_close(zero, zero.new_tensor([maxq, 0]), rtol=0, atol=0)
    codes = encode_affine(values, scale, zero, bits)
    decoded = decode_affine(codes, scale, zero, bits)
    expected = decoded.new_tensor([[-maxq * unit, 0], [0, maxq * unit]])
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_rejects_rows_without_a_representable_scale(device):
    dtype = torch.float32
    unit = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    values = torch.tensor([[0, unit]], dtype=dtype, device=device)

    with pytest.raises(KronQConfigError, match="grid fit found no"):
        fit_kronq_grid(values, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_does_not_read_scalar_per_shrink_step(device):
    torch.manual_seed(11)
    values = torch.randn(16, 128, device=device)
    recorder = _ScalarReadRecorder()
    with recorder:
        scale, zero = fit_kronq_grid(values, 4)
    assert torch.isfinite(scale).all()
    assert torch.isfinite(zero).all()
    # The 80-step shrink search must stay queued; only setup/final checks
    # may synchronize.
    assert recorder.reads < 10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("dtype", "row", "expected_scale", "expected_zero"),
    [
        (torch.float16, [21, 13, 19, -7, -22, -18, -9], 0.4052734375, 8),
        (torch.bfloat16, [-9, -24, -23, 26, 29, -24, 7], 0.482421875, 7),
    ],
)
def test_grid_fit_retains_the_scored_low_precision_grid(
    device, dtype, row, expected_scale, expected_zero
):
    values = torch.tensor([row], dtype=dtype, device=device) / 7
    scale, zero = fit_kronq_grid(values, 4)

    # These candidates win when scored with the working dtype. Rounding the
    # shrink factor before multiplying the span yields a different scale.
    torch.testing.assert_close(scale, values.new_tensor([expected_scale]), rtol=0, atol=0)
    torch.testing.assert_close(zero, values.new_tensor([expected_zero]), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_working_solver_accumulates_loss_on_device(device):
    torch.manual_seed(11)
    rows, columns = 2, 32
    w = torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.3
    h = torch.eye(columns, dtype=torch.float32, device=device) * 2.0
    recorder = _ScalarReadRecorder()
    with recorder:
        result = kronq_quantize_working(
            w,
            h,
            None,
            bits=4,
            group_size=-1,
            damp_percent=0.01,
            alpha=0.0,
            block_size=columns,
            desc_act=False,
        )
    assert result.loss_sum > 0.0
    # The per-column loss must not turn into one host read per column.
    assert recorder.reads < columns


@pytest.mark.parametrize("device", DEVICES)
def test_working_solver_preserves_finite_loss_across_columns(device):
    weight = torch.arange(-32, 32, dtype=torch.float32, device=device)[None, :] / 32 * 1e20
    hessian = torch.eye(weight.shape[1], dtype=weight.dtype, device=device)
    result = kronq_quantize_working(
        weight, hessian, None, alpha=0.0, damp_percent=0.0
    )

    # The identity Hessian gives independent columns and unit pivots.
    decoded = result.scale.double() * (result.codes.double() - result.zero.double())
    squared_error = (decoded - weight.double()).square()
    fp32_max = torch.finfo(weight.dtype).max
    assert squared_error.max().item() < fp32_max < squared_error.sum().item()
    assert result.loss_sum == pytest.approx(squared_error.sum().item() / 2, rel=1e-6)


AUTOCAST_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            reason="accelerator BF16 autocast is unavailable",
        ),
    ),
]


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_biip_preprocess_ignores_ambient_autocast(device):
    torch.manual_seed(7)
    w = torch.randn(16, 52, device=device, dtype=torch.float32)
    h = torch.eye(52, device=device, dtype=torch.float32)
    g = torch.eye(16, device=device, dtype=torch.float32)
    s_in = torch.ones(52, device=device, dtype=torch.float32)
    s_out = torch.ones(16, device=device, dtype=torch.float32)
    device_type = torch.device(device).type

    reference = biip_preprocess(
        w, h, None, g, rotation="hadamard", sign_in=s_in, sign_out=s_out
    )
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        assert torch.is_autocast_enabled(device_type)
        actual = biip_preprocess(
            w, h, None, g, rotation="hadamard", sign_in=s_in, sign_out=s_out
        )

    for name in (
        "weight",
        "hessian",
        "drift",
        "scale_in",
        "scale_out",
        "sign_in",
        "sign_out",
        "input_mul",
        "output_mul",
    ):
        expected = getattr(reference, name)
        observed = getattr(actual, name)
        assert observed.dtype == torch.float32
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_kronq_working_solver_ignores_ambient_autocast(device):
    torch.manual_seed(13)
    w = torch.randn(4, 8, device=device, dtype=torch.float32) * 0.4
    h = torch.eye(8, device=device, dtype=torch.float32) * 3.0 + 0.1
    c = torch.randn(8, 8, device=device, dtype=torch.float32) * 0.05
    kwargs = {
        "bits": 4,
        "group_size": 4,
        "damp_percent": 0.01,
        "damp_auto_increment": 0.0,
        "alpha": 0.25,
        "block_size": 4,
        "desc_act": False,
    }
    device_type = torch.device(device).type

    reference = kronq_quantize_working(w, h, c, **kwargs)
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        assert torch.is_autocast_enabled(device_type)
        actual = kronq_quantize_working(w, h, c, **kwargs)

    for name in ("codes", "scale", "zero", "gid"):
        expected = getattr(reference, name)
        observed = getattr(actual, name)
        if expected is None:
            assert observed is None
        else:
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert actual.loss_sum == reference.loss_sum


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_kronq_effective_weight_uses_weight_device_for_autocast(device):
    rows, columns = 4, 52
    weight = torch.arange(rows * columns, dtype=torch.float32).sin().reshape(rows, columns).to(device)
    input_mul = torch.linspace(0.3, 1.5, columns)
    output_mul = torch.tensor([-1.5, 1.0, -2.0, 0.1])
    expected = _hadamard_matrix(rows) @ weight.cpu().double() @ _hadamard_matrix(columns).T
    expected = expected * output_mul[:, None] * input_mul[None, :]
    reference = kronq_effective_weight(weight, input_mul, output_mul)
    torch.testing.assert_close(reference.cpu().double(), expected, rtol=1e-6, atol=1e-6)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        assert torch.is_autocast_enabled(device)
        actual = kronq_effective_weight(
            input_mul=input_mul, output_mul=output_mul, working_weight=weight
        )
        assert torch.is_autocast_enabled(device)

    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_kronq_grid_fit_preserves_bfloat16_scoring_under_autocast(device):
    values = torch.tensor([[-28, 4, 5]], device=device, dtype=torch.bfloat16) / 7
    expected_scale = values.new_tensor([0.310546875])
    expected_zero = values.new_tensor([13])

    scale, zero = fit_kronq_grid(values, 4)
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
    torch.testing.assert_close(zero, expected_zero, rtol=0, atol=0)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        assert torch.is_autocast_enabled(device)
        scale, zero = fit_kronq_grid(values, 4)
        assert torch.is_autocast_enabled(device)

    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
    torch.testing.assert_close(zero, expected_zero, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_scores_accept_parameters_and_preserve_scale_gradient(device):
    values = torch.nn.Parameter(torch.tensor([[-2.0, 0.0, 1.0]], device=device))
    scale, zero = fit_kronq_grid(values, 4)
    expected_scale, expected_zero = fit_kronq_grid(values.detach(), 4)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(zero, expected_zero)
    scale.sum().backward()
    expected_grad = values.new_tensor([[-1.0, 0.0, 1.0]]) * expected_scale / 3
    torch.testing.assert_close(values.grad, expected_grad)
