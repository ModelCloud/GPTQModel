# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent numerical oracles for the MagR weight preprocessor.

Every expected value here is computed from the paper's equations with a
separate FP64 implementation (bisection for the L1-ball projection), not from
the production sorting code.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization import magr
from gptqmodel.quantization.config import GPTQConfig, MagRConfig, ResCompConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.magr import magr_preprocess, prox_l_infinity


def _oracle_prox(v: np.ndarray, radius: float) -> np.ndarray:
    """Proximal operator of ``radius * ||.||_inf`` by bisection."""

    v = np.asarray(v, dtype=np.float64)
    if radius <= 0.0:
        return v.copy()
    l1 = np.abs(v).sum()
    if l1 <= radius:
        return np.zeros_like(v)
    lo, hi = 0.0, float(np.abs(v).max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        residual = np.maximum(np.abs(v) - mid, 0.0).sum() - radius
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    projection = np.sign(v) * np.maximum(np.abs(v) - theta, 0.0)
    return v - projection


def _oracle_magr(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    alpha: float,
    iterations: int,
    group_size: int,
) -> np.ndarray:
    """Independent FP64 reference of the paper's Algorithm 1."""

    w0 = np.asarray(weight, dtype=np.float64)
    h = np.asarray(hessian, dtype=np.float64)
    if iterations <= 0 or alpha <= 0.0:
        return w0.copy()
    eigmax = float(np.linalg.eigvalsh(h)[-1])
    if eigmax <= 0.0:
        return w0.copy()
    eta = 1.0 / eigmax
    radius = eta * alpha
    columns = w0.shape[1]
    width = columns if group_size <= 0 else min(int(group_size), columns)
    starts = list(range(0, columns, width))
    u = w0.copy()
    for _ in range(iterations):
        v = u - eta * ((u - w0) @ h)
        nxt = np.empty_like(v)
        for row in range(v.shape[0]):
            for start in starts:
                end = min(start + width, columns)
                nxt[row, start:end] = _oracle_prox(v[row, start:end], radius)
        u = nxt
    return u


def _objective(weight: np.ndarray, w0: np.ndarray, hessian: np.ndarray, alpha: float, group_size: int) -> float:
    h = np.asarray(hessian, dtype=np.float64)
    diff = np.asarray(weight, dtype=np.float64) - np.asarray(w0, dtype=np.float64)
    quad = 0.5 * float(np.einsum("ij,jk,ik->", diff, h, diff))
    columns = diff.shape[1]
    width = columns if group_size <= 0 else min(int(group_size), columns)
    reg = 0.0
    for start in range(0, columns, width):
        reg += float(np.abs(np.asarray(weight, dtype=np.float64)[:, start:start + width]).max(axis=1).sum())
    return quad + alpha * reg


def test_prox_l_infinity_matches_bisection_oracle():
    generator = torch.Generator().manual_seed(17)
    values = torch.randn((4, 7), generator=generator, dtype=torch.float64)
    radii = [0.0, 0.1, 0.5, 1.0, 2.0, 10.0]
    for radius in radii:
        got = prox_l_infinity(values, radius)
        expected = np.stack([
            _oracle_prox(row.numpy(), radius) for row in values
        ])
        assert np.max(np.abs(got.numpy() - expected)) <= 1e-10, radius


@pytest.mark.parametrize(
    "vector,radius,expected",
    [
        ([3.0, -3.0, 1.0], 2.0, [2.0, -2.0, 1.0]),
        ([0.5, -0.5], 2.0, [0.0, 0.0]),
        ([1.5, -1.5], 2.0, [0.5, -0.5]),
        ([1.0, -1.0], 2.0, [0.0, 0.0]),
        ([3.0, -1.0], 0.25, [2.75, -1.0]),
        ([3.0, -3.0, 1.0], 0.0, [3.0, -3.0, 1.0]),
        ([2.0, 2.0, -2.0, -2.0, 1.0], 3.0, None),
    ],
    ids=["spec-example", "inside-ball", "half-boundary", "exact-boundary", "one-step-radius", "zero-radius", "ties"],
)
def test_prox_l_infinity_boundaries(vector, radius, expected):
    got = prox_l_infinity(torch.tensor([vector], dtype=torch.float64), radius)[0]
    if expected is None:
        expected = _oracle_prox(np.asarray(vector, dtype=np.float64), radius)
    assert torch.allclose(got, torch.tensor(expected, dtype=torch.float64), atol=1e-12, rtol=0.0)


def test_prox_l_infinity_ties_follow_original_positions():
    # Equal magnitudes must resolve to the same projection; the output for
    # tied entries is identical regardless of their original order, while the
    # per-row result stays deterministic.
    first = torch.tensor([[2.0, -2.0, 1.0]], dtype=torch.float64)
    second = torch.tensor([[-2.0, 2.0, 1.0]], dtype=torch.float64)
    got_first = prox_l_infinity(first, 2.5)
    got_second = prox_l_infinity(second, 2.5)
    assert torch.equal(got_first, got_second[:, [1, 0, 2]])
    assert torch.equal(prox_l_infinity(first, 2.5), prox_l_infinity(first, 2.5))


def test_magr_one_step_raw_and_normalized_units():
    weight = torch.tensor([[3.0, -1.0]], dtype=torch.float64)

    raw = magr_preprocess(
        weight,
        4.0 * torch.eye(2, dtype=torch.float64),
        alpha=1.0,
        iterations=1,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    normalized = magr_preprocess(
        weight,
        torch.eye(2, dtype=torch.float64),
        alpha=1.0,
        iterations=1,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )

    assert torch.allclose(raw, torch.tensor([[2.75, -1.0]], dtype=torch.float64), atol=1e-12, rtol=0.0)
    assert torch.allclose(normalized, torch.tensor([[2.0, -1.0]], dtype=torch.float64), atol=1e-12, rtol=0.0)


def test_magr_raw_objective_scale_invariance():
    weight = torch.tensor([[3.0, -1.0], [0.5, 2.0]], dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64)

    base = magr_preprocess(
        weight, 4.0 * eye, alpha=1.0, iterations=3, group_size=-1,
        hessian_scale=1.0, work_dtype=torch.float64,
    )
    scaled = magr_preprocess(
        weight, 16.0 * eye, alpha=4.0, iterations=3, group_size=-1,
        hessian_scale=1.0, work_dtype=torch.float64,
    )
    assert torch.allclose(base, scaled, atol=1e-12, rtol=0.0)


def test_magr_fp32_is_independent_of_cpu_autocast():
    weight = torch.tensor([[3.125, -1.25, 0.75]])
    hessian = torch.tensor([[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]])
    expected = _oracle_magr(weight.numpy(), hessian.numpy(), alpha=0.37, iterations=5, group_size=2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = magr_preprocess(weight, hessian, alpha=0.37, iterations=5, group_size=2)

    torch.testing.assert_close(actual, torch.from_numpy(expected).float(), atol=1e-6, rtol=1e-6)


def test_magr_normalizes_the_hessian_before_multiplication():
    weight = torch.tensor([[2e10, -1e10]])
    hessian = torch.eye(2) * 1e30
    actual = magr_preprocess(weight, hessian, alpha=5e39, iterations=2)
    torch.testing.assert_close(actual, torch.tensor([[1.5e10, -1e10]]))


def test_prox_l_infinity_handles_a_prefix_sum_beyond_fp32_range():
    values = torch.tensor([[2e38, -2e38, 1e37]])
    actual = prox_l_infinity(values, 1e38)
    torch.testing.assert_close(actual, torch.tensor([[1.5e38, -1.5e38, 1e37]]))


def test_magr_gptq_hessian_scale_conversion():
    weight = torch.tensor([[2.5, -1.25, 0.75]], dtype=torch.float64)
    raw_hessian = torch.tensor(
        [[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]],
        dtype=torch.float64,
    )
    samples = 8
    gptq_hessian = raw_hessian * (2.0 / samples)

    from_raw = magr_preprocess(
        weight, raw_hessian, alpha=0.02, iterations=2, group_size=2,
        hessian_scale=1.0, work_dtype=torch.float64,
    )
    from_gptq = magr_preprocess(
        weight, gptq_hessian, alpha=0.02, iterations=2, group_size=2,
        hessian_scale=samples / 2.0, work_dtype=torch.float64,
    )
    assert torch.allclose(from_raw, from_gptq, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("group_size", [-1, 1, 2, 3, 5, 8])
def test_magr_matches_fp64_oracle_for_groups_and_tail(group_size):
    generator = torch.Generator().manual_seed(101 + group_size)
    rows, columns = 5, 7
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor
    alpha = 0.37
    iterations = 4

    got = magr_preprocess(
        weight, hessian, alpha=alpha, iterations=iterations,
        group_size=group_size, hessian_scale=1.0, work_dtype=torch.float64,
        device="cpu",
    )
    expected = _oracle_magr(
        weight.numpy(), hessian.numpy(), alpha=alpha,
        iterations=iterations, group_size=group_size,
    )
    assert np.max(np.abs(got.numpy() - expected)) <= 1e-10


def test_magr_objective_decreases_over_iterations():
    generator = torch.Generator().manual_seed(7)
    rows, columns = 6, 5
    w0 = torch.randn((rows, columns), generator=generator, dtype=torch.float64)

    def run(iterations):
        return magr_preprocess(
            w0, 2.5 * torch.eye(columns, dtype=torch.float64),
            alpha=0.25, iterations=iterations, group_size=-1,
            hessian_scale=1.0, work_dtype=torch.float32,
        ).double()

    values = [
        _objective(run(k).numpy(), w0.numpy(), (2.5 * np.eye(columns)).astype(np.float64), 0.25, -1)
        for k in range(0, 6)
    ]
    for before, after in zip(values, values[1:]):
        assert after <= before + 1e-5


def test_magr_zero_alpha_zero_iterations_and_zero_hessian_preserve_weight():
    weight = torch.randn((3, 4), dtype=torch.float32, generator=torch.Generator().manual_seed(3))
    hessian = torch.eye(4, dtype=torch.float32)

    same_alpha = magr_preprocess(
            weight, hessian, alpha=0.0, iterations=3, group_size=2, work_dtype=torch.float32
    )
    same_iters = magr_preprocess(
            weight, hessian, alpha=0.5, iterations=0, group_size=2, work_dtype=torch.double
    )
    zero_hessian = magr_preprocess(
            weight, torch.zeros_like(hessian), alpha=0.5, iterations=3,
            group_size=2, work_dtype=torch.double,
    )
    assert torch.equal(same_alpha, weight)
    assert torch.equal(same_iters, weight)
    assert torch.equal(zero_hessian, weight)


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf")])
def test_magr_rejects_nonfinite_weight(bad_weight):
    weight = torch.zeros((2, 3), dtype=torch.float64)

    weight[0, 0] = bad_weight
    with pytest.raises(ValueError, match="non-finite"):
        magr_preprocess(
            weight, torch.eye(3, dtype=torch.float64),
            alpha=0.1, iterations=1, group_size=1, work_dtype=torch.double,
        )


def test_magr_rejects_nonfinite_hessian():
    hessian = torch.eye(3, dtype=torch.float64)

    hessian[1, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        magr_preprocess(
            torch.zeros((2, 3), dtype=torch.float64), hessian,
            alpha=0.1, iterations=1, group_size=1, work_dtype=torch.double,
        )


def test_magr_rejects_non_psd_largest_eigenvalue():
    hessian = -torch.eye(2, dtype=torch.float64)

    with pytest.raises(ValueError, match="positive"):
        magr_preprocess(
            torch.zeros((2, 2), dtype=torch.float64), hessian,
            alpha=0.1, iterations=1, group_size=-1, work_dtype=torch.double,
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_magr_work_dtype_preserves_output_dtype(dtype):
    work_dtype = torch.float32 if dtype == "float32" else torch.float64
    weight = torch.randn((2, 4), dtype=torch.float32, generator=torch.Generator().manual_seed(9))
    out = magr_preprocess(
            weight, torch.eye(4, dtype=work_dtype),
            alpha=0.1, iterations=1, group_size=2, work_dtype=work_dtype,
    )
    assert out.dtype == torch.float32
    assert out.device == weight.device


def test_gptq_config_accepts_magr_and_serializes_meta():
    config = GPTQConfig(bits=4, group_size=128, magr=MagRConfig())

    assert isinstance(config.magr, MagRConfig)
    assert config.to_dict()["meta"]["magr"] == config.magr.meta_payload()


def test_gptq_processor_rejects_magr_with_unsupported_solver_combinations():
    from gptqmodel.quantization.config import FOEMConfig, GPTAQConfig

    for kwargs, fragment in [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"rescomp": ResCompConfig()}, "rescomp"),
        ({"mock_quantization": True}, "mock"),
    ]:
        with pytest.raises(ValueError, match=fragment):
            GPTQConfig(bits=4, group_size=128, magr=MagRConfig(), **kwargs)


def test_magrs_do_not_modify_live_module_weight_or_retain_hessian():
    torch.manual_seed(31)
    layer = nn.Linear(7, 5, bias=False)
    original = layer.weight.detach().clone()
    qcfg = GPTQConfig(
        bits=4,
        group_size=3,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        magr=MagRConfig(alpha=0.2, iterations=2, dtype="float64"),
        fallback=None,
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    x = torch.randn(9, 7)
    task.add_batch(x, None)
    task.quantize()

    assert torch.equal(layer.weight.detach(), original)
    assert task.H is None


def test_magrs_alpha_zero_matches_plain_gptq_output():
    torch.manual_seed(37)
    layer = nn.Linear(8, 4, bias=False)
    rows = torch.randn(12, 8)

    def run(magr):
        qcfg = GPTQConfig(
            bits=4,
            group_size=4,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            magr=magr,
            fallback=None,
            mse=0,
        )
        task = GPTQ(layer, qcfg=qcfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(rows, None)
        return task.quantize()

    plain = run(None)
    zero = run(MagRConfig(alpha=0.0, iterations=2))
    for left, right in zip(plain[:4], zero[:4]):
        assert torch.equal(left, right)


def test_magrs_large_alpha_changes_packed_codes_and_keeps_layout():
    torch.manual_seed(41)
    layer = nn.Linear(8, 4, bias=False)
    rows = torch.randn(12, 8)

    def run(magr):
        qcfg = GPTQConfig(
            bits=4,
            group_size=4,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            magr=magr,
            fallback=None,
            mse=0,
        )
        task = GPTQ(layer, qcfg=qcfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(rows, None)
        return task.quantize()

    plain = run(None)
    magr = run(MagRConfig(alpha=10.0, iterations=2, dtype="float64"))
    assert magr[0].shape == plain[0].shape
    assert magr[1].shape == plain[1].shape
    assert magr[2].shape == plain[2].shape
    assert magr[3].shape == plain[3].shape
    assert not torch.equal(magr[0], plain[0])


def test_magrs_uses_full_accumulated_hessian_not_last_batch(monkeypatch):
    torch.manual_seed(43)
    layer = nn.Linear(6, 3, bias=False)
    batches = [torch.randn(5, 6), torch.randn(7, 6)]

    qcfg = GPTQConfig(
        bits=4,
        group_size=3,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        magr=MagRConfig(alpha=0.4, iterations=1, dtype="float64"),
        fallback=None,
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    for batch in batches:
        task.add_batch(batch, None)
    captured = task.finalize_hessian()
    expected_w0 = task.clone_module(device=torch.device("cpu"))
    expected = magr_preprocess(
            expected_w0, captured, alpha=0.4, iterations=1, group_size=3,
            hessian_scale=task.nsamples / 2.0, work_dtype=torch.double,
    )
    seen = []
    original_prepare = task.prepare_block_grid

    def record(weight, *args, **kwargs):
        seen.append(weight.detach().clone())
        return original_prepare(weight, *args, **kwargs)

    monkeypatch.setattr(task, "prepare_block_grid", record)
    task.quantize()
    assert seen
    assert torch.allclose(seen[0], expected, atol=1e-4, rtol=1e-4)


def test_magrs_rtn_solver_skips_gptq_inverse_and_keeps_layout():
    from gptqmodel.quantization.config import FallbackStrategy

    torch.manual_seed(47)
    layer = nn.Linear(8, 4, bias=False)
    rows = torch.randn(12, 8)

    def make(magr):
        qcfg = GPTQConfig(
            bits=4,
            group_size=4,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            magr=magr,
            fallback=None,
            mse=0,
        )
        task = GPTQ(layer, qcfg=qcfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(rows, None)
        return task

    plain = make(None)
    plain.finalize_hessian()
    expected = plain._fallback_quantize(FallbackStrategy.RTN, 128)

    rtn_zero = make(MagRConfig(solver="rtn", alpha=0.0, iterations=1))
    got_zero = rtn_zero.quantize()
    for left, right in zip(expected[:4], got_zero[:4]):
        assert torch.equal(left, right)

    rtn_magr = make(MagRConfig(solver="rtn", alpha=10.0, iterations=2, dtype="float64"))

    def fail_inverse(hessian):
        raise AssertionError("MagR+RTN must not invert the Hessian")

    rtn_magr.hessian_inverse = fail_inverse
    got_magr = rtn_magr.quantize()
    assert got_magr[0].shape == got_zero[0].shape
    assert not torch.equal(got_magr[0], got_zero[0])


def test_magr_zero_calibration_energy_uses_rtn_on_the_source_weight():
    from gptqmodel.quantization.config import FallbackStrategy

    layer = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -1.25, 1.0, 2.0]]))
    qcfg = GPTQConfig(bits=4, group_size=-1, magr=True, fallback=None, offload=OffloadConfig(enabled=False))
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(torch.zeros(3, 4), None)

    plain = GPTQ(layer, qcfg=GPTQConfig(bits=4, group_size=-1, fallback=None, offload=OffloadConfig(enabled=False)))
    plain.quantizer.configure(perchannel=True)
    expected = plain._fallback_quantize(FallbackStrategy.RTN, 128)
    actual = task.quantize()

    assert actual[-1] == 3
    for value, reference in zip(actual[:4], expected[:4], strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_magr_config_rejects_rtn_solver_with_desc_act():
    from gptqmodel.quantization.config import MagRConfig

    with pytest.raises(ValueError, match="desc_act"):
        GPTQConfig(
            bits=4,
            group_size=128,
            desc_act=True,
            magr=MagRConfig(solver="rtn"),
        )


def test_resolve_magr_alpha_uses_paper_defaults():
    from gptqmodel.quantization.magr import resolve_magr_alpha

    assert resolve_magr_alpha(None, -1, 4096) == pytest.approx(1e-3)
    assert resolve_magr_alpha(None, 4096, 4096) == pytest.approx(1e-3)
    assert resolve_magr_alpha(None, 128, 4096) == pytest.approx(1e-4)
    assert resolve_magr_alpha(0.25, 128, 4096) == pytest.approx(0.25)


def test_magr_rejects_embedding_quantization():
    torch.manual_seed(53)
    embedding = nn.Embedding(16, 8)
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        magr=MagRConfig(alpha=0.2, iterations=1),
        fallback=None,
        mse=0,
    )
    task = GPTQ(embedding, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(torch.tensor([[0, 1, 2, 3, 4]]), None)
    with pytest.raises(ValueError, match="embedding"):
        task.quantize()


@pytest.mark.parametrize(
    "desc_act,static_groups",
    [(True, False), (False, True), (True, True)],
    ids=["desc-act", "static", "desc-act-static"],
)
def test_magrs_gptq_activation_ordering_and_static_groups(desc_act, static_groups):
    torch.manual_seed(59)
    layer = nn.Linear(8, 4, bias=False)
    rows = torch.randn(12, 8)
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=desc_act,
        static_groups=static_groups,
        act_group_aware=False,
        magr=MagRConfig(alpha=0.5, iterations=2, dtype="float64"),
        fallback=None,
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(rows, None)
    result = task.quantize()
    assert result[0].shape == (4, 8)
    assert torch.isfinite(result[0]).all()
    assert result[1].shape == (4, 2)


def test_magr_radius_beyond_fp32_range_preserves_nonzero_solution():
    # Identity Hessian gives a single projection. Removing 4e38 of L1
    # mass from two equal magnitudes leaves 1e38 on each coordinate.
    weight = torch.tensor([[3e38, -3e38]])
    actual = magr_preprocess(weight, torch.eye(2), alpha=4e38, iterations=1)
    torch.testing.assert_close(actual, torch.tensor([[1e38, -1e38]]))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_prox_batches_strided_groups_and_preserves_tail(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires accelerator")
    storage = torch.full((2, 38), 99.0, device=device)
    values = storage[:, 1::2]
    values.copy_(torch.arange(38, device=device).view_as(values) % 7 - 3)
    expected = storage.cpu().clone()
    for row in expected[:, 1::2]:
        for group in row.split(4):
            group.copy_(torch.from_numpy(_oracle_prox(group.numpy(), 1.5)))

    calls = []

    def record_prox(block, radius, **kwargs):
        calls.append((block.numel(), block.shape[-1]))
        return prox_l_infinity(block, radius, **kwargs)

    monkeypatch.setattr(magr, "prox_l_infinity", record_prox)
    magr._apply_grouped_prox_(values, 4, 1.5)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
    assert calls == [(32, 4), (6, 3)]


def test_grouped_prox_limits_batch_bytes(monkeypatch):
    values = torch.tensor([[4.0, -4.0, 2.0, -1.0] * 5], dtype=torch.float64)
    calls = []

    def record_prox(block, radius, **kwargs):
        calls.append(block.nbytes)
        return prox_l_infinity(block, radius, **kwargs)

    monkeypatch.setattr(magr, "_PROX_BATCH_BYTES", 64)
    monkeypatch.setattr(magr, "prox_l_infinity", record_prox)
    magr._apply_grouped_prox_(values, 4, 2.0)
    assert calls == [64, 64, 32]
    assert values.tolist() == [[3.0, -3.0, 2.0, -1.0] * 5]
