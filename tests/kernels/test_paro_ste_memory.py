# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro STE transient-memory and numerics regressions.

"""Regression tests for Paro STE transient scratch and gradient parity.

The CUDA affine and symmetric STE forward passes used to save full-size
intermediates for the backward, and the optimizer stage snapshotted every model
parameter instead of only the ones the optimizer can change. These tests pin
both the bounded transient footprint and the bitwise forward/backward contract.
"""

import pytest
import torch

from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.quantization.paro.modules import ste


MIB = 1024**2

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required for CUDA Paro STE kernels",
)


def _peak_delta(fn) -> int:
    """Return the peak device allocation made by ``fn`` over its live inputs."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    torch.cuda.synchronize()
    return peak


def _affine_composed(w, s, z, group_size, qmin, qmax):
    """Composed reference graph for the asymmetric pseudo-quantizer."""
    view = w.reshape(-1, group_size)
    bounded = paro_optimization._clamp_ste(s, min_value=1e-5, max_value=1e5)
    round_zero = paro_optimization._clamp_ste(-paro_optimization._round_ste(z), qmin, qmax)
    quant = paro_optimization._round_ste(view / bounded) + round_zero
    quant = paro_optimization._clamp_ste(quant, qmin, qmax)
    return ((quant - round_zero) * bounded).reshape_as(w)


def _sym_composed(w, s, group_size, qmin, qmax):
    """Composed reference graph for the symmetric pseudo-quantizer."""
    view = w.reshape(-1, group_size)
    bounded = paro_optimization._clamp_ste(s, min_value=1e-5, max_value=1e5)
    quant = paro_optimization._clamp_ste(
        paro_optimization._round_ste(view / bounded),
        qmin,
        qmax,
    )
    return (quant * bounded).reshape_as(w)


def _affine_fp64_oracle(w, s, z, group_size, qmin, qmax):
    """Independent FP64 affine forward and straight-through factors."""
    view = w.double().reshape(-1, group_size)
    bounded = s.double().clamp(1e-5, 1e5)
    round_zero = (-z.double()).round().clamp(qmin, qmax)
    scaled = view / bounded
    quant = (scaled.round() + round_zero).clamp(qmin, qmax)
    centered = quant - round_zero
    out = (centered * bounded).reshape_as(w).float()
    return out, bounded, centered, scaled


def _sym_fp64_oracle(w, s, group_size, qmin, qmax):
    """Independent FP64 symmetric forward and straight-through factors."""
    view = w.double().reshape(-1, group_size)
    bounded = s.double().clamp(1e-5, 1e5)
    scaled = view / bounded
    quant = scaled.round().clamp(qmin, qmax)
    out = (quant * bounded).reshape_as(w).float()
    return out, bounded, quant, scaled


def _boundary_weights(rows, group_size, scale, device):
    """Fill every group with binary rounding and clamp boundary values."""
    values = torch.tensor(
        [
            -3.5, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5,
            -0.5000001, -0.4999999, 0.4999999, 0.5000001,
            -1.5000001, -1.4999999, 1.4999999, 1.5000001,
            -2.0, -1.0, -0.25, 0.25, 1.0, 2.0, 1024.0, -1024.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    repeats = (group_size + values.numel() - 1) // values.numel()
    row = values.repeat(repeats)[:group_size]
    return row.repeat(rows).reshape(rows, group_size) * scale


def _assert_affine_parity(
    node, w, s, z, qmin, qmax, group_size, *, grad_output=None, bitwise=True
):
    """Check one affine STE node against the composed graph bit for bit."""
    expected_w = w.clone().requires_grad_(True)
    expected_s = s.clone().requires_grad_(True)
    expected_z = z.clone().requires_grad_(True)
    expected = _affine_composed(expected_w, expected_s, expected_z, group_size, qmin, qmax)
    upstream = torch.randn_like(w) if grad_output is None else grad_output
    expected_grads = torch.autograd.grad(
        expected,
        [expected_w, expected_s, expected_z],
        grad_outputs=upstream,
    )

    actual_w = w.clone().requires_grad_(True)
    actual_s = s.clone().requires_grad_(True)
    actual_z = z.clone().requires_grad_(True)
    actual = node.apply(actual_w, actual_s, actual_z, qmin, qmax, group_size)
    actual_grads = torch.autograd.grad(
        actual,
        [actual_w, actual_s, actual_z],
        grad_outputs=upstream,
    )

    assert torch.equal(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        if bitwise:
            assert torch.equal(actual_grad, expected_grad)
        else:
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)


def _assert_sym_parity(
    node, w, s, qmin, qmax, group_size, *, grad_output=None, bitwise=True
):
    """Check one symmetric STE node against the composed graph bit for bit."""
    expected_w = w.clone().requires_grad_(True)
    expected_s = s.clone().requires_grad_(True)
    expected = _sym_composed(expected_w, expected_s, group_size, qmin, qmax)
    upstream = torch.randn_like(w) if grad_output is None else grad_output
    expected_grads = torch.autograd.grad(
        expected,
        [expected_w, expected_s],
        grad_outputs=upstream,
    )

    actual_w = w.clone().requires_grad_(True)
    actual_s = s.clone().requires_grad_(True)
    actual = node.apply(actual_w, actual_s, qmin, qmax, group_size)
    actual_grads = torch.autograd.grad(
        actual,
        [actual_w, actual_s],
        grad_outputs=upstream,
    )

    assert torch.equal(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        if bitwise:
            assert torch.equal(actual_grad, expected_grad)
        else:
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)


@requires_nvidia_cuda
def test_affine_ste_fresh_autograd_worker():
    pytest.importorskip("cuda.bindings")
    w = torch.ones(1, 16, device="cuda", requires_grad=True)
    s = torch.ones(1, 1, device="cuda")
    z = torch.zeros_like(s)
    out = ste._AffineQuantDequantCudaSTE.apply(w, s, z, 0, 15, 16)
    out.backward(torch.ones_like(w))
    torch.testing.assert_close(w.grad, torch.ones_like(w))


@requires_nvidia_cuda
def test_paro_affine_ste_forward_peak_avoids_saved_intermediates():
    """The affine STE forward must not save full-size centered/neg-scaled tensors."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape, group_size = (4096, 4096), 128
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3

    for node in (ste._AffineQuantDequantHybridSTE, ste._AffineQuantDequantCudaSTE):
        w = weight.clone().requires_grad_(True)
        s = scale.clone().requires_grad_(True)
        z = zero_point.clone().requires_grad_(True)

        def _forward():
            return node.apply(w, s, z, 0, 15, group_size)

        _forward()
        peak = _peak_delta(_forward)
        assert peak < 96 * MIB, f"{node.__name__} forward peak {peak / MIB:.1f} MiB exceeded 96 MiB"


@requires_nvidia_cuda
@pytest.mark.parametrize("node_name", ["hybrid", "cuda"])
def test_paro_affine_ste_training_peak_bounded(node_name):
    """Affine STE forward+backward must stay below the old 385 MiB transient peak."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    node = (
        ste._AffineQuantDequantHybridSTE
        if node_name == "hybrid"
        else ste._AffineQuantDequantCudaSTE
    )
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape, group_size = (4096, 4096), 128
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
    upstream = torch.randn(shape, device=device, dtype=torch.float32)

    w = weight.clone().requires_grad_(True)
    s = scale.clone().requires_grad_(True)
    z = zero_point.clone().requires_grad_(True)

    def _train_step():
        out = node.apply(w, s, z, 0, 15, group_size)
        return torch.autograd.grad(out, [w, s, z], grad_outputs=upstream)

    _train_step()
    peak = _peak_delta(_train_step)
    assert peak < 260 * MIB, f"{node_name} training peak {peak / MIB:.1f} MiB exceeded 260 MiB"


@requires_nvidia_cuda
def test_paro_sym_ste_peak_bounded():
    """The symmetric STE must drop its full-size saved quant/neg intermediates."""
    if not ste.sym_quant_dequant_ste_available():
        pytest.skip("CUDA symmetric STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape, group_size = (4096, 4096), 128
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    upstream = torch.randn(shape, device=device, dtype=torch.float32)

    w = weight.clone().requires_grad_(True)
    s = scale.clone().requires_grad_(True)

    def _forward():
        return ste._SymQuantDequantCudaSTE.apply(w, s, -8, 7, group_size)

    def _train_step():
        out = ste._SymQuantDequantCudaSTE.apply(w, s, -8, 7, group_size)
        return torch.autograd.grad(out, [w, s], grad_outputs=upstream)

    _forward()
    forward_peak = _peak_delta(_forward)
    assert forward_peak < 96 * MIB, f"sym forward peak {forward_peak / MIB:.1f} MiB exceeded 96 MiB"

    _train_step()
    train_peak = _peak_delta(_train_step)
    assert train_peak < 260 * MIB, f"sym training peak {train_peak / MIB:.1f} MiB exceeded 260 MiB"


@requires_nvidia_cuda
@pytest.mark.parametrize(
    "shape,bound_mib",
    [
        ((4096, 4096), 155),
        ((4096, 14336), 500),
    ],
)
def test_paro_cuda_affine_ste_backward_scratch_bounded(shape, bound_mib):
    """The CUDA affine backward must chunk its partial plane, not allocate a full copy."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    rows, cols = shape
    group_size = 128
    groups = rows * cols // group_size
    weight = torch.randn(rows, cols, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
    upstream = torch.randn(rows, cols, device=device, dtype=torch.float32)

    w = weight.clone().requires_grad_(True)
    s = scale.clone().requires_grad_(True)
    z = zero_point.clone().requires_grad_(True)

    def _train_step():
        out = ste._AffineQuantDequantCudaSTE.apply(w, s, z, 0, 15, group_size)
        return torch.autograd.grad(out, [w, s, z], grad_outputs=upstream)

    _train_step()
    peak = _peak_delta(_train_step)
    assert peak < bound_mib * MIB, (
        f"{shape} CUDA affine training peak {peak / MIB:.1f} MiB exceeded {bound_mib} MiB"
    )


@requires_nvidia_cuda
def test_paro_chunked_ste_backward_reused_planes_bounded():
    """Hybrid and symmetric backward must reuse their bounded recompute planes."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape, group_size = (4096, 4096), 128
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
    upstream = torch.randn(shape, device=device, dtype=torch.float32)

    w = weight.clone().requires_grad_(True)
    s = scale.clone().requires_grad_(True)
    z = zero_point.clone().requires_grad_(True)

    def _hybrid_step():
        out = ste._AffineQuantDequantHybridSTE.apply(w, s, z, 0, 15, group_size)
        return torch.autograd.grad(out, [w, s, z], grad_outputs=upstream)

    _hybrid_step()
    hybrid_peak = _peak_delta(_hybrid_step)
    assert hybrid_peak < 166 * MIB, f"hybrid training peak {hybrid_peak / MIB:.1f} MiB exceeded 166 MiB"

    w_sym = weight.clone().requires_grad_(True)
    s_sym = scale.clone().requires_grad_(True)

    def _sym_step():
        out = ste._SymQuantDequantCudaSTE.apply(w_sym, s_sym, -8, 7, group_size)
        return torch.autograd.grad(out, [w_sym, s_sym], grad_outputs=upstream)

    _sym_step()
    sym_peak = _peak_delta(_sym_step)
    assert sym_peak < 166 * MIB, f"sym training peak {sym_peak / MIB:.1f} MiB exceeded 166 MiB"


@requires_nvidia_cuda
def test_paro_cuda_affine_ste_multichunk_boundary_matches_composed():
    """Chunk boundaries and the final tail chunk keep bitwise affine parity."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(8)
    group_size, bits = 128, 4
    rows = ste._CHUNK_ELEMS // group_size + 3
    qmin, qmax = 0, 2**bits - 1
    scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0] * (rows // 4 + 1),
        dtype=torch.float32,
        device=device,
    )[:rows].reshape(rows, 1)
    zero_point = torch.tensor(
        [0.0, 0.5, -0.5, 1.5, -1.5, 3.0, -3.0, 7.5],
        dtype=torch.float32,
        device=device,
    ).repeat(rows // 8 + 1)[:rows].reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)

    _assert_affine_parity(
        ste._AffineQuantDequantCudaSTE,
        weight,
        scale,
        zero_point,
        qmin,
        qmax,
        group_size,
    )


@requires_nvidia_cuda
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_paro_affine_ste_boundary_values_match_composed(bits, group_size):
    """Boundary ties, clamps, tail rows and group sizes stay bitwise equal."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    rows = 9
    qmin, qmax = 0, 2**bits - 1
    scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0, 0.25, 0.5, 1.0, 2.0, 0.5],
        dtype=torch.float32,
        device=device,
    ).reshape(rows, 1)
    zero_point = torch.tensor(
        [0.0, 0.5, -0.5, 1.5, -1.5, 3.0, -3.0, float(qmax), -float(qmax)],
        dtype=torch.float32,
        device=device,
    ).reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)

    nodes = (
        ste._AffineQuantDequantHybridSTE,
        ste._AffineQuantDequantCudaSTE,
        paro_optimization._AffineQuantDequantSTE,
    )
    for node in nodes:
        _assert_affine_parity(node, weight, scale, zero_point, qmin, qmax, group_size)


@requires_nvidia_cuda
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_paro_sym_ste_boundary_values_match_composed(bits, group_size):
    """Symmetric STE boundary ties, clamps and tail rows stay bitwise equal."""
    if not ste.sym_quant_dequant_ste_available():
        pytest.skip("CUDA symmetric STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    rows = 9
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0, 0.25, 0.5, 1.0, 2.0, 0.5],
        dtype=torch.float32,
        device=device,
    ).reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)

    _assert_sym_parity(ste._SymQuantDequantCudaSTE, weight, scale, qmin, qmax, group_size)


@requires_nvidia_cuda
def test_paro_affine_ste_noncontiguous_grad_matches_composed():
    """A transposed upstream gradient must not perturb the affine STE results."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(3)
    rows, group_size, bits = 9, 64, 4
    qmin, qmax = 0, 2**bits - 1
    weight = torch.randn((rows, group_size), device=device, dtype=torch.float32)
    scale = torch.rand((rows, 1), device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn((rows, 1), device=device, dtype=torch.float32) * 0.3
    upstream = torch.randn((rows, group_size), device=device, dtype=torch.float32).t().contiguous().t()
    assert not upstream.is_contiguous()

    for node in (
        ste._AffineQuantDequantHybridSTE,
        ste._AffineQuantDequantCudaSTE,
        paro_optimization._AffineQuantDequantSTE,
    ):
        _assert_affine_parity(
            node,
            weight,
            scale,
            zero_point,
            qmin,
            qmax,
            group_size,
            grad_output=upstream,
            bitwise=False,
        )


@requires_nvidia_cuda
def test_paro_sym_ste_noncontiguous_grad_matches_composed():
    """A transposed upstream gradient must not perturb the symmetric STE results."""
    if not ste.sym_quant_dequant_ste_available():
        pytest.skip("CUDA symmetric STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(4)
    rows, group_size, bits = 9, 64, 4
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    weight = torch.randn((rows, group_size), device=device, dtype=torch.float32)
    scale = torch.rand((rows, 1), device=device, dtype=torch.float32) * 1e-2 + 1e-3
    upstream = torch.randn((rows, group_size), device=device, dtype=torch.float32).t().contiguous().t()
    assert not upstream.is_contiguous()
    _assert_sym_parity(
        ste._SymQuantDequantCudaSTE,
        weight,
        scale,
        qmin,
        qmax,
        group_size,
        grad_output=upstream,
        bitwise=False,
    )


@requires_nvidia_cuda
def test_paro_affine_ste_matches_fp64_oracle():
    """Exact binary inputs must match an independent FP64 forward/gradient oracle."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(5)
    rows, group_size, bits = 33, 64, 4
    qmin, qmax = 0, 2**bits - 1
    scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0] * 9,
        dtype=torch.float32,
        device=device,
    )[:rows].reshape(rows, 1)
    zero_point = torch.tensor(
        [0.0, 0.5, -0.5, 1.5, -1.5, 3.0, -3.0, 7.5, -7.5] * 4,
        dtype=torch.float32,
        device=device,
    )[:rows].reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)
    upstream = torch.randint(-4, 5, (rows, group_size), device=device, dtype=torch.int32).float() / 4.0

    out_oracle, bounded, centered, scaled = _affine_fp64_oracle(
        weight, scale, zero_point, group_size, qmin, qmax
    )
    upstream64 = upstream.double()
    scale_oracle = (upstream64 * centered).sum(dim=1, keepdim=True) + (
        upstream64 * bounded * (-scaled / bounded)
    ).sum(dim=1, keepdim=True)

    nodes = (
        ste._AffineQuantDequantHybridSTE,
        ste._AffineQuantDequantCudaSTE,
        paro_optimization._AffineQuantDequantSTE,
    )
    for node in nodes:
        aw = weight.clone().requires_grad_(True)
        a_s = scale.clone().requires_grad_(True)
        az = zero_point.clone().requires_grad_(True)

        actual = node.apply(aw, a_s, az, qmin, qmax, group_size)
        g_w, g_s, g_z = torch.autograd.grad(actual, [aw, a_s, az], grad_outputs=upstream)

        torch.testing.assert_close(actual, out_oracle, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(g_w, upstream, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(g_s.double(), scale_oracle, rtol=1e-5, atol=1e-5)
        assert torch.equal(g_z, torch.zeros_like(zero_point))


@requires_nvidia_cuda
def test_paro_sym_ste_matches_fp64_oracle():
    """Exact binary symmetric inputs must match an independent FP64 oracle."""
    if not ste.sym_quant_dequant_ste_available():
        pytest.skip("CUDA symmetric STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(6)
    rows, group_size, bits = 33, 64, 4
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0] * 9,
        dtype=torch.float32,
        device=device,
    )[:rows].reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)
    upstream = torch.randint(-4, 5, (rows, group_size), device=device, dtype=torch.int32).float() / 4.0

    out_oracle, bounded, quant, scaled = _sym_fp64_oracle(
        weight, scale, group_size, qmin, qmax
    )
    upstream64 = upstream.double()
    scale_oracle = (upstream64 * quant).sum(dim=1, keepdim=True) + (
        upstream64 * bounded * (-scaled / bounded)
    ).sum(dim=1, keepdim=True)

    aw = weight.clone().requires_grad_(True)
    a_s = scale.clone().requires_grad_(True)
    actual = ste._SymQuantDequantCudaSTE.apply(aw, a_s, qmin, qmax, group_size)
    g_w, g_s = torch.autograd.grad(actual, [aw, a_s], grad_outputs=upstream)

    torch.testing.assert_close(actual, out_oracle, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(g_w, upstream, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_s.double(), scale_oracle, rtol=1e-5, atol=1e-5)


class _OldAffineQuantDequantSTE(torch.autograd.Function):
    """Pre-change affine STE node kept as a compiled-parity oracle."""

    @staticmethod
    def forward(ctx, weight, scale, zero_point_float, qmin, qmax, group_size):
        view = weight.reshape(-1, group_size)
        bounded_scale = paro_optimization._clamp_scale(scale, 1e-5, 1e5)
        round_zero_point = (-zero_point_float).round().clamp(qmin, qmax)
        code_lo, code_hi = paro_optimization._finite_code_bounds_for_weight(
            weight, bounded_scale, round_zero_point, qmin, qmax, sym=False
        )
        scaled = view / bounded_scale
        quant = (scaled.round() + round_zero_point).clamp(code_lo, code_hi)
        centered = quant - round_zero_point
        ctx.save_for_backward(scaled, bounded_scale, centered)
        ctx.group_size = group_size
        ctx.zero_point_shape = zero_point_float.shape
        return (centered * bounded_scale).reshape_as(weight)

    @staticmethod
    def backward(ctx, grad_output):
        scaled, bounded_scale, centered = ctx.saved_tensors
        grad_view = grad_output.reshape(-1, ctx.group_size)
        grad_scaled = grad_view * bounded_scale
        grad_weight = grad_scaled / bounded_scale
        grad_scale = (grad_view * centered).sum(dim=1, keepdim=True) + (
            grad_scaled * (-scaled / bounded_scale)
        ).sum(dim=1, keepdim=True)
        grad_zero_point = grad_scale.new_zeros(ctx.zero_point_shape)
        return grad_weight.reshape_as(grad_output), grad_scale, grad_zero_point, None, None, None


@requires_nvidia_cuda
def test_paro_compiled_affine_ste_matches_previous_graph():
    """Compiled eager/Inductor parity must survive the chunked backward."""
    pytest.importorskip("triton")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(7)
    shape, group_size, bits = (256, 256), 64, 4
    qmin, qmax = 0, 2**bits - 1
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
    upstream = torch.randn(shape, device=device, dtype=torch.float32)

    def _run(node, compiled):
        w = weight.clone().requires_grad_(True)
        s = scale.clone().requires_grad_(True)
        z = zero_point.clone().requires_grad_(True)
        if compiled:
            fn = torch.compile(
                lambda a, b, c: node.apply(a, b, c, qmin, qmax, group_size),
                fullgraph=True,
                dynamic=True,
            )
        else:
            def fn(a, b, c):
                return node.apply(a, b, c, qmin, qmax, group_size)
        out = fn(w, s, z)
        grads = torch.autograd.grad(out, [w, s, z], grad_outputs=upstream)
        return out, grads

    for compiled in (False, True):
        old_out, old_grads = _run(_OldAffineQuantDequantSTE, compiled)
        new_out, new_grads = _run(paro_optimization._AffineQuantDequantSTE, compiled)
        assert torch.equal(old_out, new_out)
        for old_grad, new_grad in zip(old_grads, new_grads):
            assert torch.equal(old_grad, new_grad)


def test_paro_active_snapshot_tracks_only_optimizer_parameters():
    """Best-state snapshots must copy only optimizer-active parameters in place."""

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32))
            self.bias = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))

    model = _Model()
    active_names = paro_optimization._active_param_names(model, [{"params": [model.bias]}])
    assert active_names == ("bias",)

    snapshot = paro_optimization._snapshot_active_state(
        model, active_names, target_dtype=torch.float16
    )
    assert list(snapshot) == ["bias"]
    assert snapshot["bias"].dtype == torch.float16
    storage_ptr = snapshot["bias"].data_ptr()

    with torch.no_grad():
        model.bias.add_(1.0)
    paro_optimization._update_active_snapshot(model, snapshot)
    assert snapshot["bias"].data_ptr() == storage_ptr
    assert torch.equal(snapshot["bias"], torch.full((2,), 2.0, dtype=torch.float16))

    with torch.no_grad():
        model.bias.mul_(0.0)
        model.weight.mul_(0.0)
    paro_optimization._restore_active_snapshot(model, snapshot)
    assert torch.equal(model.bias, torch.full((2,), 2.0, dtype=torch.float32))
    assert torch.equal(model.weight, torch.zeros_like(model.weight))


@requires_nvidia_cuda
def test_paro_ste_few_rows_match_composed():
    """Fewer rows than eager chunks must still match, including empty chunks."""
    if not ste.affine_quant_dequant_ste_available():
        pytest.skip("CUDA affine STE kernels are unavailable on this host.")
    device = torch.device("cuda", torch.cuda.current_device())
    rows, group_size, bits = 3, 64, 4
    qmin, qmax = 0, 2**bits - 1
    scale = torch.tensor(
        [0.5, 1.0, 2.0],
        dtype=torch.float32,
        device=device,
    ).reshape(rows, 1)
    zero_point = torch.tensor(
        [0.0, 1.5, -1.5],
        dtype=torch.float32,
        device=device,
    ).reshape(rows, 1)
    weight = _boundary_weights(rows, group_size, scale, device)

    for node in (
        ste._AffineQuantDequantHybridSTE,
        ste._AffineQuantDequantCudaSTE,
        paro_optimization._AffineQuantDequantSTE,
    ):
        _assert_affine_parity(node, weight, scale, zero_point, qmin, qmax, group_size)

    sym_qmin, sym_qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    _assert_sym_parity(
        ste._SymQuantDequantCudaSTE,
        weight,
        scale,
        sym_qmin,
        sym_qmax,
        group_size,
    )


def test_paro_ste_config_uses_native_cuda_names():
    from gptqmodel.utils.backend_config import ParoCUDAConfig
    from gptqmodel.utils.kernel import KernelConfig

    settings = ParoCUDAConfig(sym_ste_cuda=False, affine_ste_cuda=False, affine_ste_cuda_backward=True)
    config = settings.to_kernel_config()
    assert not config.paro_sym_ste_cuda
    assert not config.paro_affine_ste_cuda
    assert config.paro_affine_ste_cuda_backward
    with pytest.raises(TypeError, match="sym_ste_triton"):
        ParoCUDAConfig(sym_ste_triton=False)
    with pytest.raises(TypeError, match="paro_affine_ste_triton"):
        KernelConfig(paro_affine_ste_triton=False)


@requires_nvidia_cuda
@pytest.mark.parametrize("operand", ["weight", "scale", "zero", "upstream"])
def test_affine_ste_negative_views(operand):
    pytest.importorskip("cuda.bindings")
    w = torch.arange(-8, 8, dtype=torch.float32, device="cuda")[None, :]
    s = torch.ones((1, 1), device="cuda")
    z = torch.full_like(s, -5.)
    grad = torch.ones_like(w)
    values = [w, s, z, grad]
    index = ["weight", "scale", "zero", "upstream"].index(operand)
    values[index] = torch._neg_view(-values[index])
    actual = ste._AffineQuantDequantCudaSTE.apply(
        *(t.requires_grad_() for t in values[:3]), 0, 15, 16,
    )
    expected = _affine_composed(*(t.clone().requires_grad_() for t in (w, s, z)), 16, 0, 15)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with torch.autograd.set_multithreading_enabled(False):
        gw, = torch.autograd.grad(actual, values[0], grad_outputs=values[3])
    torch.testing.assert_close(gw, grad, rtol=0, atol=0)
