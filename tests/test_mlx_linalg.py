# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact-FP32 Metal linear algebra for the Apple Silicon quantization path.

Accuracy is the contract here: every kernel is checked against a float64
reference *and* against the torch sequence it replaces, before any speed claim.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal linear algebra needs MPS"
)

from gptqmodel.quantization.gptq import recover_damped_hessian_factor
from gptqmodel.quantization.nvfp4 import _damped_inverse_factor
from gptqmodel.quantization.vptq import VPTQ
from gptqmodel.utils import mlx_linalg
from gptqmodel.utils.kernel import KernelConfig, configure_kernel
from gptqmodel.utils.mlx_linalg import (
    fp32_gemm,
    inverse_cholesky_factor,
    inverse_diagonal_blocks,
    inverse_lower,
    metal_factor_supported,
)


@pytest.fixture(autouse=True)
def _fresh_kernel_policy():
    configure_kernel(None)
    try:
        yield
    finally:
        configure_kernel(None)


def _spd(n: int, *, seed: int = 0, dtype=torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=generator, dtype=dtype)
    return a @ a.T + n * torch.eye(n, dtype=dtype)


def _rel(actual, expected) -> float:
    actual = np.asarray(actual.detach().cpu() if torch.is_tensor(actual) else actual, np.float64)
    expected = np.asarray(expected.detach().cpu() if torch.is_tensor(expected) else expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _reference_factor(H: torch.Tensor) -> torch.Tensor:
    """The classic ``cholesky -> cholesky_inverse -> cholesky`` factor in FP64."""

    factor = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True)


# ---------------------------------------------------------------------------
# Exactness of the GEMM primitive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(64, 64, 64), (128, 256, 96), (256, 128, 384), (512, 512, 512)],
)
def test_fp32_gemm_is_bit_identical_to_torch(m, k, n):
    torch.manual_seed(m * k + n)
    a = torch.randn(m, k)
    b = torch.randn(k, n)
    actual = fp32_gemm(mx.array(a.numpy()), mx.array(b.numpy()))
    np.testing.assert_array_equal(np.array(actual), (a @ b).numpy())


@pytest.mark.parametrize(("m", "k", "n"), [(64, 64, 64), (128, 128, 192)])
def test_fp32_gemm_transposed_is_bit_identical_to_torch(m, k, n):
    torch.manual_seed(m + k + n)
    a = torch.randn(m, k)
    b = torch.randn(n, k)
    actual = fp32_gemm(mx.array(a.numpy()), mx.array(b.numpy()), transpose_b=True)
    np.testing.assert_array_equal(np.array(actual), (a @ b.T).numpy())


def test_fp32_gemm_rejects_unaligned_shapes():
    with pytest.raises(ValueError):
        fp32_gemm(mx.zeros((48, 64)), mx.zeros((64, 64)))
    with pytest.raises(ValueError):
        fp32_gemm(mx.zeros((64, 40)), mx.zeros((40, 64)))


# ---------------------------------------------------------------------------
# Triangular inverse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [32, 64, 256])
def test_inverse_diagonal_blocks_matches_float64(n):
    lower = torch.linalg.cholesky(_spd(n))
    blocks = inverse_diagonal_blocks(mx.array(lower.float().numpy()))
    assert blocks.shape == (n // mlx_linalg.BLOCK, mlx_linalg.BLOCK, mlx_linalg.BLOCK)
    expected = torch.linalg.inv(lower)
    for index in range(n // mlx_linalg.BLOCK):
        start = index * mlx_linalg.BLOCK
        block = np.array(blocks[index])
        assert _rel(block, expected[start:start + mlx_linalg.BLOCK, start:start + mlx_linalg.BLOCK]) < 1e-6


@pytest.mark.parametrize("n", [64, 256, 1024])
def test_inverse_diagonal_blocks_wider_base_case_matches_float64(n):
    lower = torch.linalg.cholesky(_spd(n, seed=3))
    width = mlx_linalg.INVERSE_BLOCK
    blocks = inverse_diagonal_blocks(mx.array(lower.float().numpy()), width=width)
    expected = torch.linalg.inv(lower)
    for index in range(n // width):
        start = index * width
        block = np.array(blocks[index])
        assert _rel(block, expected[start:start + width, start:start + width]) < 1e-6


def test_inverse_diagonal_blocks_rejects_oversized_width():
    with pytest.raises(ValueError):
        inverse_diagonal_blocks(mx.zeros((256, 256)), width=256)


@pytest.mark.parametrize("n", [64, 512, 1024])
def test_inverse_lower_is_an_accurate_left_inverse(n):
    lower = torch.linalg.cholesky(_spd(n, seed=1))
    actual = np.array(inverse_lower(mx.array(lower.float().numpy())))
    expected = torch.linalg.inv(lower).numpy()
    assert _rel(actual, expected) < 1e-6
    residual = lower.float().numpy().astype(np.float64) @ actual.astype(np.float64)
    assert np.linalg.norm(residual - np.eye(n)) / np.linalg.norm(np.eye(n)) < 1e-6
    assert np.allclose(np.triu(actual, 1), 0.0)


@pytest.mark.parametrize("n", [96, 160])
def test_inverse_lower_handles_sizes_between_block_and_base_case(n):
    """96 and 160 are 32-aligned but not 64-aligned, so the base case falls back."""

    lower = torch.linalg.cholesky(_spd(n, seed=4))
    actual = np.array(inverse_lower(mx.array(lower.float().numpy())))
    residual = lower.float().numpy().astype(np.float64) @ actual.astype(np.float64)
    assert np.linalg.norm(residual - np.eye(n)) / np.linalg.norm(np.eye(n)) < 1e-6


def test_inverse_lower_agrees_across_base_block_widths(monkeypatch):
    n = 512
    lower = mx.array(torch.linalg.cholesky(_spd(n, seed=5)).float().numpy())
    monkeypatch.setattr(mlx_linalg, "INVERSE_BLOCK", mlx_linalg.BLOCK)
    narrow = np.array(inverse_lower(lower))
    monkeypatch.setattr(mlx_linalg, "INVERSE_BLOCK", mlx_linalg.BLOCK * 2)
    wide = np.array(inverse_lower(lower))
    assert _rel(wide, narrow) < 1e-6


def test_inverse_lower_batches_a_whole_level(monkeypatch):
    """The narrow levels must share launches instead of one triple per node.

    1024 rows is 4 recursion levels above the 64-wide base, so a depth-first
    walk issues 46 launches (2 GEMMs plus 1 assembly per node, plus the batched
    diagonal inverse).  Batching the levels at or below 512 collapses those to
    13.  Pinning the count keeps a future refactor from quietly walking the
    tree node by node again.
    """

    calls = []
    original = mx.fast.metal_kernel

    class Counting:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self, *args, **kwargs):
            calls.append(kwargs.get("name"))
            return self._inner(*args, **kwargs)

    def counting_kernel(**kwargs):
        return Counting(original(**kwargs))

    lower = mx.array(torch.linalg.cholesky(_spd(1024, seed=11)).float().numpy())
    mx.eval(inverse_lower(lower))
    monkeypatch.setattr(mx.fast, "metal_kernel", counting_kernel)
    try:
        mx.eval(inverse_lower(lower))
    finally:
        # ``lru_cache`` holds the kernels built above, so drop them to re-count.
        for name in ("_gemm_kernel", "_batched_gemm_kernel", "_block_inverse_kernel",
                     "_assemble_kernel", "_batched_assemble_kernel"):
            getattr(mlx_linalg, name).cache_clear()
    assert len(calls) <= 13, f"{len(calls)} launches: {calls}"


@pytest.mark.parametrize("n", [512, 1024])
def test_inverse_lower_agrees_across_batch_switch(monkeypatch, n):
    """Batching a level may not change a single bit of the result."""

    lower = mx.array(torch.linalg.cholesky(_spd(n, seed=12)).float().numpy())
    monkeypatch.setattr(mlx_linalg, "BATCH_SWITCH", mlx_linalg.BLOCK)
    depth_first = np.array(inverse_lower(lower))
    monkeypatch.setattr(mlx_linalg, "BATCH_SWITCH", n)
    batched = np.array(inverse_lower(lower))
    np.testing.assert_array_equal(batched, depth_first)


def test_inverse_lower_rejects_unaligned_size():
    with pytest.raises(ValueError):
        inverse_lower(mx.zeros((48, 48)))


def test_assemble_blocks_matches_the_block_matrix():
    """The fused assembly must reproduce ``[[left, 0], [corner, right]]``."""

    from gptqmodel.utils.mlx_linalg import _assemble_blocks

    left = mx.array(np.arange(9, dtype=np.float32).reshape(3, 3))
    corner = mx.array(np.arange(15, dtype=np.float32).reshape(5, 3)) + 100.0
    right = mx.array(np.arange(25, dtype=np.float32).reshape(5, 5)) + 200.0
    expected = np.block(
        [
            [np.array(left), np.zeros((3, 5), dtype=np.float32)],
            [np.array(corner), np.array(right)],
        ]
    )
    np.testing.assert_array_equal(np.array(_assemble_blocks(left, corner, right)), expected)


def test_assemble_blocks_reverse_is_the_anti_diagonal_permutation():
    """``reverse=True`` must equal ``P @ X @ P`` without a second buffer."""

    from gptqmodel.utils.mlx_linalg import _assemble_blocks

    left = mx.array(np.arange(9, dtype=np.float32).reshape(3, 3))
    corner = mx.array(np.arange(15, dtype=np.float32).reshape(5, 3)) + 100.0
    right = mx.array(np.arange(25, dtype=np.float32).reshape(5, 5)) + 200.0
    straight = np.array(_assemble_blocks(left, corner, right))
    reversed_ = np.array(_assemble_blocks(left, corner, right, reverse=True))
    np.testing.assert_array_equal(reversed_, straight[::-1, ::-1])


@pytest.mark.parametrize("n", [64, 512])
def test_inverse_lower_transposed_matches_the_explicit_transpose(n):
    """Reading the factor through its transpose must equal transposing first."""

    lower = torch.linalg.cholesky(_spd(n, seed=7))
    straight = inverse_lower(mx.array(lower.float().numpy()))
    # ``upper`` holds the transpose of the factor, which is the orientation
    # ATen's Cholesky hands back.
    upper = mx.array(lower.float().numpy().T)
    transposed = inverse_lower(upper, transposed=True)
    np.testing.assert_array_equal(np.array(transposed), np.array(straight))


@pytest.mark.parametrize("n", [64, 256])
def test_inverse_diagonal_blocks_transposed_matches_the_explicit_transpose(n):
    lower = torch.linalg.cholesky(_spd(n, seed=8))
    width = mlx_linalg.INVERSE_BLOCK
    straight = inverse_diagonal_blocks(mx.array(lower.float().numpy()), width=width)
    transposed = inverse_diagonal_blocks(
        mx.array(lower.float().numpy().T), width=width, transposed=True,
    )
    np.testing.assert_array_equal(np.array(transposed), np.array(straight))


@pytest.mark.parametrize("n", [64, 512])
def test_inverse_lower_reverse_matches_the_permuted_inverse(n):
    lower = torch.linalg.cholesky(_spd(n, seed=6))
    source = mx.array(lower.float().numpy())
    straight = np.array(inverse_lower(source))
    reversed_ = np.array(inverse_lower(source, reverse=True))
    np.testing.assert_array_equal(reversed_, straight[::-1, ::-1])


# ---------------------------------------------------------------------------
# The quantizer's inverse-Cholesky factor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [512, 1024])
def test_inverse_cholesky_factor_matches_float64(n):
    H = _spd(n, seed=2)
    actual = inverse_cholesky_factor(H.float().to("mps"))
    expected = _reference_factor(H)
    assert torch.equal(actual, torch.triu(actual))
    assert _rel(actual, expected) < 1e-6
    hosted = actual.cpu().double()
    inverse = hosted.T @ hosted
    assert _rel(inverse.numpy(), torch.linalg.inv(H).numpy()) < 1e-6


def test_inverse_cholesky_factor_pads_unaligned_width():
    n = 100
    H = _spd(n, seed=3)
    actual = inverse_cholesky_factor(H.float().to("mps"))
    assert actual.shape == (n, n)
    assert _rel(actual, _reference_factor(H)) < 1e-6


def test_inverse_cholesky_factor_matches_torch_mps_at_2048():
    """Large factor parity.

    The FP64 reference stops here on purpose: torch's float64 CPU Cholesky at
    2048 rows segfaults intermittently on this macOS/PyTorch pair, so the
    large-size check compares the two FP32 paths instead. The FP64 comparison
    above covers 512 and 1024.
    """

    n = 2048
    H = _spd(n, seed=4).float()
    torch_factor = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H.to("mps"))), upper=True
    )
    metal_factor = inverse_cholesky_factor(H.to("mps"))

    assert torch.equal(metal_factor, torch.triu(metal_factor))
    assert _rel(metal_factor, torch_factor) < 2e-6


def test_inverse_cholesky_factor_rejects_singular_input():
    a = torch.randn(256, 64)
    singular = (a @ a.T).float().to("mps")
    with pytest.raises(torch._C._LinAlgError):
        inverse_cholesky_factor(singular)


def test_inverse_factor_output_stays_on_metal(monkeypatch):
    """The MPS factor returns through DLPack instead of a host copy."""

    from gptqmodel_torch.linalg import _bridge

    def fail(*args, **kwargs):
        raise AssertionError("MPS inverse must not be copied through the host")

    monkeypatch.setattr(_bridge, "array_to_torch", fail)
    H = _spd(128).float().to("mps")

    factor = inverse_cholesky_factor(H)

    assert factor.device.type == "mps"


# ---------------------------------------------------------------------------
# Dispatch guard
# ---------------------------------------------------------------------------


def test_metal_factor_supported_gates(monkeypatch):
    configure_kernel(KernelConfig(metal_linalg=True))
    H = _spd(1024, seed=5).float()
    host = _spd(2048, seed=5).float()

    assert metal_factor_supported(H.to("mps")) is True
    assert metal_factor_supported(host) is True  # host Hessians are staged to MPS
    assert metal_factor_supported(H) is True  # at MIN_HOST_METAL_DIM and above
    assert metal_factor_supported(_spd(512, seed=5).float()) is False  # below MIN_HOST_METAL_DIM
    assert metal_factor_supported(_spd(512, seed=5).float().to("mps")) is False  # below MIN_METAL_DIM
    assert metal_factor_supported(H.double()) is False  # FP64 unsupported
    # The triangular inverse needs a BLOCK-aligned side length.
    assert metal_factor_supported(_spd(808, seed=5).float()) is False

    asymmetric = H.clone()
    asymmetric[0, 1] += 1e-3
    assert metal_factor_supported(asymmetric.to("mps")) is False
    asymmetric_host = host.clone()
    asymmetric_host[0, 1] += 1e-3
    assert metal_factor_supported(asymmetric_host) is False

    configure_kernel(KernelConfig(metal_linalg=False))
    assert metal_factor_supported(H.to("mps")) is False


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


def test_recover_damped_hessian_factor_matches_torch_sequence(monkeypatch):
    n = 1024
    H = (_spd(n, seed=6).float()).to("mps")

    configure_kernel(KernelConfig(metal_linalg=False))
    torch_factor, torch_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    configure_kernel(KernelConfig(metal_linalg=True))
    metal_factor, metal_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    assert metal_damp == torch_damp
    assert torch.equal(metal_factor, torch.triu(metal_factor))
    assert _rel(metal_factor, torch_factor) < 1e-6


def test_recover_damped_hessian_factor_stages_a_host_hessian(monkeypatch):
    """A CPU-resident Hessian takes the Metal path and stays on the host."""

    n = 2048
    H = _spd(n, seed=10).float()

    configure_kernel(KernelConfig(metal_linalg=False))
    torch_factor, torch_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    configure_kernel(KernelConfig(metal_linalg=True))
    assert metal_factor_supported(H) is True
    metal_factor, metal_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    assert metal_factor.device.type == "cpu"
    assert metal_damp == torch_damp
    assert torch.equal(metal_factor, torch.triu(metal_factor))
    assert _rel(metal_factor, torch_factor) < 1e-6


def test_moe_expert_width_takes_the_metal_path(monkeypatch):
    """A 768-wide host Hessian (Qwen3-MoE expert) must not fall back to LAPACK."""

    n = 768  # moe_intermediate_size for Qwen3-30B-A3B
    H = _spd(n, seed=12).float()
    assert metal_factor_supported(H) is True

    configure_kernel(KernelConfig(metal_linalg=False))
    torch_factor, torch_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    configure_kernel(KernelConfig(metal_linalg=True))
    metal_factor, metal_damp = recover_damped_hessian_factor(
        H.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )

    assert metal_factor.device.type == "cpu"
    assert metal_damp == torch_damp
    assert torch.equal(metal_factor, torch.triu(metal_factor))
    assert _rel(metal_factor, torch_factor) < 1e-6


def test_unaligned_host_hessian_stays_on_torch(monkeypatch):
    """The triangular inverse needs BLOCK alignment; the gate must refuse it."""

    configure_kernel(KernelConfig(metal_linalg=True))
    aligned = _spd(1024, seed=13).float()
    unaligned = _spd(808, seed=13).float()  # 808 % 32 != 0
    assert metal_factor_supported(aligned) is True
    assert metal_factor_supported(unaligned) is False

    factor, damp = recover_damped_hessian_factor(
        unaligned.clone(), damp_percent=0.01, damp_auto_increment=0.0, name="test"
    )
    assert factor is not None
    assert torch.equal(factor, torch.triu(factor))


def test_blockfloat_inverse_upper_factor_matches_the_torch_sequence(monkeypatch):
    """The Tenstorrent block-float solve uses the same Metal factor."""

    from gptqmodel.utils.tt_blockfloat_quant import _inverse_upper_factor

    H = _spd(2048, seed=11).float()

    configure_kernel(KernelConfig(metal_linalg=False))
    expected = _inverse_upper_factor(H)
    configure_kernel(KernelConfig(metal_linalg=True))
    assert metal_factor_supported(H) is True
    actual = _inverse_upper_factor(H)

    assert actual.device.type == "cpu"
    assert torch.equal(actual, torch.triu(actual))
    assert _rel(actual, expected) < 1e-6


def test_recover_damped_hessian_factor_keeps_the_retry_walk(monkeypatch):
    """A singular Hessian must land on the same damp value on both paths."""

    n = 256
    a = torch.randn(n, n // 4)
    singular = (a @ a.T).to("mps")

    configure_kernel(KernelConfig(metal_linalg=False))
    torch_factor, torch_damp = recover_damped_hessian_factor(
        singular.clone(), damp_percent=0.0, damp_auto_increment=0.01, name="test"
    )
    configure_kernel(KernelConfig(metal_linalg=True))
    metal_factor, metal_damp = recover_damped_hessian_factor(
        singular.clone(), damp_percent=0.0, damp_auto_increment=0.01, name="test"
    )

    assert (torch_factor is None) is (metal_factor is None)
    assert metal_damp == torch_damp
    if torch_factor is not None:
        assert _rel(metal_factor, torch_factor) < 1e-5


def test_nvfp4_damped_inverse_factor_matches_torch_sequence(monkeypatch):
    n = 1024
    H = _spd(n, seed=7).float().to("mps")

    configure_kernel(KernelConfig(metal_linalg=False))
    expected = _damped_inverse_factor(H, 0.01)
    configure_kernel(KernelConfig(metal_linalg=True))
    actual = _damped_inverse_factor(H, 0.01)

    assert torch.equal(actual, torch.triu(actual))
    assert _rel(actual, expected) < 1e-6


def test_vptq_inverse_hessian_cholesky_matches_torch_sequence(monkeypatch):
    n = 1024
    H = _spd(n, seed=8).float().to("mps")
    quantizer = SimpleNamespace(qcfg=SimpleNamespace(percdamp=0.01), name="test")

    configure_kernel(KernelConfig(metal_linalg=False))
    expected = VPTQ._inverse_hessian_cholesky(quantizer, H)
    configure_kernel(KernelConfig(metal_linalg=True))
    actual = VPTQ._inverse_hessian_cholesky(quantizer, H)

    assert torch.equal(actual, torch.triu(actual))
    assert _rel(actual, expected) < 1e-6
