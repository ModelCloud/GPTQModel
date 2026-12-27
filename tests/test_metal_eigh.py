# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tests for the JIT Metal symmetric eigensolver.

The kernel is currently an opt-out: no measured shape beats
``torch.linalg.eigh``, so the predicate must stay false and the public op must
raise.  The parity/immutability/speed cases remain in place and activate
automatically once a shape is added to ``SUPPORTED_DIMS``.
"""

import pytest
import torch

from gptqmodel_torch.linalg.eigh import SUPPORTED_DIMS, eigh, eigh_supported
from tests.metal_linalg_helpers import requires_metal


SHAPES = (64, 128, 192, 256)


def _symmetric(n: int, device: str = "mps") -> torch.Tensor:
    generator = torch.Generator().manual_seed(n)
    a = torch.randn(n, n, generator=generator).to(device)
    return a @ a.T + n * torch.eye(n, device=device)


@requires_metal
def test_eigh_supported_is_opt_out():
    """No shape may be advertised until it clears the 1.0x speed gate."""

    assert SUPPORTED_DIMS == frozenset()
    for n in SHAPES:
        assert eigh_supported(_symmetric(n)) is False


@requires_metal
def test_eigh_rejects_unsupported_shapes():
    matrix = _symmetric(128)
    before = matrix.clone()
    with pytest.raises(ValueError):
        eigh(matrix)
    # The rejection path must not touch the input either.
    assert torch.equal(matrix, before)


@pytest.mark.parametrize("n", SHAPES)
@requires_metal
def test_eigh_parity_when_supported(n):
    matrix = _symmetric(n)
    if not eigh_supported(matrix):
        pytest.skip("shape is outside the measured winning envelope")

    values, vectors = eigh(matrix)
    oracle = matrix.cpu().double()
    expected_values, expected_vectors = torch.linalg.eigh(oracle)

    values64 = values.cpu().double()
    residual = torch.linalg.norm(oracle @ vectors.cpu().double() - vectors.cpu().double() * values64)
    scale = torch.linalg.norm(oracle)
    assert residual / scale < 1e-4
    assert torch.linalg.norm(vectors.cpu().double().T @ vectors.cpu().double() - torch.eye(n)) < 1e-4
    assert torch.all(values[1:] >= values[:-1])
    assert torch.linalg.norm(values64 - expected_values) / torch.linalg.norm(expected_values) < 1e-4
    # Eigenvectors are determined only up to sign; compare the projectors.
    p_actual = vectors.cpu().double() @ vectors.cpu().double().T
    p_expect = expected_vectors @ expected_vectors.T
    assert torch.linalg.norm(p_actual - p_expect) < 1e-4


@requires_metal
def test_eigh_does_not_mutate_input_when_supported():
    n = min(SHAPES)
    matrix = _symmetric(n)
    if not eigh_supported(matrix):
        pytest.skip("shape is outside the measured winning envelope")
    before = matrix.clone()
    eigh(matrix)
    assert torch.equal(matrix, before)


@requires_metal
def test_eigh_speed_gate_when_supported():
    """Best-of-N gate: any advertised shape must beat torch's path."""

    tested = 0
    for n in SHAPES:
        matrix = _symmetric(n)
        if not eigh_supported(matrix):
            continue
        tested += 1
        torch.mps.synchronize()
        for _ in range(3):
            torch.linalg.eigh(matrix)
            eigh(matrix)
        torch.mps.synchronize()

        def best(call):
            timings = []
            for _ in range(5):
                start = torch.mps.Event(enable_timing=True)
                end = torch.mps.Event(enable_timing=True)
                start.record()
                call()
                end.record()
                torch.mps.synchronize()
                timings.append(start.elapsed_time(end))
            return min(timings)

        torch_ms = best(lambda: torch.linalg.eigh(matrix))
        metal_ms = best(lambda: eigh(matrix))
        assert metal_ms <= torch_ms, f"{n}x{n}: Metal {metal_ms:.3f} ms vs torch {torch_ms:.3f} ms"
    if tested == 0:
        pytest.skip("opt-out: no shape clears the speed gate")
    assert tested > 0
