# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the ``gptqmodel_torch.linalg`` Metal kernel tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

requires_metal = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal linear algebra needs an MPS device"
)

#: The 25%-faster targets below were measured on an idle host. A loaded box
#: inflates both timing arms and can miss a target by 10-20%, so the perf
#: assertions allow this tolerance; the numbers in the PR and docs come from
#: ``scripts/bench_metal_linalg.py`` on an idle host. The product gate (Metal
#: must not be slower than torch) stays exact and is asserted separately.
SPEED_TOLERANCE = 0.75


def spd(n: int, *, seed: int = 0, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """A well-conditioned symmetric positive-definite ``n x n`` matrix."""

    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=generator, dtype=dtype)
    return a @ a.T + n * torch.eye(n, dtype=dtype)


def rel(actual, expected) -> float:
    """Relative Frobenius error between torch/MLX/NumPy operands."""

    actual = np.asarray(actual.detach().cpu() if torch.is_tensor(actual) else actual, np.float64)
    expected = np.asarray(expected.detach().cpu() if torch.is_tensor(expected) else expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def np_of(array) -> np.ndarray:
    """Materialise an MLX array as a NumPy array."""

    mx.eval(array)
    return np.array(array)


__all__ = ["SPEED_TOLERANCE", "mx", "np_of", "rel", "requires_metal", "spd"]
