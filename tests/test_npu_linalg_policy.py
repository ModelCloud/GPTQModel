# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Backend-selection tests for ``quantization.npu_linalg``.

The Apple ANE is not an ``npu`` device (Core ML is the only entry point), so
these run on hosts without torch-npu and pin the CPU/MLX fallback behavior.
"""

import types

import pytest
import torch

from gptqmodel.quantization.npu_linalg import (
    npu_cholesky,
    npu_inverse_cholesky_factor,
    npu_linalg_available,
)
from gptqmodel.utils.torch import HAS_NPU


@pytest.mark.skipif(HAS_NPU, reason="pins the no-NPU fallback path")
def test_npu_linalg_unavailable_without_torch_npu():
    assert npu_linalg_available() is False


def test_npu_linalg_available_false_when_probe_raises(monkeypatch):
    class Broken:
        def is_available(self):
            raise RuntimeError("driver missing")

    monkeypatch.setattr(torch, "npu", Broken(), raising=False)
    assert npu_linalg_available() is False


def test_npu_linalg_available_true_when_backend_reports_device(monkeypatch):
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(is_available=lambda: True), raising=False)
    assert npu_linalg_available() is True


def test_npu_cholesky_rejects_cpu_tensor():
    with pytest.raises(ValueError, match="only intended for NPU tensors"):
        npu_cholesky(torch.eye(8))


def test_npu_cholesky_rejects_non_square():
    with pytest.raises(ValueError, match="2D square matrix"):
        npu_cholesky(torch.zeros(4, 8))


def test_npu_inverse_cholesky_factor_rejects_cpu_tensor():
    with pytest.raises(ValueError, match="only intended for NPU tensors"):
        npu_inverse_cholesky_factor(torch.eye(8))
