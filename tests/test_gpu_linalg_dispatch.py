# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_dispatch
from gptqmodel_torch.linalg._gpu_bridge import KernelBuildError, supported_device


def test_dispatch_ignores_cpu_and_preserves_autograd(monkeypatch):
    matrix = torch.eye(2, requires_grad=True)
    assert not supported_device(matrix)

    def unexpected_import(_name):
        pytest.fail("The GPU implementation was looked up during autograd")

    monkeypatch.setattr(_gpu_dispatch, "supported_device", lambda _matrix, *, kernel: True)
    monkeypatch.setattr(_gpu_dispatch, "_implementation", unexpected_import)
    factor = _gpu_dispatch.linalg_dispatch("cholesky", matrix, upper=True)
    factor.sum().backward()
    assert matrix.grad is not None


@pytest.mark.parametrize("mode", ["unsupported", "build_failure", "native", "numerical_error"])
def test_dispatch_fallback_and_numerical_errors(monkeypatch, mode):
    matrix = torch.eye(2)
    native_result = torch.full((2, 2), 7.0)

    def kernel(operand, *, upper):
        assert operand is matrix and upper
        if mode == "build_failure":
            raise KernelBuildError("compiler unavailable")
        if mode == "numerical_error":
            raise torch.linalg.LinAlgError("not positive-definite")
        assert mode == "native"
        return native_result

    def supported(operand, *, upper):
        assert operand is matrix and upper
        return mode != "unsupported"

    monkeypatch.setattr(_gpu_dispatch, "supported_device", lambda _matrix, *, kernel: True)
    monkeypatch.setattr(_gpu_dispatch, "_implementation", lambda _name: (kernel, supported))
    if mode == "numerical_error":
        with pytest.raises(torch.linalg.LinAlgError):
            _gpu_dispatch.linalg_dispatch("cholesky", matrix, upper=True)
        return
    result = _gpu_dispatch.linalg_dispatch("cholesky", matrix, upper=True)
    if mode == "native":
        assert result is native_result
    else:
        torch.testing.assert_close(result, matrix)


def test_svd_retries_with_torch_when_jacobi_cannot_converge(monkeypatch):
    matrix = torch.eye(3)

    def jacobi(*args, **kwargs):
        raise torch.linalg.LinAlgError("Jacobi iteration limit")

    monkeypatch.setattr(_gpu_dispatch, "supported_device", lambda _matrix, *, kernel: True)
    monkeypatch.setattr(_gpu_dispatch, "_implementation", lambda _name: (jacobi, lambda _matrix: True))
    result = _gpu_dispatch.linalg_dispatch("svd", matrix)
    torch.testing.assert_close(result.S, torch.ones(3))


def test_vector_norm_preserves_torch_input_keyword():
    x = torch.tensor([[3., 4.], [5., 12.]])
    actual = _gpu_dispatch.linalg_dispatch("vector_norm", input=x, dim=1, keepdim=True)
    torch.testing.assert_close(actual, torch.linalg.vector_norm(input=x, dim=1, keepdim=True))
