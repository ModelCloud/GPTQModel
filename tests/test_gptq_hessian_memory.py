"""Numerical checks for Hessian inversion buffer reuse."""

import pytest
import torch

from gptqmodel.quantization import gptq as gptq_module
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.torch_linalg import cholesky_upper
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def _dispatched_factor(hessian):
    """Return the inverse-Cholesky factor through the same dispatched kernels.

    ``hessian_inverse`` selects native CUDA/HIP kernels when the host is
    supported. The reference must follow that dispatch; otherwise the
    comparison pins Torch's rounding instead of the buffer-reuse behaviour
    under test.
    """

    factor, info = linalg_dispatch("cholesky_ex", hessian, check_errors=False)
    if int(info.item()) != 0:
        raise torch._C._LinAlgError(f"cholesky_ex info={int(info.item())}")
    linalg_dispatch("cholesky_inverse", factor, out=factor)
    return cholesky_upper(factor)


def _linear_grid_oracle(hessian, damp_percent, damp_auto_increment):
    """Reference the former recovery loop without using the implementation under test."""

    damp = damp_percent
    while 0 < damp < 1:
        candidate = hessian.clone()
        candidate.diagonal().add_(damp * hessian.diagonal().mean())
        try:
            return _dispatched_factor(candidate), damp
        except torch._C._LinAlgError:
            damp += damp_auto_increment
    return None, 1.0


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("size", [3, 129, 512])
def test_hessian_inverse_reuses_buffer_with_exact_factor(device_type, size):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    device = torch.device(device_type)
    torch.manual_seed(733)
    matrix = torch.randn(size, size, device=device)
    hessian = matrix.T @ matrix + torch.eye(size, device=device) * size
    original = hessian.clone()
    config = QuantizeConfig(damp_percent=0.05)
    layer = torch.nn.Linear(size, 1, bias=False, device=device)
    task = GPTQ(layer, qcfg=config)

    factor, used_damp = task.hessian_inverse(hessian)
    reference_hessian = original.clone()
    reference_hessian.diagonal().add_(used_damp * original.diagonal().mean())
    reference = _dispatched_factor(reference_hessian)

    assert used_damp == config.damp_percent
    torch.testing.assert_close(factor, reference, rtol=0, atol=0)
    torch.testing.assert_close(hessian, original, rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_hessian_inverse_retry_preserves_original_matrix(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    device = torch.device(device_type)
    original = torch.tensor([[1.0, 1.4], [1.4, 1.0]], device=device)
    hessian = original.clone()
    config = QuantizeConfig(damp_percent=0.05, damp_auto_increment=0.25)
    task = GPTQ(torch.nn.Linear(2, 1, bias=False, device=device), qcfg=config)

    factor, used_damp = task.hessian_inverse(hessian)
    reference_hessian = original.clone()
    reference_hessian.diagonal().add_(used_damp * original.diagonal().mean())
    reference = _dispatched_factor(reference_hessian)

    assert used_damp == pytest.approx(0.55)
    torch.testing.assert_close(factor, reference, rtol=0, atol=0)
    torch.testing.assert_close(hessian, original, rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_hessian_inverse_binary_search_matches_default_linear_grid(device_type, monkeypatch):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    device = torch.device(device_type)
    original = torch.tensor([[1.0, 1.7], [1.7, 1.0]], device=device)
    config = QuantizeConfig(damp_percent=0.01, damp_auto_increment=0.0015)
    reference, reference_damp = _linear_grid_oracle(
        original,
        config.damp_percent,
        config.damp_auto_increment,
    )

    cholesky_attempts = 0
    real_dispatch = gptq_module.linalg_dispatch

    def counted_dispatch(name, *args, **kwargs):
        nonlocal cholesky_attempts
        if name == "cholesky_ex":
            cholesky_attempts += 1
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(gptq_module, "linalg_dispatch", counted_dispatch)
    hessian = original.clone()
    task = GPTQ(torch.nn.Linear(2, 1, bias=False, device=device), qcfg=config)

    factor, used_damp = task.hessian_inverse(hessian)

    assert used_damp == reference_damp
    # ``> 0`` guards the counter itself: a native dispatch that bypasses
    # ``torch.linalg.cholesky_ex`` must not turn the bound into a no-op.
    assert 0 < cholesky_attempts <= 12
    torch.testing.assert_close(factor, reference, rtol=0, atol=0)
    torch.testing.assert_close(hessian, original, rtol=0, atol=0)


def test_hessian_inverse_diagonal_floor_recovery_is_preserved():
    hessian = torch.tensor([[0.0, 0.01], [0.01, 0.0]])
    config = QuantizeConfig(damp_percent=0.05, damp_auto_increment=0.0)
    task = GPTQ(torch.nn.Linear(2, 1, bias=False), qcfg=config)

    factor, used_damp = task.hessian_inverse(hessian)

    assert factor is not None
    assert used_damp == config.damp_percent
    torch.testing.assert_close(
        hessian.diagonal(),
        torch.full((2,), 0.01),
        rtol=0,
        atol=1e-7,
    )


def test_hessian_inverse_compatible_search_preserves_quantized_output():
    hessian = torch.tensor([[1.0, 1.7], [1.7, 1.0]])
    weight = torch.tensor(
        [
            [-0.81, 0.37],
            [0.22, 0.93],
            [-0.44, 0.61],
        ]
    )

    def make_task():
        config = QuantizeConfig(
            bits=4,
            group_size=2,
            damp_percent=0.01,
            damp_auto_increment=0.0015,
        )
        layer = torch.nn.Linear(2, 3, bias=False)
        layer.weight.data.copy_(weight)
        task = GPTQ(layer, qcfg=config)
        task.quantizer.configure(perchannel=True)
        task.H = hessian.clone()
        task.nsamples = 1
        return task

    reference_task = make_task()
    reference_task.hessian_inverse = lambda matrix: _linear_grid_oracle(
        matrix,
        reference_task.qcfg.damp_percent,
        reference_task.qcfg.damp_auto_increment,
    )
    reference = reference_task.quantize(blocksize=2)

    actual = make_task().quantize(blocksize=2)

    for actual_tensor, reference_tensor in zip(actual[:4], reference[:4]):
        torch.testing.assert_close(actual_tensor, reference_tensor, rtol=0, atol=0)
    assert actual[6] == reference[6]


def test_hessian_inverse_inverse_step_failure_is_a_candidate_failure():
    """A factor that passes Cholesky but cannot be inverted must not abort recovery."""

    hessian = torch.diag(torch.tensor([1e38, 1e-38]))
    config = QuantizeConfig(damp_percent=0.01, damp_auto_increment=0.25)
    reference, reference_damp = _linear_grid_oracle(
        hessian,
        config.damp_percent,
        config.damp_auto_increment,
    )
    # The legacy walk gives up on this Hessian instead of returning a factor.
    assert reference is None

    task = GPTQ(torch.nn.Linear(2, 1, bias=False), qcfg=config)
    factor, used_damp = task.hessian_inverse(hessian)

    assert factor is None
    assert used_damp == reference_damp


def test_hessian_inverse_walks_grid_when_selected_factor_fails_inversion(monkeypatch):
    """The legacy walk continues past a factorization whose inverse step fails."""

    hessian = torch.tensor([[1.0, 1.7], [1.7, 1.0]])
    config = QuantizeConfig(damp_percent=0.01, damp_auto_increment=0.0015)
    real_cholesky = torch.linalg.cholesky
    injected_failures = 2
    state = {"remaining": injected_failures}

    def flaky_cholesky(matrix, upper=False, **kwargs):
        if upper and state["remaining"] > 0:
            state["remaining"] -= 1
            raise torch._C._LinAlgError("injected inverse failure")
        return real_cholesky(matrix, upper=upper, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky", flaky_cholesky)
    task = GPTQ(torch.nn.Linear(2, 1, bias=False), qcfg=config)
    factor, used_damp = task.hessian_inverse(hessian)
    monkeypatch.setattr(torch.linalg, "cholesky", real_cholesky)

    # Independent legacy walk with the same injected inverse failures.
    expected = None
    expected_damp = 1.0
    remaining = injected_failures
    damp = config.damp_percent
    while 0 < damp < 1:
        candidate = hessian.clone()
        candidate.diagonal().add_(damp * hessian.diagonal().mean())
        try:
            chol = real_cholesky(candidate)
            if remaining > 0:
                remaining -= 1
                raise torch._C._LinAlgError("injected inverse failure")
            torch.cholesky_inverse(chol, out=chol)
            expected = real_cholesky(chol, upper=True)
            expected_damp = damp
            break
        except torch._C._LinAlgError:
            damp += config.damp_auto_increment

    assert state["remaining"] == 0
    assert expected is not None
    assert used_damp == expected_damp
    torch.testing.assert_close(factor, expected, rtol=0, atol=0)
