# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Riemannian optimizer, cosine schedule and KL-Top loss checks."""

import math

import pytest
import torch

import gptqmodel.quantization.ost.optim as ost_optim
from gptqmodel.quantization.ost.optim import (
    OstOptimizer,
    cosine_learning_rate,
    project_stiefel,
    retract_qr,
)
from gptqmodel.quantization.ost.train import kl_top_loss


def _random_orthogonal(size):
    matrix, _ = torch.linalg.qr(torch.randn(size, size))
    return matrix


def test_project_stiefel_returns_a_tangent_matrix():
    torch.manual_seed(0)
    param = _random_orthogonal(16)
    gradient = torch.randn(16, 16)
    tangent = project_stiefel(gradient, param)
    product = param.transpose(0, 1) @ tangent
    assert torch.allclose(product + product.transpose(0, 1), torch.zeros_like(product), atol=1e-5)


def test_retract_qr_preserves_orthogonality():
    torch.manual_seed(0)
    param = _random_orthogonal(16)
    step = torch.randn(16, 16) * 0.01
    retracted = retract_qr(param, step)
    identity = torch.eye(16)
    assert torch.allclose(retracted.transpose(0, 1) @ retracted, identity, atol=1e-6)
    # Canonicalized signs keep the retraction close to the previous iterate.
    assert (retracted - param).abs().max().item() < 0.5


def test_cosine_learning_rate_endpoints():
    assert cosine_learning_rate(1.0, 0, 10) == pytest.approx(1.0)
    assert cosine_learning_rate(1.0, 9, 10) == pytest.approx(0.0, abs=1e-12)
    assert cosine_learning_rate(1.0, 4, 10) == pytest.approx(
        0.5 * (1.0 + math.cos(math.pi * 4 / 9))
    )
    assert cosine_learning_rate(1.0, 0, 1) == pytest.approx(1.0)


def test_ost_optimizer_updates_orthogonal_and_scaling_parameters():
    torch.manual_seed(0)
    rotation = torch.nn.Parameter(_random_orthogonal(16))
    scaling = torch.nn.Parameter(torch.ones(16))
    optimizer = OstOptimizer(
        [("r", rotation)],
        [("s", scaling)],
        rotation_learning_rate=0.02,
        scaling_learning_rate=0.002,
    )
    before = scaling.detach().clone()
    rotation.grad = torch.randn_like(rotation)
    scaling.grad = torch.randn_like(scaling)
    optimizer.step(10)

    identity = torch.eye(16)
    assert torch.allclose(rotation @ rotation.transpose(0, 1), identity, atol=1e-6)
    assert not torch.equal(scaling.detach(), before)
    assert optimizer.orthogonality_error() < 1e-6
    assert optimizer.step_index == 1

    optimizer.zero_grad()
    assert rotation.grad is None and scaling.grad is None


def test_zero_learning_rate_final_step_skips_retraction_and_parameter_updates(monkeypatch):
    torch.manual_seed(0)
    rotation = torch.nn.Parameter(_random_orthogonal(16))
    scaling = torch.nn.Parameter(torch.ones(16))
    optimizer = OstOptimizer(
        [("r", rotation)],
        [("s", scaling)],
        rotation_learning_rate=0.02,
        scaling_learning_rate=0.002,
    )
    for _ in range(2):
        rotation.grad = torch.randn_like(rotation)
        scaling.grad = torch.randn_like(scaling)
        optimizer.step(3)

    rotation_before = rotation.detach().clone()
    scaling_before = scaling.detach().clone()
    retract_calls = 0
    original_retract = ost_optim.retract_qr

    def counted_retract(*args, **kwargs):
        nonlocal retract_calls
        retract_calls += 1
        return original_retract(*args, **kwargs)

    monkeypatch.setattr(ost_optim, "retract_qr", counted_retract)
    rotation.grad = torch.randn_like(rotation)
    scaling.grad = torch.randn_like(scaling)
    optimizer.step(3)

    assert torch.equal(rotation.detach(), rotation_before)
    assert torch.equal(scaling.detach(), scaling_before)
    assert retract_calls == 0
    assert optimizer.step_index == 3


@pytest.mark.parametrize(
    ("rotation_lr", "scaling_lr", "rotation_changes", "scaling_changes"),
    [
        (0.0, 0.002, False, True),
        (0.02, 0.0, True, False),
    ],
)
def test_zero_learning_rate_skips_only_its_parameter_group(
    rotation_lr,
    scaling_lr,
    rotation_changes,
    scaling_changes,
):
    torch.manual_seed(0)
    rotation = torch.nn.Parameter(_random_orthogonal(16))
    scaling = torch.nn.Parameter(torch.ones(16))
    optimizer = OstOptimizer(
        [("r", rotation)],
        [("s", scaling)],
        rotation_learning_rate=rotation_lr,
        scaling_learning_rate=scaling_lr,
    )
    rotation_before = rotation.detach().clone()
    scaling_before = scaling.detach().clone()
    rotation.grad = torch.randn_like(rotation)
    scaling.grad = torch.randn_like(scaling)

    optimizer.step(1)

    assert torch.equal(rotation.detach(), rotation_before) != rotation_changes
    assert torch.equal(scaling.detach(), scaling_before) != scaling_changes


def test_rotation_adam_uses_a_manifold_norm_per_head():
    rotation = torch.nn.Parameter(torch.eye(2).repeat(2, 1, 1))
    rotation.grad = torch.tensor([[[0.0, -1.0], [1.0, 0.0]], [[0.0, 3.0], [-3.0, 0.0]]])
    learning_rate = 0.2
    optimizer = OstOptimizer(
        [("rotation", rotation)], [], rotation_learning_rate=learning_rate, scaling_learning_rate=0.1,
    )

    optimizer.step(1)

    # Each head starts at identity with a tangent gradient. Adam's corrected
    # first update has unit Frobenius norm, and QR normalizes the two columns.
    step = learning_rate / 2**0.5
    expected = torch.tensor([
        [[1.0, step], [-step, 1.0]],
        [[1.0, -step], [step, 1.0]],
    ]) / (1 + step**2)**0.5
    torch.testing.assert_close(rotation, expected, rtol=1e-6, atol=1e-6)


def test_ost_optimizer_clamps_scaling_away_from_zero():
    scaling = torch.nn.Parameter(torch.ones(4))
    optimizer = OstOptimizer(
        [],
        [("s", scaling)],
        rotation_learning_rate=0.02,
        scaling_learning_rate=100.0,
    )
    for _ in range(5):
        scaling.grad = -torch.ones_like(scaling)
        optimizer.step(10)
    assert scaling.min().item() >= 1e-3


def _manual_kl_top(student, teacher, mask, k):
    student = student.float().reshape(-1, student.shape[-1])[mask]
    teacher = teacher.float().reshape(-1, teacher.shape[-1])[mask]
    top_teacher, indices = teacher.topk(k, dim=-1, sorted=False)
    top_student = student.gather(-1, indices)
    expected = torch.nn.functional.kl_div(
        torch.log_softmax(top_student, dim=-1),
        torch.softmax(top_teacher, dim=-1),
        reduction="sum",
    ) / student.shape[0]
    return expected


def test_kl_top_loss_matches_the_manual_topk_kl():
    torch.manual_seed(0)
    student = torch.randn(2, 5, 32, requires_grad=True)
    reference = student.detach().clone().requires_grad_(True)
    teacher = torch.randn(2, 5, 32)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    actual = kl_top_loss(student, teacher, mask, top_k=8, chunk_size=3)
    expected = _manual_kl_top(reference, teacher, mask.reshape(-1), 8)
    assert torch.allclose(actual, expected, atol=1e-5)
    actual.backward()
    expected.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    torch.testing.assert_close(student.grad, reference.grad, atol=1e-5, rtol=1e-5)
    masked = ~mask.reshape(-1)
    assert torch.count_nonzero(student.grad.reshape(-1, 32)[masked]) == 0


@pytest.mark.parametrize(
    "mask",
    [
        None,
        torch.ones(2, 5, dtype=torch.bool),
        torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool),
    ],
    ids=["no-mask", "all-valid", "partial-mask"],
)
def test_kl_top_loss_does_not_retain_extra_full_vocab_student_copy(mask):
    torch.manual_seed(0)
    student = torch.randn(2, 5, 32, requires_grad=True)
    teacher = torch.randn(2, 5, 32)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = kl_top_loss(student, teacher, mask, top_k=8, chunk_size=3)

    input_storage = student.untyped_storage().data_ptr()
    extra_full_vocab = [
        tuple(tensor.shape)
        for tensor in saved
        if tensor.ndim > 0
        and tensor.shape[-1] == student.shape[-1]
        and tensor.untyped_storage().data_ptr() != input_storage
    ]
    assert not extra_full_vocab, f"retained full-vocabulary student copies: {extra_full_vocab}"
    loss.backward()
    assert student.grad is not None


def test_kl_top_loss_ignores_padding_only_batches():
    student = torch.randn(1, 2, 8, requires_grad=True)
    teacher = torch.randn(1, 2, 8)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    loss = kl_top_loss(student, teacher, mask, top_k=4)
    assert loss.item() == 0.0
    loss.backward()
    assert student.grad is not None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_kl_top_loss_fully_masked_ignores_overflowing_bf16_logits(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU runtime unavailable")

    sentinel = -torch.finfo(torch.bfloat16).max
    student = torch.full(
        (1, 2, 4),
        sentinel,
        dtype=torch.bfloat16,
        device=device,
        requires_grad=True,
    )
    teacher = torch.full_like(student.detach(), sentinel)
    mask = torch.zeros(1, 2, dtype=torch.bool, device=device)

    loss = kl_top_loss(student, teacher, mask, top_k=4)

    assert loss.dtype == torch.float32
    assert loss.item() == 0.0
    assert loss.grad_fn is not None
    loss.backward()
    assert student.grad is not None
    assert torch.equal(student.grad, torch.zeros_like(student))
