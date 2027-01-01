# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""G2PTQ solver transient scratch bounds and oracle parity."""

from __future__ import annotations

import weakref
from copy import deepcopy

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.g2ptq_processor import G2PTQProcessor, _fresh_value
from gptqmodel.quantization.config import G2PTQConfig, QuantizeConfig
from gptqmodel.quantization.g2ptq import (
    G2PTQ,
    g2ptq_compensate,
    trust_region_beta,
)
from tests.memory_measurement import measure_peak_memory


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=(), ignore_ptrs=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self._ignore.update(ignore_ptrs)

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure(fn, inputs=(), ignore_ptrs=()):
    probe = _LiveBytesProbe(ignore=inputs, ignore_ptrs=ignore_ptrs)
    with probe:
        output = fn()
    return output, probe.peak


def _dense_trust_region_beta(weight, gradient, fake_quantized, factor, alpha):
    """Independent dense FP64 reference for Eq. 13/14 and Eq. 56."""

    inverse = factor.transpose(1, 2) @ factor
    ghinv = gradient @ inverse
    diag = inverse.diagonal(dim1=-2, dim2=-1).unsqueeze(1)
    tiny = torch.finfo(diag.dtype).tiny
    safe = torch.where(diag.abs() > tiny, diag, torch.ones_like(diag))
    error = fake_quantized - weight
    loss = ((error * ghinv + 0.5 * error.square()) / safe).abs()
    loss = torch.where(diag.abs() > tiny, loss, torch.zeros_like(loss))
    curvature = (gradient * ghinv).sum(dim=-1, keepdim=True) - (ghinv.square() / safe)
    curvature = torch.where(diag.abs() > tiny, curvature, torch.zeros_like(curvature))
    budget = 2.0 * alpha * loss
    denominator = curvature.clamp_min(budget).clamp_min(tiny)
    fraction = budget / denominator
    beta = fraction / (1.0 + torch.sqrt(1.0 - fraction))
    return beta.mean(dim=-1, keepdim=True)


def _fake_quantize(weight: torch.Tensor, levels: int = 15) -> torch.Tensor:
    scale = weight.abs().amax().clamp_min(1e-8) / levels
    return (weight / scale).round().clamp(-levels, levels) * scale


def _brute_force_columns(weight, hessian, gradient, beta, levels=15):
    """Eq. 16 evaluated per column with an explicit Schur complement."""

    work = weight.clone()
    q = torch.zeros_like(weight)
    for column in range(weight.shape[-1]):
        w = work[:, :, column]
        quantized = _fake_quantize(w, levels)
        q[:, :, column] = quantized
        sub = torch.linalg.inv(hessian[:, column:, column:])
        diagonal = sub[:, 0, 0].unsqueeze(-1)
        row = sub[:, 0, :].unsqueeze(1)
        f = torch.bmm(gradient[:, :, column:], sub)
        delta = ((quantized - w) / diagonal).unsqueeze(-1) * row
        delta = delta + beta * (f[:, :, 0:1] / diagonal.unsqueeze(-1) * row - f)
        work[:, :, column:] += delta
    return q, work


@pytest.mark.parametrize("device", DEVICES)
def test_trust_region_beta_scratch_bound_and_oracle(device):
    torch.manual_seed(0)
    groups, rows, columns = 2, 128, 1024
    weight = torch.randn((groups, rows, columns), device=device)
    gradient = torch.randn((groups, rows, columns), device=device) * 1e-3
    fake = weight.clone()
    factor = torch.randn((groups, columns, columns), device=device) * 1e-2
    factor += torch.eye(columns, device=device).expand(groups, -1, -1) * 0.1

    _, peak = _measure(
        lambda: trust_region_beta(
            weight,
            gradient=gradient,
            fake_quantized=fake,
            alpha=0.01,
            factor=factor,
        ),
        (weight, gradient, fake, factor),
    )
    assert peak <= 8 * _MIB

    # Independent dense FP64 oracle on a small shape, including a dead column.
    small_groups, small_rows, small_columns = 2, 7, 11
    torch.manual_seed(5)
    base = torch.randn(
        (small_groups, small_columns, small_columns),
        dtype=torch.float64,
        device=device,
    )
    small_factor = torch.triu(base * 0.05 + torch.eye(small_columns, dtype=torch.float64, device=device))
    small_weight = torch.randn(
        (small_groups, small_rows, small_columns),
        dtype=torch.float64,
        device=device,
    )
    small_gradient = torch.randn_like(small_weight) * 1e-3
    small_fake = small_weight + torch.randn_like(small_weight) * 0.1
    expected = _dense_trust_region_beta(
        small_weight.cpu(),
        small_gradient.cpu(),
        small_fake.cpu(),
        small_factor.cpu(),
        alpha=0.3,
    )
    actual = trust_region_beta(
        small_weight,
        gradient=small_gradient,
        fake_quantized=small_fake,
        alpha=0.3,
        factor=small_factor,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_g2ptq_compensate_scratch_bound_and_oracle(device):
    torch.manual_seed(1)
    groups, rows, columns = 4, 512, 512
    weight = torch.randn((groups, rows, columns), device=device)
    gradient = torch.randn((groups, rows, columns), device=device) * 1e-3
    beta = torch.rand((groups, rows, 1), device=device)
    factor = torch.randn((groups, columns, columns), device=device) * 1e-2
    factor += torch.eye(columns, device=device).expand(groups, -1, -1) * 0.1

    _, peak = _measure(
        lambda: g2ptq_compensate(
            weight,
            factor,
            gradient,
            beta,
            lambda column: weight[:, :, column],
            blocksize=64,
        ),
        (weight, factor, gradient, beta),
    )
    assert peak <= 22 * _MIB

    # Independent Eq. 15/16 oracle on a small shape with mixed zero beta rows.
    torch.manual_seed(6)
    small_groups, small_rows, small_columns = 3, 5, 11
    small_weight = torch.randn(
        (small_groups, small_rows, small_columns),
        dtype=torch.float64,
        device=device,
    )
    hessian_base = torch.randn(
        (small_groups, small_columns, small_columns),
        dtype=torch.float64,
        device=device,
    )
    hessian = hessian_base @ hessian_base.transpose(1, 2) + 0.5 * torch.eye(
        small_columns, dtype=torch.float64, device=device
    )
    inverse = torch.linalg.inv(hessian)
    small_factor = torch.linalg.cholesky(inverse, upper=True)
    small_gradient = torch.randn_like(small_weight) * 1e-2
    small_beta = torch.rand(
        (small_groups, small_rows, 1),
        dtype=torch.float64,
        device=device,
    )
    small_beta[0, 0, 0] = 0.0

    expected_q, _ = _brute_force_columns(small_weight, hessian, small_gradient, small_beta)
    work = small_weight.clone()

    def quantize_column(column):
        return _fake_quantize(work[:, :, column])

    actual_q, actual_error = g2ptq_compensate(
        work,
        small_factor,
        small_gradient,
        small_beta,
        quantize_column,
        blocksize=3,
    )
    torch.testing.assert_close(actual_q, expected_q, rtol=1e-9, atol=1e-9)
    assert actual_error.shape == small_weight.shape

    # The internal solver path drops the full error and loss planes without
    # changing the quantized weights or the accumulated loss value.
    work_reduced = small_weight.clone()
    full_loss = torch.empty_like(work_reduced)
    scalar_loss = torch.zeros((), dtype=work_reduced.dtype, device=device)

    def quantize_reduced(column):
        return _fake_quantize(work_reduced[:, :, column])

    q_reduced, error_reduced = g2ptq_compensate(
        work_reduced,
        small_factor,
        small_gradient,
        small_beta,
        quantize_reduced,
        blocksize=3,
        loss_terms=scalar_loss,
        return_error=False,
    )
    assert error_reduced is None
    torch.testing.assert_close(q_reduced, actual_q, rtol=0, atol=0)
    torch.testing.assert_close(work_reduced, work, rtol=0, atol=0)

    work_full = small_weight.clone()

    def quantize_full(column):
        return _fake_quantize(work_full[:, :, column])

    q_full, _ = g2ptq_compensate(
        work_full,
        small_factor,
        small_gradient,
        small_beta,
        quantize_full,
        blocksize=3,
        loss_terms=full_loss,
    )
    torch.testing.assert_close(q_full, q_reduced, rtol=0, atol=0)
    torch.testing.assert_close(
        scalar_loss.cpu(),
        full_loss.sum().cpu(),
        rtol=1e-10,
        atol=1e-12,
    )


def _build_solver(device, ordering):
    groups, rows_per_group, columns = 4, 64, 512
    torch.manual_seed(1)
    module = nn.Linear(columns, groups * rows_per_group, bias=False, device=device)
    options = {}
    if ordering == "desc_act":
        options["desc_act"] = True
    elif ordering == "act_group_aware":
        options["desc_act"] = False
        options["act_group_aware"] = True
    else:
        options["desc_act"] = False
        options["act_group_aware"] = False
    qcfg = QuantizeConfig(
        bits=4,
        group_size=64,
        damp_percent=0.01,
        g2ptq=G2PTQConfig(num_groups=groups, alpha_mse=0.01),
        **options,
    )
    task = G2PTQ(module, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    basis = torch.randn((groups, columns, columns), device=device) / columns**0.5
    hessian = (basis @ basis.transpose(1, 2) + 0.5 * torch.eye(columns, device=device)).float()
    gradient = torch.randn((groups * rows_per_group, columns), device=device) * 1e-3
    activations = torch.randn((64, columns), device=device)
    task.add_batch(activations, None)
    task.set_block_statistics(
        group_hessians=hessian,
        weight_gradient=gradient,
        activation_square=torch.ones(columns, device=device),
        trust_alpha=0.01,
    )
    return task


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ordering", ["natural", "desc_act", "act_group_aware"])
def test_g2ptq_solver_bounded_scratch(device, ordering):
    if device == "cuda":
        def setup():
            task = _build_solver(device, ordering)
            return lambda: task.quantize(blocksize=32)

        report = measure_peak_memory(
            setup=setup,
            baseline_matmul_shapes=[
                ((64, 512), (512, 512), torch.float32),
                ((512, 512), (512, 512), torch.float32),
            ],
            device=device,
        )
        report.assert_within(4 * _MIB, label=f"G2PTQ solver {ordering}")
    else:
        task = _build_solver(device, ordering)
        ignore_ptrs = {
            tensor.untyped_storage().data_ptr()
            for tensor in (
                task.group_hessians,
                task.weight_gradient,
                task.activation_square,
                task.module.weight,
            )
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        _, peak = _measure(lambda: task.quantize(blocksize=32), ignore_ptrs=ignore_ptrs)
        assert peak <= 12 * _MIB


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ordering", ["natural", "desc_act", "act_group_aware"])
def test_g2ptq_solver_is_deterministic(device, ordering):
    task = _build_solver(device, ordering)
    first = task.quantize(blocksize=32)
    second_task = _build_solver(device, ordering)
    second = second_task.quantize(blocksize=32)
    for first_value, second_value in zip(first[:4], second[:4]):
        assert torch.equal(first_value, second_value)
    assert first[5] == second[5]


def test_g2ptq_solver_preserves_a_caller_held_hessian():
    torch.manual_seed(2)
    device = torch.device("cpu")
    module = nn.Linear(8, 4, bias=False, device=device)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=4,
        damp_percent=0.01,
        g2ptq=G2PTQConfig(num_groups=2, alpha_mse=0.01),
        desc_act=False,
        act_group_aware=False,
    )
    task = G2PTQ(module, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    hessian = torch.eye(8, device=device).repeat(2, 1, 1) * 2.0
    hessian[0, 0, 0] = 3.0
    original = hessian.clone()
    task.add_batch(torch.randn(16, 8, device=device), None)
    task.set_block_statistics(
        group_hessians=hessian,
        weight_gradient=torch.randn(4, 8, device=device) * 1e-2,
        activation_square=torch.ones(8, device=device),
    )
    task.quantize(blocksize=4)
    assert torch.equal(hessian, original)


# ---------------------------------------------------------------------------
# Processor replay scratch bounds.  These pin the row-tiled statistics and
# the no-copy paths that replace full FP32 activation, saliency and parameter
# clones in the block refresh.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_g2ptq_processor_statistics_scratch_is_bounded(device):
    torch.manual_seed(7)
    rows, columns = 4096, 2048
    activation = torch.randn((rows, columns), device=device, dtype=torch.float16)
    gradient = torch.randn((rows, columns), device=device, dtype=torch.float16)

    (module_rows, saliency), rows_peak = _measure(
        lambda: G2PTQProcessor._module_rows(activation, gradient),
        inputs=(activation, gradient),
    )
    assert rows_peak < 48 * _MIB, f"{device} module rows peak {rows_peak / _MIB:.2f} MiB"

    # Independent FP32 reference for the widened square.
    expected_saliency = gradient.float().square()
    torch.testing.assert_close(saliency, expected_saliency, rtol=0, atol=0)

    _, energy_peak = _measure(
        lambda: G2PTQProcessor._activation_square(module_rows),
        inputs=(activation, gradient, module_rows, saliency),
    )
    assert energy_peak < 24 * _MIB, f"{device} activation square peak {energy_peak / _MIB:.2f} MiB"

    hessian, hessian_peak = _measure(
        lambda: G2PTQProcessor._accumulate_grouped_hessian(
            None, module_rows, saliency, num_groups=4
        ),
        inputs=(activation, gradient, module_rows, saliency),
    )
    assert hessian.shape == (4, columns, columns)
    assert hessian_peak < 112 * _MIB, f"{device} grouped hessian peak {hessian_peak / _MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_g2ptq_chunked_statistics_match_fp64_oracle(device, monkeypatch):
    monkeypatch.setattr(
        "gptqmodel.looper.g2ptq_processor._G2PTQ_PROCESS_TILE_ELEMENTS", 1024, raising=True
    )
    generator = torch.Generator().manual_seed(19)
    rows, columns, channels, groups = 137, 17, 12, 3
    activation = torch.randn((rows, columns), generator=generator).to(device)
    gradient = torch.randn((rows, channels), generator=generator).to(device)
    gradient[0, :] = 0.0  # one all-zero saliency row

    rows_view, saliency = G2PTQProcessor._module_rows(activation, gradient)
    actual = G2PTQProcessor._accumulate_grouped_hessian(
        None, rows_view, saliency, num_groups=groups
    )
    a64 = rows_view.double()
    s64 = saliency.double()
    per_group = channels // groups
    expected = torch.stack(
        [
            torch.einsum(
                "i,ij,ik->jk",
                s64[:, group * per_group:(group + 1) * per_group].mean(dim=1),
                a64,
                a64,
            )
            for group in range(groups)
        ]
    )
    torch.testing.assert_close(
        actual.double(), expected, rtol=1e-5, atol=1e-5 * float(a64.square().sum())
    )

    actual_energy = G2PTQProcessor._activation_square(rows_view)
    expected_energy = a64.square().sum(dim=0)
    torch.testing.assert_close(actual_energy.double(), expected_energy, rtol=1e-5, atol=1e-5)

    # Control boundaries: no rows and an all-zero saliency input.
    empty = torch.empty((0, columns), device=device)
    assert torch.equal(
        G2PTQProcessor._activation_square(empty), torch.zeros(columns, device=device)
    )
    zero_hessian = G2PTQProcessor._accumulate_grouped_hessian(
        None,
        torch.zeros((4, columns), device=device),
        torch.zeros((4, channels), device=device),
        num_groups=groups,
    )
    assert not torch.count_nonzero(zero_hessian)


@pytest.mark.parametrize("device", DEVICES)
def test_g2ptq_differentiable_block_reuses_frozen_parameter_storage(device):
    layer = nn.Sequential(
        nn.Linear(1024, 1024, bias=False, device=device),
        nn.GELU(),
        nn.Linear(1024, 512, bias=False, device=device),
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.requires_grad_(False)
    owned = deepcopy(layer)
    owned_ptrs = [
        parameter.untyped_storage().data_ptr() for parameter in owned.parameters()
    ]

    snapshot, peak = _measure(
        lambda: G2PTQProcessor._differentiable_block(owned, layer=layer),
        inputs=tuple(owned.parameters()),
    )
    assert snapshot is owned
    assert peak < 1 * _MIB, f"{device} differentiable block cloned {peak / _MIB:.2f} MiB"
    assert all(parameter.requires_grad for parameter in snapshot.parameters())
    # Non-inference frozen leaves are reused, not rebuilt as fresh storage.
    for original, rebuilt in zip(layer.parameters(), snapshot.parameters(), strict=True):
        assert rebuilt.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
        assert not original.requires_grad
    assert [
        parameter.untyped_storage().data_ptr() for parameter in snapshot.parameters()
    ] == owned_ptrs
    snapshot(torch.randn((4, 1024), device=device)).square().sum().backward()
    assert all(parameter.grad is not None for parameter in snapshot.parameters())


@pytest.mark.parametrize("device", DEVICES)
def test_g2ptq_fresh_value_reuses_ordinary_tensors_and_copies_inference_tensors(device):
    ordinary = torch.randn((128, 128), device=device)
    reused = _fresh_value(ordinary)
    assert reused.untyped_storage().data_ptr() == ordinary.untyped_storage().data_ptr()
    assert not reused.is_inference()

    with torch.inference_mode():
        inference = torch.randn((128, 128), device=device)
    copied = _fresh_value(inference)
    assert copied.untyped_storage().data_ptr() != inference.untyped_storage().data_ptr()
    assert not copied.is_inference()
    torch.testing.assert_close(copied, inference, rtol=0, atol=0)
