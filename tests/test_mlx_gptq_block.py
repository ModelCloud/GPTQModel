# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The row-parallel Metal GPTQ block must reproduce the eager column loop.

Accuracy is the contract: the kernel is only usable if it produces the same
codes, the same propagated weights and the same ``avg_loss`` as the torch loop
it replaces.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn


mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="the block kernel needs Metal"
)

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.mlx_gptq_block import (
    block_update_available,
    gptq_block_update_mlx,
)
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


@pytest.fixture(autouse=True)
def _fresh_kernel_policy():
    configure_kernel(None)
    try:
        yield
    finally:
        configure_kernel(None)


def _eager_block(weight, hinv, scale, zero, maxq, start, stop):
    """The eager in-block column loop, lifted from ``_quantize_impl``."""

    block = weight.clone()
    quantized = torch.zeros_like(block)
    raw = torch.zeros_like(block)
    scaled = torch.zeros_like(block)
    for i in range(start, stop):
        w = block[:, i]
        q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
        q = scale * (q - zero)
        quantized[:, i] = q
        delta = raw[:, i]
        torch.sub(w, q, out=delta)
        scaled[:, i] = delta
        scaled[:, i].div_(hinv[i, i])
        block[:, i:] -= scaled[:, i].unsqueeze(1) * hinv[i, i:]
    # The loss term the eager loop builds, in the eager loop's order.
    losses = raw.square() / hinv.diagonal().square().unsqueeze(0)
    losses.div_(2)
    return quantized, block, losses, scaled


def _spd(size, seed=0):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(1024, size, generator=generator)
    hessian = (a.T @ a).float().to("mps")
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean())
    return hessian


@pytest.mark.parametrize(("block", "bits"), ((128, 4), (64, 3), (256, 8), (128, 2)))
@pytest.mark.parametrize("segment", (False, True))
def test_block_kernel_matches_the_eager_loop(block, bits, segment):
    torch.manual_seed(0)
    rows = 300
    weight = (torch.randn(rows, block) * 0.02).to("mps")
    hinv = _spd(block)
    maxq = 2**bits - 1
    scale = (weight.abs().amax(dim=1) / maxq).clamp_min(torch.finfo(torch.float32).tiny)
    zero = torch.full_like(scale, float(1 << (bits - 1)))
    start, stop = (block // 2, block) if segment else (0, block)

    quantized, updated, losses, scaled, _pre = gptq_block_update_mlx(
        weight, hinv, scale, zero, start=start, stop=stop, maxq=maxq
    )
    eager_q, eager_w, eager_losses, eager_scaled = _eager_block(
        weight.cpu(), hinv.cpu(), scale.cpu(), zero.cpu(), maxq, start, stop
    )

    # Only the segment columns are written; the kernel leaves the rest of the
    # output buffers untouched, exactly like the eager loop.
    assert torch.equal(quantized[:, start:stop].cpu(), eager_q[:, start:stop])
    assert torch.equal(losses[:, start:stop].cpu(), eager_losses[:, start:stop])
    assert torch.equal(scaled[:, start:stop].cpu(), eager_scaled[:, start:stop])
    assert torch.equal(updated.cpu(), eager_w)


def _solve(size, *, bits, group, block, disable, desc_act=False):
    configure_kernel(KernelConfig(mlx_gptq_block=not disable))
    torch.manual_seed(0)
    device = torch.device("mps")
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device=device).eval()
    layer.weight.data.copy_(
        torch.randn(
            size, size, dtype=torch.float16, generator=torch.Generator().manual_seed(1)
        )
    )
    x = torch.randn(
        32, size, dtype=torch.float16, generator=torch.Generator().manual_seed(2)
    ).to(device)
    x[:, 0] *= 30.0
    solver = GPTQ(
        layer, qcfg=QuantizeConfig(bits=bits, group_size=group, desc_act=desc_act)
    )
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    weight, _scale, _zero, _g_idx, _elapsed, avg_loss, *_ = solver.quantize(
        blocksize=block
    )
    return weight.clone(), avg_loss


@pytest.mark.parametrize(
    ("bits", "group", "block", "desc_act"),
    (
        (4, 128, 128, False),
        (4, 64, 128, False),
        (4, 256, 128, False),
        (4, 128, 64, False),
        (3, 128, 128, False),
        (2, 128, 128, False),
        (8, 128, 128, False),
        (4, 128, 128, True),
    ),
)
def test_layer_is_bit_identical_without_the_kernel(bits, group, block, desc_act):
    eager = _solve(512, bits=bits, group=group, block=block, disable=True, desc_act=desc_act)
    metal = _solve(
        512, bits=bits, group=group, block=block, disable=False, desc_act=desc_act
    )

    assert torch.equal(metal[0], eager[0])
    assert metal[1] == eager[1]


def test_ungrouped_layers_stay_on_the_eager_path():
    configure_kernel(KernelConfig(mlx_gptq_block=True))
    solver = GPTQ(
        nn.Linear(64, 32, bias=False), qcfg=QuantizeConfig(bits=4, group_size=-1)
    )
    solver.quantizer.configure(perchannel=True)
    weight = torch.randn(32, 64)
    assert solver._mlx_block_update_supported(weight, torch.eye(64), 128) is False


def test_halving_after_the_division_is_exact():
    """The kernel folds ``div_(2)`` into the term; that must be bit-exact.

    Halving is an exponent decrement, so ``(a / b) * 0.5`` and ``(a / b) / 2``
    agree for every finite value the loss can take, subnormals included.
    """

    generator = torch.Generator().manual_seed(0)
    raw = torch.randn(200_000, generator=generator, dtype=torch.float32)
    # Widen the dynamic range so the comparison covers subnormals and the
    # largest magnitudes the loss term can reach.
    raw = torch.cat(
        (
            raw,
            raw * 1e-30,
            raw * 1e15,
            torch.tensor([0.0, -0.0, 1e-45, -1e-45], dtype=torch.float32),
        )
    )
    diagonal = torch.rand(raw.shape, generator=generator, dtype=torch.float32) + 0.5

    quotient = raw.square() / diagonal.square()
    assert torch.equal(quotient.div(2), quotient * 0.5)
    assert torch.equal(raw.square(), raw * raw)


def _eager_corrected_block(weight, hinv, correction, scale, zero, maxq):
    """The eager GPTAQ in-block loop, including the ``P`` term."""

    block = weight.clone()
    columns = block.shape[1]
    quantized = torch.zeros_like(block)
    scaled = torch.zeros_like(block)
    pre_update = torch.empty_like(block)
    for i in range(columns):
        w = block[:, i]
        pre_update[:, i] = w
        q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
        q = scale * (q - zero)
        quantized[:, i] = q
        error = (w - q) / hinv[i, i]
        scaled[:, i] = error
        block[:, i:] -= error.unsqueeze(1) * hinv[i, i:].unsqueeze(
            0
        ) - w.unsqueeze(1) * correction[i, i:].unsqueeze(0)
    return quantized, block, scaled, pre_update


@pytest.mark.parametrize(("block", "bits"), ((128, 4), (64, 3), (128, 2)))
def test_block_kernel_matches_the_eager_gptaq_loop(block, bits):
    torch.manual_seed(0)
    rows = 300
    weight = (torch.randn(rows, block) * 0.02).to("mps")
    hinv = _spd(block, seed=4)
    # Strictly upper triangular, like GPTAQ's correction matrix.
    correction = torch.triu(torch.randn(block, block, generator=torch.Generator().manual_seed(1)) * 0.01, diagonal=1)
    correction = correction.to("mps")
    maxq = 2**bits - 1
    scale = (weight.abs().amax(dim=1) / maxq).clamp_min(torch.finfo(torch.float32).tiny)
    zero = torch.full_like(scale, float(1 << (bits - 1)))

    quantized, updated, _losses, scaled, pre_update = gptq_block_update_mlx(
        weight,
        hinv,
        scale,
        zero,
        start=0,
        stop=block,
        maxq=maxq,
        correction=correction,
    )
    eager_q, eager_w, eager_scaled, eager_pre = _eager_corrected_block(
        weight.cpu(), hinv.cpu(), correction.cpu(), scale.cpu(), zero.cpu(), maxq
    )

    assert torch.equal(quantized.cpu(), eager_q)
    assert torch.equal(updated.cpu(), eager_w)
    assert torch.equal(scaled.cpu(), eager_scaled)
    assert torch.equal(pre_update.cpu(), eager_pre)


def test_returned_tensors_survive_later_launches():
    """The results alias MLX storage; a later launch must not rewrite them."""

    block, bits = 128, 4
    maxq = 2**bits - 1
    hinv = _spd(block, seed=3)
    generator = torch.Generator().manual_seed(0)

    def run():
        weight = (torch.randn(256, block, generator=generator) * 0.02).to("mps")
        scale = (weight.abs().amax(dim=1) / maxq).clamp_min(1e-30)
        zero = torch.full_like(scale, float(1 << (bits - 1)))
        return gptq_block_update_mlx(
            weight, hinv, scale, zero, start=0, stop=block, maxq=maxq
        )

    # ``pre_update`` is only written for GPTAQ, so compare the four outputs the
    # plain path fills in.
    first = run()[:4]
    snapshot = [tensor.clone() for tensor in first]
    for _ in range(4):
        run()

    for kept, expected in zip(first, snapshot):
        assert torch.equal(kept, expected)


def test_mps_results_do_not_round_trip_through_the_host(monkeypatch):
    """Metal-resident outputs stay on Metal instead of a host copy."""

    from gptqmodel_torch.linalg import _bridge

    def fail(*args, **kwargs):
        raise AssertionError("MPS block outputs must not be copied through the host")

    monkeypatch.setattr(_bridge, "array_to_torch", fail)
    block, rows = 128, 64
    weight = (torch.randn(rows, block) * 0.02).to("mps")
    hinv = _spd(block)
    scale = (weight.abs().amax(dim=1) / 15).clamp_min(1e-30)
    zero = torch.full_like(scale, 8.0)

    outputs = gptq_block_update_mlx(
        weight, hinv, scale, zero, start=0, stop=block, maxq=15
    )

    assert all(tensor.device.type == "mps" for tensor in outputs)


def test_disable_switch_forces_the_eager_path():
    configure_kernel(KernelConfig(mlx_gptq_block=False))
    assert block_update_available() is False
    configure_kernel(KernelConfig(mlx_gptq_block=True))
    assert block_update_available() is True


def _gptaq_solver(size, *, alpha=0.25, samples=32):
    import copy

    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
    from gptqmodel.quantization.config import GPTAQConfig
    from gptqmodel.quantization.gptaq import GPTAQ

    torch.manual_seed(0)
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device="mps").eval()
    layer.weight.data.copy_(
        torch.randn(
            size, size, dtype=torch.float16, generator=torch.Generator().manual_seed(1)
        )
    )
    x = torch.randn(
        samples, size, dtype=torch.float16, generator=torch.Generator().manual_seed(2)
    ).to("mps")
    x[:, 0] *= 30.0
    named = NamedModule(
        copy.deepcopy(layer), name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    solver = GPTAQ(
        named,
        qcfg=QuantizeConfig(
            bits=4, group_size=128, sym=True, fallback=None, gptaq=GPTAQConfig(alpha=alpha)
        ),
    )
    solver.quantizer.configure(perchannel=True)
    solver.H = 2.0 / samples * (x.T.float() @ x.float())
    solver.nsamples = samples
    # Stand in for the captured native delta so the correction term is live.
    solver.dXXT = (
        torch.randn(size, size, generator=torch.Generator().manual_seed(7)) * 0.01
    ).to("mps")
    return solver


def _solve_gptaq(size, *, disable):
    configure_kernel(KernelConfig(mlx_gptq_block=not disable))
    solver = _gptaq_solver(size)
    weight, _scale, _zero, _g_idx, _elapsed, avg_loss, *_ = solver.quantize(
        blocksize=128
    )
    return weight.clone(), avg_loss


@pytest.mark.parametrize("size", (256, 512))
def test_gptaq_layer_is_bit_identical_without_the_kernel(size):
    """The correction term must not change the stored weights or the loss."""

    eager = _solve_gptaq(size, disable=True)
    metal = _solve_gptaq(size, disable=False)

    assert torch.equal(metal[0], eager[0])
    assert metal[1] == eager[1]


def test_gptaq_gate_rejects_a_block_that_differs_from_the_group():
    solver = _gptaq_solver(256)
    weight = torch.randn(256, 256, device="mps")
    hinv = torch.eye(256, device="mps")

    assert solver._mlx_gptaq_block_supported(weight, hinv, 128) is True
    assert solver._mlx_gptaq_block_supported(weight, hinv, 64) is False


# ---------------------------------------------------------------------------
# Fitting the group grid inside the block kernel
# ---------------------------------------------------------------------------


def _fitted_grid(weight, *, sym, groupwise, limit, scale_min=0.0):
    from gptqmodel.quantization.mlx_gptq_block import BlockFit

    rows, group = weight.shape
    spec = BlockFit(
        width=group,
        sym=sym,
        groupwise=groupwise,
        scale_min=scale_min,
        value_limit=limit,
    )
    outputs = gptq_block_update_mlx(
        weight,
        torch.eye(group, device="mps"),
        weight.new_zeros(rows),
        weight.new_zeros(rows),
        start=0,
        stop=group,
        maxq=15,
        fit=spec,
        origin=weight,
    )
    return outputs[5:]


@pytest.mark.parametrize(
    ("sym", "groupwise", "limit"),
    [
        (False, False, 65504.0),
        (True, False, 65504.0),
        (False, True, 65504.0),
        (False, False, None),
        (False, False, 2.0),
        (False, False, 1.0),
    ],
    ids=["affine", "sym", "groupwise", "unbounded", "bounded2", "bounded1"],
)
def test_fused_grid_is_bit_identical_to_the_grid_fit_kernel(sym, groupwise, limit):
    """The in-kernel fit must reproduce ``fit_grid_mlx`` exactly.

    ``limit`` smaller than the group's range is what makes the code bounds
    bite, which is the branch that decides whether an endpoint is storable.
    """

    from gptqmodel.quantization.mlx_grid_fit import fit_grid_mlx

    torch.manual_seed(13)
    weight = (torch.randn(2048, 128, device="mps") * 0.7).float()
    expected = fit_grid_mlx(
        weight,
        scale_min=5.960464477539063e-08,
        value_limit=limit,
        maxq=15,
        sym=sym,
        groupwise=groupwise,
    )
    actual = _fitted_grid(
        weight, sym=sym, groupwise=groupwise, limit=limit, scale_min=5.960464477539063e-08
    )
    for got, want in zip(actual, expected):
        if want is None:
            continue
        assert torch.equal(got, want.reshape(-1, 1))


def test_fused_grid_matches_a_caller_fit_for_the_whole_block_pass():
    """Adopting the kernel's grid must not move a single weight or the loss."""

    from gptqmodel.quantization.gptq import GPTQ

    def solve(size, group, *, fused):
        generator = torch.Generator().manual_seed(0)
        layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device="mps").eval()
        layer.weight.data.copy_(
            torch.randn(size, size, generator=generator, dtype=torch.float16)
        )
        x = torch.randn(32, size, generator=generator, dtype=torch.float16).to("mps")
        solver = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=group))
        solver.quantizer.configure(perchannel=True)
        solver.add_batch(x, None)
        if not fused:
            solver._mlx_block_fit_spec = lambda blocksize, has_energy=False: None
        weight, _scale, _zero, _g_idx, _elapsed, avg_loss, *_ = solver.quantize()
        return weight.clone(), avg_loss

    # ``group=64`` puts two groups in one block, so the second group's fit reads
    # the block as it entered the loop rather than the in-block updates.
    for group in (128, 64):
        eager = solve(512, group, fused=False)
        fused = solve(512, group, fused=True)
        assert torch.equal(fused[0], eager[0])
        assert fused[1] == eager[1]


def test_block_fit_spec_declines_configs_the_kernel_cannot_reproduce():
    solver = _gptaq_solver(256)

    assert solver._mlx_block_fit_spec(128) is not None
    # A block that is not a whole number of groups cannot fit the group inside
    # the kernel, because the fit reads every column of the group at once.
    assert solver._mlx_block_fit_spec(192) is None


def test_block_fit_spec_declines_an_mse_grid():
    """The kernel fits the plain grid, so an ``mse`` shrink keeps the caller's fit."""

    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(256, 256, bias=False, dtype=torch.float16, device="mps").eval()
    solver = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=128, mse=2.5))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(torch.randn(32, 256, generator=generator, dtype=torch.float16).to("mps"), None)

    assert solver._mlx_block_fit_spec(128) is None
