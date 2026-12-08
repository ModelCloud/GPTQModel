# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The row-parallel Metal GPTQ block must reproduce the eager column loop.

Accuracy is the contract: the kernel is only usable if it produces the same
codes, the same propagated weights and the same ``avg_loss`` as the torch loop
it replaces.
"""

from __future__ import annotations

import os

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
    DISABLE_ENV,
    block_update_available,
    gptq_block_update_mlx,
)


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

    quantized, updated, losses, scaled = gptq_block_update_mlx(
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
    os.environ[DISABLE_ENV] = "1" if disable else "0"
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


def test_ungrouped_layers_stay_on_the_eager_path(monkeypatch):
    monkeypatch.setenv(DISABLE_ENV, "0")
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


def test_returned_tensors_survive_later_launches():
    """The results alias MLX storage; a later launch must not rewrite them."""

    block, bits = 128, 4
    maxq = 2**bits - 1
    hinv = _spd(block, seed=3)
    generator = torch.Generator().manual_seed(0)

    def run(seed):
        weight = (torch.randn(256, block, generator=generator) * 0.02).to("mps")
        scale = (weight.abs().amax(dim=1) / maxq).clamp_min(1e-30)
        zero = torch.full_like(scale, float(1 << (bits - 1)))
        return gptq_block_update_mlx(
            weight, hinv, scale, zero, start=0, stop=block, maxq=maxq
        )

    first = run(0)
    snapshot = [tensor.clone() for tensor in first]
    for _ in range(4):
        run(1)

    for kept, expected in zip(first, snapshot):
        assert torch.equal(kept, expected)


def test_disable_switch_forces_the_eager_path(monkeypatch):
    monkeypatch.setenv(DISABLE_ENV, "1")
    assert block_update_available() is False
    monkeypatch.setenv(DISABLE_ENV, "0")
    assert block_update_available() is True
