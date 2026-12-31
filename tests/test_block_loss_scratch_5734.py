# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #5734: the GPTQ family must not keep a full rows x columns loss buffer.

The block pass only reads the per-block loss as one scalar for ``avg_loss``.
It used to zero-fill a W-sized fp32 ``Losses`` tensor (plus a per-block
``Losses1`` in GPTAQ/FOEM). The tests below pin the replacement contract:

* GPTQ and QQQ write quantized columns in place and make no W-sized
  ``zeros_like`` allocation;
* GPTAQ/FOEM still keep only the W-sized quantized output ``Q``;
* ``avg_loss`` still equals the independently summed per-column loss.

The loss oracle uses a positive diagonal Hessian: with no off-diagonal
correction every column is quantized from its pre-pass weight, so each loss
term can be recomputed column by column.
"""

import copy

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization import qqq as qqq_module
from gptqmodel.quantization.config import FOEMConfig, GPTAQConfig, QQQConfig, QuantizeConfig
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.quantization.qqq import quantize as qqq_quantize
from gptqmodel.quantization.quantizer import FitLimits


ROWS, COLUMNS, BLOCK, GROUP = 16, 64, 16, 16
SAMPLES = 32
BATCH_REQUESTS = 8
CLASSES = {"gptq": GPTQ, "gptaq": GPTAQ, "foem": FOEM}


def _qcfg(kind):
    common = {"bits": 4, "group_size": GROUP, "sym": True, "desc_act": False, "act_group_aware": False}
    if kind == "gptaq":
        return QuantizeConfig(**common, gptaq=GPTAQConfig(alpha=0.25))
    if kind == "foem":
        # ``beta=0`` makes FOEM's in-block correction a no-op, so the diagonal
        # Hessian keeps every column at its pre-pass weight and the oracle
        # below applies unchanged.
        return QuantizeConfig(**common, foem=FOEMConfig(alpha=0.25, beta=0.0))
    return QuantizeConfig(**common)


def _qqq_qcfg():
    return QQQConfig(
        bits=4,
        group_size=GROUP,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        fallback=None,
        offload=OffloadConfig(enabled=False),
    )


def _task(kind):
    torch.manual_seed(5734)
    linear = nn.Linear(COLUMNS, ROWS, bias=False)
    named = NamedModule(linear, name="proj", full_name="model.layers.0.proj", layer_index=0)
    # GPTAQ/FOEM consume the native capture at construction; the loss oracle
    # below re-derives the same grids, so an empty capture is enough here.
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    task = CLASSES[kind](named, _qcfg(kind))
    task.quantizer.configure(perchannel=True)
    task.H = torch.eye(COLUMNS, dtype=torch.float32) * COLUMNS
    if kind in ("gptaq", "foem"):
        task.dXXT = torch.zeros_like(task.H)
    task.nsamples = SAMPLES
    task._gptaq_batch_request_count = BATCH_REQUESTS
    return task


def _qqq_task():
    torch.manual_seed(5734)
    linear = nn.Linear(COLUMNS, ROWS, bias=False)
    named = NamedModule(linear, name="proj", full_name="model.layers.0.proj", layer_index=0)
    task = QQQ(named, _qqq_qcfg())
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=GROUP)
    task.H = torch.eye(COLUMNS, dtype=torch.float32) * COLUMNS
    task._materialized_samples = SAMPLES
    task.nsamples = SAMPLES
    return task


def _spy_on_w_shaped_zeros_like(monkeypatch):
    real_zeros_like = torch.zeros_like
    calls = []

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.dim() == 2
            and tuple(tensor.shape) == (ROWS, COLUMNS)
        ):
            calls.append(tensor.dtype)
        return real_zeros_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", spy)
    return calls


def _capture_inverse_factor(task):
    """Record the inverse factor the block pass actually used."""

    captured = {}
    real_hessian_inverse = task.hessian_inverse

    def recording_hessian_inverse(hessian):
        factor, damp = real_hessian_inverse(hessian)
        captured["factor"] = factor.detach().clone()
        return factor, damp

    task.hessian_inverse = recording_hessian_inverse
    return captured


def _expected_loss_total(task, factor):
    """Sum the per-column GPTQ loss terms that ``avg_loss`` reports."""

    weight = task.module.weight.detach().float()
    quantizer = copy.deepcopy(task.quantizer)
    total = torch.zeros((), dtype=torch.float32)
    for start in range(0, COLUMNS, GROUP):
        stop = min(start + GROUP, COLUMNS)
        # The solver weights its scale search by the Hessian diagonal, which
        # is uniform here.
        quantizer.find_params(
            weight[:, start:stop], weight=True, energy=torch.ones(stop - start)
        )
        for column in range(start, stop):
            q = quantizer.quantize(weight[:, column].unsqueeze(1)).flatten()
            d = factor[column, column]
            total += ((weight[:, column] - q) ** 2 / d**2).sum() / 2
    return total


def _expected_avg_loss(kind, total):
    if kind == "gptaq":
        return total.item() * BATCH_REQUESTS / SAMPLES**2
    return total.item() / SAMPLES


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
def test_block_pass_keeps_no_full_loss_buffer(kind, monkeypatch):
    task = _task(kind)
    calls = _spy_on_w_shaped_zeros_like(monkeypatch)

    task.quantize(blocksize=BLOCK)

    # GPTQ replaces processed columns of ``W`` in place, while GPTAQ/FOEM
    # keep their existing W-sized quantized output and still avoid a full loss
    # buffer.
    assert calls == ([] if kind == "gptq" else [torch.float32])


def test_qqq_block_pass_keeps_no_full_loss_or_quantized_buffer(monkeypatch):
    task = _qqq_task()
    calls = _spy_on_w_shaped_zeros_like(monkeypatch)

    task.quantize(blocksize=BLOCK + 1)

    # QQQ writes every Q and loss column before reading it, so neither needs a
    # full-projection zero-fill. BLOCK + 1 also exercises the ragged final
    # slice of the reusable loss scratch.
    assert calls == []


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
def test_block_pass_reports_the_same_avg_loss(kind):
    task = _task(kind)
    captured = _capture_inverse_factor(task)

    _Q, _scale, _zero, _g_idx, _duration, avg_loss, _damp, _samples = task.quantize(
        blocksize=BLOCK
    )

    expected = _expected_avg_loss(kind, _expected_loss_total(task, captured["factor"]))
    assert isinstance(avg_loss, float)
    assert avg_loss == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_qqq_block_pass_reports_the_same_avg_loss(monkeypatch):
    task = _qqq_task()
    captured = {}
    real_recover = qqq_module.recover_damped_hessian_factor

    def recording_recover(hessian, **kwargs):
        factor, damp = real_recover(hessian, **kwargs)
        captured["factor"] = factor.detach().clone()
        return factor, damp

    monkeypatch.setattr(qqq_module, "recover_damped_hessian_factor", recording_recover)

    weight = task.layer.weight.detach().float().clone()
    quantizer = copy.deepcopy(task.quantizer)
    result = task.quantize(blocksize=BLOCK + 1)
    avg_loss = result[5]

    limits = FitLimits.for_module(task.layer)
    factor = captured["factor"]
    total = torch.zeros((), dtype=torch.float32)
    for start in range(0, COLUMNS, GROUP):
        stop = min(start + GROUP, COLUMNS)
        quantizer.fit_weight(weight[:, start:stop], limits)
        for column in range(start, stop):
            q = qqq_quantize(
                weight[:, column : column + 1],
                quantizer.scale,
                quantizer.zero,
                quantizer._maxq_value,
                quantizer.sym,
                quantizer.groupsize,
                code_lo=quantizer.code_lo,
                code_hi=quantizer.code_hi,
            ).flatten()
            d = factor[column, column]
            total += ((weight[:, column] - q) ** 2 / d**2).sum() / 2

    assert isinstance(avg_loss, float)
    assert avg_loss == pytest.approx(total.item() / SAMPLES, rel=1e-5, abs=1e-6)
