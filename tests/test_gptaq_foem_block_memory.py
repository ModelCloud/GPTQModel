# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTAQ and FOEM bound their block-pass scratch.

Both solvers used to keep a full ``rows x columns`` FP32 ``Q`` beside the
working weight, clone a full block of ``W`` and ``Err`` per block, and (for
FOEM's default ``beta``) keep a second full FP32 raw-weight copy.  The trailing
propagation also materialized two or three full ``rows x remaining_columns``
products before subtracting them into ``W``.

These tests pin the absence of a full W-shaped zero fill, a bounded CUDA peak,
and numerical parity with an independent FP64 sequential oracle.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization.config import FOEMConfig, GPTAQConfig, QuantizeConfig
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from tests.memory_measurement import MIB, measure_peak_memory


def _task(
    kind,
    rows,
    cols,
    *,
    dtype=torch.float32,
    device="cpu",
    bits=4,
    group_size=16,
    ordering="none",
    static_groups=False,
    weight=None,
    alpha=0.25,
    beta=0.2,
    damp_percent=0.01,
):
    layer = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    if weight is not None:
        with torch.no_grad():
            layer.weight.copy_(weight)
    extra = (
        {"gptaq": GPTAQConfig(alpha=alpha)}
        if kind == "gptaq"
        else {"foem": FOEMConfig(alpha=alpha, beta=beta)}
    )
    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group_size,
        sym=False,
        desc_act=ordering == "desc_act",
        act_group_aware=ordering == "act_group_aware",
        static_groups=static_groups,
        damp_percent=damp_percent,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
        **extra,
    )
    named = NamedModule(
        layer, name="p", full_name="model.layers.0.p", layer_index=0
    )
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    cls = GPTAQ if kind == "gptaq" else FOEM
    task = cls(named, qcfg)
    task.quantizer.configure(perchannel=True)
    generator = torch.Generator(device=device).manual_seed(123)
    diag = torch.linspace(1.0, 2.0, cols, device=device)
    if ordering != "none":
        diag = diag[torch.randperm(cols, generator=generator, device=device)]
    task.H = torch.diag(diag)
    task.dXXT = torch.randn((cols, cols), generator=generator, device=device) * 0.01
    task.nsamples = 64
    task.expected_nsamples = 100
    task._gptaq_batch_request_count = 64
    return task


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,cols,group,ordering,static",
    [
        (5, 37, 16, "none", False),
        (7, 33, 7, "desc_act", False),
        (3, 129, 129, "act_group_aware", False),
        (4, 64, 16, "desc_act", True),
        (2, 19, -1, "none", False),
    ],
)
def test_block_pass_does_not_allocate_a_full_quantized_copy(
    kind, dtype, rows, cols, group, ordering, static, monkeypatch
):
    task = _task(
        kind,
        rows,
        cols,
        dtype=dtype,
        bits=2 if cols == 33 else 8 if cols == 129 else 4,
        group_size=group,
        ordering=ordering,
        static_groups=static,
    )
    real_zeros_like = torch.zeros_like
    calls = []

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.dim() == 2
            and tuple(tensor.shape) == (rows, cols)
        ):
            calls.append(tensor.dtype)
        return real_zeros_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", spy)
    task.quantize(blocksize=8)

    assert calls == [], (
        f"{kind} allocated a full rows x cols zero-fill: {calls}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["gptaq", "foem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ordering", ["none", "desc_act"])
def test_block_pass_peak_transient_memory_is_bounded(kind, dtype, ordering):
    rows, cols = 4096, 1024
    device = torch.device("cuda", 0)

    def setup():
        task = _task(
            kind,
            rows,
            cols,
            dtype=dtype,
            device=device,
            group_size=128,
            ordering=ordering,
        )
        return lambda: task.quantize(blocksize=128)

    report = measure_peak_memory(
        setup=setup,
        baseline_matmul_shapes=[
            ((rows, 128), (128, cols - 128), torch.float32),
            ((cols, cols), (cols, cols), torch.float32),
        ],
        device=device,
    )
    # FP32 FOEM modules keep an exact FP32 raw-weight plane; FP16/BF16 modules
    # narrow that plane to the module dtype.
    if kind == "foem":
        allowance = 60 * MIB
    else:
        allowance = 44 * MIB if dtype == torch.float32 else 52 * MIB
    report.assert_within(allowance, label=f"{kind} {dtype} {ordering}")


def _fp64_oracle(weight, kind, alpha, beta, damp_percent):
    rows, columns = weight.shape
    work = weight.double().clone()
    raw = work.clone()
    hessian = torch.diag(torch.linspace(1.0, 2.0, columns, dtype=torch.float64))
    hessian.diagonal().add_(damp_percent * hessian.diagonal().mean())
    h_inv = torch.linalg.cholesky(torch.linalg.inv(hessian), upper=True)
    dxx = torch.zeros((columns, columns), dtype=torch.float64)
    # Strictly upper-triangular native deltas exercise both P terms.
    for row, column in ((1, 0), (2, 1), (4, 2), (5, 3)):
        if column < columns and row < columns:
            dxx[row, column] = 0.25 + 0.1 * row
    p = alpha * ((dxx @ h_inv.T).triu(diagonal=1)) @ h_inv

    # The asymmetric grid clamps the range to straddle zero, matching the
    # production quantizer's ``aminmax`` fit.
    xmin = work.amin(1, keepdim=True).clamp(max=0)
    xmax = work.amax(1, keepdim=True).clamp(min=0)
    scale = (xmax - xmin) / 15
    zero = (-xmin / scale).round()
    expected = torch.empty_like(work)
    for column in range(columns):
        value = work[:, column]
        codes = (value / scale[:, 0]).round().add(zero[:, 0]).clamp(0, 15)
        quantized = scale[:, 0] * (codes - zero[:, 0])
        expected[:, column] = quantized
        error = value - quantized
        if kind == "foem":
            error = error - (value - raw[:, column]) * beta
        error = error / h_inv[column, column]
        work[:, column:] -= error[:, None] * h_inv[column, column:].unsqueeze(0)
        if alpha > 0:
            work[:, column:] += value[:, None] * p[column, column:].unsqueeze(0)
        if kind == "foem" and column + 1 < columns:
            work[:, column + 1] -= beta * (work[:, column + 1] - raw[:, column + 1])
    return expected.float(), scale.float(), zero.float()


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
def test_block_pass_matches_sequential_fp64_oracle(kind):
    rows, columns = 4, 8
    generator = torch.Generator().manual_seed(1073)
    weight = torch.randn(rows, columns, generator=generator) * 0.5
    task = _task(
        kind,
        rows,
        columns,
        weight=weight,
        group_size=-1,
        damp_percent=0.01,
    )
    # The oracle uses the same diagonal Hessian, but the task must use it too.
    task.H = torch.diag(torch.linspace(1.0, 2.0, columns))
    expected_q, expected_scale, expected_zero = _fp64_oracle(
        weight, kind, alpha=0.25, beta=0.2, damp_percent=0.01
    )
    q, scale, zero, _g_idx, _duration, _loss, _damp, _samples = task.quantize(
        blocksize=1
    )
    torch.testing.assert_close(q.cpu(), expected_q, rtol=0, atol=0)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)
    torch.testing.assert_close(zero.cpu(), expected_zero, rtol=0, atol=0)
