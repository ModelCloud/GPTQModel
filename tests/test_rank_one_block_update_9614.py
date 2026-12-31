# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #9614: the per-column block update must stay bit-identical.

GPTQ's eager loop updates the working weight with the rank-1 product of one
column error and one inverse-factor row. QQQ, GPTAQ and FOEM computed that
product with ``matmul`` (a K=1 GEMM); the elementwise broadcast is the same
single rounding per element, so every packed tensor must be identical while
the update runs several times faster.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization import foem as foem_module
from gptqmodel.quantization import gptaq as gptaq_module
from gptqmodel.quantization import qqq as qqq_module
from gptqmodel.quantization.config import (
    FOEMConfig,
    GPTAQConfig,
    QQQConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import _rank_one_outer
from gptqmodel.quantization.qqq import QQQ


ROWS, COLUMNS, GROUP, SAMPLES, BLOCK = 32, 128, 64, 8, 64
QUANTIZER_MODULES = {
    "qqq": qqq_module,
    "gptaq": gptaq_module,
    "foem": foem_module,
}


def _legacy_outer(error, factor_row):
    """The pre-#9614 K=1 GEMM form."""

    return error.unsqueeze(1).matmul(factor_row.unsqueeze(0))


def _devices():
    yield pytest.param("cpu", id="cpu")
    if torch.cuda.is_available():
        yield pytest.param("cuda", id="cuda")


@pytest.mark.parametrize("device", list(_devices()))
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.float64],
    ids=str,
)
def test_rank_one_outer_matches_k1_matmul_exactly(device, dtype):
    torch.manual_seed(9614)
    error = torch.randn(ROWS, device=device, dtype=dtype) * 3
    # A row of a transposed factor: stride > 1, as in the block loop.
    factor = torch.randn(GROUP, GROUP, device=device, dtype=dtype)
    # A column slice, like a row of a transposed Cholesky factor.
    row = factor[:, GROUP // 2][1:]

    assert not row.is_contiguous()
    assert torch.equal(_rank_one_outer(error, row), _legacy_outer(error, row))


@pytest.mark.parametrize("device", list(_devices()))
@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_rank_one_outer_matches_under_reduced_matmul_precision(device, precision):
    """A lower GEMM precision (TF32/bf16 reduction) must not change the result."""

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        torch.manual_seed(9614)
        error = torch.randn(ROWS, device=device) * 3
        factor = torch.randn(GROUP, GROUP, device=device)
        row = factor[:, GROUP // 2][1:]
        assert torch.equal(_rank_one_outer(error, row), _legacy_outer(error, row))
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("device", list(_devices()))
def test_rank_one_outer_keeps_mixed_dtype_contract(device):
    """``matmul`` rejects mixed dtypes; the fast path must not silently promote."""

    error = torch.randn(4, device=device, dtype=torch.float32)
    row = torch.randn(8, device=device, dtype=torch.float16)
    with pytest.raises(RuntimeError):
        _legacy_outer(error, row)
    with pytest.raises(RuntimeError):
        _rank_one_outer(error, row)


def _fixture():
    torch.manual_seed(9614)
    weight = torch.randn(ROWS, COLUMNS)
    factors = torch.randn(COLUMNS, COLUMNS) / COLUMNS**0.5
    hessian = factors.T @ factors + torch.diag(torch.full((COLUMNS,), 2.0))
    native = torch.randn(COLUMNS, COLUMNS) / COLUMNS**0.5
    return weight, hessian, 0.1 * (native.T @ native)


def _task(kind, device):
    weight, hessian, native_hessian = _fixture()
    layer = nn.Linear(COLUMNS, ROWS, bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    common = {
        "bits": 4,
        "group_size": GROUP,
        "sym": True,
        "desc_act": False,
        "act_group_aware": False,
        "fallback": None,
    }
    if kind == "qqq":
        task = QQQ(layer, QQQConfig(**common, offload=OffloadConfig(enabled=False)))
        task.quantizer.configure(
            bits=4, perchannel=True, sym=True, groupsize=GROUP, mse=False
        )
        task.H = hessian.to(device)
        task.nsamples = SAMPLES
        task._materialized_samples = SAMPLES
        return task
    named = NamedModule(
        layer, name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    if kind == "gptaq":
        task = GPTAQ(named, QuantizeConfig(**common, gptaq=GPTAQConfig(alpha=1.0)))
        task.dXXT = native_hessian.to(device)
        task._gptaq_batch_request_count = SAMPLES
    else:
        task = FOEM(named, QuantizeConfig(**common, foem=FOEMConfig(alpha=0.0, beta=0.2)))
    task.quantizer.configure(perchannel=True)
    task.H = hessian.to(device)
    task.nsamples = SAMPLES
    return task


def _packed_output(kind, device):
    result = _task(kind, device).quantize(blocksize=BLOCK)
    return [result[index].detach().cpu().clone() for index in range(4)]


@pytest.mark.parametrize("device", list(_devices()))
@pytest.mark.parametrize("kind", sorted(QUANTIZER_MODULES))
def test_block_update_packs_identical_tensors(monkeypatch, kind, device):
    """Every packed tensor must match the K=1 GEMM form exactly."""

    reference = _packed_output(kind, device)

    monkeypatch.setattr(QUANTIZER_MODULES[kind], "_rank_one_outer", _legacy_outer)
    legacy = _packed_output(kind, device)

    for name, expected, actual in zip(
        ("weight", "scales", "zeros", "g_idx"), reference, legacy
    ):
        assert torch.equal(actual, expected), f"{kind} {device}: {name} changed"

@pytest.mark.slow
@pytest.mark.parametrize("device", list(_devices()))
def test_rank_one_update_is_not_slower_than_the_gemm(device):
    """Record the update cost; fail only on a real regression.

    The broadcast wins 1.4x-4.8x on CPU at the row widths a real projection
    uses. A loaded CI host can shrink that, so compare the best of interleaved
    rounds and only reject a result clearly worse than the GEMM.
    """

    import time

    torch.manual_seed(9614)
    rows, width = 4096, 64
    error = torch.randn(rows, device=device)
    factor = torch.randn(width, width, device=device)
    row = factor[:, width // 2][1:]
    buffer = torch.zeros(rows, width, device=device)

    def legacy_update():
        buffer[:, : row.numel()] -= _legacy_outer(error, row)

    def broadcast_update():
        buffer[:, : row.numel()] -= _rank_one_outer(error, row)

    def elapsed(update):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        update()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    gemm = broadcast = float("inf")
    for _ in range(5):
        legacy_update()
        broadcast_update()
    for _ in range(30):
        gemm = min(gemm, elapsed(legacy_update))
        broadcast = min(broadcast, elapsed(broadcast_update))

    ratio = gemm / broadcast
    print(
        f"{device}: gemm={gemm * 1e6:.1f}us broadcast={broadcast * 1e6:.1f}us "
        f"speedup={ratio:.2f}x"
    )
    if device == "cpu":
        # Measured 2.4x here and 4.8x at 8192 rows. The old K=1 GEMM scores
        # 1.0x.
        assert ratio >= 1.5
    else:
        # Launch latency dominates at this width, so the two forms measure
        # within noise of each other; only reject a pathological regression.
        assert broadcast <= gemm * 2.0
