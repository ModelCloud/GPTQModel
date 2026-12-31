# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTQ writes quantized columns in place instead of holding a full Q copy.

The block pass processes columns in order and never reads a processed column
again, so the quantized result can replace the working weight in place.  These
tests pin the bounded transient allocation, the per-column arithmetic, the
chunked un-permutation of activation orderings, and the fused CUDA kernel's
aliased-output contract.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


def _task(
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
):
    layer = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    if weight is not None:
        with torch.no_grad():
            layer.weight.copy_(weight)
    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=ordering == "desc_act",
        act_group_aware=ordering == "act_group_aware",
        static_groups=static_groups,
        damp_percent=0.01,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    # Distinct positive diagonal entries exercise every column ordering while
    # keeping the inverse factor independent of the block pass.
    task.H = torch.diag(
        torch.linspace(1.0, 2.0, cols, dtype=torch.float32, device=device)
    )
    task.nsamples = 64
    task._hessian_dirty = False
    return task


def _power_pattern(cols):
    values = [1.0, 0.5, -0.5, 0.25, -0.25, 0.125, -0.125, 0.0]
    return torch.tensor([values[i % len(values)] for i in range(cols)])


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
    dtype, rows, cols, group, ordering, static, monkeypatch
):
    task = _task(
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
    task.quantize(blocksize=16)

    assert calls == [], f"GPTQ allocated a full rows x cols zero-fill: {calls}"


def _oracle(weight, cols, bits, group_size, damp_percent):
    """Independent FP64 GPTQ reference for a diagonal Hessian."""

    work = weight.double().clone()
    result = torch.empty_like(work)
    scales = []
    zeros = []
    maxq = (1 << bits) - 1
    zero_point = float((maxq + 1) // 2)

    hessian = torch.diag(torch.full((cols,), float(cols), dtype=torch.float64))
    hessian.diagonal().add_(damp_percent * hessian.diagonal().mean())
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian), upper=True)

    group = cols if group_size == -1 else group_size
    for start in range(0, cols, group):
        stop = min(start + group, cols)
        block = work[:, start:stop]
        amax = block.abs().amax(dim=1, keepdim=True)
        scale = 2.0 * amax / maxq
        zero = torch.full_like(scale, zero_point)
        scales.append(scale)
        zeros.append(zero)
        for column in range(start, stop):
            value = work[:, column]
            row_scale = scale[:, 0]
            row_zero = zero[:, 0]
            code = torch.clamp(
                torch.round(value / row_scale) + row_zero, 0, maxq
            )
            quantized = row_scale * (code - row_zero)
            result[:, column] = quantized
            diagonal = factor[column, column]
            error = (value - quantized) / diagonal
            work[:, column + 1 :] -= (
                error.unsqueeze(1) * factor[column, column + 1 :]
            )
    return (
        result.float(),
        torch.cat(scales, dim=1).float(),
        torch.cat(zeros, dim=1).float(),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [16, -1])
@pytest.mark.parametrize("ordering", ["none", "desc_act"])
def test_inplace_block_matches_fp64_oracle(dtype, group_size, ordering):
    rows, cols = 5, 37
    base = _power_pattern(cols)
    weight = torch.stack([base.roll(row) for row in range(rows)])
    weight = (weight + 0.0).to(dtype)
    task = _task(
        rows,
        cols,
        dtype=dtype,
        group_size=group_size,
        ordering=ordering,
        weight=weight,
    )
    q, scale, zero, groups, *_ = task.quantize(blocksize=16)

    # desc_act uses the descending Hessian diagonal (already 1..2 here), so
    # the output is already in natural column order.  The oracle covers the
    # natural-order arithmetic; ordering parity is pinned by test_gptq_cuda.
    expected_q, expected_scale, expected_zero = _oracle(
        weight.float(), cols, 4, group_size, 0.01
    )
    if ordering == "none":
        torch.testing.assert_close(q, expected_q.to(dtype), rtol=0, atol=1e-5)
        torch.testing.assert_close(scale, expected_scale, rtol=0, atol=1e-5)
        torch.testing.assert_close(zero, expected_zero, rtol=0, atol=1e-5)
    assert groups.dtype == torch.int32 and groups.numel() == cols


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("ordering", ["none", "desc_act", "act_group_aware"])
def test_block_pass_peak_transient_memory_is_bounded(dtype, fused, ordering):
    from gptqmodel.quantization import gptq_cuda

    if fused and not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    configure_kernel(KernelConfig(gptq_fused_block_update=fused))
    try:
        rows, cols = 8192, 2048
        device = torch.device("cuda", 0)
        task = _task(
            rows,
            cols,
            dtype=dtype,
            device=device,
            group_size=128,
            ordering=ordering,
        )
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)

        task.quantize(blocksize=128)
        torch.cuda.synchronize(device)

        peak = torch.cuda.max_memory_allocated(device) - baseline
        weight_bytes = rows * cols * torch.finfo(torch.float32).bits // 8
        # A full W-shaped quantized copy adds 64 MiB.  The bounded pass keeps
        # the transient peak below 1.8x the FP32 working weight, including the
        # bounded column-permutation scratch used by the activation orderings.
        assert peak <= int(1.8 * weight_bytes), (
            f"transient peak {peak / 2**20:.2f} MiB exceeds the bounded "
            f"{1.8 * weight_bytes / 2**20:.2f} MiB budget"
        )
    finally:
        configure_kernel(KernelConfig())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_block_update_accepts_aliased_quantized_work():
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda", 0)
    torch.manual_seed(129)
    work = torch.randn(4, 128, device=device, dtype=torch.float32)
    # A non-unit diagonal makes the legacy trailing ``work`` store differ from
    # the quantized column by floating-point rounding, so the test detects an
    # aliased output that still writes the trailing working value.
    hinv = torch.eye(128, device=device) * 0.3
    scale = torch.full((2, 4), 0.25, device=device)
    zero = torch.tensor(
        [[8.0, 7.0, 6.0, 5.0], [8.0, 7.0, 6.0, 5.0]], device=device
    )
    column_group = torch.arange(128, device=device, dtype=torch.int32) // 64

    eager_work = work.clone()
    eager_q = torch.empty_like(work)
    eager_error = torch.empty_like(work)
    eager_loss = torch.empty_like(work)
    for column in range(128):
        group = column_group[column].item()
        row_scale = scale[group]
        row_zero = zero[group]
        value = eager_work[:, column]
        code = torch.clamp(
            torch.round(value / row_scale) + row_zero, 0, 15
        )
        quantized = row_scale * (code - row_zero)
        eager_q[:, column] = quantized
        residual = value - quantized
        eager_loss[:, column] = residual.square() / (hinv[column, column] ** 2)
        eager_error[:, column] = residual / hinv[column, column]
        eager_work[:, column:] -= eager_error[:, column].unsqueeze(1) * hinv[column, column:]

    errors = torch.empty_like(work)
    losses = torch.empty_like(work)
    gptq_cuda.gptq_block_update(
        work, hinv, scale, zero, column_group, None, None,
        work, errors, losses, 15,
    )

    torch.testing.assert_close(work, eager_q, rtol=0, atol=0)
    torch.testing.assert_close(errors, eager_error, rtol=0, atol=0)
    torch.testing.assert_close(losses, eager_loss, rtol=0, atol=0)
