# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GSQ transient memory lifecycle regressions.

The fused scalar relaxation computes its group-scale reduction without a
full ``[rows, columns]`` ``scale_terms`` plane, and lazy staged batching
materializes one microbatch at a time instead of holding every microbatch of
an optimizer batch on the device at once.
"""

import gc
import weakref

import pytest
import torch

from gptqmodel.quantization.gsq_batching import (
    LazyLlamaStageBatches,
    llama_stage_batches,
)
from gptqmodel.quantization.gsq_cuda_relaxation import cuda_relaxed_scalar_weights


def _cuda_relaxation_available():
    logits = torch.zeros((5, 1, 1), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    initial = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.full_like(logits, 0.5)
    return cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, 1, 1.0, 1.0,
    ) is not None


def _oracle(logits, scales, initial, valid, uniform, group_size, temperature, multiplier):
    """Independent FP64 Torch oracle for the fused scalar relaxation."""
    rows, columns = initial.shape
    groups = torch.arange(columns, device=initial.device) // group_size
    # Run the Gumbel chain in the uniform tensor's dtype (BF16 for BF16 logits,
    # FP32 for FP32 logits), matching the precision contract, then widen.
    noise = (-torch.log(-torch.log(uniform + 1e-8) + 1e-8)).double()
    logits_oracle = logits.detach().double().requires_grad_()
    scales_oracle = scales.detach().double().requires_grad_()
    score = (logits_oracle * multiplier + noise) / temperature
    score = score.masked_fill(~valid, float("-inf"))
    probability = score.softmax(0)
    levels = torch.arange(-2, 3, device=initial.device, dtype=torch.float64)[:, None, None]
    expected = initial.double() + (probability * levels).sum(0)
    output = expected * scales_oracle[:, groups]
    return output, logits_oracle, scales_oracle


@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,columns,group_size", [
    (1, 1, 1),
    (2, 5, 3),
    (3, 7, 4),
    (8, 256, 32),
])
def test_cuda_gsq_relaxation_matches_fp64_oracle_without_scale_terms_plane(
    logits_dtype, rows, columns, group_size,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    torch.manual_seed(131 + rows + columns)
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=logits_dtype) * 0.2).requires_grad_()
    scales = (torch.rand(rows, (columns + group_size - 1) // group_size,
                         device="cuda", dtype=torch.float32) + 0.5).requires_grad_()
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32) * 0.1
    valid = torch.rand_like(logits, dtype=torch.float32) > 0.2
    valid[0] = True  # every column keeps at least one legal choice
    uniform = torch.rand_like(logits)
    upstream = torch.randn(rows, columns, device="cuda", dtype=torch.float32)

    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()

    expected, logits_oracle, scales_oracle = _oracle(
        logits.detach(), scales.detach(), initial, valid, uniform,
        group_size, 0.7, 125.0,
    )
    (expected * upstream.double()).sum().backward()

    # The scale gradient now comes from the fused reduction reading grad_output
    # and expected directly; compare it with an independent FP64 reduction.
    assert fused.shape == expected.shape
    torch.testing.assert_close(fused.double(), expected, rtol=1e-5, atol=1e-5)
    logits_tol = 2e-2 if logits_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(logits.grad.double(), logits_oracle.grad, rtol=logits_tol, atol=logits_tol)
    torch.testing.assert_close(scales.grad.double(), scales_oracle.grad, rtol=1e-4, atol=1e-5)


def test_cuda_gsq_relaxation_accepts_noncontiguous_grad_output():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    torch.manual_seed(77)
    rows, columns, group_size = 4, 32, 16
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
    scales = (torch.rand(rows, columns // group_size, device="cuda", dtype=torch.float32) + 0.5).requires_grad_()
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32) * 0.1
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.rand_like(logits)
    upstream = torch.randn(columns, rows, device="cuda", dtype=torch.float32).t()
    assert not upstream.is_contiguous()

    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()

    expected, logits_oracle, scales_oracle = _oracle(
        logits.detach(), scales.detach(), initial, valid, uniform,
        group_size, 0.7, 125.0,
    )
    (expected * upstream.double()).sum().backward()
    torch.testing.assert_close(fused.double(), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scales.grad.double(), scales_oracle.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits.grad.double(), logits_oracle.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows,columns", [(0, 32), (4, 0), (0, 0)])
def test_cuda_gsq_relaxation_empty_geometry_keeps_eager_contract(rows, columns):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    group_size = 8
    logits = torch.empty((5, rows, columns), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones((rows, (columns + group_size - 1) // group_size), device="cuda", dtype=torch.float32)
    initial = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.full_like(logits, 0.5)
    assert cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 1.0, 1.0,
    ) is None


def test_cuda_gsq_relaxation_has_no_full_scale_terms_plane():
    """The backward must not allocate a full [rows, columns] FP32 terms plane."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    rows, columns, group_size = 4096, 4096, 64
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    scales = torch.rand(rows, columns // group_size, device="cuda", dtype=torch.float32) + 1.0
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.rand_like(logits)
    upstream = torch.randn(rows, columns, device="cuda")  # FP32

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # Base allocated 737 MiB here; without the 64 MiB terms plane it peaks near
    # 673 MiB. The limit is below the old allocation and above the new one.
    assert peak <= 700 * 1024**2, f"peak {peak / 1024**2:.1f} MiB exceeds 700 MiB"


def _documents(count, tokens, width, *, dtype=torch.bfloat16, rotary_width=16):
    generator = torch.Generator().manual_seed(0)
    captured = []
    for _ in range(count):
        hidden = torch.randn(1, tokens, width, generator=generator).to(dtype)
        captured.append((hidden, {
            "position_ids": torch.arange(tokens).unsqueeze(0),
            "attention_mask": None,
            "position_embeddings": (
                torch.randn(1, tokens, rotary_width, generator=generator),
                torch.randn(1, tokens, rotary_width, generator=generator),
            ),
        }))
    return captured


def test_lazy_stage_batches_release_materialized_microbatch():
    """A consumed microbatch is not retained by the lazy batch sequence."""
    captured = _documents(6, 8, 4, dtype=torch.float32)
    lazy = llama_stage_batches(
        captured, batch_size=4, microbatch_size=2, device="cpu",
        implicit_causal=True, lazy=True,
    )
    assert isinstance(lazy, LazyLlamaStageBatches)
    microbatches = lazy[0]
    proxy, count = microbatches[0]
    hidden, kwargs, mask = proxy
    assert count == hidden.numel()
    assert mask is None
    reference = weakref.ref(hidden)
    del hidden, kwargs, mask, proxy
    gc.collect()
    assert reference() is None, "lazy staging retained a consumed microbatch"
    del microbatches


def test_lazy_stage_batches_edge_geometry():
    assert llama_stage_batches(
        [], batch_size=4, microbatch_size=2, device="cpu", lazy=True,
    ).__len__() == 0

    captured = _documents(5, 8, 4, dtype=torch.float32)
    lazy = llama_stage_batches(
        captured, batch_size=4, microbatch_size=2, device="cpu",
        implicit_causal=True, lazy=True,
    )
    assert len(lazy) == 2
    # The trailing optimizer batch has one document, hence one microbatch.
    trailing = lazy[1]
    assert len(trailing) == 1
    proxy, count = trailing[0]
    hidden, kwargs, mask = proxy
    assert hidden.shape == (1, 8, 4)
    assert count == hidden.numel()
    assert mask is None
    assert kwargs["position_ids"].shape == (1, 8)

    with pytest.raises(ValueError, match="microbatch size exceeds"):
        llama_stage_batches(captured, batch_size=4, microbatch_size=8, device="cpu", lazy=True)


def test_lazy_stage_batches_materialize_one_microbatch_on_device():
    """The device peak must be one microbatch, not the whole optimizer batch."""
    if not torch.cuda.is_available():
        pytest.skip("GPU device required")
    captured = _documents(8, 2048, 2048, dtype=torch.bfloat16)
    lazy = llama_stage_batches(
        captured, batch_size=8, microbatch_size=2, device="cuda",
        implicit_causal=True, lazy=True,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    microbatches = lazy[0]
    # Building the microbatches list must not materialize their tensors.
    assert torch.cuda.memory_allocated() == baseline
    for proxy, count in microbatches:
        hidden, kwargs, mask = proxy
        assert count == hidden.numel()
        assert mask is None
        # Touch a value to make sure the allocation is real, then release it.
        hidden[0, 0, 0].item()
        del hidden, kwargs, mask, proxy
    del microbatches
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # One microbatch is ~16.6 MiB; the old eager-per-batch path peaked at ~66 MiB.
    assert peak <= 32 * 1024**2, f"peak {peak / 1024**2:.1f} MiB exceeds 32 MiB"
