# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV2 act-order row staging is bounded and bitwise correct.

``make_q_matrix`` reorders the packed rows for act-order checkpoints through a
transient device buffer.  The staging buffer is capped at 4 MiB and allocated
through the Torch allocator, so a wide layer does not double its packed weight
in VRAM while loading.  These tests pin the chunked reorder against an
independent Torch decode of the runtime nibble layout and compare GPTQ
desc_act forward outputs with an FP64 oracle over decode and prefill rows.
"""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.utils.exllamav2 import (
    exllamav2_awq_make_q_matrix,
    exllamav2_free_q_matrix,
    exllamav2_make_q_matrix,
)
from gptqmodel.utils.model import gptqmodel_post_init


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="ExLlamaV2 GPTQ and AWQ require NVIDIA CUDA",
)

_MIB = 1024 * 1024
_K = 4096
_N = 11008
_GROUP = 128


def _pack_linear(codes: torch.Tensor) -> torch.Tensor:
    """Pack codes into the checkpoint nibble order consumed by make_q_matrix."""

    rows, cols = codes.shape
    shifts = torch.arange(8, device=codes.device, dtype=torch.int32) * 4
    return (codes.reshape(-1, 8, cols) << shifts[None, :, None]).sum(dim=1)


def _decode_runtime(qweight, qzeros, scales, groupsize):
    """Decode the shuffled runtime words with the documented nibble layout."""

    rows = qweight.shape[0] * 8
    cols = qweight.shape[1]
    groups = qzeros.shape[0]
    row_ids = torch.arange(rows, device=qweight.device)
    lane = row_ids % 8
    shift = (4 * (lane // 2) + 16 * (lane % 2)).to(torch.int32)
    words = qweight[row_ids // 8]
    codes = ((words >> shift[:, None]) & 15).to(torch.int32)
    row_group = row_ids // groupsize
    assert row_group.max() < groups
    zero = torch.zeros((rows, cols), dtype=torch.int32, device=qweight.device)
    scale = torch.zeros((rows, cols), dtype=torch.float32, device=qweight.device)
    column_ids = torch.arange(cols, device=qweight.device)
    for group in range(groups):
        rows_in_group = (row_group == group).nonzero().flatten()
        if rows_in_group.numel() == 0:
            continue
        zero_words = qzeros[group]
        zeros = ((zero_words[column_ids // 8] >> (4 * (column_ids % 8))) & 15).to(torch.int32)
        zero[rows_in_group] = zeros[None, :]
        scale[rows_in_group] = scales[group].float()
    return (codes - zero).to(torch.float32) * scale


def _decode_checkpoint(qweight, qzeros, scales, g_idx, groupsize):
    """Decode the unshuffled linear nibble layout indexed by checkpoint g_idx."""

    rows = qweight.shape[0] * 8
    cols = qweight.shape[1]
    row_ids = torch.arange(rows, device=qweight.device)
    shift = (4 * (row_ids % 8)).to(torch.int32)
    codes = ((qweight[row_ids // 8] >> shift[:, None]) & 15).to(torch.int32)
    column_ids = torch.arange(cols, device=qweight.device)
    zero = torch.zeros((rows, cols), dtype=torch.int32, device=qweight.device)
    scale = torch.zeros((rows, cols), dtype=torch.float32, device=qweight.device)
    for group in range(qzeros.shape[0]):
        rows_in_group = (g_idx == group).nonzero().flatten()
        if rows_in_group.numel() == 0:
            continue
        zero_words = qzeros[group]
        zeros = ((zero_words[column_ids // 8] >> (4 * (column_ids % 8))) & 15).to(torch.int32)
        zero[rows_in_group] = zeros[None, :]
        scale[rows_in_group] = scales[group].float()
    return (codes - zero).to(torch.float32) * scale


def _peak_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / _MIB


def _act_order_inputs(k, n, groups, device):
    group_size = k // groups
    labels = torch.arange(k, device=device, dtype=torch.int32) // group_size
    permutation = torch.randperm(k, generator=torch.Generator().manual_seed(2026)).to(device)
    g_idx = labels[permutation]
    packed_row = torch.arange(k // 8, device=device, dtype=torch.int32)[:, None]
    lane = torch.arange(8, device=device, dtype=torch.int32)[None, :]
    nibbles = ((packed_row * 8 + lane) % 7) + 1
    qweight = (
        (nibbles << (lane * 4)).sum(dim=1).to(torch.int32).unsqueeze(1).expand(-1, n).contiguous()
    )
    qzeros = torch.full((groups, n // 8), 0x22222222, dtype=torch.int32, device=device)
    scales = torch.full((groups, n), 0.5, dtype=torch.float16, device=device)
    q_perm = torch.empty((k,), dtype=torch.short, device=device)
    q_invperm = torch.empty_like(q_perm)
    return qweight, qzeros, scales, q_perm, q_invperm, g_idx.cpu()


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_act_order_reorder_matches_torch_oracle(kind):
    device = torch.device("cuda")
    k, n, groups, group_size = _K, _N, 32, _GROUP
    qweight, qzeros, scales, q_perm, q_invperm, g_idx = _act_order_inputs(k, n, groups, device)
    original = _decode_checkpoint(
        qweight, qzeros, scales, g_idx.to(device), group_size
    )
    expected_order = torch.argsort(g_idx, stable=True).to(torch.int64)
    expected_inverse = torch.argsort(expected_order, stable=True)
    make = exllamav2_make_q_matrix if kind == "gptq" else exllamav2_awq_make_q_matrix
    handle = make(
        qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
    )
    try:
        assert torch.equal(
            q_perm.cpu().to(torch.int64) & 0xFFFF,
            expected_order,
        )
        assert torch.equal(
            q_invperm.cpu().to(torch.int64) & 0xFFFF,
            expected_inverse,
        )
        reordered = _decode_runtime(qweight, qzeros, scales, group_size)
        torch.testing.assert_close(
            reordered, original[expected_order], rtol=0.0, atol=0.0
        )
    finally:
        exllamav2_free_q_matrix(handle, awq=(kind == "awq"))


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_act_order_staging_is_bounded_allocator_scratch(kind):
    device = torch.device("cuda")
    k, n, groups = _K, _N, 32
    qweight, qzeros, scales, q_perm, q_invperm, g_idx = _act_order_inputs(k, n, groups, device)
    make = exllamav2_make_q_matrix if kind == "gptq" else exllamav2_awq_make_q_matrix
    handles = []

    def call():
        handle = make(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )
        handles.append(handle)

    peak = _peak_mib(call)
    for handle in handles:
        exllamav2_free_q_matrix(handle, awq=(kind == "awq"))
    # A 4096 x 11008 packed layer is 21.5 MiB.  The 4 MiB staging budget keeps
    # the transient allocation under 8 MiB, and it must be visible to the
    # Torch allocator rather than an untracked full-size cudaMalloc.
    assert 0.0 < peak <= 8.0, f"{kind} act-order staging peak {peak:.1f} MiB outside (0, 8]"


@pytest.mark.parametrize("rows", [1, 8, 16, 64, 512, 2048])
def test_gptq_desc_act_forward_matches_fp64_oracle(rows):
    device = torch.device("cuda")
    k, n, groups = 512, 768, 4
    group_size = k // groups
    layer = (
        ExllamaV2Linear(
            bits=4,
            group_size=group_size,
            desc_act=True,
            sym=True,
            in_features=k,
            out_features=n,
            bias=False,
            register_buffers=True,
        )
        .cuda()
        .eval()
    )
    rows_idx = torch.arange(k, device=device, dtype=torch.int32)
    cols_idx = torch.arange(n, device=device, dtype=torch.int32)
    labels = rows_idx // group_size
    permutation = torch.randperm(k, generator=torch.Generator().manual_seed(99)).to(device)
    g_idx = labels[permutation]
    codes = 1 + ((rows_idx[:, None] + cols_idx[None, :]) % 5)
    zeros_by_group = torch.stack(
        [torch.full((n,), 2 + group, dtype=torch.int32, device=device) for group in range(groups)]
    )
    scales_by_group = torch.stack(
        [torch.full((n,), 0.25 * (group + 1), dtype=torch.float16, device=device) for group in range(groups)]
    )
    with torch.no_grad():
        layer.qweight.copy_(_pack_linear(codes))
        layer.qzeros.copy_(
            (
                zeros_by_group.reshape(groups, n // 8, 8)
                << (torch.arange(8, device=device, dtype=torch.int32) * 4)[None, None, :]
            ).sum(dim=2)
        )
        layer.scales.copy_(scales_by_group)
        layer.g_idx.copy_(g_idx)
    layer = gptqmodel_post_init(layer).eval()

    selected = torch.arange(0, k, 64, device=device)
    x = torch.zeros((rows, k), dtype=torch.float16, device=device)
    for row in range(rows):
        signs = 1 - 2 * ((torch.arange(selected.numel(), device=device) + row) % 2)
        x[row, selected] = signs.to(torch.float16)
    weight = (
        (codes - zeros_by_group[g_idx.to(torch.int64)]).to(torch.float64)
        * scales_by_group[g_idx.to(torch.int64)].to(torch.float64)
    )
    expected = (x.to(torch.float64) @ weight).to(torch.float16)
    with torch.inference_mode():
        actual = layer(x)
    assert torch.equal(actual, expected), (actual.float() - expected.float()).abs().max().item()
