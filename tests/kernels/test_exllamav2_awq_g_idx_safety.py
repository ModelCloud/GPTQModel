# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-safety regression tests for ExLlamaV2 AWQ make_q_matrix_awq (#6820).

Verifies that direct callers of the native ExLlamaV2 AWQ torch.ops entry point
cannot trigger host heap out-of-bounds writes, short prefix-sum truncation, or
infinite loops via untrusted ``gptq_g_idx`` or ``groups == 0`` inputs.
"""

import pytest
import torch

from gptqmodel.utils.exllamav2 import (
    exllamav2_awq_make_q_matrix,
    exllamav2_free_q_matrix,
)
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = [
    pytest.mark.skipif(
        IS_ROCM or not torch.cuda.is_available(),
        reason="CUDA GPU required",
    ),
    pytest.mark.cuda,
]


def _awq_tensors(in_features=128, out_features=64, groups=4):
    device = torch.device("cuda", 0)
    qweight = torch.zeros(
        (in_features // 8, out_features), dtype=torch.int32, device=device
    )
    qzeros = torch.zeros(
        (groups, out_features // 8), dtype=torch.int32, device=device
    )
    scales = torch.ones(
        (groups, out_features), dtype=torch.float16, device=device
    )
    q_perm = torch.empty((in_features,), dtype=torch.short, device=device)
    q_invperm = torch.empty((in_features,), dtype=torch.short, device=device)
    return qweight, qzeros, scales, q_perm, q_invperm


def test_make_q_matrix_awq_rejects_zero_groups():
    qweight, qzeros, scales, _, _ = _awq_tensors(in_features=128, out_features=64, groups=0)
    with pytest.raises(RuntimeError, match="at least one scale group"):
        exllamav2_awq_make_q_matrix(
            qweight, None, None, None, None, None, qzeros, scales, None
        )


def test_make_q_matrix_awq_rejects_cuda_g_idx():
    qweight, qzeros, scales, q_perm, q_invperm = _awq_tensors()
    g_idx = torch.zeros((128,), dtype=torch.int32, device=qweight.device)
    with pytest.raises(RuntimeError, match="CPU tensor"):
        exllamav2_awq_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )


def test_make_q_matrix_awq_rejects_mismatched_scale_groups():
    qweight, qzeros, scales, _, _ = _awq_tensors()
    with pytest.raises(RuntimeError, match="scales and zeros must have the same number of groups"):
        exllamav2_awq_make_q_matrix(
            qweight, None, None, None, None, None, qzeros, scales[:-1], None
        )


@pytest.mark.parametrize("bad_len", [64, 256])
def test_make_q_matrix_awq_rejects_mismatched_g_idx_length(bad_len):
    qweight, qzeros, scales, q_perm, q_invperm = _awq_tensors()
    g_idx = torch.zeros((bad_len,), dtype=torch.int32, device="cpu")
    with pytest.raises(RuntimeError, match="entries but the weight has"):
        exllamav2_awq_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )


@pytest.mark.parametrize("bad_value", [-1, 4, 1_000_000])
def test_make_q_matrix_awq_rejects_out_of_range_g_idx(bad_value):
    qweight, qzeros, scales, q_perm, q_invperm = _awq_tensors()
    g_idx = torch.zeros((128,), dtype=torch.int32, device="cpu")
    g_idx[17] = bad_value
    with pytest.raises(RuntimeError, match=r"gptq_g_idx must be in \[0, 3\]"):
        exllamav2_awq_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )


def test_make_q_matrix_awq_rejects_missing_perm_buffers_with_g_idx():
    qweight, qzeros, scales, _, _ = _awq_tensors()
    g_idx = torch.arange(128, dtype=torch.int32, device="cpu") // 32
    with pytest.raises(RuntimeError, match="q_perm"):
        exllamav2_awq_make_q_matrix(
            qweight, None, None, None, None, None, qzeros, scales, g_idx
        )


def test_make_q_matrix_awq_valid_act_order_and_large_group_prefix_sum():
    # Group 0 holds 36864 rows (>= 32768), which previously overflowed the
    # signed `short` prefix-sum accumulator in make_sequential().
    in_features, out_features, groups = 65536, 64, 2
    qweight, qzeros, scales, q_perm, q_invperm = _awq_tensors(
        in_features=in_features, out_features=out_features, groups=groups
    )
    # A repeated nibble survives the kernel's within-word shuffle. Distinct
    # packed rows still reveal whether each eight-row block moved as expected.
    packed_rows = torch.arange(qweight.shape[0], dtype=torch.int32, device=qweight.device)
    packed_rows = (packed_rows % 5 + 1) * 0x11111111
    qweight.copy_(packed_rows[:, None].expand_as(qweight))
    g_idx = torch.cat(
        [
            torch.ones((in_features - 36864,), dtype=torch.int32),
            torch.zeros((36864,), dtype=torch.int32),
        ]
    )

    stream = torch.cuda.Stream(device=qweight.device)
    stream.wait_stream(torch.cuda.current_stream(qweight.device))
    with torch.cuda.stream(stream):
        handle = exllamav2_awq_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )
    torch.cuda.current_stream(qweight.device).wait_stream(stream)
    try:
        assert handle != 0
        expected = torch.argsort(g_idx, stable=True)
        assert torch.equal(q_perm.cpu().to(torch.int64) & 0xFFFF, expected)
        assert torch.equal(q_invperm.cpu().to(torch.int64) & 0xFFFF, expected.argsort())
        expected_rows = packed_rows[expected[::8].to(qweight.device) // 8]
        torch.testing.assert_close(qweight, expected_rows[:, None].expand_as(qweight))
    finally:
        exllamav2_free_q_matrix(handle, awq=True)


def test_make_q_matrix_awq_rejects_rows_beyond_the_permutation_width():
    in_features = 65536 + 8
    qweight, qzeros, scales, q_perm, q_invperm = _awq_tensors(in_features=in_features)
    g_idx = torch.zeros(in_features, dtype=torch.int32, device="cpu")
    with pytest.raises(RuntimeError, match="act-order supports at most 65536 rows"):
        exllamav2_awq_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )


def test_make_q_matrix_awq_already_shuffled_skips_g_idx():
    qweight, qzeros, scales, _, _ = _awq_tensors()
    ignored_g_idx = torch.full((4,), 999, dtype=torch.int32, device="cpu")
    handle = exllamav2_awq_make_q_matrix(
        qweight,
        None,
        None,
        None,
        None,
        None,
        qzeros,
        scales,
        ignored_g_idx,
        already_shuffled=True,
    )
    try:
        assert handle != 0
    finally:
        exllamav2_free_q_matrix(handle, awq=True)
