# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-safety regression tests for QQQ native qqq_gemm operand shapes (#6824).

Verifies that direct callers of ``torch.ops.gptqmodel_qqq.qqq_gemm`` cannot
trigger out-of-bounds GPU reads or writes via mismatched ``B``, ``C``, ``D``,
``s1``, ``s2``, ``s3``, ``workspace``, ``bias``, or ``max_par`` arguments.
"""

import pytest
import torch

from gptqmodel.utils.qqq import qqq_gemm, qqq_runtime_available, qqq_runtime_error
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = [
    pytest.mark.skipif(
        IS_ROCM or not torch.cuda.is_available(),
        reason="CUDA GPU required",
    ),
    pytest.mark.cuda,
]


def _valid_operands(m=4, k=256, n=128, group_size=128, max_par=16, dtype=torch.float16):
    device = torch.device("cuda", 0)
    A = torch.randint(-128, 127, (m, k), dtype=torch.int8, device=device)
    B = torch.zeros((k // 16, n * 2), dtype=torch.int32, device=device)
    C = torch.zeros((max_par * 64, n), dtype=torch.int32, device=device)
    D = torch.empty((m, n), dtype=dtype, device=device)
    s1 = torch.ones((m, 1), dtype=torch.float32, device=device)
    s2 = torch.ones((1, n), dtype=torch.float32, device=device)
    if group_size == -1:
        s3 = torch.empty(0, dtype=torch.float16, device=device)
    else:
        s3 = torch.ones((k // group_size, n), dtype=torch.float16, device=device)
    workspace = torch.zeros(((n + 63) // 64) * max_par, dtype=torch.int32, device=device)
    return A, B, C, D, s1, s2, s3, workspace


def _require_qqq():
    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")


def test_qqq_gemm_accepts_valid_grouped_and_channelwise_operands():
    _require_qqq()
    for group_size in (128, -1):
        A, B, C, D, s1, s2, s3, workspace = _valid_operands(group_size=group_size)
        qqq_gemm(A, B, C, D, s1, s2, s3, workspace, max_par=16)
        torch.cuda.synchronize()
        assert torch.isfinite(D.float()).all()


def test_qqq_gemm_rejects_invalid_weight_b():
    _require_qqq()
    A, B, C, D, s1, s2, s3, workspace = _valid_operands()

    # Undersized packed k-blocks
    bad_k = torch.zeros((B.shape[0] - 1, B.shape[1]), dtype=torch.int32, device=B.device)
    with pytest.raises(RuntimeError, match="packed k-blocks"):
        qqq_gemm(A, bad_k, C, D, s1, s2, s3, workspace, max_par=16)

    # Wrong rank (3-D)
    bad_rank = torch.zeros((16, 16, 4), dtype=torch.int32, device=B.device)
    with pytest.raises(RuntimeError, match="B must be 2-D"):
        qqq_gemm(A, bad_rank, C, D, s1, s2, s3, workspace, max_par=16)

    # Wrong dtype
    bad_dtype = torch.zeros_like(B, dtype=torch.int16)
    with pytest.raises(RuntimeError, match="B dtype must be int32"):
        qqq_gemm(A, bad_dtype, C, D, s1, s2, s3, workspace, max_par=16)

    # Non-contiguous B
    bad_stride = torch.zeros((B.shape[0], B.shape[1] * 2), dtype=torch.int32, device=B.device)[:, ::2]
    with pytest.raises(RuntimeError, match="B must be contiguous"):
        qqq_gemm(A, bad_stride, C, D, s1, s2, s3, workspace, max_par=16)

    # Odd second dimension
    bad_odd = torch.zeros((B.shape[0], B.shape[1] - 1), dtype=torch.int32, device=B.device)
    with pytest.raises(RuntimeError, match="even"):
        qqq_gemm(A, bad_odd, C, D, s1, s2, s3, workspace, max_par=16)


def test_qqq_gemm_rejects_undersized_or_mismatched_reduce_buffer_c():
    _require_qqq()
    A, B, C, D, s1, s2, s3, workspace = _valid_operands(max_par=16)

    # m=4 needs 16 rows; 8 rows is undersized.
    small_c = torch.zeros((8, C.shape[1]), dtype=torch.int32, device=C.device)
    with pytest.raises(RuntimeError, match="C must have shape"):
        qqq_gemm(A, B, small_c, D, s1, s2, s3, workspace, max_par=16)

    # Mismatched N (must derive prob_n from B, not trust C.size(1))
    narrow_c = torch.zeros((C.shape[0], C.shape[1] - 64), dtype=torch.int32, device=C.device)
    with pytest.raises(RuntimeError, match="C must have shape"):
        qqq_gemm(A, B, narrow_c, D, s1, s2, s3, workspace, max_par=16)

    # Wrong dtype
    bad_c_dtype = torch.zeros_like(C, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="C dtype must be int32"):
        qqq_gemm(A, B, bad_c_dtype, D, s1, s2, s3, workspace, max_par=16)


@pytest.mark.parametrize(
    ("m", "max_par", "required_rows"),
    [
        (1, 16, 16),
        (16, 16, 16),
        (17, 16, 32),
        (32, 16, 32),
        (33, 16, 48),
        (49, 16, 64),
        (64, 16, 64),
        (65, 16, 64),
        (127, 16, 64),
        (128, 16, 128),
        (191, 16, 128),
        (192, 16, 192),
        (255, 16, 192),
        (256, 16, 256),
        (256, 2, 128),
    ],
)
def test_qqq_gemm_c_requires_only_the_rows_the_batch_reaches(
    m, max_par, required_rows
):
    _require_qqq()
    n = 128
    A, B, _, D, s1, s2, s3, workspace = _valid_operands(
        m=m, n=n, max_par=max_par
    )
    C = torch.zeros((required_rows, n), dtype=torch.int32, device=A.device)
    qqq_gemm(A, B, C, D, s1, s2, s3, workspace, max_par=max_par)
    torch.cuda.synchronize()
    assert torch.isfinite(D.float()).all()

    too_small = torch.zeros(
        (required_rows - 1, n), dtype=torch.int32, device=A.device
    )
    with pytest.raises(RuntimeError, match="C must have shape"):
        qqq_gemm(A, B, too_small, D, s1, s2, s3, workspace, max_par=max_par)


def test_qqq_gemm_rejects_undersized_output_d():
    _require_qqq()
    A, B, C, D, s1, s2, s3, workspace = _valid_operands()

    narrow_d = torch.empty((D.shape[0], D.shape[1] - 64), dtype=D.dtype, device=D.device)
    with pytest.raises(RuntimeError, match="D must have shape"):
        qqq_gemm(A, B, C, narrow_d, s1, s2, s3, workspace, max_par=16)

    short_d = torch.empty((D.shape[0] - 1, D.shape[1]), dtype=D.dtype, device=D.device)
    with pytest.raises(RuntimeError, match="D must have shape"):
        qqq_gemm(A, B, C, short_d, s1, s2, s3, workspace, max_par=16)


def test_qqq_gemm_rejects_mismatched_scales_workspace_and_max_par():
    _require_qqq()
    A, B, C, D, s1, s2, s3, workspace = _valid_operands()

    # Undersized s1
    bad_s1 = torch.ones((A.shape[0] - 1, 1), dtype=torch.float32, device=A.device)
    with pytest.raises(RuntimeError, match="s1 must have"):
        qqq_gemm(A, B, C, D, bad_s1, s2, s3, workspace, max_par=16)

    # Undersized s2
    bad_s2 = torch.ones((1, D.shape[1] - 64), dtype=torch.float32, device=A.device)
    with pytest.raises(RuntimeError, match="s2 must have"):
        qqq_gemm(A, B, C, D, s1, bad_s2, s3, workspace, max_par=16)

    # Mismatched s3 width
    bad_s3 = torch.ones((s3.shape[0], D.shape[1] - 64), dtype=torch.float16, device=A.device)
    with pytest.raises(RuntimeError, match="s3 second dimension"):
        qqq_gemm(A, B, C, D, s1, s2, bad_s3, workspace, max_par=16)

    for unsupported_group_size in (8, 64):
        bad_s3 = s3.repeat_interleave(128 // unsupported_group_size, dim=0)
        with pytest.raises(RuntimeError, match="one scale row per 128 input features"):
            qqq_gemm(A, B, C, D, s1, s2, bad_s3, workspace, max_par=16)

    # Wrong workspace dtype
    bad_ws = torch.zeros_like(workspace, dtype=torch.int16)
    with pytest.raises(RuntimeError, match="workspace dtype must be int32"):
        qqq_gemm(A, B, C, D, s1, s2, s3, bad_ws, max_par=16)

    # Non-positive max_par
    with pytest.raises(RuntimeError, match="max_par must be positive"):
        qqq_gemm(A, B, C, D, s1, s2, s3, workspace, max_par=0)

    # CPU tensor passed alongside CUDA A
    with pytest.raises(RuntimeError, match="same device"):
        qqq_gemm(A, B.cpu(), C, D, s1, s2, s3, workspace, max_par=16)
