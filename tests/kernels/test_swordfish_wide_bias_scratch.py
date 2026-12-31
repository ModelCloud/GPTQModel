# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient scratch for the Swordfish biased wide epilogue.

Swordfish (SM100) cannot execute on the Ada/consumer GPUs available here, so
the tests substitute ``swordfish_dequant_dense`` with a call-local stand-in
that allocates the same per-tile weight panels.  The stand-in also validates
that each column tile addresses the matching packed-weight block and scale /
zero-point slices, so a wrong offset fails the oracle comparison.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear import swordfish as swordfish_module
from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for peak-memory checks"
)

BLOCK_N = 64
BLOCK_K = 64


def _packed_weight(in_features, out_features, bits, device="cuda"):
    words = 512 if bits == 4 else 1024
    return torch.zeros(
        (out_features // BLOCK_N, in_features // BLOCK_K, words),
        dtype=torch.int32,
        device=device,
    )


def _scales(in_features, out_features, group_size, dtype, device="cuda"):
    groups = in_features if group_size == -1 else in_features // group_size
    return torch.empty((groups, out_features), dtype=dtype, device=device)


def _mock_dequant(full_weight, packed, scales, zeros, calls):
    kb = packed.shape[1]
    words = packed.shape[2]
    block_bytes = kb * words * packed.element_size()

    def fake_dequant(
        *,
        b_packed,
        group_scales,
        group_zps,
        num_bits,
        group_size,
        size_k,
        size_n,
        transpose=False,
    ):
        assert transpose is False
        offset_bytes = b_packed.data_ptr() - packed.data_ptr()
        assert offset_bytes >= 0
        start_block = offset_bytes // block_bytes
        assert offset_bytes == start_block * block_bytes
        col_start = start_block * BLOCK_N
        assert size_k == full_weight.shape[0]
        assert size_n % BLOCK_N == 0
        assert b_packed.shape == (size_n // BLOCK_N, kb, words)
        assert b_packed.is_contiguous()
        assert torch.equal(
            group_scales,
            scales[:, col_start : col_start + size_n].contiguous(),
        )
        if zeros is not None:
            assert group_zps is not None
            assert torch.equal(
                group_zps,
                zeros[:, col_start : col_start + size_n].contiguous(),
            )
        else:
            assert group_zps is None
        calls.append((col_start, size_n))
        return full_weight[:, col_start : col_start + size_n].clone()

    return fake_dequant


@requires_cuda
@pytest.mark.cuda
def test_swordfish_wide_bias_prefill_bounds_weight_and_product_scratch():
    torch.manual_seed(0)
    rows, in_features, out_features = 4096, 4096, 4096
    packed = _packed_weight(in_features, out_features, bits=4)
    scales = _scales(in_features, out_features, 128, torch.float16).fill_(0.01)
    full_weight = torch.randn(
        (in_features, out_features), dtype=torch.float16, device="cuda"
    ) * 0.01
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")
    calls = []
    fake = _mock_dequant(full_weight, packed, scales, None, calls)

    def run():
        with mock.patch.object(
            swordfish_module, "swordfish_dequant_dense", side_effect=fake
        ):
            return swordfish_module._wide_bias_linear(
                x,
                packed,
                scales,
                None,
                bias,
                bits=4,
                group_size=128,
                in_features=in_features,
                out_features=out_features,
            )

    run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    calls.clear()
    output = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert output.shape == (rows, out_features)
    assert output.dtype is torch.float16

    # The pre-fix full-weight reconstruction peaks at 104.1 MiB on this shape
    # (32 MiB weight + 64 MiB FP32 product + ~8 MiB cuBLAS workspace).  The
    # tiled path bounds the weight and product to 1024-column panels.
    assert peak < 88 * 1024 * 1024, (
        f"biased Swordfish prefill peak {peak / 1048576:.2f} MiB exceeds 88 MiB"
    )
    assert len(calls) > 1, "large prefill batch did not tile the weight"
    assert max(width for _, width in calls) <= 1024
    assert sum(width for _, width in calls) == out_features
    assert [start for start, _ in calls] == list(range(0, out_features, 1024))


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("with_zero_points", [False, True])
def test_swordfish_wide_bias_tiled_matches_fp64_oracle(dtype, bits, with_zero_points):
    if bits == 8 and with_zero_points:
        pytest.skip("Swordfish 8-bit zero points are not a supported combination")

    torch.manual_seed(1)
    rows, in_features, out_features = 2048, 256, 4096
    group_size = 128
    packed = _packed_weight(in_features, out_features, bits=bits)
    scales = torch.randn(
        (in_features // group_size, out_features),
        dtype=dtype,
        device="cuda",
    )
    zeros = (
        torch.randn_like(scales) if with_zero_points else None
    )
    full_weight = (
        torch.randn((in_features, out_features), dtype=torch.float32, device="cuda")
        * 0.1
    ).to(dtype)
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda") * 0.5
    x = torch.randn((rows, in_features), dtype=dtype, device="cuda")
    calls = []
    fake = _mock_dequant(full_weight, packed, scales, zeros, calls)

    with mock.patch.object(
        swordfish_module, "swordfish_dequant_dense", side_effect=fake
    ):
        actual = swordfish_module._wide_bias_linear(
            x,
            packed,
            scales,
            zeros,
            bias,
            bits=bits,
            group_size=group_size,
            in_features=in_features,
            out_features=out_features,
        )

    assert len(calls) == 4
    assert [width for _, width in calls] == [1024] * 4

    oracle = x.double() @ full_weight.double() + bias.double()
    # Output is rounded to the activation dtype; BF16's unit in the last place
    # is about 0.0078 relative, so the gate carries that storage granularity on
    # top of the 2e-3 FP16 inference acceptance limit.
    output_eps = torch.finfo(dtype).eps
    tolerance = max(2e-3, output_eps) * oracle.abs() + 2e-3
    error = (actual.double() - oracle).abs()
    assert (error <= tolerance).all(), (
        f"max abs error {error.max().item():.6g} exceeds FP64 oracle tolerance"
    )

    # The old single-panel path is an independent parity control for the same
    # reconstructed weight and bias.  Column tiling can pick a different cuBLAS
    # kernel, so the two are compared within the same gate.
    reference = linear_wide_bias(x, full_weight.t(), bias)
    reference_tolerance = (
        max(2e-3, output_eps) * reference.double().abs() + 2e-3
    )
    assert (
        (actual.double() - reference.double()).abs() <= reference_tolerance
    ).all()


@requires_cuda
@pytest.mark.cuda
def test_swordfish_wide_bias_balanced_partial_tile():
    torch.manual_seed(4)
    rows, in_features, out_features = 2048, 128, 1088
    packed = _packed_weight(in_features, out_features, bits=4)
    scales = _scales(in_features, out_features, 128, torch.float16).fill_(0.01)
    full_weight = torch.randn(
        (in_features, out_features), dtype=torch.float16, device="cuda"
    ) * 0.05
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")
    calls = []
    fake = _mock_dequant(full_weight, packed, scales, None, calls)

    with mock.patch.object(
        swordfish_module, "swordfish_dequant_dense", side_effect=fake
    ):
        actual = swordfish_module._wide_bias_linear(
            x,
            packed,
            scales,
            None,
            bias,
            bits=4,
            group_size=128,
            in_features=in_features,
            out_features=out_features,
        )

    # 1088 columns split into two block-aligned, balanced panels rather than
    # a 1024 + 64 remainder.
    assert calls == [(0, 576), (576, 512)]
    oracle = x.double() @ full_weight.double() + bias.double()
    tolerance = 2e-3 * oracle.abs() + 2e-3
    error = (actual.double() - oracle).abs()
    assert (error <= tolerance).all()


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("rows", [1, 16, 512, 1024, 2047])
def test_swordfish_wide_bias_small_batch_keeps_single_gemm(rows):
    torch.manual_seed(2)
    in_features, out_features = 512, 1024
    packed = _packed_weight(in_features, out_features, bits=4)
    scales = _scales(in_features, out_features, 128, torch.float16).fill_(0.01)
    full_weight = torch.randn(
        (in_features, out_features), dtype=torch.float16, device="cuda"
    )
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")
    calls = []
    fake = _mock_dequant(full_weight, packed, scales, None, calls)

    with mock.patch.object(
        swordfish_module, "swordfish_dequant_dense", side_effect=fake
    ):
        actual = swordfish_module._wide_bias_linear(
            x,
            packed,
            scales,
            None,
            bias,
            bits=4,
            group_size=128,
            in_features=in_features,
            out_features=out_features,
        )

    assert calls == [(0, out_features)]
    reference = linear_wide_bias(x, full_weight.t(), bias)
    assert torch.equal(actual, reference)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("reason", ["grad", "noncontiguous_scales"])
def test_swordfish_wide_bias_unsafe_cases_keep_full_path(reason):
    torch.manual_seed(3)
    rows, in_features, out_features = 2048, 256, 1024
    packed = _packed_weight(in_features, out_features, bits=4)
    scales = _scales(in_features, out_features, 128, torch.float16).fill_(0.01)
    full_weight = torch.randn(
        (in_features, out_features), dtype=torch.float16, device="cuda"
    )
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")
    calls = []

    if reason == "grad":
        x.requires_grad_(True)
    else:
        scales = torch.empty(
            (in_features // 128, out_features * 2),
            dtype=torch.float16,
            device="cuda",
        ).fill_(0.01)[:, ::2]
        assert not scales.is_contiguous()
        assert scales.shape[-1] == out_features

    fake = _mock_dequant(full_weight, packed, scales, None, calls)
    with mock.patch.object(
        swordfish_module, "swordfish_dequant_dense", side_effect=fake
    ):
        actual = swordfish_module._wide_bias_linear(
            x,
            packed,
            scales,
            None,
            bias,
            bits=4,
            group_size=128,
            in_features=in_features,
            out_features=out_features,
        )

    assert calls == [(0, out_features)]
    reference = linear_wide_bias(x, full_weight.t(), bias)
    assert torch.equal(actual, reference)
