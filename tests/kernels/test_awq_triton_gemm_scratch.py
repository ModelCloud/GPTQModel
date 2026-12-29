# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AWQ Triton GEMM must not stage a full output-dtype or widened-scale plane.

``awq_gemm_triton`` allocated the result in an accumulator dtype and cast it
after the kernel; FP16 scales also allocated a full FP32 copy of the scale
table for BF16 activations. The kernel can write the requested output dtype
directly and consume the scale dtype as stored, so the only transient plane is
the output itself.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.quantization.awq.modules.triton.gemm import awq_gemm_triton
from gptqmodel.quantization.awq.quantize import scale as awq_scale


MIB = 1024 * 1024
GROUP_SIZE = 128

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    packed = torch.zeros((codes.shape[0], codes.shape[1] // 8), dtype=torch.int32, device=codes.device)
    for lane, source in enumerate(order):
        packed |= (codes[:, source::8].to(torch.int32) & 0xF) << (4 * lane)
    return packed


def _buffers(rows, in_features, out_features, *, activation_dtype, scale_dtype, seed=7):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    codes = torch.randint(0, 16, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, 16, (groups, out_features), generator=generator, dtype=torch.int32)
    scales = (torch.rand(groups, out_features, generator=generator, dtype=torch.float32) * 0.02 + 0.001).to(scale_dtype)
    x = torch.randn(rows, in_features, generator=generator).to(activation_dtype)
    qweight = _pack_codes(codes).cuda()
    qzeros = _pack_codes(zeros).cuda()
    return x.cuda(), qweight, qzeros, scales.cuda(), codes, zeros, scales


def _peak_delta(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, out


def _oracle(x, codes, zeros, scales):
    group_index = torch.arange(codes.shape[0], device=codes.device) // GROUP_SIZE
    weight = (
        (codes.double() - zeros.double()[group_index]) * scales.double()[group_index]
    )
    return x.detach().cpu().double() @ weight


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("activation_dtype", "scale_dtype", "output_dtype"),
    [
        (torch.float16, torch.float16, torch.float16),
        (torch.float16, torch.float32, torch.float16),
        (torch.bfloat16, torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float32, torch.bfloat16),
        (torch.float16, torch.float16, torch.float32),
    ],
)
@requires_cuda
def test_awq_gemm_single_split_allocates_only_the_output(
    activation_dtype, scale_dtype, output_dtype
):
    rows, in_features, out_features = 2048, 4096, 4096
    x, qweight, qzeros, scales, codes, zeros, host_scales = _buffers(
        rows, in_features, out_features,
        activation_dtype=activation_dtype,
        scale_dtype=scale_dtype,
    )
    with torch.inference_mode():
        peak, out = _peak_delta(
            lambda: awq_gemm_triton(
                x, qweight, scales, qzeros, 1,
                fp32_accum=True, output_dtype=output_dtype,
            )
        )
        expected = _oracle(x, codes, zeros, host_scales)

    assert out.shape == (rows, out_features)
    assert out.dtype == output_dtype
    assert torch.isfinite(out).all()
    # The fused kernel accumulates in FP64 for wide scales and FP32 otherwise.
    # Compare within a few output-dtype ULPs of the peak oracle magnitude.
    delta = (out.detach().cpu().double() - expected).abs()
    peak_value = max(expected.abs().max().item(), 1.0)
    tolerance = max(4 * torch.finfo(output_dtype).eps * peak_value, 1e-3 * peak_value)
    assert delta.max().item() <= tolerance, f"max error {delta.max().item()} > {tolerance}"

    output_bytes = rows * out_features * output_dtype.itemsize
    # The old cast plane added at least one full output-sized tensor, and a
    # BF16/FP16-scale call also copied the whole scale table to FP32.
    assert peak <= output_bytes + 2 * MIB, (
        f"peak {peak / MIB:.2f} MiB exceeds output {output_bytes / MIB:.2f} MiB + 2 MiB"
    )


@pytest.mark.cuda
@requires_cuda
def test_awq_gemm_split_k_still_matches_oracle():
    rows, in_features, out_features = 16, 1024, 1024
    x, qweight, qzeros, scales, codes, zeros, host_scales = _buffers(
        rows, in_features, out_features,
        activation_dtype=torch.float16,
        scale_dtype=torch.float16,
    )
    with torch.inference_mode():
        out = awq_gemm_triton(
            x, qweight, scales, qzeros, 2,
            fp32_accum=True, output_dtype=torch.float16,
        )
        expected = _oracle(x, codes, zeros, host_scales)
    assert out.dtype == torch.float16
    delta = (out.detach().cpu().double() - expected).abs()
    tolerance = 4 * torch.finfo(torch.float16).eps * max(expected.abs().max().item(), 1.0)
    assert delta.max().item() <= tolerance


def _clip_oracle(weight, max_val):
    rows, groups = max_val.shape[:2]
    view = weight.reshape(rows, groups, -1)
    return torch.where(
        view > max_val,
        max_val,
        torch.where(view < -max_val, -max_val, view),
    ).reshape(weight.shape)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@requires_cuda
def test_awq_clip_triton_matches_oracle_without_weight_plane(dtype):
    rows, in_features, groups = 4096, 4096, 32
    max_val = (torch.rand(rows, groups, 1) * 2).to(dtype).cuda()
    weight = (torch.randn(rows, in_features) * 4).to(dtype).cuda()
    bound = max_val[0, 0, 0]
    weight[0, 0] = bound
    weight[0, 1] = -bound
    weight[0, 2] = torch.nextafter(bound, torch.tensor(float("inf"), dtype=dtype, device="cuda"))
    weight[0, 3] = torch.nextafter(bound, torch.tensor(float("-inf"), dtype=dtype, device="cuda"))
    weight[1, 0] = float("inf")
    weight[1, 1] = float("-inf")
    weight[1, 2] = float("nan")
    weight[1, 3] = -0.0

    layer = nn.Linear(in_features, rows, bias=False, dtype=dtype).cuda()
    layer.weight.data = weight
    module = nn.Sequential(layer)
    expected = _clip_oracle(weight.clone(), max_val)

    peak, _ = _peak_delta(
        lambda: awq_scale.apply_clip(module, [("0", max_val)])
    )

    assert torch.allclose(
        layer.weight, expected, rtol=0, atol=0, equal_nan=True
    )
    assert peak <= MIB, f"clip peak {peak / MIB:.2f} MiB exceeded 1 MiB"


@pytest.mark.cuda
@requires_cuda
def test_awq_clip_small_and_strided_weights_keep_oracle_values():
    for rows, in_features, noncontiguous in [(512, 512, False), (1024, 1024, True)]:
        max_val = (torch.rand(rows, in_features // 32, 1) * 2).cuda()
        weight = (torch.randn(rows, in_features) * 4).cuda()
        layer = nn.Linear(in_features, rows, bias=False).cuda()
        layer.weight.data = weight.t().contiguous().t() if noncontiguous else weight
        original = layer.weight.detach().clone()
        expected = _clip_oracle(original, max_val)
        awq_scale.apply_clip(nn.Sequential(layer), [("0", max_val)])
        assert torch.allclose(layer.weight, expected, rtol=0, atol=0)
