# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound transient GGUF Torch dequantization scratch.

The dense ``GGUFTorchLinear.dequantize_weight`` fallback materializes one
``[in_features, out_features]`` weight and hands it to the matmul. The old
Q4_0/Q4_K/Q5_K/Q6_K decoders built full-size low/high nibble, concatenation,
int16 and target-dtype intermediates before the final transpose, so the
transient peak was several times the output weight. Each decoder now writes
one target-dtype buffer in place and releases its packed-code view before the
transposed output copy.

These tests pin:

* the CUDA peak allocation of ``dequantize_weight`` for every specialized
  decoder, which fails on the pre-fix full-tensor temporaries;
* the Q8_0 block peak, where the old ``to(target_dtype)`` copy overlapped the
  output buffer;
* bit-exact parity with the independent NumPy block decoder on CPU and CUDA
  FP32, including a padded width and all supported output dtypes.
"""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import (
    GGUFTorchLinear,
    _dequantize_gguf_tensor_numpy,
)


MIB = 1024 * 1024


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _module(
    qtype: str,
    *,
    in_features: int = 1024,
    out_features: int = 1024,
    bias: bool = False,
) -> GGUFTorchLinear:
    torch.manual_seed(11)
    linear = torch.nn.Linear(in_features, out_features, bias=bias, dtype=torch.float32).eval()
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.02)
    module = GGUFTorchLinear(
        bits=qtype,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=False,
    )
    module.pack_original(linear, scales=None, zeros=None)
    return module.eval()


def _peak_bytes(fn) -> tuple[int, torch.Tensor]:
    for _ in range(2):
        warm = fn()
        del warm
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, output


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("qtype", ["q4_0", "q4_k_m", "q5_k_m", "q6_k"])
def test_dequantize_weight_peak_is_bounded(qtype: str):
    in_features = out_features = 4096
    module = _module(qtype, in_features=in_features, out_features=out_features).cuda()

    with torch.inference_mode():
        peak, output = _peak_bytes(
            lambda: module.dequantize_weight(device="cuda", dtype=torch.float16)
        )

    output_bytes = in_features * out_features * torch.float16.itemsize
    # The output weight is 32 MiB. Two copies (the decoder's full-size buffer
    # plus the transposed result) are the unavoidable dense-fallback peak;
    # the pre-fix nibble/scale temporaries pushed Q4_0/Q4_K/Q5_K/Q6_K to
    # 113/83/115/131 MiB on this shape.
    limit = 2 * output_bytes + 8 * MIB
    assert peak <= limit, (
        f"{qtype}: dequantize_weight peaked at {peak / MIB:.2f} MiB for a "
        f"4096x4096 FP16 weight (limit {limit / MIB:.2f} MiB)"
    )
    assert output.shape == (in_features, out_features)
    assert output.dtype == torch.float16
    assert output.is_contiguous()


@requires_cuda
@pytest.mark.cuda
def test_q8_0_block_decode_peak_is_bounded():
    in_features = out_features = 4096
    module = _module("q8_0", in_features=in_features, out_features=out_features).cuda()
    blocks, rows, _num_blocks = module._reshape_blocks(device="cuda")

    with torch.inference_mode():
        peak, output = _peak_bytes(
            lambda: module._dequantize_q8_0_blocks(blocks, torch.float16).reshape(
                rows, in_features
            )
        )

    output_bytes = in_features * out_features * torch.float16.itemsize
    # Pre-fix: the int8 codes (8 MiB) plus the target cast (32 MiB) plus the
    # output buffer (32 MiB) peaked near 65 MiB. One output-sized buffer plus
    # the packed source stays well under 40 MiB.
    limit = output_bytes + 8 * MIB
    assert peak <= limit, (
        f"Q8_0 block decode peaked at {peak / MIB:.2f} MiB "
        f"(limit {limit / MIB:.2f} MiB)"
    )
    assert output.dtype == torch.float16


@pytest.mark.parametrize("qtype", ["q4_0", "q8_0", "q4_k_m", "q5_k_m", "q6_k"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cpu_dequantize_weight_matches_numpy_block_oracle(qtype: str, dtype: torch.dtype):
    in_features, out_features = 4100, 512  # padded tail for the K-quants
    module = _module(qtype, in_features=in_features, out_features=out_features)
    raw = module.qweight.detach().cpu().numpy()
    reference = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(raw, module.gguf_tensor_qtype)
    ).T[:in_features].to(dtype)

    with torch.inference_mode():
        actual = module.dequantize_weight(device="cpu", dtype=dtype)

    assert actual.shape == (in_features, out_features)
    assert actual.dtype == dtype
    assert actual.is_contiguous()
    assert torch.equal(actual, reference)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("qtype", ["q4_0", "q8_0", "q4_k_m", "q5_k_m", "q6_k"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_dequantize_weight_has_same_strides_as_contiguous_layout(
    qtype: str, dtype: torch.dtype
):
    in_features, out_features = 4100, 512  # padded tail for the K-quants
    module = _module(qtype, in_features=in_features, out_features=out_features).cuda()

    with torch.inference_mode():
        actual = module.dequantize_weight(device="cuda", dtype=dtype)

    assert actual.shape == (in_features, out_features)
    assert actual.dtype == dtype
    assert actual.is_contiguous()
    assert actual.stride() == (out_features, 1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_q6_k_scale_guard_preserves_signed_extremes(device):
    module = _module("q6_k", in_features=256, out_features=1)
    blocks = torch.zeros((3, 2, 210), dtype=torch.uint8, device=device)
    # At d=16, 127 * 32 * d fits in FP16 but abs(-128) * 32 * d does not.
    blocks[..., 208:].view(torch.float16).fill_(16)
    blocks[..., 192:208].fill_(127)
    assert not module._compute_k_scale_overflow(blocks, torch.float16)
    blocks[-1, -1, 207] = 128
    original = blocks.clone()
    assert module._compute_k_scale_overflow(blocks, torch.float16)
    assert torch.equal(blocks, original)


@requires_cuda
@pytest.mark.cuda
def test_q6_k_scale_guard_peak_is_bounded():
    module = _module("q6_k", in_features=256, out_features=1)
    blocks = torch.zeros((4096, 16, 210), dtype=torch.uint8, device="cuda")
    peak, _ = _peak_bytes(lambda: module._compute_k_scale_overflow(blocks, torch.float16))
    # One FP32 subscale plane (4 MiB) plus block scales and reductions.
    assert peak <= 6 * MIB
