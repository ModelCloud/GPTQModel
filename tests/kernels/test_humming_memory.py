# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Peak-memory regressions for the Humming conversion path.

Humming's post_init() converts a checkpoint layer into padded packed operands.
The checkpoint tensors and the converted, padded and repacked copies must not
overlap as full-size allocations, and unused checkpoint fields must be released.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.humming import (
    AwqHummingLinear,
    HummingFP8Linear,
    HummingLinear,
)
from gptqmodel.utils.humming import (
    humming_import_exception,
    humming_supported_device_indices,
)
from tests.accelerator_gates import cuda_only_skip_reason


def _skip_reason() -> str | None:
    rocm_reason = cuda_only_skip_reason("Humming")
    if rocm_reason is not None:
        return rocm_reason
    if humming_import_exception is not None:
        return f"humming-kernels is not installed: {humming_import_exception}"
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if not humming_supported_device_indices():
        return "Humming requires SM75+; no visible device is supported"
    return None


_SKIP_REASON = _skip_reason()
requires_humming = pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")


def _device() -> torch.device:
    return torch.device("cuda", humming_supported_device_indices()[0])


def _pack_gptq(codes: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    out_features, in_features = codes.shape
    words = torch.zeros((in_features // pack_factor, out_features), dtype=torch.int64)
    for index in range(pack_factor):
        field = codes[:, index::pack_factor].T.to(torch.int64) & mask
        words |= field << (bits * index)
    return words.to(torch.int32)


def _pack_gptq_zeros(zeros: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    out_features, groups = zeros.shape
    words = torch.zeros((groups, out_features // pack_factor), dtype=torch.int64)
    for index in range(pack_factor):
        field = zeros.T[:, index::pack_factor].to(torch.int64) & mask
        words |= field << (bits * index)
    return words.to(torch.int32)


def _pack_awq(codes: torch.Tensor, bits: int) -> torch.Tensor:
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    rows, columns = codes.shape
    grouped = (codes.to(torch.int64) & ((1 << bits) - 1)).reshape(
        rows, columns // 8, 8
    )
    grouped = grouped[:, :, order]
    words = torch.zeros((rows, columns // 8), dtype=torch.int64)
    for index in range(8):
        words |= grouped[:, :, index] << (bits * index)
    return words.to(torch.int32)


def _quantize(weight: torch.Tensor, bits: int, group_size: int, sym: bool):
    out_features, in_features = weight.shape
    levels = (1 << bits) - 1
    half_range = 1 << (bits - 1)
    groups = in_features // group_size
    codes = torch.empty_like(weight)
    scales = torch.empty((out_features, groups), dtype=weight.dtype)
    zeros = torch.empty((out_features, groups), dtype=weight.dtype)
    for group in range(groups):
        block = weight[:, group * group_size : (group + 1) * group_size]
        if sym:
            scale = block.abs().amax(dim=1, keepdim=True) / (half_range - 1)
            zero = torch.full_like(scale, float(half_range))
        else:
            low = block.amin(dim=1, keepdim=True)
            high = block.amax(dim=1, keepdim=True)
            scale = (high - low) / levels
            zero = torch.round(-low / scale.clamp_min(torch.finfo(weight.dtype).eps))
            zero = zero.clamp(0, levels)
        scale = scale.clamp_min(torch.finfo(weight.dtype).eps)
        codes[:, group * group_size : (group + 1) * group_size] = torch.round(
            block / scale + zero
        ).clamp_(0, levels)
        scales[:, group] = scale.squeeze(1)
        zeros[:, group] = zero.squeeze(1)
    return codes, scales, zeros


def _payload_bytes(module: torch.nn.Module) -> int:
    tensors = list(module.parameters()) + list(module.buffers())
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def _measure_post_init_peak(module: torch.nn.Module) -> int:
    device = next(
        t.device
        for t in (*module.parameters(), *module.buffers())
        if isinstance(t, torch.Tensor) and t.numel() > 0
    )
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    module.post_init()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) - base


def _make_gptq(
    *, sym: bool, in_features: int = 4096, out_features: int = 4096
) -> HummingLinear:
    bits, group_size = 4, 128
    dtype = torch.float16
    torch.manual_seed(101)
    weight = torch.randn((out_features, in_features), dtype=dtype) * 0.5
    codes, scales, zeros = _quantize(weight, bits=bits, group_size=group_size, sym=sym)

    module = HummingLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=sym,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        dtype=dtype,
    )
    module.qweight = torch.nn.Parameter(_pack_gptq(codes, bits), requires_grad=False)
    module.scales = torch.nn.Parameter(scales.T.contiguous(), requires_grad=False)
    module.qzeros = torch.nn.Parameter(_pack_gptq_zeros(zeros, bits), requires_grad=False)
    module.g_idx = torch.nn.Parameter(
        torch.arange(in_features, dtype=torch.int32) // group_size,
        requires_grad=False,
    )
    module.qzero_format(format=2)
    return module.to(device=_device())


def _make_fp8_row() -> HummingFP8Linear:
    in_features, out_features = 4096, 4096
    dtype = torch.float16
    torch.manual_seed(202)
    source = torch.randn(out_features, in_features) * 0.05
    module = HummingFP8Linear(
        bits=8,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        weight_scale_method="row",
        weight_scale_semantics="inverse",
        dtype=dtype,
    ).to(device=_device())
    multiplier = (448.0 / source.abs().amax(dim=1).clamp_min(1e-8)).float()
    codes = (source / multiplier.view(-1, 1)).to(torch.float8_e4m3fn)
    module.weight.copy_(codes.to(_device()))
    module.weight_scale_inv.copy_(multiplier.reciprocal().to(_device()))
    return module


def _make_awq(
    *, in_features: int = 4096, out_features: int = 4096
) -> AwqHummingLinear:
    bits, group_size = 4, 128
    dtype = torch.float16
    torch.manual_seed(202)
    weight = torch.randn((out_features, in_features), dtype=dtype) * 0.5
    codes, scales, zeros = _quantize(weight, bits=bits, group_size=group_size, sym=False)

    module = AwqHummingLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int32,
        dtype=dtype,
    )
    module.qweight = torch.nn.Parameter(
        _pack_awq(codes.T.contiguous(), bits), requires_grad=False
    )
    module.scales = torch.nn.Parameter(scales.T.contiguous(), requires_grad=False)
    module.qzeros = torch.nn.Parameter(
        _pack_awq(zeros.T.contiguous(), bits), requires_grad=False
    )
    module.bias = torch.randn(out_features, dtype=dtype)
    return module.to(device=_device())


def _make_mxfp4() -> torch.nn.Module:
    from gptqmodel.nn_modules.qlinear.humming import HummingMXFP4Linear
    from gptqmodel.quantization.macaq import (
        mxfp4_rtn_signed_index,
        pack_mxfp4_from_signed_index,
    )

    in_features, out_features = 4096, 4096
    torch.manual_seed(303)
    weight = torch.randn(out_features, in_features, device=_device()) * 0.05
    index, log2_scale, *_ = mxfp4_rtn_signed_index(weight)
    packed, scales = pack_mxfp4_from_signed_index(index, log2_scale)

    module = HummingMXFP4Linear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        dtype=torch.float16,
    ).to(device=_device())
    module.W_packed.copy_(packed)
    module.W_scales.copy_(scales.view(torch.uint8))
    return module


@requires_humming
@pytest.mark.parametrize("sym", [True, False])
def test_gptq_humming_post_init_peak_is_bounded(sym: bool):
    module = _make_gptq(sym=sym)
    payload = _payload_bytes(module)
    peak = _measure_post_init_peak(module)

    # The checkpoint source, converted, padded and repacked weight tensors
    # must not all overlap: the peak stays within two packed-weight copies.
    assert peak <= 2 * payload, f"post_init peak {peak} > 2 * payload {2 * payload}"
    # g_idx is not consumed after conversion and must not stay resident.
    assert module.g_idx.numel() == 0


@requires_humming
def test_fp8_humming_post_init_peak_is_bounded():
    module = _make_fp8_row()
    weight_bytes = module.weight.numel() * module.weight.element_size()
    peak = _measure_post_init_peak(module)

    # The source E4M3 weight is released before the repacked FP8 operand is
    # written; only one extra full-size weight may be transiently live.
    assert peak <= int(1.5 * weight_bytes), f"post_init peak {peak} > 1.5 * weight"


@requires_humming
def test_mxfp4_humming_post_init_peak_is_bounded():
    module = _make_mxfp4()
    payload = _payload_bytes(module)
    peak = _measure_post_init_peak(module)
    assert peak <= int(1.75 * payload), f"post_init peak {peak} > 1.75 * payload"


@requires_humming
def test_awq_humming_post_init_peak_is_bounded():
    module = _make_awq()
    payload = _payload_bytes(module)
    peak = _measure_post_init_peak(module)

    # The tiled AWQ converter must not materialize the full unpacked and
    # transposed weight planes alongside the checkpoint and final operands.
    assert peak <= int(1.5 * payload), f"post_init peak {peak} > 1.5 * payload {payload}"


@requires_humming
def test_humming_forward_wider_activation_peak_is_bounded():
    module = _make_gptq(sym=True, in_features=512, out_features=256)
    module.post_init()
    rows = 512
    backing = torch.randn(
        rows, module.in_features * 2, dtype=torch.float32, device=_device()
    )
    x = backing[:, ::2]
    assert not x.is_contiguous()

    device = x.device
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = module(x)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    out_bytes = out.numel() * out.element_size()

    assert out.dtype == torch.float32
    # The contiguous fp32 copy and the fp16 kernel input must not overlap with
    # the fp16 result and its fp32 cast; only the two result buffers remain.
    assert peak <= int(1.6 * out_bytes), f"forward peak {peak} > 1.6 * out {out_bytes}"


@requires_humming
def test_humming_forward_nonviewable_wider_activation_peak_is_bounded():
    module = _make_gptq(sym=True, in_features=512, out_features=256)
    module.post_init()
    batch, sequence = 2, 256
    backing = torch.randn(
        sequence, batch, module.in_features, dtype=torch.float32, device=_device()
    )
    x = backing.transpose(0, 1)
    assert not x.is_contiguous()
    assert x.reshape(-1, module.in_features).data_ptr() != x.data_ptr()

    device = x.device
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = module(x)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    out_bytes = out.numel() * out.element_size()

    assert out.dtype == torch.float32
    # Flattening a non-viewable leading layout must not stage a second full
    # plane beside the compute-dtype copy and the fp32 output cast.
    assert peak <= int(1.6 * out_bytes), f"forward peak {peak} > 1.6 * out {out_bytes}"
