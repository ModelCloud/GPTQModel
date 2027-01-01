# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import numpy as np  # noqa: F401  (used by the extracted reference below)
import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, pack_intweight
from gptqmodel.utils.gemv import calculate_zeros_width


# The reference below is the exact pre-vectorization implementation, extracted
# verbatim from git history so the comparison is against the real old code.
def _reference_pack_intweight(unpacked_qweight, interleave, kstride):
    # unpacked_qweight: [N, K]
    N = unpacked_qweight.shape[0]
    K = unpacked_qweight.shape[1]

    Packed_Kernel = unpacked_qweight.cpu().numpy().reshape(N, K // 32, 32)
    # np.arange(32).reshape(4, 4, 2).transpose(1, 0, 2) => [0, 1, 8, 9, 16, 17, 24, 25, ...]
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 4, 4, 2).transpose(0, 1, 3, 2, 4)
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 32)

    # reorder each 8 weights for fast dequantization
    # [0, 1, 2, 3, 4, 5, 6, 7] => [0, 2, 4, 6, 1, 3, 5, 7]
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 4, 8)
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 4, 4, 2).transpose(0, 1, 2, 4, 3)
    Packed_Kernel = Packed_Kernel.reshape(N, K)

    # interleaving every four rows
    Packed_Kernel = Packed_Kernel.reshape(
        N // interleave, interleave, K // kstride, kstride
    )
    # N // 4, K // 64, 4, 64
    Packed_Kernel = Packed_Kernel.transpose(0, 2, 1, 3)
    Packed_Kernel = Packed_Kernel.reshape(
        N // interleave, K // kstride, kstride, interleave
    )
    # Packing -> (N // 4, K // 64, 64)
    Packed_Kernel = (
            Packed_Kernel[..., 0]
            | (Packed_Kernel[..., 1] << 4)
            | (Packed_Kernel[..., 2] << 8)
            | (Packed_Kernel[..., 3] << 12)
    )
    # reshape to (N // 4, K), FP16 format
    Packed_Kernel = Packed_Kernel.reshape(N // interleave, K)
    qweight = (
        torch.tensor(Packed_Kernel.astype("int16"))
        .to(unpacked_qweight.device)
        .contiguous()
    )
    return qweight




def test_pack_intweight_matches_numpy_reference():
    torch.manual_seed(0)
    for num_rows, num_cols in ((64, 256), (128, 512), (256, 1024), (512, 2048)):
        codes = torch.randint(0, 16, (num_rows, num_cols), dtype=torch.int32)
        assert torch.equal(
            pack_intweight(codes, interleave=4, kstride=64),
            _reference_pack_intweight(codes, interleave=4, kstride=64),
        )


def _reference_gemv_fast_pack(module, linear, scales, zeros, qscales):
    """Scalar FP32 quantization followed by the original NumPy layout."""

    scale_zeros = zeros.float() * scales.float()
    intweight = []
    for idx in range(module.in_features):
        intweight.append(
            torch.round(
                (linear.weight.data[:, idx].float() + scale_zeros[:, idx // module.group_size])
                / qscales[:, idx // module.group_size].float()
            ).clamp(0, (1 << module.bits) - 1).to(torch.int)[:, None]
        )
    intweight = torch.cat(intweight, dim=1).to(dtype=torch.int32)
    qweight = _reference_pack_intweight(intweight.contiguous(), interleave=4, kstride=64)

    zeros = zeros.to(dtype=torch.int32)
    qzeros = torch.zeros_like(qscales)
    qzeros[:, : scales.shape[1]] = -(
        qscales[:, : scales.shape[1]] * zeros.to(torch.float32)
    ).to(torch.float16)
    return qweight, qzeros.transpose(1, 0).contiguous()


def test_gemv_fast_pack_matches_scalar_fp32_reference():
    torch.manual_seed(0)

    for out_features, in_features, group_size in (
        (128, 256, 128),
        (256, 512, 128),
        (128, 1024, 128),
        (128, 128, 128),
    ):
        linear = nn.Linear(in_features, out_features, bias=False)
        module = AwqGEMVFastLinear(
            bits=4,
            group_size=group_size,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=False,
        )

        groups = in_features // group_size
        weight = linear.weight.data
        weight_groups = weight.view(out_features, groups, group_size)
        weight_min = weight_groups.min(dim=2).values
        weight_max = weight_groups.max(dim=2).values
        scales = ((weight_max - weight_min) / 15.0).to(torch.float16)
        zeros = torch.round(-weight_min / scales.float()).to(torch.int32)

        qscales = torch.zeros(
            (out_features, calculate_zeros_width(in_features, group_size) * 8),
            dtype=torch.float16,
        )
        qscales[:, : scales.shape[1]] = scales

        expected_qweight, expected_qzeros = _reference_gemv_fast_pack(
            module, linear, scales.clone(), zeros.clone(), qscales
        )

        module.pack(linear, scales.clone(), zeros.clone())

        assert torch.equal(module.qweight, expected_qweight)
        assert torch.equal(getattr(module, module.zeros_name), expected_qzeros)



@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pack_intweight_masks_only_one_nibble_lane_at_a_time(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class MaskInputs(TorchDispatchMode):
        def __init__(self):
            self.sizes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.bitwise_and.Scalar, torch.ops.aten.bitwise_and_.Scalar):
                self.sizes.append(args[0].numel())
            return func(*args, **(kwargs or {}))

    codes = torch.arange(-41, 8 * 128 - 41, dtype=torch.int32, device=device).view(8, 128)
    expected = _reference_pack_intweight(codes & 15, interleave=4, kstride=64)
    with MaskInputs() as masks:
        packed = pack_intweight(codes, interleave=4, kstride=64)
    assert torch.equal(packed, expected)
    assert masks.sizes and max(masks.sizes) <= codes.numel() // 4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_pack_intweight_releases_consumed_lanes(device, dtype):
    from tests.test_awq_pack_rounding_scratch import _AllocationProbe

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    codes = torch.arange(512 * 2048, device=device, dtype=torch.int32).to(dtype).view(512, 2048)
    expected = _reference_pack_intweight(codes & 15, interleave=4, kstride=64)
    with _AllocationProbe((codes,)) as probe:
        actual = pack_intweight(codes, interleave=4, kstride=64)
    assert torch.equal(actual, expected)
    # The accumulator and one lane in the input dtype plus the column indices.
    assert probe.peak_bytes <= codes.element_size() * codes.numel() // 2 + 8 * codes.size(1), probe.peak_bytes


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gemv_fast_affine_pack_bounds_code_tiles(device):
    from tests.test_awq_pack_rounding_scratch import _AllocationProbe

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    n, k = 2176, 1024  # Two full tiles and a tail.
    module = AwqGEMVFastLinear(
        bits=4, group_size=128, sym=False, desc_act=False, in_features=k,
        out_features=n, bias=False, register_buffers=False,
    )
    linear = nn.Linear(k, n, bias=False, device=device, dtype=torch.float16)
    scales = torch.randint(1, 8, (n, k // 128), device=device).half()
    zeros = torch.randint(0, 16, scales.shape, device=device).half()
    linear.weight.detach().random_(-32, 32)
    with _AllocationProbe((linear.weight, scales, zeros)) as probe:
        module.pack(linear, scales, zeros)

    codes = (linear.weight.detach().double().view(n, -1, 128) / scales[..., None]).round()
    codes = (codes + zeros[..., None]).clamp(0, 15).int().view(n, k)
    assert torch.equal(module.qweight, _reference_pack_intweight(codes, 4, 64))
    assert probe.peak_bytes < 10 << 20, probe.peak_bytes


@pytest.mark.parametrize("field", ["scales", "zeros"])
def test_gemv_fast_rejects_short_metadata_before_replacing_buffers(field):
    module = AwqGEMVFastLinear(
        bits=4, group_size=128, sym=False, desc_act=False, in_features=256,
        out_features=128, bias=False, register_buffers=False,
    )
    linear = nn.Linear(256, 128, bias=False)
    grid = {"scales": torch.ones(128, 2), "zeros": torch.zeros(128, 2)}
    module.pack(linear, **grid)
    original = dict(module.named_buffers())
    grid[field] = grid[field][:1]
    with pytest.raises(ValueError, match=field):
        module.pack(linear, **grid)
    for name, tensor in original.items():
        assert getattr(module, name) is tensor
