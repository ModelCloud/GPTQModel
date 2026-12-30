# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Continuous INT3 crosses word boundaries in both weights and zero points."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear import _int3_cuda
from gptqmodel.utils.model_dequant import pack_cols


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or _int3_cuda.driver is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="Requires NVIDIA SM80+ and CUDA bindings",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int3_grouped_decode(dtype, scale_dtype):
    with torch.cuda.stream(torch.cuda.Stream()):
        # Start from unpacked codes so the oracle never uses the decoder.
        codes = torch.arange(96 * 160, device="cuda").reshape(96, 160)
        codes = (codes + codes // 160) % 8
        zeros = torch.arange(160, device="cuda")[None, :].expand(3, -1)
        zeros = (zeros * 3 + torch.arange(3, device="cuda")[:, None]) % 8
        weight = pack_cols(codes.t().contiguous(), 3, pack_dtype=torch.int32).t().contiguous()
        packed_zeros = pack_cols(zeros, 3, pack_dtype=torch.int32)
        scales = torch.linspace(0.01, 3, 480, device="cuda").reshape(3, 160).to(scale_dtype)
        groups = (torch.arange(96, device="cuda", dtype=torch.int32) % 3) - 1
        expected = (codes - zeros[groups]).float() * scales[groups].float()
        actual = _int3_cuda.decode(dtype, weight, scales, packed_zeros, groups)
        torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)
        assert _int3_cuda.decode(dtype, weight[:-1], scales, packed_zeros, groups) is None
        assert _int3_cuda.decode(dtype, weight, scales, packed_zeros[:, :-1], groups) is None


def test_int3_native_and_triton_match_all_crossing_codes(monkeypatch):
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import FORMAT

    layer = TorchLinear(bits=3, group_size=32, sym=False, desc_act=False, in_features=256,
                        out_features=256, bias=False, format=FORMAT.GPTQ_V2, register_buffers=True).cuda().eval()
    layer.qzero_format(format=2)
    lanes = torch.arange(256, device="cuda")
    codes = (lanes[:, None] + lanes[None, :]) % 8
    zeros = (lanes[:8, None] + lanes[None, :] * 3) % 8
    layer.qweight.copy_(pack_cols(codes.t(), 3, pack_dtype=torch.int32).t())
    layer.qzeros.copy_(pack_cols(zeros, 3, pack_dtype=torch.int32))
    layer.scales.fill_(0.25)
    layer.post_init()
    expected = (codes - zeros[layer.g_idx]).float() * 0.25
    monkeypatch.setattr(layer, "_triton_dequant_enabled", False)
    from unittest.mock import patch

    with patch.object(_int3_cuda, "decode", wraps=_int3_cuda.decode) as native:
        torch.testing.assert_close(layer.dequantize_weight(dtype=torch.float32), expected, rtol=0, atol=0)
        native.assert_called_once()
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.triton_utils.dequant import dequant

    result = dequant(torch.float32, layer.qweight, layer.scales, layer.qzeros, layer.g_idx, 3, 32, 7)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
