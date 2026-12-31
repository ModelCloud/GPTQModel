# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify packed GPTQ weights and zero points against unpacked integer codes."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear import _packed_cuda
from gptqmodel.utils.model_dequant import pack_cols


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or _packed_cuda.driver is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="Requires NVIDIA SM80+ and CUDA bindings",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_packed_grouped_decode(dtype, scale_dtype, bits):
    with torch.cuda.stream(torch.cuda.Stream()):
        # Start from unpacked codes so the oracle never uses the decoder.
        codes = torch.arange(96 * 160, device="cuda").reshape(96, 160)
        codes = (codes + codes // 160) % (1 << bits)
        zeros = torch.arange(160, device="cuda")[None, :].expand(3, -1)
        zeros = (zeros * 3 + torch.arange(3, device="cuda")[:, None]) % (1 << bits)
        weight = pack_cols(codes.t().contiguous(), bits, pack_dtype=torch.int32).t().contiguous()
        packed_zeros = pack_cols(zeros, bits, pack_dtype=torch.int32)
        scales = torch.linspace(0.01, 3, 480, device="cuda").reshape(3, 160).to(scale_dtype)
        groups = (torch.arange(96, device="cuda", dtype=torch.int32) % 3) - 1
        expected = (codes - zeros[groups]).float() * scales[groups].float()
        actual = _packed_cuda.decode(dtype, weight, scales, packed_zeros, groups, bits)
        torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)
        assert _packed_cuda.decode(dtype, weight[:-1], scales, packed_zeros, groups, bits) is None
        assert _packed_cuda.decode(dtype, weight, scales, packed_zeros[:, :-1], groups, bits) is None


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_native_and_triton_match_packed_codes(monkeypatch, bits):
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import FORMAT

    layer = TorchLinear(bits=bits, group_size=32, sym=False, desc_act=False, in_features=256,
                        out_features=256, bias=False, format=FORMAT.GPTQ_V2, register_buffers=True).cuda().eval()
    layer.qzero_format(format=2)
    lanes = torch.arange(256, device="cuda")
    codes = (lanes[:, None] + lanes[None, :]) % (1 << bits)
    zeros = (lanes[:8, None] + lanes[None, :] * 3) % (1 << bits)
    layer.qweight.copy_(pack_cols(codes.t(), bits, pack_dtype=torch.int32).t())
    layer.qzeros.copy_(pack_cols(zeros, bits, pack_dtype=torch.int32))
    layer.scales.fill_(0.25)
    layer.post_init()
    expected = (codes - zeros[layer.g_idx]).float() * 0.25
    monkeypatch.setattr(layer, "_triton_dequant_enabled", False)
    from unittest.mock import patch

    with patch.object(_packed_cuda, "decode", wraps=_packed_cuda.decode) as native:
        torch.testing.assert_close(layer.dequantize_weight(dtype=torch.float32), expected, rtol=0, atol=0)
        native.assert_called_once()
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.triton_utils.dequant import dequant

    result = dequant(torch.float32, layer.qweight, layer.scales, layer.qzeros, layer.g_idx, bits, 32, (1 << bits) - 1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sym", [True, False])
def test_marlin_checkpoint_tiles_without_triton(monkeypatch, bits, sym):
    from types import SimpleNamespace

    from gptqmodel.nn_modules.qlinear import marlin

    monkeypatch.setattr(marlin, "triton_dequant", None)
    codes = torch.randint(1 << bits, (128, 320), device="cuda")
    zeros = torch.randint(1 << bits, (4, 320), device="cuda")
    groups = torch.arange(128, device="cuda", dtype=torch.int32) % 4
    scales = torch.rand(4, 320, device="cuda")
    layer = SimpleNamespace(
        bits=bits, sym=sym, pack_dtype_bits=32, scales=scales,
        qweight=pack_cols(codes.t().contiguous(), bits, pack_dtype=torch.int32).t().contiguous(),
        qzeros=None if sym else pack_cols(zeros, bits, pack_dtype=torch.int32),
    )
    expected = (codes - ((1 << (bits - 1)) if sym else zeros[groups])) * scales[groups]
    for columns in (None, (64, 192), (192, 320)):
        actual = marlin.MarlinLinear._decode_checkpoint_weight(layer, groups, columns)
        reference = expected if columns is None else expected[:, slice(*columns)]
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_packed_matmul_forward_backward_and_tiles(monkeypatch, bits):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.triton_utils import dequant as backend

    def unexpected(*args, **kwargs):
        pytest.fail("eligible forward product reached Triton")

    mask = (1 << bits) - 1
    codes = torch.randint(mask + 1, (128, 320), device="cuda")
    zeros = torch.randint(mask + 1, (4, 320), device="cuda")
    groups = torch.arange(128, device="cuda", dtype=torch.int32) % 4
    scales = torch.full((4, 320), 0.25, device="cuda")
    weight = pack_cols(codes.t().contiguous(), bits, pack_dtype=torch.int32).t().contiguous()
    packed = pack_cols(zeros, bits, pack_dtype=torch.int32)
    args = weight, scales, packed, groups, bits, 32, mask
    dense = (codes - zeros[groups]) * scales[groups]
    x = torch.ones(3, 128, device="cuda", requires_grad=True)
    original = backend.dequant
    monkeypatch.setattr(backend, "dequant", unexpected)
    y = backend.QuantLinearFunction.apply(x, *args)
    torch.testing.assert_close(y, x @ dense, rtol=0, atol=0)
    # Backward runs on an autograd worker and keeps the Triton decoder.
    from unittest.mock import Mock

    fallback = Mock(wraps=original)
    monkeypatch.setattr(backend, "dequant", fallback)
    y.sum().backward()
    fallback.assert_called_once()
    torch.testing.assert_close(x.grad, torch.ones_like(y) @ dense.t(), rtol=0, atol=0)
    monkeypatch.setattr(backend, "dequant", unexpected)
    with torch.no_grad():
        tiled = backend._tiled_quant_matmul(x, *args, None, 128, 2, 320)
        torch.testing.assert_close(tiled, y, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_whole_weight_cuda_limit(monkeypatch, bits):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.triton_utils import dequant as backend

    # Keep the next larger aligned weight on the existing decoder.
    fallback = object()
    monkeypatch.setattr(backend, "dequant", lambda *args, **kwargs: fallback)
    groups = torch.arange(2048, device="cuda", dtype=torch.int32) // 128
    for width in (2048, 2080):
        words = groups.new_full((64 * bits, width), -1)
        scales = torch.ones((16, width), device="cuda", dtype=torch.float16)
        zeros = groups.new_zeros((16, width // 32 * bits))
        value = backend._decode_for_matmul(
            torch.float16, words, scales, zeros, groups, bits, 32, (1 << bits) - 1,
        )
        if width == 2048:
            assert torch.equal(value, scales.new_full((2048, width), (1 << bits) - 1))
        else:
            assert value is fallback


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_cuda_column_limit_uses_tile_size(monkeypatch, bits):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.triton_utils import dequant as backend

    fallback = object()
    monkeypatch.setattr(backend, "dequant", lambda *args, **kwargs: fallback)
    groups = torch.arange(4096, device="cuda", dtype=torch.int32) // 128
    width = 4160
    words = groups.new_full((128 * bits, width), -1)
    scales = torch.ones((32, width), device="cuda", dtype=torch.float16)
    scales[:, :32] = 0
    zeros = groups.new_zeros((32, width // 32 * bits))
    mask = (1 << bits) - 1
    args = torch.float16, words, scales, zeros, groups, bits, 32, mask

    # A nonzero offset checks that the decoder reads the parent row pitch.
    tile = backend._decode_for_matmul(*args, columns=(32, 4128))
    assert tile.shape == (4096, 4096)
    assert torch.all(tile == mask)
    assert backend._decode_for_matmul(*args, columns=(32, 4160)) is fallback
    mixed = (torch.float16, words, scales.bfloat16(), zeros, groups, bits, 32, mask)
    assert backend._decode_for_matmul(*mixed, columns=(32, 4128)) is fallback
