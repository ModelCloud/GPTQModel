# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel import FTQGroupedLinear, FTQLinear
from gptqmodel.nn_modules.qlinear.ftq import FTQModelLinear
from gptqmodel.quantization.ftq import _builtin_lut, _encode_tiles, _rate_layout


GB10 = torch.cuda.is_available() and torch.version.hip is None and torch.cuda.get_device_capability() == (12, 1)
pytestmark = pytest.mark.skipif(not GB10, reason="NVIDIA GB10 (SM 12.1) required")


@pytest.mark.parametrize("rate", [8, 9, 23, 24, 35, 42, 53, 62, 64])
def test_gb10_encoder_matches_complete_packed_payload(rate):
    rng = torch.Generator().manual_seed(123)
    tiles = torch.randn(7, 16, 16, generator=rng)
    tiles[0].zero_()
    tiles[1, :, ::2] = -0.0
    tiles[1, :, 1::2] = 0.0
    _, fine = _rate_layout(rate)
    lut = _builtin_lut(2 if fine else 0, tiles.device)
    delta = 1 / (1 << fine) if fine else 0.0
    if fine:
        # Exact threshold cases, their adjacent floats, and clipped residuals.
        edge = torch.tensor([-1.0, -delta, 0.0, delta, 1.0])
        tiles[2, 0, :5] = edge
        tiles[2, 0, 5:10] = edge.nextafter(torch.full_like(edge, float("inf")))
        tiles[2, 0, 10:15] = edge.nextafter(torch.full_like(edge, -float("inf")))
    expected = _encode_tiles(tiles, rate, delta, lut)
    actual = _encode_tiles(tiles.cuda(), rate, delta, lut.cuda(), gb10=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gb10_decode_prefill_bias_and_storage(dtype):
    torch.manual_seed(67)
    source = nn.Linear(259, 37, device="cuda")
    layer = FTQLinear.from_linear(source, bits=4.125, backend="gb10")
    layer.bias[0] = 1.0003
    weight = layer.dequantize_weight().double()
    checkpoint = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    for tokens in (1, 4, 5, 17, 35):
        x = torch.randn(tokens, 259, device="cuda", dtype=dtype)
        result = layer(x)
        assert result.dtype == dtype
        expected = F.linear(x.double(), weight, layer.bias.double()).to(dtype)
        torch.testing.assert_close(result, expected, atol=2e-3, rtol=2e-3)
    assert layer.state_dict().keys() == checkpoint.keys()
    for name, tensor in layer.state_dict().items():
        torch.testing.assert_close(tensor, checkpoint[name], rtol=0, atol=0)
    assert not any(tensor.shape == source.weight.shape for tensor in layer.buffers())


@pytest.mark.parametrize("counts", [(1, 0, 2), (19, 0, 5)])
@pytest.mark.parametrize("gated", [False, True])
def test_gb10_grouped_expert_projections(counts, gated):
    torch.manual_seed(746)
    banks = [
        [
            FTQLinear.from_linear(nn.Linear(65, 35, bias=(expert != 1), device="cuda"), bits=3.125)
            for expert in range(3)
        ]
        for _ in range(2 if gated else 1)
    ]
    grouped = FTQGroupedLinear(banks[0], up=banks[1] if gated else None, backend="gb10")
    x = torch.randn(sum(counts), 65, device="cuda", dtype=torch.bfloat16)
    expected = []
    for expert, tokens in enumerate(x.split(counts)):
        projections = []
        for bank in banks:
            linear = bank[expert]
            bias = None if linear.bias is None else linear.bias.double()
            projections.append(F.linear(tokens.double(), linear.dequantize_weight().double(), bias))
        expected.append(F.silu(projections[0]) * projections[1] if gated else projections[0])
    torch.testing.assert_close(grouped(x, counts), torch.cat(expected).to(x.dtype), atol=2e-3, rtol=2e-3)
    assert not any(tensor.ndim == 3 and tensor.shape[-2:] == (35, 65) for tensor in grouped.buffers())
    assert grouped(x[:0], (0, 0, 0)).shape == (0, 35)


@pytest.mark.parametrize("rate", [9, 24, 35, 46, 53, 63, 64])
def test_gb10_reads_every_fine_plane_layout(rate):
    rng = torch.Generator().manual_seed(141)
    layer = FTQLinear(
        shape=(17, 23),
        rate_q3=rate,
        payload=torch.randint(256, (16 * rate,), dtype=torch.uint8, generator=rng).cuda(),
        scales=torch.rand(32, generator=rng).half().cuda(),
        lut_kind=1,
        fine_delta=0.0625,
        backend="gb10",
    )
    weight = layer.dequantize_weight().double()
    for batch in (1, 17):
        x = torch.randn(batch, 23, generator=rng).cuda()
        torch.testing.assert_close(layer(x), F.linear(x.double(), weight).float(), atol=2e-4, rtol=2e-4)


def test_gb10_grouped_model_experts_share_input_rotation():
    torch.manual_seed(67)
    experts = []
    for _ in range(2):
        layer = FTQModelLinear(4, 67, 35, bias=True, register_buffers=False)
        layer.pack_original(nn.Linear(67, 35, device="cuda"))
        experts.append(layer.cuda())
    grouped = FTQGroupedLinear(experts, backend="gb10")
    tokens = torch.randn(20, 67, device="cuda")
    outputs = [
        F.linear(x.double(), layer.dequantize_weight().double(), layer.bias.double())
        for x, layer in zip(tokens.split((18, 2)), experts, strict=True)
    ]
    torch.testing.assert_close(grouped(tokens, (18, 2)), torch.cat(outputs).float(), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("banks,splits", [(1, 7), (2, 1), (2, 4)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gb10_partial_reduction_handles_empty_expert_and_tail(monkeypatch, portable, banks, splits, dtype):
    from gptqmodel.quantization import ftq_gb10

    if portable:
        monkeypatch.setattr(ftq_gb10, "driver", None)
    elif ftq_gb10.driver is None:
        pytest.skip("requires CUDA bindings")
    groups = (19, 0, 5)
    width = 37
    with torch.cuda.stream(torch.cuda.Stream()):
        # Exact binary fractions isolate routing and gating from reduction order.
        p = torch.arange(banks * splits * 24 * width, device="cuda").reshape(banks, splits, 24, width)
        partials = ((p % 29) - 14).float() / 16
        bias = torch.arange(banks * 3 * width * 2, device="cuda").to(dtype).reshape(banks * 3, -1)[:, ::2]
        plan = torch.tensor([(0, 0, 19), (0, 16, 19), (2, 19, 24)], device="cuda", dtype=torch.int32)
        out = torch.empty((24, width), device="cuda", dtype=dtype)
        for offsets in (None, bias):
            ftq_gb10._reduce(partials, offsets, plan, out, groups, 16, len(plan))
            expected = partials.double().sum(1)
            if offsets is not None:
                expected[:, :19] += offsets[::3, None].double()
                expected[:, 19:] += offsets[2::3, None].double()
            target = expected[0] if banks == 1 else F.silu(expected[0]) * expected[1]
            torch.testing.assert_close(out, target.to(dtype), rtol=max(2e-6, torch.finfo(dtype).eps), atol=1e-6)
