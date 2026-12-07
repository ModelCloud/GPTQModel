# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import LlamaConfig

from gptqmodel import SealKVConfig
from gptqmodel.utils.turboquant import make_kv_quant_cache


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("codebook", ["cptc", "1mad"])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_sealed_payload_and_replay(device, codebook, bits):
    config = LlamaConfig(hidden_size=32, head_dim=32, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits, bits, codebook=codebook)).layers[0]
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(1, 1, 401, 32, generator=generator).to(device)
    k, _ = layer.update(x, -x)
    assert torch.equal(k, x)
    k, v = layer.materialize()
    torch.testing.assert_close(k[..., :128, :], x[..., :128, :], rtol=0, atol=0)
    torch.testing.assert_close(v[..., 160:, :], -x[..., 160:, :], rtol=0, atol=0)
    block = layer._chunks[1]
    # Decode each 10-bit circular window independently from the packed bytes.
    row = int.from_bytes(bytes(block["k_codes"][0, 0, 0].tolist()), "little")
    stream = row | (row << (32 * bits))
    indices = [(stream >> (bits * i)) & 1023 for i in range(32)]
    mean = int.from_bytes(bytes(block["k_mean"][0, 0, 0].tolist()), "little")
    levels = torch.tensor([((mean >> (4 * i)) & 15) - 8 for i in range(32)], device=device)
    rotated = layer.book[indices] * block["k_scale"][0, 0, 0] + levels * block["k_step"].float().item()
    hadamard = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(32)] for i in range(32)], device=device, dtype=torch.float32
    )
    expected = ((rotated * layer.signs) @ hadamard) / 32**0.5
    torch.testing.assert_close(k[0, 0, 128], expected)
    error = (k[..., 128:160, :] - x[..., 128:160, :]).square().mean().item()
    assert error < {2: 0.20, 3: 0.065, 4: 0.025}[bits]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize(
    "width,dtype", [(8, torch.float32), (64, torch.float16), (128, torch.bfloat16), (256, torch.float32)]
)
def test_cuda_codec_matches_torch(bits, width, dtype):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _encode

    config = LlamaConfig(hidden_size=width, head_dim=width, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits, bits)).layers[0]
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((2, 2, 16, width), device=device, dtype=dtype)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        layer.lazy_initialization(x, x)
        assert layer.cuda_backend is sealkv_cuda
        rows = x[:, :, ::8, :].float()
        rows[0].zero_()  # equal-cost branches must use the same predecessor
        actual = sealkv_cuda.encode(rows, bits, layer.book)
        assert torch.equal(actual, _encode(rows, bits, layer.book))
        block = layer._seal({"k": x, "v": -x})
        output = layer._read(block, "k", bits)
        layer.cuda_backend = None
        expected = layer._read(block, "k", bits)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
