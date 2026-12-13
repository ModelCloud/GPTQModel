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
@pytest.mark.parametrize("exponent", [10, 70])
def test_cuda_sealing_scale_matches_fp64_residual_variance(exponent):
    width = 64
    config = LlamaConfig(hidden_size=width, head_dim=width, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(4, 4)).layers[0]
    rng = torch.Generator().manual_seed(8347)
    x = (torch.randn(1, 1, 401, width, generator=rng).bfloat16().float() * 2.0**exponent).bfloat16().cuda()
    layer.update(x, x)
    assert layer.cuda_backend is not None
    chunk = layer._chunks[1]
    code = chunk["k_mean"]
    levels = torch.stack((code & 15, code >> 4), dim=-1).flatten(-2).double() - 8
    transform = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(width)] for i in range(width)],
        device=x.device,
        dtype=torch.float64,
    )
    rotated = (x[..., 128:144, :].double() @ transform) * (width**-0.5 * layer.signs.double())
    residual = rotated - levels * chunk["k_step"].double()
    expected = (residual.std(-1, correction=0, keepdim=True) / 2).bfloat16()
    torch.testing.assert_close(chunk["k_scale"], expected, rtol=0, atol=0)
    assert chunk["k_scale"].isfinite().all()
    assert layer.materialize()[0].isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cuda_prefill_seals_bounded_groups_with_identical_payload(bits, monkeypatch):
    config = LlamaConfig(hidden_size=128, head_dim=64, num_attention_heads=2, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits, bits)).layers[0]
    rng = torch.Generator().manual_seed(8347)
    x = torch.randn(2, 2, 537, 64, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 2, 537, 64, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    layer.lazy_initialization(x, y)
    assert layer.cuda_backend is not None
    seal = layer._seal
    sink, block, sealed = 128, 16, 160
    expected = [
        seal({"k": x[..., start:start + block, :], "v": y[..., start:start + block, :]})
        for start in range(sink, sink + sealed, block)
    ]
    group_sizes = []

    def trace(operand):
        k = operand["k"]
        group_sizes.append(k.shape[0] if k.ndim == 5 else 1)
        return seal(operand)

    monkeypatch.setattr(layer, "_seal", trace)
    layer.update(x, y)
    assert group_sizes == [8, 2]
    assert len(layer._chunks) == len(expected) + 2
    for expected_block, observed in zip(expected, layer._chunks[1:-1], strict=True):
        for field, value in expected_block.items():
            torch.testing.assert_close(value, observed[field], rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[0]["k"], x[..., :sink, :], rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[-1]["v"], y[..., sink + sealed:, :], rtol=0, atol=0)

    # Crossing the dense-tail boundary by one token still seals a single block.
    group_sizes.clear()
    more = torch.randn(2, 2, 8, 64, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    layer.update(more, more)
    assert group_sizes == [1]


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
        reference = layer._seal({"k": x, "v": -x})
        for name, data in block.items():
            torch.testing.assert_close(data, reference[name], atol=0, rtol=0)
        expected = layer._read(block, "k", bits)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kb,vb,dtype,mask_kind",
    [
        (2, 2, torch.bfloat16, None),
        (2, 3, torch.bfloat16, "bool"),
        (2, 4, torch.bfloat16, "additive"),
        (3, 2, torch.bfloat16, "additive"),
        (3, 3, torch.bfloat16, None),
        (3, 4, torch.float16, "bool"),
        (4, 2, torch.bfloat16, "additive"),
        (4, 3, torch.float32, "additive"),
        (4, 4, torch.bfloat16, None),
    ],
)
@torch.inference_mode()
def test_fused_attention_matches_packed_cache(kb, vb, dtype, mask_kind):
    from types import SimpleNamespace

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(18)
    dim = 128 if dtype == torch.bfloat16 else 64
    config = LlamaConfig(
        hidden_size=6 * dim, head_dim=dim, num_attention_heads=6, num_key_value_heads=2, num_hidden_layers=1
    )
    cache = make_kv_quant_cache(config, SealKVConfig(kb, vb))
    layer = cache.layers[0]
    module = SimpleNamespace(
        training=False,
        config=SimpleNamespace(_attn_implementation="sdpa"),
        _forward_hooks={},
        scaling=dim**-0.5,
        layer_idx=0,
    )
    x = torch.randn(2, 2, 447, dim, device="cuda", dtype=dtype)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.update(x, x.flip([-2]))
    for length in (448, 449, 450):
        if length == 450:
            layer.reorder_cache(torch.tensor([1, 0], device=x.device))
        q = torch.randn(2, 6, 1, dim, device=x.device, dtype=dtype)
        k, v = torch.randn_like(q[:, :2]), torch.randn_like(q[:, :2])
        mask = None
        if mask_kind == "bool":
            mask = torch.ones(2, 1, 1, length, dtype=torch.bool, device=x.device)
            mask[0, ..., ::3] = False
            mask[1] = False
        elif mask_kind == "additive":
            mask = torch.randn(1, 6, 1, length, device=x.device)
            mask[..., 32:99] = -float("inf")
        out = cache.sealkv_decode(module, q, k, v, mask, {})
        assert out is not None
        assert layer.get_seq_length() == length
        keys, values = layer.materialize()
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), keys.float(), values.float(), attn_mask=mask, enable_gqa=True
        )
        torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.002 if dtype != torch.float32 else 2e-6)
    layer.reset()
    assert layer.storage_bytes() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch, heads, blocks", [(1, 1, 2049), (8, 8, 232)])
@torch.inference_mode()
def test_fused_attention_with_rotated_query(batch, heads, blocks):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(42)
    dim = 128
    qheads = heads * 4
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads, num_hidden_layers=1
    )
    layer = make_kv_quant_cache(config, SealKVConfig(3, 2)).layers[0]
    q = torch.randn(batch, qheads, 1, dim, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(q):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    sink = {n: torch.randn(batch, heads, 128, dim, device=q.device, dtype=q.dtype) for n in ("k", "v")}
    tail = {n: torch.randn_like(t).repeat(1, 1, 2, 1) for n, t in sink.items()}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in sink.items()}) for i in (0, 16)]
    arena = {n: torch.stack([records[i % 2][n] for i in range(blocks)]) for n in records[0]}
    mask = torch.rand(1, 1, 1, 384 + 16 * blocks, device=q.device) > 0.3
    out = sealkv_cuda._packed_attention(q, sink, tail, arena, blocks, layer.book, layer.signs, 3, 2, mask, dim**-0.5)
    dense = []
    for name, bits in (("k", 3), ("v", 2)):
        pair = [layer._read(record, name, bits) for record in records]
        dense.append(torch.cat([sink[name], *[pair[i % 2] for i in range(blocks)], tail[name]], dim=-2))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), *(t.float() for t in dense), attn_mask=mask, enable_gqa=True
    )
    torch.testing.assert_close(out.float(), expected, rtol=0.015, atol=0.004)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_native_qwen3_fused_decode_uses_packed_cache(monkeypatch):
    from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
    from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    cfg = Qwen3Config(
        num_hidden_layers=2,
        vocab_size=64,
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    ids = torch.randint(64, (1, 401), device="cuda")
    fused, reference = (make_kv_quant_cache(cfg, SealKVConfig(4, 2)) for _ in range(2))
    if not sealkv_cuda.supported(torch.empty(32, device=ids.device)):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    for cache in (fused, reference):
        model(ids[:, :-1], cache=cache, use_cache=True)
    monkeypatch.setattr(reference, "sealkv_decode", None)
    for layer in fused.layers:
        monkeypatch.setattr(layer, "_materialize", lambda *_: pytest.fail("unexpected dense K/V replay"))
    actual = model(ids[:, -1:], cache=fused, use_cache=True).logits
    expected = model(ids[:, -1:], cache=reference, use_cache=True).logits
    assert fused.get_seq_length() == 401
    assert all(layer._arena_used == 2 for layer in fused.layers)
    assert fused.layers[0]._attention_workspace is fused.layers[1]._attention_workspace
    assert fused.layers[0]._attention_workspace
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.01)
