# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
from transformers import LlamaConfig

from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel.utils.turboquant import make_kv_quant_cache
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024


def _unique_tensor_bytes(tensors):
    storages = {}
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _peak_delta(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB, result


@pytest.mark.parametrize("device", ["cpu", "cuda", "two_cuda"])
def test_sealkv_shares_codec_tables_per_cache_width_and_device(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "two_cuda" and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")

    config = LlamaConfig(hidden_size=128, head_dim=128, num_attention_heads=1, num_hidden_layers=4)
    policy = SealKVConfig(bits=KVBitsConfig(4, 2), seed=8436)
    cache = make_kv_quant_cache(config, policy)
    reference = make_kv_quant_cache(config, policy)
    target = "cuda:0" if device == "two_cuda" else device
    other = "cuda:1" if device == "two_cuda" else target
    for layer, width, placement in zip(cache.layers, (128, 128, 64, 128), (target, target, target, other)):
        states = torch.empty(1, 1, 0, width, device=placement, dtype=torch.bfloat16)
        layer.lazy_initialization(states, states)
    states = torch.empty(1, 1, 0, 128, device=target, dtype=torch.bfloat16)
    reference.layers[0].lazy_initialization(states, states)

    first, second, narrower, other_layer = cache.layers
    for name in ("signs", "book", "book_lookup"):
        table = getattr(first, name)
        independent = getattr(reference.layers[0], name)
        assert getattr(second, name) is table
        assert getattr(narrower, name) is not table
        assert independent is not table
        torch.testing.assert_close(independent, table, rtol=0, atol=0)
        if device == "two_cuda":
            other_table = getattr(other_layer, name)
            assert other_table.device != table.device
            torch.testing.assert_close(other_table.to(table.device), table, rtol=0, atol=0)
        else:
            assert getattr(other_layer, name) is table


def test_sealkv_attention_lookup_table_is_lossless():
    config = LlamaConfig(hidden_size=128, head_dim=128, num_attention_heads=1, num_hidden_layers=1)
    cache = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2), seed=8436))
    layer = cache.layers[0]
    states = torch.empty(1, 1, 0, 128, dtype=torch.bfloat16)
    layer.lazy_initialization(states, states)

    assert layer.book_lookup.dtype is torch.bfloat16
    torch.testing.assert_close(layer.book_lookup.float(), layer.book, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kb,codebook,expected",
    [
        (2, "cptc", [-2.140625, 0.296875, 2.140625]),
        (2, "cptc-rate2", [-1.296875, 0.0390625, 1.296875]),
        (3, "cptc-rate3", [0.59765625, -3.71875, -0.59765625]),
    ],
)
def test_sealkv_selects_shared_codebook(kb, codebook, expected):
    config = LlamaConfig(head_dim=128, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(kb, 2), codebook=codebook)).layers[0]
    states = torch.empty(1, 1, 0, 128, dtype=torch.bfloat16)
    layer.lazy_initialization(states, states)
    assert layer.book.shape == (1024,)
    # Values at fixed trellis windows from the analytic reference.
    torch.testing.assert_close(layer.book[[1, 2, 1023]], torch.tensor(expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "kb,vb,codebook",
    [(bits, bits, book) for book in ("cptc", "1mad") for bits in (2, 3, 4)]
    + [(2, 2, "cptc-rate2"), (3, 2, "cptc-rate3")],
)
def test_sealed_payload_and_replay(device, kb, vb, codebook):
    config = LlamaConfig(hidden_size=32, head_dim=32, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(kb, vb), codebook=codebook)).layers[0]
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(1, 1, 401, 32, generator=generator).to(device)
    k, _ = layer.update(x, -x)
    assert torch.equal(k, x)
    k, v = layer.materialize()
    torch.testing.assert_close(k[..., :128, :], x[..., :128, :], rtol=0, atol=0)
    torch.testing.assert_close(v[..., 160:, :], -x[..., 160:, :], rtol=0, atol=0)
    block = layer._chunks[1]
    hadamard = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(32)] for i in range(32)], device=device, dtype=torch.float32
    )
    for name, bits, decoded, original in (("k", kb, k, x), ("v", vb, v, -x)):
        # Decode each 10-bit circular window independently from the packed bytes.
        row = block[name + "_codes"][0, 0, 0]
        assert row.numel() == 32 * bits // 8
        row = int.from_bytes(bytes(row.tolist()), "little")
        stream = row | (row << (32 * bits))
        indices = [(stream >> (bits * i)) & 1023 for i in range(32)]
        mean = int.from_bytes(bytes(block[name + "_mean"][0, 0, 0].tolist()), "little")
        levels = torch.tensor([((mean >> (4 * i)) & 15) - 8 for i in range(32)], device=device)
        rotated = layer.book[indices] * block[name + "_scale"][0, 0, 0] + levels * block[name + "_step"].float().item()
        expected = ((rotated * layer.signs) @ hadamard) / 32**0.5
        torch.testing.assert_close(decoded[0, 0, 128], expected)
        error = (decoded[..., 128:160, :] - original[..., 128:160, :]).square().mean().item()
        assert error < {2: 0.20, 3: 0.065, 4: 0.025}[bits]


def test_sealkv_fallback_tiny_mean_keeps_step_and_reconstruction():
    from gptqmodel.utils.turboquant import _unpack_codes

    config = LlamaConfig(
        hidden_size=8, head_dim=8, num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    states = torch.empty(1, 1, 0, 8, dtype=torch.float32)
    layer.lazy_initialization(states, states)

    x = torch.full((1, 1, 16, 8), 1e-40, dtype=torch.float32)
    record = layer._seal({"k": x, "v": x.clone()})

    assert record["k_step"].dtype is torch.bfloat16
    assert record["k_step"].float().item() > 0
    levels = _unpack_codes(record["k_mean"], 4, 8) - 8
    assert levels.ne(0).any()
    decoded = layer._read(record, "k", 4)
    torch.testing.assert_close(decoded, x, rtol=5e-2, atol=0)
    torch.testing.assert_close(decoded.mean(), x.mean(), rtol=5e-2, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("value_bits", [3, 4])
def test_sealkv_zero_mean_residual_retains_bf16_scale_across_fp32_variance_range(device, value_bits):
    from gptqmodel.utils.turboquant import _unpack_codes

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    width = 8
    amplitudes = torch.tensor([0.0, 1.0, 2.0**-68, 2.0**-85, 2.0**-130, 2.0**65])
    heads = amplitudes.numel()
    config = LlamaConfig(
        hidden_size=heads * width, head_dim=width, num_attention_heads=heads,
        num_key_value_heads=heads, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, value_bits))).layers[0]
    states = torch.empty(1, heads, 0, width, device=device, dtype=torch.float32)
    layer.lazy_initialization(states, states)
    if device == "cuda" and torch.version.cuda is not None and layer.cuda_backend is None:
        pytest.skip("requires NVIDIA SM80+ and Triton")

    x = torch.empty(1, heads, 16, width, device=device, dtype=torch.float32)
    x[..., 0::2, :] = amplitudes.to(device)[None, :, None, None]
    x[..., 1::2, :] = -x[..., 0::2, :]
    record = layer._seal({"k": x, "v": -x})

    # A signed normalized Hadamard transform maps a constant row to one
    # coordinate of magnitude sqrt(width) * amplitude and width - 1 zeros.
    expected = (amplitudes.double() * (math.sqrt((width - 1) / width) / 2)).bfloat16()
    for name, bits, original in (("k", 4, x), ("v", value_bits, -x)):
        assert record[name + "_step"].eq(0).all()
        assert _unpack_codes(record[name + "_mean"], 4, width).eq(8).all()
        scale = record[name + "_scale"].cpu()
        torch.testing.assert_close(scale, expected[None, :, None, None].expand_as(scale), rtol=0, atol=0)
        decoded = layer._read(record, name, bits).cpu().double()
        assert decoded[:, 0].eq(0).all()
        original = original.cpu().double()[:, 1:]
        relative = (decoded[:, 1:] - original).norm(dim=-1) / original.norm(dim=-1)
        assert (relative < 0.35).all()


def test_sealkv_fallback_zero_block_decodes_zero():
    config = LlamaConfig(
        hidden_size=8, head_dim=8, num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    states = torch.empty(1, 1, 0, 8, dtype=torch.float32)
    layer.lazy_initialization(states, states)

    x = torch.zeros(1, 1, 16, 8, dtype=torch.float32)
    record = layer._seal({"k": x, "v": x.clone()})

    assert record["k_step"].float().item() == 0
    assert (record["k_scale"].float() == 0).all()
    assert torch.equal(layer._read(record, "k", 4), x)


def test_sealkv_fallback_mixed_head_magnitudes_keep_independent_steps():
    config = LlamaConfig(
        hidden_size=16, head_dim=8, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    states = torch.empty(1, 2, 0, 8, dtype=torch.float32)
    layer.lazy_initialization(states, states)

    x = torch.empty(1, 2, 16, 8, dtype=torch.float32)
    x[:, 0] = 1e-40
    x[:, 1] = 1.0
    record = layer._seal({"k": x, "v": x.clone()})

    steps = record["k_step"].float().flatten()
    assert (steps > 0).all()
    decoded = layer._read(record, "k", 4)
    torch.testing.assert_close(decoded[:, 0], x[:, 0], rtol=5e-2, atol=0)
    torch.testing.assert_close(decoded[:, 1], x[:, 1], rtol=5e-2, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sealkv_cuda_tiny_mean_keeps_step_and_reconstruction():
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.turboquant import _unpack_codes

    config = LlamaConfig(
        hidden_size=8, head_dim=8, num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    x = torch.full((1, 1, 16, 8), 1e-40, device="cuda", dtype=torch.float32)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    states = torch.empty(1, 1, 0, 8, device="cuda", dtype=torch.float32)
    layer.lazy_initialization(states, states)
    assert layer.cuda_backend is sealkv_cuda

    record = layer._seal({"k": x, "v": x.clone()})

    assert record["k_step"].dtype is torch.bfloat16
    assert record["k_step"].float().item() > 0
    levels = _unpack_codes(record["k_mean"], 4, 8) - 8
    assert levels.ne(0).any()
    decoded = layer._read(record, "k", 4)
    torch.testing.assert_close(decoded, x, rtol=5e-2, atol=0)
    torch.testing.assert_close(decoded.mean(), x.mean(), rtol=5e-2, atol=0)


def test_replay_reuses_only_unchanged_consecutive_blocks():
    from gptqmodel.utils.sealkv import _packed_group_view, _PackedBlock

    packed = {"k_codes": torch.arange(24, dtype=torch.uint8).view(4, 2, 3)}
    blocks = [_PackedBlock({"k_codes": view}, packed, i) for i, view in enumerate(packed["k_codes"].unbind())]
    fields = ("k_codes",)
    view = _packed_group_view(blocks[1:3], fields)["k_codes"]
    assert view.data_ptr() == packed["k_codes"][1].data_ptr()
    torch.testing.assert_close(view, packed["k_codes"][1:3], rtol=0, atol=0)

    blocks[2]["k_codes"] = torch.zeros_like(blocks[2]["k_codes"])
    for group in (blocks, [blocks[1], blocks[0]]):
        assert _packed_group_view(group, fields) is None


def test_packed_prefill_transform_batches_fields_across_groups():
    from gptqmodel.utils.sealkv import _packed_blocks, _packed_group_view

    config = LlamaConfig(head_dim=32, num_attention_heads=4, num_key_value_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    fields = tuple(name + suffix for name in ("k", "v") for suffix in ("_codes", "_mean", "_scale", "_step"))

    def group(offset):
        packed = {}
        for index, name in enumerate(fields):
            shape = (2, 2, 1, 3, 2 if name.endswith("_codes") else 1)
            size = math.prod(shape)
            packed[name] = torch.arange(offset + index * size, offset + (index + 1) * size).reshape(shape)
        return packed

    groups = [group(index * 1_000_000) for index in range(40)]
    dense = {
        "k": torch.zeros(2, 1, 1, 32, dtype=torch.uint8),
        "v": torch.ones(2, 1, 1, 32, dtype=torch.uint8),
    }
    tail = {name: tensor + 2 for name, tensor in dense.items()}
    packed_blocks = []
    for packed in groups:
        packed_blocks.extend(_packed_blocks(packed))
    layer._chunks = [dense, *packed_blocks, tail]
    calls = []

    def repeat(tensor, dim):
        calls.append(dim)
        return tensor.repeat_interleave(2, dim=dim)

    layer._transform_packed_batch(repeat, 4)

    # One launch per sink field, one per packed field across all groups, and
    # one per tail field.
    assert len(calls) == 12
    actual = _packed_group_view(layer._chunks[1:-1], fields)
    expected = {
        name: torch.cat([packed[name].repeat_interleave(2, dim=1) for packed in groups], dim=0)
        for name in fields
    }
    for name in fields:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[0]["k"], dense["k"].repeat_interleave(2, dim=0), rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[-1]["v"], tail["v"].repeat_interleave(2, dim=0), rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits,value_bits", [(k, v) for k in (2, 3, 4) for v in (2, 3, 4)])
@torch.inference_mode()
@pytest.mark.parametrize("negative", [False, True])
def test_packed_attention_matches_the_materialized_cache(key_bits, value_bits, negative):
    import torch.nn.functional as F

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, batch, blocks = 128, 8, 2, 2, 24
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(key_bits, value_bits))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    if negative:
        q = torch._neg_view(q)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    source = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in source.items()}) for i in (0, 16)]
    arena = {name: torch.stack([records[i % 2][name] for i in range(blocks)]) for name in records[0]}
    out = sealkv_cuda._packed_attn(
        q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, key_bits, value_bits, None, dim**-0.5,
    )
    # Decode every preset back to dense rows and score with PyTorch so a wrong
    # packed index or metadata stride in any K{n}V{n} pair cannot pass.
    dense = {}
    for name, bits in (("k", key_bits), ("v", value_bits)):
        packed = torch.cat([layer._read(records[i % 2], name, bits) for i in range(blocks)], dim=-2)
        dense[name] = torch.cat([sink[name], packed, tail[name]], dim=-2)
    expected = F.scaled_dot_product_attention(
        q.float(), dense["k"].float(), dense["v"].float(), enable_gqa=True,
    )
    # Observed worst case across the nine presets is ~3.0e-3 absolute from
    # rounding the rotated accumulation back to BF16.
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=6e-3)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits,value_bits", [(k, v) for k in (2, 3, 4) for v in (2, 3, 4)])
@torch.inference_mode()
def test_packed_attention_short_strip_matches_long_strip(key_bits, value_bits):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, batch, blocks = 128, 8, 2, 2, 24
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(key_bits, value_bits))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    source = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in source.items()}) for i in (0, 16)]
    arena = {name: torch.stack([records[i % 2][name] for i in range(blocks)]) for name in records[0]}

    def run(strip):
        return sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs,
            key_bits, value_bits, None, dim**-0.5, strip=strip,
        )

    # Strip 1 exercises the register-expanded paths; strip 16 exercises the
    # long-strip gather and split-word paths.
    torch.testing.assert_close(run(1).float(), run(16).float(), rtol=2e-2, atol=6e-3)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits,value_bits", [(2, 2), (3, 3)])
@pytest.mark.parametrize("dim", [32, 64, 256])
@torch.inference_mode()
def test_packed_attention_matches_materialized_across_head_dims(dim, key_bits, value_bits):
    import torch.nn.functional as F

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    qheads, heads, batch, blocks = 8, 2, 2, 8
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(
        config, SealKVConfig(bits=KVBitsConfig(key_bits, value_bits)),
    ).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    source = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in source.items()}) for i in (0, 16)]
    arena = {name: torch.stack([records[i % 2][name] for i in range(blocks)]) for name in records[0]}
    out = sealkv_cuda._packed_attn(
        q, sink, tail, arena, blocks, layer.book_lookup, layer.signs,
        key_bits, value_bits, None, dim**-0.5,
    )
    dense = {
        name: torch.cat(
            [
                sink[name],
                torch.cat([layer._read(records[i % 2], name, bits) for i in range(blocks)], dim=-2),
                tail[name],
            ],
            dim=-2,
        )
        for name, bits in (("k", key_bits), ("v", value_bits))
    }
    expected = F.scaled_dot_product_attention(
        q.float(), dense["k"].float(), dense["v"].float(), enable_gqa=True,
    )
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=6e-3)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits,value_bits", [(2, 2), (3, 2), (4, 4)])
@torch.inference_mode()
def test_packed_attention_mask_free_kernel_matches_all_true_mask(key_bits, value_bits):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, batch, blocks = 128, 8, 2, 2, 8
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(key_bits, value_bits))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    source = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in source.items()}) for i in (0, 16)]
    arena = {name: torch.stack([records[i % 2][name] for i in range(blocks)]) for name in records[0]}
    kwargs = (q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, key_bits, value_bits)
    unmasked = sealkv_cuda._packed_attn(*kwargs, None, dim**-0.5)
    mask = torch.ones(1, 1, 1, 128 + blocks * 16 + 32, device=q.device, dtype=torch.bool)
    masked = sealkv_cuda._packed_attn(*kwargs, mask, dim**-0.5)
    torch.testing.assert_close(unmasked.float(), masked.float(), rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("bits", [2, 3, 4])
@torch.inference_mode()
def test_packed_attention_bf16_lookup_table_is_bitwise_exact(bits):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 2, 40
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(bits, bits))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    byte_opts = {"device": "cuda", "dtype": torch.uint8}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    arena = {}
    for name in ("k", "v"):
        shape = (blocks, batch, heads)
        arena[name + "_codes"] = torch.randint(256, (*shape, 16, dim * bits // 8), **byte_opts)
        arena[name + "_mean"] = torch.randint(256, (*shape, 1, dim // 2), **byte_opts)
        arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **opts)
        arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **opts)
    exact = sealkv_cuda._packed_attn(
        q, sink, tail, arena, blocks, layer.book, layer.signs, bits, bits, None, dim**-0.5,
    )
    lookup = sealkv_cuda._packed_attn(
        q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, bits, bits, None, dim**-0.5,
    )
    torch.testing.assert_close(lookup, exact, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_packed_attention_internal_aligned_matches_checked_path():
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _decode_append

    torch.manual_seed(19)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 1, 4
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 32, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    source = torch.randn(batch, heads, blocks * layer.block_size, dim, **opts)
    records = []
    for i in range(0, blocks * layer.block_size, layer.block_size):
        block = source[..., i : i + layer.block_size, :]
        records.append(layer._seal({"k": block, "v": -block}))
    arena = {name: torch.stack([record[name] for record in records]) for name in records[0]}
    key = torch.randn(batch, heads * 8, 1, dim, **opts)[..., :heads, :, :]
    value = torch.randn(batch, heads * 8, 1, dim, **opts)[..., :heads, :, :]

    def run(internal_aligned):
        next_tail = {n: torch.zeros(batch, heads, 33, dim, **opts) for n in ("k", "v")}
        append = _decode_append(key, value, next_tail, False, 0, 33 * dim)
        out = sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5,
            append=append, internal_aligned=internal_aligned,
        )
        return out, next_tail

    checked_out, checked_tail = run(False)
    fast_out, fast_tail = run(True)
    torch.testing.assert_close(fast_out, checked_out, rtol=0, atol=0)
    for name in ("k", "v"):
        torch.testing.assert_close(fast_tail[name], checked_tail[name], rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_in_place_decode_append_matches_full_append():
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _decode_append

    torch.manual_seed(23)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 1, 4
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(sink["k"], sink["v"])
    source = torch.randn(batch, heads, blocks * layer.block_size, dim, **opts)
    records = []
    for i in range(0, blocks * layer.block_size, layer.block_size):
        block = source[..., i : i + layer.block_size, :]
        records.append(layer._seal({"k": block, "v": -block}))
    arena = {name: torch.stack([record[name] for record in records]) for name in records[0]}

    tail_rows = 7
    storage = {n: torch.randn(batch, heads, layer.window, dim, **opts) for n in ("k", "v")}
    key = torch.randn(batch, heads, 1, dim, **opts)
    value = torch.randn(batch, heads, 1, dim, **opts)
    out_stride = layer.window * dim
    compact = _decode_append(key, value, storage, True, 0, out_stride)
    assert len(compact) == 2 and compact[0] is key and compact[1] is value
    strided_key = torch.randn(batch, heads, 1, dim * 2, **opts)[..., ::2]
    strided_value = torch.randn(batch, heads, 1, dim * 2, **opts)[..., ::2]
    assert len(_decode_append(strided_key, strided_value, storage, True, 0, out_stride)) == 13

    def run(compact_append):
        tail = {n: storage[n].clone() for n in ("k", "v")}
        append = (
            compact
            if compact_append
            else (key, value, tail["k"], tail["v"], True, 0, out_stride)
        )
        out = sealkv_cuda._packed_attn(
            q, sink, None, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5,
            append=append, internal_aligned=True, tail_storage=tail, tail_length=tail_rows,
        )
        return out, tail

    compact_out, compact_tail = run(True)
    full_out, full_tail = run(False)
    assert torch.equal(compact_out.view(torch.uint8), full_out.view(torch.uint8))
    for name in ("k", "v"):
        assert torch.equal(compact_tail[name].view(torch.uint8), full_tail[name].view(torch.uint8))


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_packed_attention_cached_launch_respects_specializations(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 2, 48
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    arena = {}
    for name in ("k", "v"):
        shape = (blocks, batch, heads)
        arena[name + "_codes"] = torch.randint(256, (*shape, 16, dim * 2 // 8), device="cuda", dtype=torch.uint8)
        arena[name + "_mean"] = torch.randint(256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8)
        arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **opts)
        arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **opts)

    def build_mask(blocks, tail_len, stride, offset=0):
        length = 128 + blocks * 16 + tail_len
        base = torch.randn(batch, 1, 1, length * stride + offset, device="cuda") > 0
        return base[..., offset::stride]

    cases = [
        (16, 256, dim**-0.5, None),
        (17, 255, 0.07, build_mask(17, 255, 2)),
        (24, 256, dim**-0.5, None),
        (25, 17, dim**-0.5, build_mask(25, 17, 1)),
        (26, 17, dim**-0.5, build_mask(26, 17, 1, 1)),
    ]

    def run(blocks, tail_len, scale, mask):
        return sealkv_cuda._packed_attn(
            q,
            sink,
            {n: tail[n][..., :tail_len, :] for n in ("k", "v")},
            arena,
            blocks,
            layer.book_lookup,
            layer.signs,
            2,
            2,
            mask,
            scale,
        )

    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    cached = [run(*case) for case in cases]
    for case, expected in zip(cases, cached):
        monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
        actual = run(*case)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A mask view that starts at an odd byte must not reuse the aligned
    # pointer specialization even when its strides and shape match.
    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    aligned = build_mask(16, 256, 1)
    unaligned = build_mask(16, 256, 1, 1)
    run(16, 256, dim**-0.5, aligned)
    entries = len(sealkv_cuda._LAUNCH_CACHE)
    run(16, 256, dim**-0.5, unaligned)
    assert len(sealkv_cuda._LAUNCH_CACHE) == entries + 1


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_packed_attention_reuses_launch_across_block_boundaries(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(3)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 1, 240
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    arena = {}
    for name in ("k", "v"):
        shape = (blocks, batch, heads)
        arena[name + "_codes"] = torch.randint(256, (*shape, 16, dim * 2 // 8), device="cuda", dtype=torch.uint8)
        arena[name + "_mean"] = torch.randint(256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8)
        arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **opts)
        arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **opts)

    def run(blocks):
        return sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5
        )

    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    run(blocks - 1)
    entries = len(sealkv_cuda._LAUNCH_CACHE)
    # Runtime block and split counts must not create a new specialization
    # when they cross a multiple of sixteen.
    actual = run(blocks)
    assert len(sealkv_cuda._LAUNCH_CACHE) == entries
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_packed_attention_direct_launch_matches_runner_and_respects_hooks(monkeypatch):
    from types import SimpleNamespace

    from gptqmodel.utils import sealkv_cuda

    class HookChain:
        def __init__(self, *calls):
            self.calls = list(calls)

    torch.manual_seed(11)
    dim, qheads, heads, batch, blocks = 128, 32, 8, 1, 24
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **opts)
    sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
    tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
    layer.lazy_initialization(sink["k"], sink["v"])
    if not sealkv_cuda.supported(sink["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    arena = {}
    for name in ("k", "v"):
        shape = (blocks, batch, heads)
        arena[name + "_codes"] = torch.randint(256, (*shape, 16, dim * 2 // 8), device="cuda", dtype=torch.uint8)
        arena[name + "_mean"] = torch.randint(256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8)
        arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **opts)
        arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **opts)

    def run():
        return sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5,
        )

    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    direct = run()
    entries = [entry for entry in sealkv_cuda._LAUNCH_CACHE.values() if entry[0] is not False]
    assert entries and all(entry[2] is not None for entry in entries)

    original_ready = sealkv_cuda._direct_launch_ready
    monkeypatch.setattr(sealkv_cuda, "_direct_launch_ready", lambda: False)
    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    runner = run()
    torch.testing.assert_close(direct, runner, rtol=0, atol=0)

    monkeypatch.setattr(sealkv_cuda, "_direct_launch_ready", original_ready)
    runtime = SimpleNamespace(
        launch_enter_hook=HookChain(lambda *args, **kwargs: None),
        launch_exit_hook=HookChain(),
    )
    monkeypatch.setattr(sealkv_cuda, "_triton_knobs", SimpleNamespace(runtime=runtime))
    assert not sealkv_cuda._direct_launch_ready()
    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    hooked = run()
    torch.testing.assert_close(direct, hooked, rtol=0, atol=0)
    assert not sealkv_cuda._launch_hook_active(HookChain())
    assert sealkv_cuda._launch_hook_active(HookChain(lambda *args, **kwargs: None))
    assert sealkv_cuda._launch_hook_active(lambda *args, **kwargs: None)
    assert sealkv_cuda._launch_hook_active(lambda *args, **kwargs: None)
    assert not sealkv_cuda._launch_hook_active(HookChain())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_packed_attention_reuses_workspace_across_batches():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(0)
    dim, qheads, heads, blocks = 128, 32, 8, 24
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    probe = torch.randn(1, heads, 128, dim, **opts)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)

    cache = {}

    def inputs(batch):
        if batch in cache:
            return cache[batch]
        q = torch.randn(batch, qheads, 1, dim, **opts)
        sink = {n: torch.randn(batch, heads, 128, dim, **opts) for n in ("k", "v")}
        tail = {n: torch.randn(batch, heads, 256, dim, **opts) for n in ("k", "v")}
        arena = {}
        for name in ("k", "v"):
            shape = (blocks, batch, heads)
            arena[name + "_codes"] = torch.randint(
                256, (*shape, 16, dim * 2 // 8), device="cuda", dtype=torch.uint8,
            )
            arena[name + "_mean"] = torch.randint(
                256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8,
            )
            arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **opts)
            arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **opts)
        cache[batch] = (q, sink, tail, arena)
        return cache[batch]

    def run(batch, workspace):
        q, sink, tail, arena = inputs(batch)
        return sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5,
            workspace=workspace,
        )

    workspace = []
    first = run(4, workspace)
    partials, lse = workspace[1], workspace[2]
    second = run(4, workspace)
    assert workspace[1] is partials
    assert workspace[2] is lse
    torch.testing.assert_close(second, first, rtol=0, atol=0)

    # A larger batch grows the shared scratch; a smaller one reuses it.
    larger = run(8, workspace)
    grown = (workspace[1], workspace[2])
    torch.testing.assert_close(run(4, workspace), first, rtol=0, atol=0)
    assert (workspace[1], workspace[2]) == grown
    torch.testing.assert_close(run(8, workspace), larger, rtol=0, atol=0)


@pytest.mark.cuda
@torch.inference_mode()
def test_packed_attention_reuses_rotation_scratch():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(53)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    dim, heads, qheads, blocks = 128, 2, 8, 500
    probe = torch.randn(1, heads, 128, dim, **options)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    layer.lazy_initialization(probe, probe)

    def inputs(batch):
        q = torch.randn(batch, qheads, 1, dim, **options)
        sink = {name: torch.randn(batch, heads, 128, dim, **options) for name in ("k", "v")}
        tail = {name: torch.randn(batch, heads, 256, dim, **options) for name in ("k", "v")}
        arena = {}
        for name in ("k", "v"):
            shape = (blocks, batch, heads)
            arena[name + "_codes"] = torch.randint(
                256, (*shape, 16, dim * 2 // 8), device="cuda", dtype=torch.uint8,
            )
            arena[name + "_mean"] = torch.randint(
                256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8,
            )
            arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **options)
            arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **options)
        return q, sink, tail, arena

    def run(inputs, workspace):
        q, sink, tail, arena = inputs
        return sealkv_cuda._packed_attn(
            q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, 2, 2, None, dim**-0.5,
            workspace=workspace,
        )

    workspace = []
    first = inputs(1)
    expected = run(first, workspace)
    qr, merged = workspace[3], workspace[4]
    assert qr is not None and merged is not None
    assert torch.equal(run(first, workspace), expected)
    assert workspace[3] is qr
    assert workspace[4] is merged

    # A larger batch must replace the rotation scratch and stay exact.
    larger = inputs(2)
    actual = run(larger, workspace)
    assert workspace[3] is not qr
    assert workspace[4] is not merged
    assert torch.equal(actual, run(larger, []))


@pytest.mark.parametrize(
    "batch,context,output_only,key_bits,value_bits,expected",
    [
        (1, 4096, True, 2, 2, 1),
        (1, 8192, False, 2, 2, 1),
        (1, 12288, False, 2, 2, 4),
        (1, 16384, False, 2, 2, 4),
        (1, 24576, False, 2, 2, 8),
        (8, 4096, False, 2, 2, 4),
        (8, 8192, False, 2, 2, 4),
        (8, 32768, False, 2, 2, 16),
        (2, 32768, False, 4, 2, 16),
        (4, 32768, False, 4, 2, 16),
        (8, 32768, False, 4, 2, 16),
        (1, 65536, False, 2, 4, 8),
        (1, 65536, False, 4, 2, 16),
        (2, 65536, False, 2, 4, 8),
        (2, 65536, False, 4, 2, 16),
        (8, 65536, False, 2, 4, 32),
        (8, 65536, False, 4, 2, 32),
        (4, 65552, False, 2, 2, 16),
        (1, 81920, False, 2, 2, 8),
        (4, 81920, False, 2, 2, 16),
        (8, 131072, False, 2, 2, 32),
        (4, 131072, False, 4, 4, 16),
        (16, 8192, False, 2, 2, 4),
        (16, 16384, False, 2, 2, 16),
        (16, 32768, False, 2, 2, 32),
        (16, 49152, False, 2, 2, 32),
        (32, 65536, False, 2, 2, 32),
        (32, 16384, False, 4, 2, 16),
        (2, 4096, False, 2, 2, 2),
        (4, 4096, False, 2, 2, 2),
        (4, 2048, False, 2, 2, 2),
        (8, 2048, False, 2, 2, 2),
        (1, 2048, False, 2, 4, 1),
        (7, 7168, False, 2, 4, 4),
        (8, 4096, False, 2, 4, 4),
        (1, 163840, False, 2, 4, 8),
        (4, 163840, False, 2, 16, 16),
        (8, 163840, False, 2, 32, 32),
    ],
)
def test_packed_attention_strip_schedule(batch, context, output_only, key_bits, value_bits, expected):
    from gptqmodel.utils.sealkv_cuda import _attn_strip

    blocks = (context - 384) // 16
    assert _attn_strip(
        batch, 32, 128, context, blocks, torch.bfloat16, output_only, key_bits, value_bits,
    ) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_grouped_cuda_replay_masks_partial_row_tile():
    from gptqmodel.utils import sealkv_cuda

    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(1, 1, 9, 64, **opts)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    cfg = LlamaConfig(head_dim=64, num_attention_heads=4, num_key_value_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(3, 2))).layers[0]
    layer.lazy_initialization(x, x)
    chunks = [layer._seal({"k": rows, "v": -rows}) for rows in x.split(3, dim=-2)]
    packed = {name: torch.stack([chunk[name] for chunk in chunks]) for name in chunks[0]}
    expected = torch.cat([layer._read(chunk, "k", 3) for chunk in chunks], dim=-2)
    out = torch.full((1, 1, 11, 64), -7, **opts)
    sealkv_cuda.replay(packed, "k", 3, layer.book, layer.signs, layer.dtype, out=out, token_offset=1)
    torch.testing.assert_close(out[..., 1:-1, :], expected, rtol=0, atol=0)
    assert (out[..., ::10, :] == -7).all()

    outputs = (torch.full_like(out, -7), torch.full_like(out, -7))
    sealkv_cuda.replay_pairs((packed,), 3, 2, layer.book, layer.signs, layer.dtype, out=outputs, token_offset=1)
    for name, bits, actual in zip(("k", "v"), (3, 2), outputs):
        expected = torch.cat([layer._read(chunk, name, bits) for chunk in chunks], dim=-2)
        torch.testing.assert_close(actual[..., 1:-1, :], expected, rtol=0, atol=0)
        assert (actual[..., ::10, :] == -7).all()


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits", (2, 3, 4))
@pytest.mark.parametrize("value_bits", (2, 3, 4))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_cuda_paired_replay_crosses_group_limit(key_bits, value_bits, dtype, monkeypatch):
    """Check mixed bit widths, field order, token offset and the second launch."""
    from gptqmodel.utils import sealkv_cuda

    width = 64
    monkeypatch.setattr(sealkv_cuda, "tl", None)
    if not sealkv_cuda._cuda_rows_supported(torch.empty(width, device="cuda")) or sealkv_cuda.driver is None:
        pytest.skip("requires native CUDA replay")
    with torch.cuda.stream(torch.cuda.Stream()):
        signs = torch.randn(width, device="cuda").sign()
        book = torch.randn(1024, device="cuda")
        groups = [{} for _ in range(17)]
        outputs = tuple(torch.full((2, 3, 104, width), -7, device="cuda", dtype=dtype) for _ in range(2))
        expected = tuple(out.clone() for out in outputs)
        for name, bits, dest in zip(("k", "v"), (key_bits, value_bits), expected, strict=True):
            prefix = (34, 2, 3)
            packed = {
                name + "_codes": torch.randint(256, (*prefix, 3, width * bits // 8), dtype=torch.uint8, device="cuda"),
                name + "_mean": torch.randint(256, (*prefix, 1, width // 2), dtype=torch.uint8, device="cuda"),
                name + "_scale": torch.rand(*prefix, 3, 1, dtype=torch.bfloat16, device="cuda"),
                name + "_step": torch.rand(*prefix, 1, 1, dtype=torch.bfloat16, device="cuda"),
            }
            for field, source in packed.items():
                for group, part in zip(groups, source.chunk(17), strict=True):
                    group[field] = part
            sealkv_cuda.replay(packed, name, bits, book, signs, dtype, out=dest, token_offset=1)
        sealkv_cuda.replay_pairs(groups, key_bits, value_bits, book, signs, dtype, out=outputs, token_offset=1)
        torch.testing.assert_close(outputs, expected, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(("bits", "limit_kib"), [(2, 1088), (3, 704), (4, 512)])
def test_torch_encode_bounds_viterbi_scratch(bits, limit_kib):
    from gptqmodel_torch.kv_codec import _encode

    generator = torch.Generator().manual_seed(483)
    rows = torch.randn(64, 32, generator=generator)
    book = torch.randn(1024, generator=generator)
    expected = _encode(rows, bits, book)
    rows, book = rows.cuda(), book.cuda()
    peak, actual = _peak_delta(lambda: _encode(rows, bits, book))

    assert torch.equal(actual.cpu(), expected)
    # Allow the byte history, one cost plane and the current reduction.
    # A repeated error plane would add 256 KiB for every bit width.
    assert peak * 1024 <= limit_kib


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("tokens", [127, 128, 1024])
def test_torch_replay_rows_bounds_window_scratch(bits, device, tokens):
    from gptqmodel_torch.kv_codec import _rotate, _unpack_codes, replay_rows

    if device == "cuda" and not requires_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    width = 128
    shape = (1, 4, tokens)
    codes = torch.randint(256, (*shape, width * bits // 8), device=device, dtype=torch.uint8)
    packed_mean = torch.randint(256, (1, 4, 1, width // 2), device=device, dtype=torch.uint8)
    step = torch.rand(1, 4, 1, 1, device=device, dtype=torch.bfloat16)
    scale = torch.rand(*shape, 1, device=device, dtype=torch.bfloat16)
    signs = torch.randn(width, device=device).sign()
    book = torch.randn(1024, device=device)
    symbols = _unpack_codes(codes, bits, width)
    windows = sum(symbols.roll(-i, -1) << (bits * i) for i in range((10 + bits - 1) // bits))
    levels = _unpack_codes(packed_mean, 4, width) - 8
    expected = _rotate(book[windows & 1023] * scale + levels * step.float(), signs)

    if device == "cpu" or tokens < 128:
        actual = replay_rows(codes, packed_mean, step, scale, bits, book, signs, torch.float32)
        assert torch.equal(actual, expected)
        return
    peak, actual = _peak_delta(
        lambda: replay_rows(codes, packed_mean, step, scale, bits, book, signs, torch.float32)
    )
    assert torch.equal(actual, expected)
    # Allow three INT32 window planes or three FP32 rotation planes plus metadata.
    assert peak <= 12 * symbols.numel() / MIB + 0.25


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_replay_window_matches_torch(width, bits, dtype):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel_torch.kv_codec import _hadamard, _unpack_codes

    if not sealkv_cuda.supported(torch.empty(width, device="cuda")):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    with torch.cuda.stream(torch.cuda.Stream()):
        signs = torch.randn(width, device="cuda").sign()
        book = torch.randn(1024, device="cuda")
        codes = torch.randint(256, (1, 1, 7, width * bits // 8), device="cuda", dtype=torch.uint8)
        mean = torch.randint(256, (1, 1, 1, width // 2), device="cuda", dtype=torch.uint8)
        scale = torch.rand(1, 1, 7, 1, device="cuda", dtype=torch.bfloat16)
        step = torch.rand(1, 1, 1, 1, device="cuda", dtype=torch.bfloat16)
        chunk = {"k_codes": codes, "k_mean": mean, "k_scale": scale, "k_step": step}
        actual = sealkv_cuda.replay(chunk, "k", bits, book, signs, dtype)
        # Form wrapping ten-bit windows from individual symbols, independently
        # of the kernel's two- or three-byte loads.
        symbols = _unpack_codes(codes, bits, width)
        windows = sum(symbols.roll(-i, -1) << (bits * i) for i in range((10 + bits - 1) // bits))
        levels = _unpack_codes(mean, 4, width) - 8
        rotated = book[windows & 1023] * scale + levels * step.float()
        expected = (_hadamard(rotated * signs) * width**-0.5).to(dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("exponent", [10, 70])
def test_cuda_sealing_scale_matches_fp64_residual_variance(exponent):
    from gptqmodel.utils import sealkv_cuda

    width = 64
    config = LlamaConfig(hidden_size=width, head_dim=width, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    rng = torch.Generator().manual_seed(8347)
    x = (torch.randn(1, 1, 401, width, generator=rng).bfloat16().float() * 2.0**exponent).bfloat16().cuda()
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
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
@pytest.mark.parametrize(
    ("key_bits", "value_bits"),
    [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4)],
)
@torch.inference_mode()
def test_fused_center_encode_preserves_exact_sealed_payload(key_bits, value_bits):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(100 + key_bits * 10 + value_bits)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(key_bits, value_bits))).layers[0]
    block = {name: torch.randn(2, 4, 16, 128, device="cuda", dtype=torch.bfloat16) for name in ("k", "v")}
    if not sealkv_cuda.supported(block["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(block["k"][:, :, :1], block["v"][:, :, :1])
    actual = layer._seal(block)

    for name, bits in (("k", key_bits), ("v", value_bits)):
        rotated = layer.cuda_backend.rotate_for_sealing(block[name], layer.signs)
        mean = rotated.mean(-2, keepdim=True)
        # Build the unfused reference in Torch, independently of the CUDA
        # encoder's centering, nibble packing and normalization kernels.
        step = (mean.abs().amax(-1, keepdim=True) / 7).bfloat16()
        levels = (mean / step.float()).round().clamp(-8, 7)
        codes = (levels + 8).byte()
        packed_mean = codes[..., ::2] | (codes[..., 1::2] << 4)
        residual = rotated - levels * step.float()
        rho = residual.std(-1, correction=0, keepdim=True)
        normalized = (2 * residual) / torch.where(rho == 0, 1.0, rho)
        scale = (rho * 0.5).bfloat16()
        expected = {
            name + "_codes": layer.cuda_backend.encode(normalized, bits, layer.book),
            name + "_mean": packed_mean,
            name + "_scale": scale,
            name + "_step": step,
        }
        for field, value in expected.items():
            torch.testing.assert_close(actual[field], value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bits", [2, 3, 4])
@torch.inference_mode()
def test_cuda_paired_center_encode_matches_single_path_across_chunks(bits):
    """A paired launch must reproduce the per-name encoder at every chunk size.

    The batch spans several trellis chunks here, which the small-block payload
    test never reaches. Both widths share one warp count so the row reductions
    keep the same order and the packed payload stays identical.
    """
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(20 + bits)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(bits, bits))).layers[0]
    blocks = 512
    probe = torch.randn(blocks, 1, 16, 128, device="cuda", dtype=torch.float32)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe[:, :, :1, :], probe[:, :, :1, :])
    for _ in range(6):
        keys = torch.randn(blocks, 1, 16, 128, device="cuda", dtype=torch.float32)
        values = torch.randn(blocks, 1, 16, 128, device="cuda", dtype=torch.float32)
        means = {"k": keys.mean(-2, keepdim=True), "v": values.mean(-2, keepdim=True)}
        paired = layer.cuda_backend.center_encode_pair(
            keys, values, means["k"], means["v"], bits, bits, layer.book,
        )
        for index, (name, rows) in enumerate((("k", keys), ("v", values))):
            single = layer.cuda_backend.center_encode(rows, means[name], bits, layer.book)
            for actual, expected, field in zip(
                paired[index], single, ("codes", "mean", "step", "scale"), strict=True,
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=field)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_paired_rotation_prefix_matches_sliced_rows():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(31)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    rows = torch.randn(2, 4, 256, 128, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(rows)
    if not sealkv_cuda.supported(rows):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(rows[:, :, :1], values[:, :, :1])
    expected = sealkv_cuda.rotate_pair_for_sealing_stacked(
        rows[..., :16, :].contiguous(), values[..., :16, :].contiguous(), layer.signs,
    )
    actual = sealkv_cuda.rotate_pair_for_sealing_stacked(rows, values, layer.signs, tokens=16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("negate", ["none", "k", "v", "signs", "both"])
def test_cuda_paired_rotation_matches_torch(width, dtype, negate):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel_torch.kv_codec import _hadamard

    if sealkv_cuda.driver is None:
        pytest.skip("requires CUDA Python bindings")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = torch.randn(2, 1, 3, 5, width, device="cuda", dtype=dtype)
        signs = torch.randn(width, device="cuda").sign()
        k = torch._neg_view(rows[0]) if negate in ("k", "both") else rows[0]
        v = torch._neg_view(rows[1]) if negate in ("v", "both") else rows[1]
        if negate == "signs":
            signs = torch._neg_view(signs)
        actual = sealkv_cuda.rotate_pair_for_sealing_stacked(k, v, signs)
        expected = _hadamard(torch.stack((k, v))) * (width**-0.5) * signs
        single = sealkv_cuda.rotate_for_sealing(k, signs)
        torch.testing.assert_close(single, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("bits", "fit_scale"), [(2, False), (4, True)])
@torch.inference_mode()
def test_cuda_paired_center_encode_arena_slot_matches_views(bits, fit_scale):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(37)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(bits, bits))).layers[0]
    rotated_k = torch.randn(2, 4, 16, 128, device="cuda", dtype=torch.float32)
    rotated_v = torch.randn(2, 4, 16, 128, device="cuda", dtype=torch.float32)
    if not sealkv_cuda.supported(rotated_k):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(rotated_k, rotated_v)
    mean_k = rotated_k.mean(-2, keepdim=True)
    mean_v = rotated_v.mean(-2, keepdim=True)
    capacity, slot = 3, 1
    nbytes = 128 * bits // 8

    def arena():
        fields = {}
        for name in ("k", "v"):
            fields[name + "_codes"] = torch.zeros(
                capacity, 2, 4, 16, nbytes, device="cuda", dtype=torch.uint8,
            )
            fields[name + "_mean"] = torch.zeros(
                capacity, 2, 4, 1, 64, device="cuda", dtype=torch.uint8,
            )
            fields[name + "_step"] = torch.zeros(
                capacity, 2, 4, 1, 1, device="cuda", dtype=torch.bfloat16,
            )
            fields[name + "_scale"] = torch.zeros(
                capacity, 2, 4, 16, 1, device="cuda", dtype=torch.bfloat16,
            )
        return fields

    expected_arena = arena()
    out = tuple(
        tuple(expected_arena[name + suffix][slot] for suffix in ("_codes", "_mean", "_step", "_scale"))
        for name in ("k", "v")
    )
    sealkv_cuda.center_encode_pair(
        rotated_k, rotated_v, mean_k, mean_v, bits, bits, layer.book,
        out=out, fit_scale=fit_scale,
    )
    actual_arena = arena()
    sealkv_cuda.center_encode_pair(
        rotated_k, rotated_v, mean_k, mean_v, bits, bits, layer.book,
        arena=actual_arena, slot=slot, fit_scale=fit_scale,
    )
    for name, value in actual_arena.items():
        torch.testing.assert_close(value[slot], expected_arena[name][slot], rtol=0, atol=0)
        assert not value[:slot].any() and not value[slot + 1 :].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("heads", "bits", "fit_scale"), [(8, 2, False), (8, 4, True), (300, 2, True)])
@torch.inference_mode()
def test_cuda_center_encode_arena_slot_matches_views(heads, bits, fit_scale):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(41)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(bits, bits))).layers[0]
    rotated = torch.randn(1, heads, 16, 128, device="cuda", dtype=torch.float32)
    if not sealkv_cuda.supported(rotated):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(rotated, rotated)
    mean = rotated.mean(-2, keepdim=True)
    capacity, slot = 2, 1
    nbytes = 128 * bits // 8

    def arena():
        return {
            "k_codes": torch.zeros(capacity, 1, heads, 16, nbytes, device="cuda", dtype=torch.uint8),
            "k_mean": torch.zeros(capacity, 1, heads, 1, 64, device="cuda", dtype=torch.uint8),
            "k_step": torch.zeros(capacity, 1, heads, 1, 1, device="cuda", dtype=torch.bfloat16),
            "k_scale": torch.zeros(capacity, 1, heads, 16, 1, device="cuda", dtype=torch.bfloat16),
        }

    expected = arena()
    out = tuple(expected[name][slot] for name in ("k_codes", "k_mean", "k_step", "k_scale"))
    sealkv_cuda.center_encode(
        rotated, mean, bits, layer.book, out=out, fit_scale=fit_scale,
    )
    actual = arena()
    sealkv_cuda.center_encode(
        rotated, mean, bits, layer.book,
        arena=actual, slot=slot, name="k", fit_scale=fit_scale,
    )
    for name in actual:
        torch.testing.assert_close(actual[name][slot], expected[name][slot], rtol=0, atol=0)
        assert not actual[name][:slot].any() and not actual[name][slot + 1 :].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_seal_cached_launches_respect_specializations(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(17)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    probe = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    signs, book = layer.signs, layer.book

    def encode_cases():
        cases = []
        for bits in (2, 3, 4):
            rows = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.float32)
            mean = rows.mean(-2, keepdim=True)
            for fit_scale in (False, True):
                cases.append((
                    "center",
                    lambda r=rows, m=mean, b=bits, f=fit_scale: sealkv_cuda.center_encode(
                        r, m, b, book, fit_scale=f,
                    ),
                ))
            cases.append((
                "pair",
                lambda r=rows, m=mean, b=bits: sealkv_cuda.center_encode_pair(
                    r, r * 0.5, m, m * 0.5, b, b, book,
                ),
            ))
        for bits, heads in ((2, 130), (4, 300)):
            rows = torch.randn(1, heads, 16, 128, device="cuda", dtype=torch.float32)
            mean = rows.mean(-2, keepdim=True)
            cases.append((
                "center_chunked",
                lambda r=rows, m=mean, b=bits: sealkv_cuda.center_encode(r, m, b, book),
            ))
            cases.append((
                "pair_chunked",
                lambda r=rows, m=mean, b=bits: sealkv_cuda.center_encode_pair(
                    r, r * 0.5, m, m * 0.5, b, b, book,
                ),
            ))
        rows = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.float32)
        mean = rows.mean(-2, keepdim=True)

        def center_out(r=rows, m=mean):
            targets = tuple(
                torch.empty(*shape, device="cuda", dtype=dtype)
                for shape, dtype in (
                    ((1, 8, 16, 128 * 2 // 8), torch.uint8),
                    ((1, 8, 1, 128 // 2), torch.uint8),
                    ((1, 8, 1, 1), torch.bfloat16),
                    ((1, 8, 16, 1), torch.bfloat16),
                )
            )
            sealkv_cuda.center_encode(r, m, 2, book, out=targets)
            return tuple(tensor.clone() for tensor in targets)

        cases.append(("center_out", center_out))
        return cases

    def rotation_cases():
        rows = torch.randn(2, 4, 16, 128, device="cuda", dtype=torch.bfloat16)
        strided = torch.randn(2, 4, 32, 128, device="cuda", dtype=torch.bfloat16)[..., ::2, :]
        cases = []
        for tensor in (rows, strided):
            cases.append((
                "rotate",
                lambda x=tensor: sealkv_cuda.rotate_for_sealing(x, signs),
            ))
            cases.append((
                "rotate_pair",
                lambda x=tensor: sealkv_cuda.rotate_pair_for_sealing_stacked(x, x, signs),
            ))
        return cases

    cases = encode_cases() + rotation_cases()
    monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
    cached = [run() for _, run in cases]
    for (name, run), expected in zip(cases, cached, strict=True):
        monkeypatch.setattr(sealkv_cuda, "_LAUNCH_CACHE", {})
        actual = run()
        if isinstance(expected, tuple):
            for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"{name}[{index}]")
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_paired_center_encode_rejects_unequal_widths():
    """Mixed widths must use the per-name path: one launch cannot match both.

    The per-name encoder picks its warp count from the width, and that count
    fixes the row-reduction order. Pairing unequal widths therefore cannot
    reproduce the packed payload bit for bit, so it is refused instead of
    silently drifting.
    """
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(7)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    rows = torch.randn(4, 1, 16, 128, device="cuda", dtype=torch.float32)
    if not sealkv_cuda.supported(rows):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(rows[:, :, :1, :], rows[:, :, :1, :])
    means = rows.mean(-2, keepdim=True)
    with pytest.raises(ValueError, match="equal key and value widths"):
        layer.cuda_backend.center_encode_pair(rows, rows, means, means, 4, 2, layer.book)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_paired_rotation_preserves_strided_rows():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(123)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    source = torch.randn(2, 4, 32, 128, device="cuda", dtype=torch.bfloat16)
    keys, values = source[..., ::2, :], source.flip(-2)[..., ::2, :]
    if not sealkv_cuda.supported(keys):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(keys, values)
    paired = layer.cuda_backend.rotate_pair_for_sealing(keys, values, layer.signs)
    for rows, actual in zip((keys, values), paired, strict=True):
        expected = layer.cuda_backend.rotate_for_sealing(rows, layer.signs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Sealing rotates into one buffer so a single reduction covers both means.
    stacked = layer.cuda_backend.rotate_pair_for_sealing_stacked(keys, values, layer.signs)
    for expected, actual in zip(paired, stacked, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    combined = stacked.mean(-2, keepdim=True)
    for index, actual in enumerate(combined):
        separate = paired[index].mean(-2, keepdim=True)
        torch.testing.assert_close(actual, separate, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_encode_scratch_shares_key_and_value_trace_buffers(monkeypatch):
    """Key and value trellis scratch share one bounded buffer per width."""
    import threading

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(71)
    monkeypatch.setattr(sealkv_cuda, "_ENCODE_SCRATCH", threading.local())
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    probe = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    keys = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    chunks = layer._stage(keys, values)
    assert "k_codes" in chunks[1]
    assert chunks[-1]["k"].shape[-2] == layer.window

    # Persistent encoder programs bound the shared backtrace plane by the
    # device's resident capacity instead of the batch row count.  The old
    # chunked encoder retained a 16 MiB backtrace plus a 2 MiB normalized
    # plane; key and value still share one bounded pair.
    entries = sealkv_cuda._ENCODE_SCRATCH.entries
    storages = {}
    for entry in entries.values():
        tensors = (
            (entry.normalized, entry.back)
            if hasattr(entry, "normalized")
            else [tensor for tensor in entry if isinstance(tensor, torch.Tensor)]
        )
        for tensor in tensors:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    scratch_bytes = sum(storages.values())
    assert scratch_bytes < 18 * 1024 * 1024, (
        f"SealKV key and value encode scratch retained {scratch_bytes / 1024**2:.2f} MiB"
    )
    # The staged rotation operands are not pinned in the encode pointer cache.
    assert layer._encode_ptrs[4] is None


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_chunked_prefill_does_not_concatenate_full_cache(monkeypatch):
    """A sealing append reads the dense tail and incoming rows without a full cat."""
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(72)
    cfg = LlamaConfig(head_dim=64, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    probe = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    prefix = torch.randn(1, 4, 384, 64, device="cuda", dtype=torch.bfloat16)
    layer.update(prefix, -prefix)
    tokens = 512
    keys = torch.randn(1, 4, tokens, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)

    # Independent reference: concatenate the dense tail with the incoming rows
    # in the test, then seal every 16-token block separately.
    combined = {
        "k": torch.cat((layer._chunks[-1]["k"], keys), dim=-2),
        "v": torch.cat((layer._chunks[-1]["v"], values), dim=-2),
    }
    sealed = 512
    expected = [
        layer._seal({
            name: tensor[..., start:start + 16, :]
            for name, tensor in combined.items()
        })
        for start in range(0, sealed, 16)
    ]

    cat_lengths = []
    original_cat = torch.cat

    def recording_cat(tensors, dim=0, **kwargs):
        result = original_cat(tensors, dim=dim, **kwargs)
        if dim in (-2, 2) and isinstance(tensors, (list, tuple)) and result.ndim == 4:
            if result.shape[-1] == 64:
                cat_lengths.append(result.shape[-2])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", recording_cat)
        chunks = layer._stage(keys, values)

    assert not cat_lengths or max(cat_lengths) <= layer.window, (
        f"SealKV concatenated a full cache chunk of {max(cat_lengths, default=0)} tokens"
    )
    assert len(chunks) == len(expected) + 2
    torch.testing.assert_close(chunks[0]["k"], prefix[..., :128, :], rtol=0, atol=0)
    for actual, reference in zip(chunks[1:-1], expected, strict=True):
        for name, value in reference.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(chunks[-1]["k"], keys[..., -256:, :], rtol=0, atol=0)
    torch.testing.assert_close(chunks[-1]["v"], values[..., -256:, :], rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cuda_prefill_seals_bounded_groups_with_identical_payload(bits, monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    config = LlamaConfig(hidden_size=128, head_dim=64, num_attention_heads=2, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(bits, bits))).layers[0]
    rng = torch.Generator().manual_seed(8347)
    x = torch.randn(2, 2, 1433, 64, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 2, 1433, 64, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(x, y)
    assert layer.cuda_backend is not None
    seal = layer._seal
    sink, block, sealed = 128, 16, 1056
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
    assert group_sizes == [64, 2]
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
@pytest.mark.parametrize(
    "bits,width,dtype,codebook",
    [
        (bits, width, dtype, "cptc")
        for bits in (2, 3, 4)
        for width, dtype in ((8, torch.float32), (64, torch.float16), (128, torch.bfloat16), (256, torch.float32))
    ]
    + [
        (2, 128, torch.bfloat16, "cptc-rate2"),
        (2, 128, torch.bfloat16, "cptc-rate3"),
        (3, 128, torch.bfloat16, "cptc-rate3"),
    ],
)
def test_cuda_codec_matches_torch(bits, width, dtype, codebook):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _encode

    config = LlamaConfig(hidden_size=width, head_dim=width, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(bits, bits), codebook=codebook)).layers[0]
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
        x[0, 0].zero_()
        x[0, 1].mul_(1e-13)
        block = layer._seal({"k": x, "v": -x})
        output = layer._read(block, "k", bits)
        layer.cuda_backend = None
        reference = layer._seal({"k": x, "v": -x})
        for name, data in block.items():
            torch.testing.assert_close(data, reference[name], atol=0, rtol=0)
        expected = layer._read(block, "k", bits)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_standalone_trellis_without_triton(width, bits, monkeypatch):
    from gptqmodel.utils import sealkv_trellis
    from gptqmodel_torch.kv_codec import _codec_tables, _encode

    monkeypatch.setattr(sealkv_trellis, "_persistent_available", lambda: False)
    rows = torch.randn(2, 5, width * 2, device="cuda")[..., ::2]
    if not sealkv_trellis.standalone_encode_supported(rows):
        pytest.skip("requires native CUDA and SM80+")
    rows[0].zero_()
    _, book = _codec_tables(width, 0, "cptc")
    book = book.cuda()
    expected = _encode(rows, bits, book)
    actual = sealkv_trellis.encode(rows, bits, book)
    assert torch.equal(actual, expected)
    assert sealkv_trellis.encode(rows[:0], bits, book).shape == (0, 5, width * bits // 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kb,vb,dtype,mask_kind,codebook",
    [
        (2, 2, torch.bfloat16, None, "cptc"),
        (2, 3, torch.bfloat16, "bool", "cptc"),
        (2, 4, torch.bfloat16, "additive", "cptc"),
        (3, 2, torch.bfloat16, "additive", "cptc"),
        (3, 3, torch.bfloat16, None, "cptc"),
        (3, 4, torch.float16, "bool", "cptc"),
        (4, 2, torch.bfloat16, "additive", "cptc"),
        (4, 3, torch.float32, "additive", "cptc"),
        (4, 4, torch.bfloat16, None, "cptc"),
        (2, 2, torch.bfloat16, None, "cptc-rate2"),
        (3, 2, torch.bfloat16, "additive", "cptc-rate3"),
    ],
)
@torch.inference_mode()
def test_fused_attention_matches_packed_cache(kb, vb, dtype, mask_kind, codebook):
    from types import SimpleNamespace

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(18)
    dim = 128 if dtype == torch.bfloat16 else 64
    config = LlamaConfig(
        hidden_size=6 * dim, head_dim=dim, num_attention_heads=6, num_key_value_heads=2, num_hidden_layers=1
    )
    cache = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(kb, vb), codebook=codebook))
    layer = cache.layers[0]
    module = SimpleNamespace(
        training=False,
        config=SimpleNamespace(resolved_attn="sdpa"),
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
@torch.inference_mode()
def test_decode_appends_strided_tail_in_attention(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(32)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(1, 16, 1, 128, **options)
    if not sealkv_cuda.supported(q):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    cfg = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    states = torch.randn(1, 4, 400, 128, **options)
    layer.update(states, -states)
    layer._decode_attn(q, states[..., :1, :], -states[..., :1, :], None, 128**-0.5)
    chunks = layer._chunks
    old_tail = chunks[-1]
    key, value = (torch.randn(1, 4, 1, 256, **options)[..., ::2] for _ in range(2))
    packed_attn = sealkv_cuda._packed_attn

    def fail_after_dispatch(*args, **kwargs):
        packed_attn(*args, **kwargs)
        raise RuntimeError("attention failed after dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(sealkv_cuda, "_packed_attn", fail_after_dispatch)
        with pytest.raises(RuntimeError, match="attention failed after dispatch"):
            layer._decode_attn(q, key, value, None, 128**-0.5)
        assert layer.get_seq_length() == 401
        assert layer._chunks[-1] is old_tail

    out = layer._decode_attn(q, key, value, None, 128**-0.5)
    assert layer._chunks is chunks
    assert layer.get_seq_length() == 402
    for name, token in (("k", key), ("v", value)):
        torch.testing.assert_close(chunks[-1][name], torch.cat((old_tail[name], token), dim=-2), rtol=0, atol=0)
    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), keys.float(), values.float(), enable_gqa=True)
    torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_batched_prefill_preserves_individual_seal_records():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(12)
    blocks, dim = 645, 64
    length = 128 + 16 * blocks + 253
    keys, values = (
        torch.randn(2, 4, length, 2 * dim, device="cuda", dtype=torch.bfloat16)[..., ::2] for _ in range(2)
    )
    if not sealkv_cuda.supported(keys):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    stored_keys, stored_values = layer.update(keys, values)
    assert stored_keys is keys and stored_values is values
    assert len(layer._chunks) == blocks + 2
    for i, record in enumerate(layer._chunks[1:-1]):
        start = 128 + i * 16
        expected = layer._seal({"k": keys[..., start:start + 16, :], "v": values[..., start:start + 16, :]})
        for name, data in record.items():
            assert data.is_contiguous()
            torch.testing.assert_close(data, expected[name], rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[-1]["k"], keys[..., -253:, :], rtol=0, atol=0)
    torch.testing.assert_close(layer._chunks[-1]["v"], values[..., -253:, :], rtol=0, atol=0)


    def check_materialize():
        for name, bits, actual in zip(("k", "v"), (4, 2), layer.materialize()):
            expected = torch.cat([layer._read(chunk, name, bits) for chunk in layer._chunks], dim=-2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    check_materialize()
    # Force an independent block alongside intact prefill groups.
    layer._chunks[-2]["k_codes"] = layer._chunks[-2]["k_codes"].clone()
    dense_prefill = layer.materialize()
    layer.batch_repeat_interleave(2)
    for actual, expected in zip(layer.materialize(), dense_prefill):
        torch.testing.assert_close(actual, expected.repeat_interleave(2, dim=0), rtol=0, atol=0)
    layer.reorder_cache(torch.tensor([1, 3], device=keys.device))
    assert layer._arena is None
    assert layer._chunks[1].group is layer._chunks[2].group
    for actual, expected in zip(layer.materialize(), dense_prefill):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    original = layer._chunks[1:-1]
    layer._arena = layer._stage_arena(layer._chunks)
    layer._arena_used = blocks
    for name, packed in layer._arena.items():
        torch.testing.assert_close(packed[:blocks], torch.stack([block[name] for block in original]), rtol=0, atol=0)
    check_materialize()
    actual = layer.update(keys[..., :34, :], values[..., :34, :])
    assert len(layer._chunks) == blocks + 4
    for name, bits, dense in zip(("k", "v"), (4, 2), actual):
        expected = torch.cat([layer._read(chunk, name, bits) for chunk in layer._chunks], dim=-2)
        torch.testing.assert_close(dense, expected, rtol=0, atol=0)
    # Grow the arena while retaining packed records for the existing prefix.
    actual = layer.update(keys[..., :224, :], values[..., :224, :])
    old_arena = layer._arena
    layer._arena = layer._stage_arena(layer._chunks)
    layer._arena_used = len(layer._chunks) - 2
    assert layer._arena is not old_arena
    for observed, expected in zip(layer.materialize(), actual):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    allocated = sum(t.numel() * t.element_size() for t in layer._arena.values())
    dense = sum(t.numel() * t.element_size() for block in (layer._chunks[0], layer._chunks[-1]) for t in block.values())
    assert layer.storage_bytes() == allocated + dense

    indices = torch.tensor([1, 0, 1], device=keys.device)
    layer.reorder_cache(indices)
    assert layer._arena["k_codes"].shape[1] == indices.numel()
    for observed, expected in zip(layer.materialize(), actual):
        torch.testing.assert_close(observed, expected.index_select(0, indices), rtol=0, atol=0)

    layer.batch_repeat_interleave(2)
    assert layer._arena["k_codes"].shape[1] == 2 * indices.numel()
    for observed, expected in zip(layer.materialize(), actual):
        torch.testing.assert_close(observed, expected.index_select(0, indices).repeat_interleave(2, dim=0), rtol=0, atol=0)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_first_decode_reuses_complete_prefill_allocation():
    from gptqmodel.utils import sealkv_cuda

    keys = torch.randn(1, 4, 512, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    if not sealkv_cuda.supported(keys):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    cfg = LlamaConfig(head_dim=64, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    layer.update(keys, values)
    packed = layer._chunks[1].group
    query = torch.randn(1, 16, 1, 64, device=keys.device, dtype=keys.dtype)
    layer._decode_attn(query, keys[..., :1, :], values[..., :1, :], None, 64**-0.5)
    # At 512 tokens the tail is full. First decode seals another block.
    assert layer._arena is not packed

    layer.reset()
    layer.update(keys[..., :-1, :], values[..., :-1, :])
    packed = layer._chunks[1].group
    layer._decode_attn(query, keys[..., -1:, :], values[..., -1:, :], None, 64**-0.5)
    assert layer._arena is packed
    expected = layer.materialize()
    layer._decode_attn(query, keys[..., :1, :], values[..., :1, :], None, 64**-0.5)
    assert layer._arena is not packed
    for actual, previous in zip(layer.materialize(), expected):
        torch.testing.assert_close(actual[..., :256, :], previous[..., :256, :], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "batch, heads, blocks, atol, rtol",
    [
        pytest.param(1, 1, 2049, 0.002, 0.002, id="1-1-2049"),
        pytest.param(1, 8, 232, 0.002, 0.002, id="1-8-232"),
        pytest.param(8, 8, 232, 0.002, 0.002, id="8-8-232"),
    ],
)
@torch.inference_mode()
def test_fused_attention_with_rotated_query(batch, heads, blocks, atol, rtol):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(42)
    dim = 128
    qheads = heads * 4
    config = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads, num_key_value_heads=heads, num_hidden_layers=1
    )
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(3, 2))).layers[0]
    q = torch.randn(batch, qheads, 1, dim, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(q):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    sink = {n: torch.randn(batch, heads, 128, dim, device=q.device, dtype=q.dtype) for n in ("k", "v")}
    tail = {n: torch.randn_like(t).repeat(1, 1, 2, 1) for n, t in sink.items()}
    layer.lazy_initialization(sink["k"], sink["v"])
    records = [layer._seal({n: t[..., i : i + 16, :] for n, t in sink.items()}) for i in (0, 16)]
    arena = {n: torch.stack([records[i % 2][n] for i in range(blocks)]) for n in records[0]}
    mask = torch.rand(1, 1, 1, 384 + 16 * blocks, device=q.device) > 0.3
    out = sealkv_cuda._packed_attn(q, sink, tail, arena, blocks, layer.book, layer.signs, 3, 2, mask, dim**-0.5)
    assert out.dtype == q.dtype
    # Decode the two distinct packed records with an explicit FP64 Walsh
    # matrix. Score one batch item at a time to bound reference scratch.
    walsh = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(dim)] for i in range(dim)], dtype=torch.float64
    )
    signs = layer.signs.cpu().double()
    codebook = layer.book.cpu().double()
    mask = mask.cpu()
    for batch_index in range(batch):
        dense = []
        for name, bits in (("k", 3), ("v", 2)):
            decoded = []
            for record in records:
                payload = record[name + "_codes"][batch_index]
                decoded.append(_decode_sealkv_record(
                    payload, record[name + "_mean"][batch_index],
                    record[name + "_scale"][batch_index], record[name + "_step"][batch_index],
                    bits, signs, codebook, walsh,
                ))
            dense.append(torch.cat([
                sink[name][batch_index].cpu().double(),
                *(decoded[i % 2] for i in range(blocks)),
                tail[name][batch_index].cpu().double(),
            ], dim=-2))
        keys, values = (operand.repeat_interleave(qheads // heads, dim=0) for operand in dense)
        scores = (q[batch_index].cpu().double() @ keys.transpose(-2, -1)) / math.sqrt(dim)
        expected = scores.masked_fill(~mask[0], -torch.inf).softmax(dim=-1) @ values
        torch.testing.assert_close(out[batch_index].cpu().double(), expected, rtol=rtol, atol=atol)


def _unpack_sealkv_fields(payload, width, bits):
    payload = payload.cpu().long()
    payload = torch.cat((payload, torch.zeros_like(payload[..., :1])), dim=-1)
    offset = torch.arange(width) * bits
    byte = offset // 8
    return ((payload[..., byte] | (payload[..., byte + 1] << 8)) >> (offset % 8)) & ((1 << bits) - 1)


def _decode_sealkv_record(codes, mean, scale, step, bits, signs, codebook, walsh):
    width = signs.numel()
    symbols = _unpack_sealkv_fields(codes, width, bits)
    index = symbols.clone()
    for shift in range(1, (10 + bits - 1) // bits):
        index |= symbols.roll(-shift, -1) << (shift * bits)
    mean = _unpack_sealkv_fields(mean, width, 4) - 8
    rotated = codebook[index & 1023] * scale.cpu().double()
    rotated += mean * step.cpu().double()
    return ((rotated * signs) @ walsh) / math.sqrt(width)


def _sealed_cache_attn_oracle(layer, query, mask):
    width = query.shape[-1]
    walsh = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(width)] for i in range(width)], dtype=torch.float64
    )
    signs = layer.signs.cpu().double()
    codebook = layer.book.cpu().double()
    operands = []
    for name, bits in (("k", layer.state.config.bits.key), ("v", layer.state.config.bits.value)):
        rows = []
        for record in layer._chunks:
            if name in record:
                rows.append(record[name].cpu().double())
                continue
            rows.append(_decode_sealkv_record(
                record[name + "_codes"], record[name + "_mean"],
                record[name + "_scale"], record[name + "_step"],
                bits, signs, codebook, walsh,
            ))
        dense = torch.cat(rows, dim=-2)
        operands.append(dense.repeat_interleave(query.shape[1] // dense.shape[1], dim=1))
    keys, values = operands
    scores = (query.cpu().double() @ keys.transpose(-2, -1)) / math.sqrt(width)
    if mask is not None:
        mask = mask.cpu()
        scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
    return scores.softmax(dim=-1) @ values


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seed", [0, 2, 29])
@torch.inference_mode()
def test_native_qwen3_fused_decode_uses_packed_cache(monkeypatch, seed):
    from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
    from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        num_hidden_layers=2,
        vocab_size=64,
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
    )
    cfg.resolved_attn = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    ids = torch.randint(64, (1, 401), device="cuda")
    fused, reference = (make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))) for _ in range(2))
    if not sealkv_cuda.supported(torch.empty(32, device=ids.device)):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    for cache in (fused, reference):
        model(ids[:, :-1], cache=cache, use_cache=True)
    monkeypatch.setattr(reference, "sealkv_decode", None)
    native_decode = fused.sealkv_decode
    checked_layers = set()

    def checked_decode(module, query, key, value, mask, options):
        context = native_decode(module, query, key, value, mask, options)
        assert context is not None
        wide = _sealed_cache_attn_oracle(fused.layers[module.layer_idx], query, mask)
        torch.testing.assert_close(context.cpu().double(), wide, atol=0.002, rtol=0.002)
        checked_layers.add(module.layer_idx)
        return context

    monkeypatch.setattr(fused, "sealkv_decode", checked_decode)
    for layer in fused.layers:
        monkeypatch.setattr(layer, "_materialize", lambda *_: pytest.fail("unexpected dense K/V replay"))
    actual = model(ids[:, -1:], cache=fused, use_cache=True).logits
    expected = model(ids[:, -1:], cache=reference, use_cache=True).logits
    assert fused.get_seq_length() == 401
    assert all(layer._arena_used == 2 for layer in fused.layers)
    assert fused.layers[0]._attn_workspace is fused.layers[1]._attn_workspace
    assert fused.layers[0]._attn_workspace
    assert checked_layers == {0, 1}
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1))
    if seed == 0:
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.01)


@pytest.mark.cuda
@torch.inference_mode()
def test_batched_decode_appends_without_copying_the_protected_tail(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(32)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    query = torch.randn(2, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    initial = torch.randn(2, 4, 408, 128, **options) * 0.125
    layer.update(initial, -initial)
    key, value = ((torch.randn(2, 4, 1, 256, **options) * 0.125)[..., ::2] for _ in range(2))
    layer._decode_attn(query, key, value, None, 128**-0.5)
    old_tail = layer._chunks[-1]
    length = old_tail["k"].shape[-2]

    original_attention = sealkv_cuda._packed_attn
    seq_len = layer.get_seq_length()

    def fail_after_dispatch(*args, **kwargs):
        original_attention(*args, **kwargs)
        raise RuntimeError("attention failed after append")

    with monkeypatch.context() as patch:
        patch.setattr(sealkv_cuda, "_packed_attn", fail_after_dispatch)
        with pytest.raises(RuntimeError, match="attention failed after append"):
            layer._decode_attn(query, key + 0.25, value, None, 128**-0.5)
        assert layer.get_seq_length() == seq_len
        assert layer._chunks[-1] is old_tail

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = layer._decode_attn(query, key, value, None, 128**-0.5)
    assert not any(event.key in {"aten::cat", "aten::copy_"} for event in profile.key_averages())
    for name, token in (("k", key), ("v", value)):
        tail = layer._chunks[-1][name]
        torch.testing.assert_close(tail[..., :length, :], old_tail[name], rtol=0, atol=0)
        torch.testing.assert_close(tail[..., length:, :], token, rtol=0, atol=0)
    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), enable_gqa=True,
    )
    torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.002)


@pytest.mark.cuda
def test_decode_attention_runs_without_grad_when_grad_is_enabled(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(53)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(1, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layers = [make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0] for _ in range(2)]
    initial = torch.randn(1, 4, 640, 128, **options) * 0.125
    key, value = (torch.randn(1, 4, 1, 128, **options) * 0.125 for _ in range(2))
    for layer in layers:
        layer.update(initial, -initial)

    with torch.no_grad():
        expected = layers[0]._decode_attn(query, key, value, None, 128**-0.5)

    seen = []
    original = layers[1]._validate_update

    def record(key_states, value_states):
        seen.append(torch.is_grad_enabled())
        return original(key_states, value_states)

    monkeypatch.setattr(layers[1], "_validate_update", record)
    with torch.enable_grad():
        actual = layers[1]._decode_attn(query, key, value, None, 128**-0.5)
    assert seen == [False]
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cuda
@torch.inference_mode()
def test_full_tail_seals_straight_into_the_arena(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(41)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(2, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    initial = torch.randn(2, 4, 640, 128, **options) * 0.125
    layer.update(initial, -initial)
    tokens = (torch.randn(2, 4, 1, 128, **options) * 0.125 for _ in range(64))

    direct = []
    original = layer._seal_arena_prefix

    def counting(tail, arena, slot):
        sealed = original(tail, arena, slot)
        if sealed:
            direct.append(slot)
        return sealed

    monkeypatch.setattr(layer, "_seal_arena_prefix", counting)
    result = None
    for token in tokens:
        result = layer._decode_attn(query, token, -token, None, 128**-0.5)
    assert direct, "a full tail should seal straight into the arena"
    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), enable_gqa=True,
    )
    torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.002)


@pytest.mark.cuda
@torch.inference_mode()
def test_batched_decode_keeps_reserved_tail_after_a_seal():
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _DenseTail

    torch.manual_seed(43)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(2, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    initial = torch.randn(2, 4, 640, 128, **options) * 0.125
    layer.update(initial, -initial)
    key, value = (torch.randn(2, 4, 1, 128, **options) * 0.125 for _ in range(2))

    # Fill the reserved tail, then seal one block and shift the rest into a
    # fresh reserved allocation on the next step.
    for _ in range(17):
        layer._decode_attn(query, key, value, None, 128**-0.5)
    tail = layer._chunks[-1]
    assert isinstance(tail, _DenseTail)
    assert tail.storage is not None
    assert tail["k"].shape[-2] == 241

    # The next append writes into that storage instead of copying the tail.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = layer._decode_attn(query, key, value, None, 128**-0.5)
    assert not any(event.key in {"aten::cat", "aten::copy_"} for event in profile.key_averages())
    assert layer._chunks[-1].storage is tail.storage
    assert layer._chunks[-1]["k"].shape[-2] == 242

    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), enable_gqa=True,
    )
    torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.002)


@pytest.mark.cuda
@torch.inference_mode()
def test_single_batch_decode_reserves_and_reuses_its_tail():
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel.utils.sealkv import _DenseTail

    torch.manual_seed(51)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(1, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    initial = torch.randn(1, 4, 640, 128, **options) * 0.125
    layer.update(initial, -initial)
    key, value = (torch.randn(1, 4, 1, 128, **options) * 0.125 for _ in range(2))

    # Prime the arena, then reserve tail storage on the next decode.
    layer._decode_attn(query, key, value, None, 128**-0.5)
    layer._decode_attn(query, key, value, None, 128**-0.5)
    tail = layer._chunks[-1]
    assert isinstance(tail, _DenseTail)
    assert tail.storage is not None
    storage = tail.storage
    length = tail.length

    # Later appends write the new token into the reserved allocation instead
    # of allocating and copying a fresh tail every step.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = layer._decode_attn(query, key, value, None, 128**-0.5)
    assert not any(event.key in {"aten::cat", "aten::copy_", "aten::new_empty"} for event in profile.key_averages())
    tail = layer._chunks[-1]
    assert tail.storage is storage
    assert tail.length == length + 1
    assert tail["k"].shape[-2] == length + 1

    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), enable_gqa=True,
    )
    torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.002)


@pytest.mark.cuda
@torch.inference_mode()
def test_decode_pointer_cache_matches_uncached_launches():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(52)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(1, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    cached = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    uncached = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    initial = torch.randn(1, 4, 640, 128, **options) * 0.125
    cached.update(initial, -initial)
    uncached.update(initial, -initial)
    key, value = (torch.randn(1, 4, 1, 128, **options) * 0.125 for _ in range(2))

    for step in range(40):
        expected = cached._decode_attn(query, key, value, None, 128**-0.5)
        assert cached._attn_ptrs[0] is not None
        # Drop the cached pointers to force a rebuild every step.
        uncached._attn_ptrs = [None, None, None]
        actual = uncached._decode_attn(query, key, value, None, 128**-0.5)
        assert torch.equal(expected, actual)
        if step == 20:
            # Packed batch transforms replace the arena and must invalidate
            # cached device pointers.
            cached.reorder_cache(torch.tensor([0], device="cuda"))
            uncached.reorder_cache(torch.tensor([0], device="cuda"))
            assert cached._attn_ptrs == [None, None, None]


@pytest.mark.cuda
@torch.inference_mode()
@pytest.mark.parametrize(
    ("key_bits", "value_bits", "codebook", "fit"),
    [
        (2, 2, "cptc", False),
        (3, 2, "cptc", False),
        (4, 2, "cptc", False),
        (2, 2, "cptc-rate2", "per-token"),
    ],
)
def test_encode_pointer_cache_matches_uncached_seals(key_bits, value_bits, codebook, fit):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(61)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    probe = torch.empty(1, 128, **options)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    spec = SealKVConfig(
        bits=KVBitsConfig(key_bits, value_bits), codebook=codebook, two_direction_fit=fit,
    )
    cached = make_kv_quant_cache(config, spec).layers[0]
    uncached = make_kv_quant_cache(config, spec).layers[0]
    initial = torch.randn(1, 4, 640, 128, **options) * 0.125
    cached.update(initial, -initial)
    uncached.update(initial, -initial)
    query = torch.randn(1, 16, 1, 128, **options) * 0.125
    keys = [torch.randn(1, 4, 1, 128, **options) * 0.125 for _ in range(56)]
    values = [torch.randn(1, 4, 1, 128, **options) * 0.125 for _ in range(56)]

    for step in range(56):
        expected = cached._decode_attn(query, keys[step], values[step], None, 128**-0.5)
        if step == 16:
            # The first full-tail seal populates the encode pointer cache.
            assert any(entry is not None for entry in cached._encode_ptrs)
        # Drop the cached pointers to force a rebuild for every seal.
        uncached._encode_ptrs = [None, None, None, None, None]
        actual = uncached._decode_attn(query, keys[step], values[step], None, 128**-0.5)
        assert torch.equal(expected, actual)
        if step == 20:
            # Packed batch transforms replace the arena and must invalidate
            # cached encode pointers.
            cached.reorder_cache(torch.tensor([0], device="cuda"))
            uncached.reorder_cache(torch.tensor([0], device="cuda"))
            assert cached._encode_ptrs == [None, None, None, None, None]
        if step == 48:
            assert any(entry is not None for entry in cached._encode_ptrs)

    for actual, expected in zip(cached.materialize(), uncached.materialize()):
        assert torch.equal(actual, expected)


@pytest.mark.cuda
@torch.inference_mode()
def test_sealkv_decode_reuses_attention_plan_across_steps():
    from types import SimpleNamespace

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(59)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    probe = torch.empty(1, 128, **options)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    cache = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2)))
    layer = cache.layers[0]
    module = SimpleNamespace(
        training=False,
        config=SimpleNamespace(resolved_attn="sdpa"),
        _forward_hooks={},
        scaling=128**-0.5,
        layer_idx=0,
    )
    initial = torch.randn(1, 8, 640, 128, **options) * 0.125
    layer.update(initial, -initial)
    query = torch.randn(1, 32, 1, 128, **options) * 0.125
    key, value = (torch.randn(1, 8, 1, 128, **options) * 0.125 for _ in range(2))

    # A gradient-enabled caller falls back to the dense path.
    with torch.enable_grad():
        assert cache.sealkv_decode(module, query, key, value, None, {}) is None

    for _ in range(2):
        assert cache.sealkv_decode(module, query, key, value, None, {}) is not None
    plan = layer._attn_plan
    assert plan is not None
    blocks = len(layer._chunks) - 2
    assert plan[0][4] == blocks

    # Appends that do not seal a block reuse the same launch geometry.
    result = cache.sealkv_decode(module, query, key, value, None, {})
    assert result is not None
    assert layer._attn_plan is plan
    assert layer._attn_plan[0][4] == blocks

    # Sealing a new block invalidates the plan so splits and strip match it.
    for _ in range(16):
        cache.sealkv_decode(module, query, key, value, None, {})
    assert len(layer._chunks) - 2 == blocks + 1
    assert layer._attn_plan is not plan
    assert layer._attn_plan[0][4] == blocks + 1


@pytest.mark.cuda
@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_full_tail_seal_does_not_materialize_a_shifted_tail(batch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(47)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(batch, 16, 1, 128, **options) * 0.125
    if not sealkv_cuda.supported(query):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    config = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(2, 2))).layers[0]
    initial = torch.randn(batch, 4, 640, 128, **options) * 0.125
    layer.update(initial, -initial)
    key, value = (torch.randn(batch, 4, 1, 128, **options) * 0.125 for _ in range(2))

    # Prime the arena and fill the tail without sealing the next block yet.
    for _ in range(16):
        layer._decode_attn(query, key, value, None, 128**-0.5)
    assert layer._arena is not None
    assert layer._chunks[-1]["k"].shape[-2] == layer.window

    # A full tail seals its first block and writes the shifted remainder while
    # attending instead of running separate cat/copy kernels.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = layer._decode_attn(query, key, value, None, 128**-0.5)
    assert not any(event.key in {"aten::cat", "aten::copy_"} for event in profile.key_averages())
    assert layer._chunks[-1]["k"].shape[-2] == layer.window - layer.block_size + 1

    keys, values = layer.materialize()
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), enable_gqa=True,
    )
    torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.002)


def test_sealkv_dynamic_feature_scope_and_precedence():
    from gptqmodel.utils.sealkv import sealkv_for_module

    policy = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", two_direction_fit=True, dynamic={
        r"-:model\.layers\.1\.self_attn$": {},
        r"+:model\.layers\.[12]\.self_attn$": {"balance": True},
    })
    for i, expected in enumerate(((False, True), (False, False), (True, True))):
        layer = sealkv_for_module(policy, f"model.layers.{i}.self_attn")
        assert (layer.balance, layer.two_direction_fit) == expected
        assert layer.dynamic is None
        assert layer.bits == KVBitsConfig(2, 2)


@pytest.mark.parametrize("kwargs", [
    {"key_bits": 2, "value_bits": 2},
    {"balance_first_layer": True},
    {"fit_value_contrast": True},
    {"bits": (2, 2)},
])
def test_sealkv_rejects_obsolete_or_untyped_config(kwargs):
    with pytest.raises(TypeError):
        SealKVConfig(**kwargs)


@pytest.mark.parametrize("fit", [True, "per-token", "four-token"])
def test_sealkv_rejects_incompatible_fit_inside_dynamic_rule(fit):
    with pytest.raises(ValueError, match="shared cptc-rate2 K2V2"):
        SealKVConfig(dynamic={r"+:model\.layers\.1\.self_attn$": {"two_direction_fit": fit}})


@pytest.mark.parametrize("mode", ["per-token", "four-token"])
def test_value_contrast_preset_selects_value_scales(mode):
    config = SealKVConfig.value_contrast_rate2(value_scales=mode, seed=7)
    assert (config.bits, config.codebook, config.seed) == (KVBitsConfig(2, 2), "cptc-rate2", 7)
    assert config.two_direction_fit == mode
    assert SealKVConfig.value_contrast_rate2().two_direction_fit is True
    if mode == "four-token":
        with pytest.raises(ValueError, match="MLX"):
            make_kv_quant_cache(LlamaConfig(num_hidden_layers=1), config).layers[0]
    else:
        cache = make_kv_quant_cache(LlamaConfig(num_hidden_layers=1), config)
        states = torch.empty(1, 1, 0, 128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="CUDA"):
            cache.layers[0].lazy_initialization(states, states)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_cuda_per_token_value_scale_fit_keeps_codes_and_lowers_error():
    from gptqmodel.utils import sealkv_cuda

    config = LlamaConfig(hidden_size=128, head_dim=128, num_attention_heads=1, num_hidden_layers=1)
    plain = make_kv_quant_cache(
        config, SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2"),
    ).layers[0]
    fitted = make_kv_quant_cache(config, SealKVConfig.value_contrast_rate2(value_scales="per-token")).layers[0]
    torch.manual_seed(0)
    block = {
        "k": torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16),
        "v": torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16),
    }
    if not sealkv_cuda.supported(block["k"]):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    for layer in (plain, fitted):
        layer.lazy_initialization(block["k"][..., :1, :], block["v"][..., :1, :])
    baseline = plain._seal({n: t.clone() for n, t in block.items()})
    tuned = fitted._seal({n: t.clone() for n, t in block.items()})
    for name in ("k_codes", "k_mean", "k_step", "v_codes", "v_mean", "v_step"):
        torch.testing.assert_close(tuned[name], baseline[name], rtol=0, atol=0)
    assert not torch.equal(tuned["v_scale"], baseline["v_scale"])
    assert torch.equal(tuned["k_scale"], baseline["k_scale"])
    target = block["v"].float()
    plain_error = (plain._read(baseline, "v", 2).float() - target).square().mean()
    fitted_error = (fitted._read(tuned, "v", 2).float() - target).square().mean()
    assert fitted_error < plain_error * 0.995


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cuda_fit_scale_respects_arena_rows(width, bits, monkeypatch):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel_torch.kv_codec import _unpack_codes

    if sealkv_cuda.driver is None:
        pytest.skip("requires native CUDA")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        payload = torch.randint(256, (10, width * bits // 8), device="cuda", dtype=torch.uint8)
        payload[2].zero_()
        book = torch.randn(1024, device="cuda").sign()
        book[0] = 0
        symbols = _unpack_codes(payload[2:9], bits, width)
        windows = sum(symbols.roll(-i, -1) << (bits * i) for i in range((10 + bits - 1) // bits))
        values = book[windows & 1023]
        factors = torch.arange(-2, 5, device="cuda", dtype=torch.float32).view(-1, 1)
        normalized = values * factors
        expected = torch.ones(10, device="cuda", dtype=torch.bfloat16)
        expected[2:9] = torch.where(values.square().sum(1) > 0, factors.flatten().clamp_min(0), 1)
        for driver in (sealkv_cuda.driver, None):
            monkeypatch.setattr(sealkv_cuda, "driver", driver)
            cache = [None] * 5
            scale = torch.ones_like(expected)
            for _ in range(2):
                scale.fill_(1)
                sealkv_cuda._fit_scale(
                    normalized, payload, book, scale, bits, width, 7, 2, payload.device.index, stream.cuda_stream, cache,
                )
                torch.testing.assert_close(scale, expected, rtol=0, atol=0)


def test_value_contrast_rejects_unknown_value_scale_mode():
    with pytest.raises(ValueError, match="value_scales"):
        SealKVConfig.value_contrast_rate2(value_scales="eight-token")
    with pytest.raises(ValueError, match="two_direction_fit"):
        SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", two_direction_fit=4)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_grouped_seal_rotation_staging_is_bounded(monkeypatch):
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(74)
    dim = 256
    cfg = LlamaConfig(
        hidden_size=8 * dim, head_dim=dim, num_attention_heads=8, num_key_value_heads=8,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    x = torch.randn(1, 8, 1024, dim, device="cuda", dtype=torch.bfloat16)
    y = torch.randn_like(x)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(x[..., :128, :], y[..., :128, :])
    grouped = {
        "k": x.unflatten(-2, (64, 16)).movedim(-3, 0),
        "v": y.unflatten(-2, (64, 16)).movedim(-3, 0),
    }
    backend = layer.cuda_backend
    original = backend.rotate_pair_for_sealing_stacked
    original_single = backend.rotate_for_sealing
    staged_bytes = []
    pair_calls = []

    def record(rows_k, rows_v, signs, *args, **kwargs):
        # The pair stages both operands into one FP32 buffer.
        pair_calls.append(rows_k.shape[0])
        staged_bytes.append(2 * rows_k.numel() * 4)
        return original(rows_k, rows_v, signs, *args, **kwargs)

    def record_single(rows, signs):
        staged_bytes.append(rows.numel() * 4)
        return original_single(rows, signs)

    monkeypatch.setattr(backend, "rotate_pair_for_sealing_stacked", record)
    monkeypatch.setattr(backend, "rotate_for_sealing", record_single)
    actual = layer._seal(grouped)
    assert not pair_calls, "large unequal-width groups must stage one operand at a time"
    assert max(staged_bytes) <= 4 * 1024 * 1024, (
        f"SealKV staged {max(staged_bytes) / 1024**2:.2f} MiB of FP32 rotation scratch"
    )
    # The bounded chunks must reproduce sealing every block independently.
    expected = [
        layer._seal_block({name: tensor[i:i + 1] for name, tensor in grouped.items()})
        for i in range(64)
    ]
    for field, tensor in actual.items():
        reference = torch.cat([part[field] for part in expected], dim=0)
        torch.testing.assert_close(tensor, reference, rtol=0, atol=0, msg=field)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_arena_growth_reuses_field_storage():
    """Growing an arena reallocates one field at a time, not the full arena."""
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(73)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    probe = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    warm = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
    layer._seal({"k": warm, "v": warm})

    tokens = 128 + 16 * 1024 + 256
    x = torch.randn(1, 8, tokens, 128, device="cuda", dtype=torch.bfloat16)
    y = torch.randn_like(x)
    layer.update(x, y)
    del x, y
    chunks = layer._chunks
    arena = layer._stage_arena(chunks)
    layer._arena = arena
    layer._arena_used = len(chunks) - 2
    used = layer._arena_used
    assert used == 1024
    old_bytes = _unique_tensor_bytes(arena.values())
    prefix = {name: tensor[:used].clone() for name, tensor in arena.items()}
    old_arena = layer._arena

    extra = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
    grown_chunks = layer._stage(extra, extra)
    count = len(grown_chunks) - 2
    assert count == used + 1
    appended = {name: grown_chunks[-2][name].clone() for name in old_arena}

    peak_mib, grown = _peak_delta(lambda: layer._stage_arena(grown_chunks))
    assert grown is not old_arena
    assert peak_mib < old_bytes / MIB * 0.9, (
        f"arena growth peaked at {peak_mib:.2f} MiB for {old_bytes / MIB:.2f} MiB of old storage"
    )
    for name, tensor in grown.items():
        assert tensor is old_arena[name]
        assert torch.equal(tensor[:used], prefix[name]), name
        assert torch.equal(tensor[used], appended[name]), name


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_batch_repeat_bounds_packed_transform_scratch():
    """Repeat/reorder write packed groups directly without a merged staging copy."""
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(74)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    probe = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    warm = torch.randn(1, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
    layer._seal({"k": warm, "v": warm})

    tokens = 128 + 16 * 1024 + 256
    x = torch.randn(1, 8, tokens, 128, device="cuda", dtype=torch.bfloat16)
    y = torch.randn_like(x)
    layer.update(x, y)
    del x, y
    before_repeat = layer._chunks
    peak_mib, _ = _peak_delta(lambda: layer.batch_repeat_interleave(2))
    repeated_bytes = _unique_tensor_bytes(
        tensor for block in layer._chunks for tensor in block.values()
    )
    assert peak_mib < repeated_bytes / MIB * 1.15, (
        f"batch repeat peaked at {peak_mib:.2f} MiB for {repeated_bytes / MIB:.2f} MiB of output"
    )
    assert len(layer._chunks) == len(before_repeat)
    for old, new in zip(before_repeat, layer._chunks, strict=True):
        for name, tensor in old.items():
            assert torch.equal(new[name], tensor.repeat_interleave(2, dim=0)), name

    before_reorder = list(layer._chunks)
    indices = torch.tensor([1, 0], device="cuda")
    layer.reorder_cache(indices)
    assert len(layer._chunks) == len(before_reorder)
    for old, new in zip(before_reorder, layer._chunks, strict=True):
        for name, tensor in old.items():
            assert torch.equal(new[name], tensor.index_select(0, indices)), name


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_prefill_rotation_stages_one_operand():
    """Large unequal-width prefill does not hold both FP32 rotated operands."""
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(75)
    cfg = LlamaConfig(head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=1)
    heads = 8
    probe = torch.randn(1, heads, 128, 128, dtype=torch.bfloat16, device="cuda")
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    warm = torch.randn(1, heads, 16, 128, dtype=torch.bfloat16, device="cuda")
    layer._seal({"k": warm, "v": warm})

    x = torch.randn(1, heads, 8192, 128, dtype=torch.bfloat16, device="cuda")
    y = torch.randn_like(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    layer.update(x, y)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    retained = torch.cuda.memory_allocated() - baseline
    overhead_mib = (peak - retained) / MIB
    assert overhead_mib < 5.5, (
        f"8,192-token prefill staged {overhead_mib:.2f} MiB of transient rotation scratch"
    )
    reference = layer._seal({
        "k": x[..., 128:144, :],
        "v": y[..., 128:144, :],
    })
    for name, tensor in reference.items():
        assert torch.equal(layer._chunks[1][name], tensor), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_sealkv_grouped_rotation_reads_storage_without_copy():
    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(75)
    dim = 128
    cfg = LlamaConfig(
        hidden_size=4 * dim, head_dim=dim, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    rows = torch.randn(1, 4, 1024, dim, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(rows)
    if not sealkv_cuda.supported(rows):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(rows[..., :128, :], values[..., :128, :])
    grouped_k = rows.unflatten(-2, (64, 16)).movedim(-3, 0)
    grouped_v = values.unflatten(-2, (64, 16)).movedim(-3, 0)
    view, layout = sealkv_cuda._rotation_input(grouped_k)
    assert layout, "grouped rotation must use the strided layout path"
    assert view.untyped_storage().data_ptr() == grouped_k.untyped_storage().data_ptr()
    actual = sealkv_cuda.rotate_pair_for_sealing_stacked(grouped_k, grouped_v, layer.signs)
    expected = sealkv_cuda.rotate_pair_for_sealing_stacked(
        grouped_k.contiguous(), grouped_v.contiguous(), layer.signs,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sealkv_cpu_materialize_fills_destination_without_dense_concat(monkeypatch):
    cfg = LlamaConfig(
        hidden_size=64, head_dim=32, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    states = torch.randn(1, 2, 500, 32, dtype=torch.float32)
    layer.update(states, -states)
    expected = layer.materialize()
    calls = []
    original = torch.cat

    def record(tensors, dim=0, **kwargs):
        calls.append(dim)
        return original(tensors, dim=dim, **kwargs)

    monkeypatch.setattr(torch, "cat", record)
    actual = layer.materialize()
    assert not calls, f"dense materialize concatenated chunks on dims {calls}"
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_encode_pointer_cache_does_not_pin_scratch(monkeypatch):
    import threading

    from gptqmodel.utils import sealkv_cuda

    torch.manual_seed(76)
    monkeypatch.setattr(sealkv_cuda, "_ENCODE_SCRATCH", threading.local())
    cfg = LlamaConfig(head_dim=128, num_attention_heads=16, num_key_value_heads=4, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    probe = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.bfloat16)
    if not sealkv_cuda.supported(probe):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    layer.lazy_initialization(probe, probe)
    keys = torch.randn(1, 4, 512, 128, device="cuda", dtype=torch.bfloat16)
    layer._stage(keys, -keys)
    scratch_storages = {
        entry.normalized.untyped_storage().data_ptr()
        for entry in sealkv_cuda._ENCODE_SCRATCH.entries.values()
    } | {
        entry.back.untyped_storage().data_ptr()
        for entry in sealkv_cuda._ENCODE_SCRATCH.entries.values()
    }
    assert scratch_storages
    cached = [entry for entry in layer._encode_ptrs if entry is not None]
    assert cached
    for entry in cached:
        for tensor in entry[0]:
            assert tensor.untyped_storage().data_ptr() not in scratch_storages, (
                "encode pointer cache retained a shared scratch plane"
            )


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width,rows", [(32, 4096), (64, 2304), (128, 512)])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_standalone_trellis_native_crossover(width, rows, bits, monkeypatch):
    from gptqmodel.utils import sealkv_cuda, sealkv_trellis
    from gptqmodel_torch.kv_codec import _codec_tables

    x = torch.randn(rows, width, device="cuda")
    if sealkv_trellis.driver is None or not sealkv_cuda.supported(x):
        pytest.skip("requires SM80+, CUDA bindings and Triton")
    _, book = _codec_tables(width, 0, "cptc")
    book = book.cuda()
    assert sealkv_trellis._NATIVE_ENCODE_MAX_ROWS[width] == rows
    actual = sealkv_trellis.encode(x, bits, book)
    monkeypatch.setattr(sealkv_trellis, "driver", None)
    assert torch.equal(actual, sealkv_trellis.encode(x, bits, book))


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("width,bits,limit", [(128, 2, 768), (128, 3, 1024), (128, 4, 3072), (256, 4, 1 << 20)])
def test_wide_standalone_trellis_dispatch(width, bits, limit, monkeypatch):
    from gptqmodel.utils import sealkv_cuda, sealkv_trellis
    from gptqmodel_torch.kv_codec import _codec_tables

    if torch.cuda.get_device_capability() != (12, 1) or sealkv_trellis.driver is None or sealkv_cuda.tl is None:
        pytest.skip("requires GB10, CUDA bindings and the comparison encoder")
    _, book = _codec_tables(width, 0, "cptc")
    book = book.cuda()
    x = torch.randn(limit + 1, width, device="cuda")
    x[::17].zero_()
    with monkeypatch.context() as m:
        m.setattr(sealkv_cuda, "_encode_kernel", None)
        native = sealkv_trellis.encode(x[:-1], bits, book)
    monkeypatch.setattr(sealkv_trellis, "_trellis_kernel", None)
    persistent = sealkv_trellis.encode(x, bits, book)
    assert torch.equal(native, persistent[:-1])


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("bits,lower,upper", [(2, 256, 576), (3, 192, 768)])
def test_standalone_trellis_mid_batch_boundaries(bits, lower, upper, monkeypatch):
    from gptqmodel.utils import sealkv_cuda, sealkv_trellis
    from gptqmodel_torch.kv_codec import _codec_tables

    if torch.cuda.get_device_capability() != (12, 1) or sealkv_trellis.driver is None or sealkv_cuda.tl is None:
        pytest.skip("requires GB10, CUDA bindings and the comparison encoder")
    book = _codec_tables(256, 0, "cptc")[1].cuda()
    x = torch.randn(upper + 1, 256, device="cuda")
    x[::17].zero_()
    with monkeypatch.context() as m:
        m.setattr(sealkv_trellis, "_trellis_kernel", None)
        reference = sealkv_trellis.encode(x, bits, book)
        assert torch.equal(sealkv_trellis.encode(x[:lower - 1], bits, book), reference[:lower - 1])
    monkeypatch.setattr(sealkv_cuda, "_encode_kernel", None)
    for rows in (lower, 384, upper):
        assert torch.equal(sealkv_trellis.encode(x[:rows], bits, book), reference[:rows])


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("bits,chunk_rows", [(4, 16), (3, 1024), (4, 2048), (4, 3072)])
def test_engram_native_pack_does_not_import_fused_cache(monkeypatch, bits, chunk_rows):
    import sys

    from gptqmodel import utils
    from gptqmodel.utils import sealkv_trellis
    from gptqmodel.utils.engram import PackedEngramEmbedding
    from gptqmodel_torch.kv_codec import _encode, _unrotate

    rows = torch.randn(17, 128, device="cuda")
    if sealkv_trellis.driver is None or not sealkv_trellis.standalone_encode_supported(rows):
        pytest.skip("requires native CUDA and SM80+")
    if chunk_rows > 512 and torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("large native chunks require GB10")
    table = PackedEngramEmbedding(chunk_rows + 1, 128, bits, device=rows.device, dtype=torch.float32)
    rotated = _unrotate(rows, table.signs)
    scale = rotated.square().mean(-1, keepdim=True).sqrt() * 0.5
    expected = _encode(rotated / scale, bits, table.book)
    monkeypatch.delattr(utils, "sealkv_cuda", raising=False)
    monkeypatch.setitem(sys.modules, "gptqmodel.utils.sealkv_cuda", None)
    # Repeat a small independent oracle across a full chunk and a one-row tail.
    indices = torch.arange(chunk_rows + 1, device=rows.device) % len(rows)
    table.pack(rows[indices], chunk_rows, rows.device)
    assert torch.equal(table.codes, expected[indices])


@pytest.mark.parametrize("tokens", [1, 96])
def test_sealkv_sink_extension_owns_rows_without_staging_clones(tokens):
    config = LlamaConfig(hidden_size=256, head_dim=128, num_attention_heads=2, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    # Interleaved heads give the append a noncontiguous token layout.
    key, value = torch.randn(2, 2, 32 + tokens, 2, 128, dtype=torch.bfloat16).transpose(2, 3)
    expected = key.clone(), value.clone()
    layer.update(key[..., :32, :], value[..., :32, :])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        output = layer.update(key[..., 32:, :], value[..., 32:, :])
    key.zero_()
    value.zero_()
    for result in (output, layer.materialize()):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert sum(event.cpu_memory_usage for event in profile.key_averages() if event.key == "aten::clone") == 0


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("key_bits", [2, 4])
@torch.inference_mode()
def test_sealkv_split_block_released_before_tail_copy(key_bits):
    from gptqmodel.utils import sealkv_cuda

    config = LlamaConfig(hidden_size=1024, head_dim=128, num_attention_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(key_bits, 2))).layers[0]
    key, value = torch.randn(2, 4, 8, 385, 128, dtype=torch.bfloat16, device="cuda")
    if not sealkv_cuda.supported(key):
        pytest.skip("requires NVIDIA SM80+ and Triton")
    # Leave one row past the sink so the first sealed block spans both inputs.
    layer.update(key[..., :129, :], value[..., :129, :])
    args = key[..., 129:, :], value[..., 129:, :]
    reference = layer._seal({"k": key[..., 128:144, :], "v": value[..., 128:144, :]})
    layer._stage(*args)
    peak, chunks = _peak_delta(lambda: layer._stage(*args))
    torch.testing.assert_close(chunks[1], reference, rtol=0, atol=0)
    torch.testing.assert_close(chunks[2], {"k": key[..., 144:, :], "v": value[..., 144:, :]}, rtol=0, atol=0)
    # Allow allocator rounding, but no overlap with even one 128 KiB scratch operand.
    live = _unique_tensor_bytes([*chunks[1].values(), *chunks[2].values()])
    assert peak * MIB < live + 128 * 1024


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_replay_without_driver_uses_returned_storage(dtype, monkeypatch):
    from gptqmodel.utils import sealkv_cuda
    from gptqmodel_torch.kv_codec import replay_rows

    width, bits = 128, 3
    signs = torch.randn(width, device="cuda").sign()
    if not sealkv_cuda._cuda_rows_supported(signs):
        pytest.skip("requires supported CUDA replay rows")
    monkeypatch.setattr(sealkv_cuda, "driver", None)
    book = torch.randn(1024, device="cuda")
    codes = torch.randint(256, (1, 4, 1024, 48), device="cuda", dtype=torch.uint8)
    mean = torch.randint(256, (1, 4, 1, 64), device="cuda", dtype=torch.uint8)
    scale = torch.rand(1, 4, 1024, 1, device="cuda", dtype=torch.bfloat16)
    step = torch.rand(1, 4, 1, 1, device="cuda", dtype=torch.bfloat16)
    chunk = {"k_codes": codes, "k_mean": mean, "k_scale": scale, "k_step": step}
    direct_peak, expected = _peak_delta(lambda: replay_rows(codes, mean, step, scale, bits, book, signs, dtype))
    peak, actual = _peak_delta(lambda: sealkv_cuda.replay(chunk, "k", bits, book, signs, dtype))
    assert torch.equal(actual, expected)
    assert peak <= direct_peak

    grouped = {name: field.unsqueeze(0) for name, field in chunk.items()}
    out = actual.new_zeros(1, 4, 1026, width)
    assert sealkv_cuda.replay(grouped, "k", bits, book, signs, dtype, out=out, token_offset=1) is out
    assert torch.equal(out[:, :, 1:-1], expected)
    assert not out[:, :, [0, -1]].any()

    chunk.update(k_codes=codes[:, :, :0], k_scale=scale[:, :, :0])
    empty = sealkv_cuda.replay(chunk, "k", bits, book, signs, dtype)
    assert empty.shape == (1, 4, 0, width)
    assert empty.dtype == dtype


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("layout", [
    "fragmented", "singleton", "arena_then_singleton", "group_then_singleton",
    "two_blocks", "three_blocks",
])
def test_sealkv_replay_stages_one_fragmented_group(layout):
    config = LlamaConfig(head_dim=128, num_attention_heads=8, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 3))).layers[0]
    empty = torch.empty(1, 8, 0, 128, device="cuda", dtype=torch.float16)
    layer.lazy_initialization(empty, empty)
    if layer.cuda_backend is None or layer.cuda_backend.driver is None:
        pytest.skip("requires native CUDA replay")
    edge = {"k": empty, "v": empty}
    count = layer._cuda_block_group_limit()
    blocks = []
    block_count = {
        "fragmented": 2 * count,
        "singleton": 1,
        "two_blocks": 2,
        "three_blocks": 3,
        "arena_then_singleton": 2,
        "group_then_singleton": count + 1,
    }[layout]
    for _ in range(block_count):
        record = {}
        for name, bits in (("k", 4), ("v", 3)):
            record[name + "_codes"] = torch.randint(256, (1, 8, 16, 16 * bits), device="cuda", dtype=torch.uint8)
            record[name + "_mean"] = torch.randint(256, (1, 8, 1, 64), device="cuda", dtype=torch.uint8)
            record[name + "_scale"] = torch.rand(1, 8, 16, 1, device="cuda", dtype=torch.bfloat16)
            record[name + "_step"] = torch.rand(1, 8, 1, 1, device="cuda", dtype=torch.bfloat16)
        blocks.append(record)
    if layout != "fragmented":
        prefix = {name: empty.new_ones(1, 8, layer.sink_size, 128) for name in ("k", "v")}
        tail = {name: empty.new_zeros(1, 8, layer.window, 128) for name in ("k", "v")}
        chunks = [prefix, *blocks, tail]
        if layout == "arena_then_singleton":
            cached = [prefix, blocks[0], tail]
            layer._arena = layer._stage_arena(cached)
            layer._arena_used = 1
            chunks[1] = cached[1]
        elif layout == "group_then_singleton":
            from gptqmodel.utils.sealkv import _packed_blocks

            packed = {key: torch.stack([block[key] for block in blocks[:-1]]) for key in blocks[0]}
            chunks[1:-2] = _packed_blocks(packed)
    else:
        chunks = [edge, *blocks, edge]
    expected = layer._materialize_direct(chunks)
    peak, actual = _peak_delta(lambda: layer._materialize(chunks))
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    if layout != "fragmented":
        assert peak * MIB == sum(t.nbytes for t in actual)
        return
    staging = count * sum(t.nbytes for t in blocks[0].values())
    assert peak * MIB <= sum(t.nbytes for t in actual) + staging + 65536


@pytest.mark.parametrize("layout", ["alias", "offset", "prefix", "strided", "external", "inference"])
def test_sealkv_padded_arena_copies_unsafe_group(layout):
    from gptqmodel.utils.sealkv import _packed_blocks

    cfg = LlamaConfig(head_dim=128, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 4))).layers[0]
    count = 17
    keys = torch.arange(count * 2, dtype=torch.uint8).view(count, 2)
    if layout == "alias":
        values = keys
    elif layout == "offset":
        values = torch.zeros(count + 1, 2, dtype=torch.uint8)[1:]
    elif layout == "prefix":
        values = torch.zeros(count + 1, 2, dtype=torch.uint8)[:-1]
    elif layout == "strided":
        values = keys.t().contiguous().t()
    elif layout == "external":
        values = torch.frombuffer(bytearray(count * 2), dtype=torch.uint8).view(count, 2)
    else:
        with torch.inference_mode():
            values = keys.clone()
    packed = {"k_codes": keys, "v_codes": values}
    chunks = [{}, *_packed_blocks(packed), {}]
    arena = layer._stage_arena(chunks)
    for name, tensor in packed.items():
        assert arena[name].data_ptr() != tensor.data_ptr()
        assert torch.equal(arena[name][:count], tensor)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_sealkv_grows_intact_prefill_group_into_padded_arena():
    from gptqmodel.utils.sealkv import _packed_blocks

    cfg = LlamaConfig(head_dim=128, num_attention_heads=8, num_key_value_heads=8, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 3))).layers[0]
    edge = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.float16)
    layer.lazy_initialization(edge, edge)
    if layer.cuda_backend is None or layer.cuda_backend.driver is None:
        pytest.skip("requires native CUDA replay")
    count = 24
    packed = {}
    for name, bits in (("k", 4), ("v", 3)):
        shape = (count, 1, 8)
        packed[name + "_codes"] = torch.randint(256, (*shape, 16, 16 * bits), device="cuda", dtype=torch.uint8)
        packed[name + "_mean"] = torch.randint(256, (*shape, 1, 64), device="cuda", dtype=torch.uint8)
        packed[name + "_scale"] = torch.rand(*shape, 16, 1, device="cuda", dtype=torch.bfloat16)
        packed[name + "_step"] = torch.rand(*shape, 1, 1, device="cuda", dtype=torch.bfloat16)
    chunks = [{"k": edge, "v": -edge}, *_packed_blocks(packed), {"k": -edge, "v": edge}]
    expected = layer._materialize_direct(chunks)
    peak, arena = _peak_delta(lambda: layer._stage_arena(chunks))
    assert arena["k_codes"].shape[0] == 32
    assert peak * MIB < sum(t.nbytes for t in arena.values())
    layer._arena = arena
    layer._arena_used = count
    for actual, reference in zip(layer._materialize(chunks), expected):
        assert torch.equal(actual, reference)

    extra = {name: tensor[0].clone() for name, tensor in packed.items()}
    chunks.insert(-1, extra)
    assert layer._stage_arena(chunks) is arena
    for name, tensor in arena.items():
        assert torch.equal(tensor[count], extra[name])


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@torch.inference_mode()
def test_grouped_seal_releases_concatenated_fields():
    from gptqmodel.utils import sealkv_cuda

    cfg = LlamaConfig(
        hidden_size=8192, head_dim=256, num_attention_heads=32, num_key_value_heads=32, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    x = torch.randn(16, 32, 128, 256, device="cuda", dtype=torch.bfloat16)
    y = torch.randn_like(x)
    if not sealkv_cuda.supported(x):
        pytest.skip("requires SealKV CUDA")
    layer.lazy_initialization(x, y)
    grouped = {name: rows.unflatten(-2, (8, 16)).movedim(-3, 0) for name, rows in (("k", x), ("v", y))}
    layer._seal(grouped)
    peak, actual = _peak_delta(lambda: layer._seal(grouped))
    # Output and all source parts together would occupy almost 26 MiB.
    assert peak < 24, f"grouped seal retained {peak:.2f} MiB"
    for i in range(8):
        block = layer._seal_block({name: tensor[i:i + 1] for name, tensor in grouped.items()})
        for field, expected in block.items():
            assert torch.equal(actual[field][i:i + 1], expected), field
