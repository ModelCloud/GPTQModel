# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device parity for the TurboQuant KV cache.

The CPU cache is the reference.  On a CUDA or ROCm device the packed codes,
norms and reconstruction must agree with it; the same file runs on both
device families.
"""

import pytest
import torch
from transformers import DynamicCache, LlamaConfig

from gptqmodel import KVBitsConfig
from gptqmodel.models.ports.native.llama.modeling_llama import (
    LlamaConfig as PortLlamaConfig,
)
from gptqmodel.models.ports.native.llama.modeling_llama import (
    LlamaForCausalLM,
)
from gptqmodel.utils.turboquant import (
    TurboQuantConfig,
    _pack_codes,
    _quantize_prod,
    _unpack_codes,
    make_turboquant_cache,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="TurboQuant device parity requires a CUDA or ROCm device",
)


def _config():
    return LlamaConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
    )


def _inputs(dtype, seed=31):
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(2, 2, 9, 32, generator=generator)
    value = torch.randn(2, 2, 9, 32, generator=generator)
    return key.to(dtype), value.to(dtype)


@pytest.mark.parametrize(("key_bits", "value_bits"), [(4, 3), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_packed_cache_matches_cpu(key_bits, value_bits, dtype):
    config = _config()
    policy = TurboQuantConfig(bits=KVBitsConfig(key_bits, value_bits))
    key, value = _inputs(dtype)
    device = torch.device("cuda:0")

    cpu_cache = make_turboquant_cache(config, policy)
    cpu_cache.update(key, value, 0)
    gpu_cache = make_turboquant_cache(config, policy)
    gpu_cache.update(key.to(device), value.to(device), 0)

    cpu_chunk = cpu_cache.layers[0]._chunks[0]
    gpu_chunk = gpu_cache.layers[0]._chunks[0]
    for name, tensor in cpu_chunk.items():
        if tensor.is_floating_point():
            assert torch.allclose(
                tensor.float(), gpu_chunk[name].cpu().float(), atol=1e-6, rtol=1e-5
            )
        else:
            assert torch.equal(tensor, gpu_chunk[name].cpu())

    cpu_keys, cpu_values = cpu_cache.layers[0].materialize()
    gpu_keys, gpu_values = gpu_cache.layers[0].materialize()
    assert gpu_keys.dtype == dtype
    assert gpu_values.dtype == dtype
    # Both devices run the same float32 dequantization and then narrow to the
    # input dtype. Their float32 last bits can differ, and a value on a
    # rounding boundary then narrows to an adjacent fp16/bf16 value. One
    # storage ULP is the expected device difference; the packed codes and the
    # float32 norms above already pin the quantization itself.
    storage_ulp = torch.finfo(dtype).eps
    assert torch.allclose(
        cpu_keys.float(), gpu_keys.cpu().float(), atol=2e-6, rtol=storage_ulp
    )
    assert torch.allclose(
        cpu_values.float(), gpu_values.cpu().float(), atol=2e-6, rtol=storage_ulp
    )
    assert gpu_cache.storage_bytes() == cpu_cache.storage_bytes()


@pytest.mark.parametrize(
    ("non_finite", "check"),
    [
        (float("inf"), torch.isposinf),
        (float("-inf"), torch.isneginf),
        (float("nan"), torch.isnan),
    ],
)
def test_channel_mean_preserves_non_finite_on_device(non_finite, check):
    from gptqmodel.utils.turboquant import _channel_mean

    device = torch.device("cuda:0")
    x = torch.tensor(
        [[non_finite, 1.0], [2.0, 3.0]], dtype=torch.float32, device=device
    ).reshape(1, 1, 2, 2)
    mean = _channel_mean(x)
    assert check(mean[0, 0, 0])
    torch.testing.assert_close(mean[0, 0, 1], torch.tensor(2.0, device=device))


def test_gpu_model_forward_parity():
    torch.manual_seed(41)
    config = PortLlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
    )
    device = torch.device("cuda:0")
    model = LlamaForCausalLM(config).to(device=device, dtype=torch.float16).eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 6), device=device)

    with torch.no_grad():
        dense = model(
            input_ids,
            cache=DynamicCache(config=config),
            use_cache=True,
        )
        cache = make_turboquant_cache(config, TurboQuantConfig(bits=KVBitsConfig(4, 3)))
        quantized = model(input_ids, cache=cache, use_cache=True)

    assert quantized.cache.get_seq_length() == input_ids.shape[1]
    difference = (dense.logits.float() - quantized.logits.float()).abs()
    assert float(difference.max()) < 0.5
    assert float(difference.mean()) < 0.05

    with torch.no_grad():
        tokens = model.generate(
            input_ids,
            max_new_tokens=4,
            do_sample=False,
            cache=make_turboquant_cache(
                config, TurboQuantConfig(bits=KVBitsConfig(4, 3))
            ),
        )
    assert tokens.shape == (1, 10)
    assert torch.isfinite(tokens).all()


@pytest.mark.cuda
@torch.inference_mode()
def test_incremental_turboquant_uses_bounded_packed_chunks():
    from gptqmodel.utils.turboquant import TurboQuantLayer, _TurboQuantState

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    tokens = 65
    state = _TurboQuantState(TurboQuantConfig(center_keys=False))
    key = torch.randn((1, 2, tokens, 64), dtype=torch.bfloat16, device="cuda")
    value = torch.randn_like(key)
    bulk = TurboQuantLayer(state)
    expected = bulk.update(key, value)
    incremental = TurboQuantLayer(state)
    for i in range(tokens):
        actual = incremental.update(key[..., i:i + 1, :], value[..., i:i + 1, :])
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    chunk_count = len(incremental._chunks)
    assert chunk_count <= tokens.bit_length()


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_pack_codes_narrow_cuda_scratch(bits):
    codes = torch.randint(1 << bits, (1024, 8, 128), dtype=torch.int64)
    codes[0].fill_((1 << bits) - 1)
    device_codes = codes.cuda()
    expected = _pack_codes(codes, bits)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    packed = _pack_codes(device_codes, bits)
    peak = torch.cuda.max_memory_allocated() - baseline
    # One shifted int32 plane and one word per eight codes, plus metadata.
    assert peak <= 5 * codes.numel()
    assert torch.equal(packed.cpu(), expected)
    for dtype in (torch.int32, torch.uint8, torch.bool):
        tail = codes[:2, :, ::2][..., :-1].to(dtype)
        assert torch.equal(_pack_codes(tail.cuda(), bits).cpu(), _pack_codes(tail, bits))


def test_qjl_key_quantization_bounds_index_scratch(monkeypatch):
    x = torch.randn(1, 8, 1024, 128, dtype=torch.float16)
    centroids = torch.linspace(-0.25, 0.25, 8)
    bounds = (centroids[1:] + centroids[:-1]) / 2
    signs = torch.randn(128).sign()
    sketch = torch.randn(128).sign()
    args = (x, centroids, bounds, signs, sketch)
    cuda_args = tuple(t.cuda() for t in args)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = _quantize_prod(*cuda_args)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert actual[0].dtype == torch.int32
    # Three FP32 planes, INT32 indices and per-row statistics.
    assert peak <= 17 * x.numel(), peak
    # Re-run with the original INT64 bucketize and advanced indexing path.
    bucketize = torch.bucketize

    def wide_bucketize(values, edges, **kwargs):
        return bucketize(values, edges)

    monkeypatch.setattr(torch, "bucketize", wide_bucketize)
    expected = _quantize_prod(*cuda_args)
    assert expected[0].dtype == torch.int64
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)


@pytest.mark.parametrize("use_qjl", [False, True])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_replay_cuda_index_scratch(bits, use_qjl):
    policy = TurboQuantConfig(bits=KVBitsConfig(bits, bits), use_qjl=use_qjl)
    layer = make_turboquant_cache(_config(), policy).layers[0]
    key = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.float16)
    expected = layer.update(key, -key)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = layer.materialize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # QJL replay holds three FP32 buffers and a byte sketch. Without
    # QJL, allow final keys and two four-byte planes plus row metadata.
    assert peak <= (13.5 if use_qjl else 11) * key.numel(), peak
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_replay_int32_unpack_matches_byte_oracle(bits):
    # Include a negative signed word for four bits, and a padded tail.
    packed = torch.tensor([255] * bits + [0x8F, 0x43, 0x21, 0xB7][:bits], dtype=torch.uint8)
    word = int.from_bytes(bytes(packed.tolist()), "little")
    expected = [(word >> (i * bits)) & ((1 << bits) - 1) for i in range(15)]
    actual = _unpack_codes(packed.cuda(), bits, 15, out_int32=True)
    assert actual.dtype == torch.int32
    assert actual.tolist() == expected
