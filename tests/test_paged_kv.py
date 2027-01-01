# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page attention, admission, packed storage and public cache policy."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import KVBitsConfig, KVCacheConfig, RadixConfig, SealKVConfig, TurboQuantConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel_torch.dispatch import ContinuousDispatch, _BatchCache, _Page, _Request
from gptqmodel_torch.paged_kv import PageCodec, SealedRows


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("heads", [2, 6])
@pytest.mark.parametrize("bias", ["none", "additive", "boolean"])
def test_single_query_matches_dense_without_gather(monkeypatch, device, dtype, heads, bias):
    torch.manual_seed(9)
    lengths = [1, 4, 5, 13]
    q = torch.randn(4, heads, 1, 16, device=device, dtype=dtype)
    keys = torch.randn(4, 2, 13, 16, device=device, dtype=dtype)
    values = torch.randn_like(keys)
    rows, expected = [], []
    mask = torch.zeros(4, 1, 1, 13, device=device, dtype=dtype)
    if bias != "none":
        mask[-1, ..., :4] = -torch.inf
        mask[1, ..., :2] = -torch.inf
    for i, length in enumerate(lengths):
        pages = []
        for start in range(0, length, 4):
            page = _Page()
            for slot, source in enumerate((keys, values)):
                t = source.new_full((2, 4, 16), torch.nan)
                n = min(4, length - start - 1)
                t[:, :n] = source[i, :, start:start + n]
                page.layers[0, slot] = t
            pages.append(page)
        rows.append(_Request([], 1, frozenset(), pages=pages, position=length - 1))
        k, v = [x[i, :, :length].float().repeat_interleave(heads // 2, dim=0) for x in (keys, values)]
        scores = (q[i].float() @ k.transpose(-1, -2)) * 0.17 + mask[i, ..., :length].float()
        expected.append(scores.softmax(-1) @ v)
    cache = _BatchCache(rows, 4, 1)
    cache.native = True
    monkeypatch.setattr(torch, "cat", lambda *a, **kw: pytest.fail("unexpected concatenation"))
    current = [torch.stack([x[i, :, n-1:n] for i, n in enumerate(lengths)]) for x in (keys, values)]
    arg = None if bias == "none" else (mask == 0 if bias == "boolean" else mask)
    actual = cache.attend(q, *current, 0, arg, 0.17)
    assert actual.dtype == dtype and cache.native_calls == 1
    atol = {torch.float32: 2e-6, torch.float16: 2e-3, torch.bfloat16: 0.016}[dtype]
    torch.testing.assert_close(actual.float(), torch.stack(expected), atol=atol, rtol=atol)


def _model():
    torch.manual_seed(4)
    config = LlamaConfig(vocab_size=50, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    return SimpleNamespace(model=model, forward=model, kv_config=None)


def _run(dispatch, prompt):
    dispatch.submit("request", prompt, max_new_tokens=2)
    tokens = []
    for _ in range(len(prompt) + 1):
        for _, token, done in dispatch.step():
            tokens.append(token)
            if done:
                return tokens
    pytest.fail("request did not finish")


@pytest.mark.parametrize("quantize", [False, True, KVBitsConfig(3, 2)])
def test_warm_cold_and_branch_ownership(quantize):
    model = _model()
    quant = SealKVConfig(bits=quantize if isinstance(quantize, KVBitsConfig) else KVBitsConfig()) if quantize else None
    policy = KVCacheConfig(backend="paged", tokens_per_page=4, radix=RadixConfig(), quantization=quant)
    dispatch = BaseQModel.continuous_dispatch(model, kv=policy)
    control = BaseQModel.continuous_dispatch(model, kv=KVCacheConfig(
        backend="paged", tokens_per_page=4, attn="gather", quantization=quant,
    ))
    for prompt in ([1, 2, 3, 4, 5], [1, 2, 3, 4, 6], [1, 2, 3, 8, 9]):
        assert _run(dispatch, prompt) == _run(control, prompt)
    stats = dispatch.cache_stats()
    assert stats.requests == 3 and stats.native_calls > 0
    assert stats.reused_tokens == (4 if quantize else 7)
    assert stats.partial_hits == (0 if quantize else 1)
    assert stats.hit_rate == stats.hits / 3
    assert control.cache_stats().prefix_pages == control.cache_stats().hits == 0
    if quantize:
        page = dispatch._prefix.lookup(None, (1, 2, 3, 4))
        assert all(isinstance(rows, SealedRows) for rows in page.layers.values())
        assert stats.compression_savings_bytes > 0
    for ident in ("a", "b"):
        dispatch.submit(ident, [1, 2, 3, 4, 7], max_new_tokens=2)
    assert len(dispatch.step()) == 2
    assert dispatch.cache_stats().shared_bytes > 0
    assert dispatch.cancel("a") and dispatch.cancel("b")
    assert dispatch.cache_stats().shared_bytes == 0


def test_paged_policy_replacement_and_snapshot():
    assert KVCacheConfig(backend="paged").tokens_per_page == 16
    with pytest.raises(TypeError, match="page_size"):
        KVCacheConfig(backend="paged", page_size=4)
    model = _model()
    policy = KVCacheConfig(backend="paged", tokens_per_page=4, radix=RadixConfig(max_pages=7),
                           quantization=SealKVConfig(bits=KVBitsConfig(4, 3), seed=8))
    BaseQModel.configure_kv(model, policy)
    dispatch = BaseQModel.continuous_dispatch(model)
    assert dispatch.kv_config.quantization.bits == KVBitsConfig(4, 3)
    assert dispatch.page_size == 4
    assert dispatch.kv_config.quantization.seed == 8 and dispatch.max_prefix_pages == 7
    dense = BaseQModel.continuous_dispatch(model, kv=KVCacheConfig(backend="paged"))
    assert dense.kv_config.quantization is None and dense.max_prefix_pages == 0
    assert model.kv_config is policy
    BaseQModel.configure_kv(model, None)
    assert model.kv_config is None and dispatch.kv_config.quantization.bits == KVBitsConfig(4, 3)


@pytest.mark.parametrize("options", [
    {"backend": "static", "quantization": SealKVConfig()},
    {"backend": "dynamic", "radix": RadixConfig()},
    {"backend": "paged", "quantization": TurboQuantConfig()},
    {"backend": "paged", "tokens_per_page": 0},
    {"backend": "paged", "quantization": SealKVConfig(balance=True)},
])
def test_invalid_kv_policy(options):
    with pytest.raises(ValueError):
        KVCacheConfig(**options)


def test_incomplete_page_fork_and_eviction():
    model = _model()
    dispatch = BaseQModel.continuous_dispatch(model, kv=KVCacheConfig(backend="paged", tokens_per_page=8, radix=RadixConfig(max_pages=1)))
    first = _run(dispatch, [1, 2, 3])
    _run(dispatch, [1, 2, 4])
    assert dispatch.cache_stats().reused_tokens == 2
    assert first == _run(dispatch, [1, 2, 3])
    _run(dispatch, list(range(8)))
    stats = dispatch.cache_stats()
    assert stats.evictions == 1 and stats.prefix_pages == 1
    assert not dispatch._prefix.branches.get((None, 1))


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_seal_page_matches_existing_codec(bits):
    from gptqmodel.utils.sealkv import SealKVLayer, _SealKVState

    torch.manual_seed(47)
    pair = KVBitsConfig(bits, bits)
    codec = PageCodec(SealKVConfig(bits=pair), torch.device("cpu"))
    layer = SealKVLayer(_SealKVState(SealKVConfig(bits=pair)))
    data = torch.randn(1, 2, 16, 32)
    layer.lazy_initialization(data, data)
    reference = layer._seal({"k": data, "v": -data})
    for slot, name in enumerate(("k", "v")):
        packed = codec.pack((-data if slot else data)[0], slot)
        for field, suffix in zip(packed.fields, ("codes", "mean", "step", "scale"), strict=True):
            assert torch.equal(field, reference[name + "_" + suffix][0])
        assert packed.nbytes < packed.dense_bytes
        torch.testing.assert_close(packed.read(), layer._read(reference, name, bits)[0])


@pytest.mark.parametrize("options", [{"full_prefill": True}, {"replay_prefix": True}, {"sliding_window": 8}])
def test_unsupported_quantization_rejects_silent_fallback(options):
    with pytest.raises(ValueError, match="SealKV"):
        ContinuousDispatch(None, device="cpu", dtype=torch.float32, kv=KVCacheConfig(backend="paged", quantization=SealKVConfig()), **options)


def test_standalone_uses_shared_kernel_and_batcher_stats():
    from gptqmodel_torch.llama import StandaloneLlama

    class DenseLlama(StandaloneLlama):
        dense_projections = True

    torch.manual_seed(9)
    model = DenseLlama({
        "model_type": "llama", "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "intermediate_size": 64, "hidden_act": "silu", "max_position_embeddings": 128,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
    })
    reference = model.continuous_dispatch(
        kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", quantization=SealKVConfig())
    )
    policy = KVCacheConfig(backend="paged", tokens_per_page=4, radix=RadixConfig(), quantization=SealKVConfig())
    with model.continuous_batcher(kv=policy) as batcher:
        for prompt in ([1, 2, 3, 4, 5], [1, 2, 3, 4, 9]):
            assert batcher.submit(prompt, max_new_tokens=2).result(timeout=15) == _run(reference, prompt)
        stats = batcher.cache_stats()
        assert stats.hits == 1 and stats.reused_tokens == 4 and stats.native_calls > 0


def test_disabled_partial_prefix_and_full_page_replay():
    model = _model()
    dispatch = BaseQModel.continuous_dispatch(model, kv=KVCacheConfig(backend="paged", tokens_per_page=4, radix=RadixConfig(partial_prefix=False)))
    _run(dispatch, [1, 2, 3, 4, 5])
    _run(dispatch, [1, 2, 3, 6])
    assert dispatch.cache_stats().reused_tokens == 0
    _run(dispatch, [1, 2, 3, 4, 7])
    assert dispatch.cache_stats().reused_tokens == 4


def test_failed_step_never_publishes_partly_written_page():
    def fail(input_ids, cache, **kwargs):
        values = input_ids[:, None, :, None].float()
        cache.update(values, values, 0)
        raise RuntimeError("failed after cache write")

    dispatch = ContinuousDispatch(fail, device="cpu", dtype=torch.float32, kv=KVCacheConfig(backend="paged", tokens_per_page=1, radix=RadixConfig()))
    dispatch.submit("bad", [1], max_new_tokens=1)
    with pytest.raises(RuntimeError, match="failed after cache write"):
        dispatch.step()
    assert dispatch.cache_stats().prefix_pages == dispatch.cache_stats().kv_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("packed", [False, True])
def test_cuda_fused_pages(monkeypatch, dtype, width, packed):
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    torch.manual_seed(11)
    codec = PageCodec(SealKVConfig(seed=31), "cuda")
    q = torch.randn(3, 8, 1, width, device="cuda", dtype=dtype)
    current = [torch.randn(3, 2, 1, width, device="cuda", dtype=dtype) for _ in range(2)]
    requests, expected = [], []
    for row, length in enumerate((17, 48, 513)):
        pages = []
        dense = [[], []]
        for start in range(0, length, 16):
            page = _Page()
            for slot in range(2):
                x = torch.randn(2, 16, width, device="cuda", dtype=dtype)
                if start + 16 < length:
                    stored = codec.pack(x, slot) if packed else x
                    dense[slot].append(stored.read() if packed else x)
                else:
                    valid = length - start - 1
                    x[:, valid:] = torch.nan
                    stored = x
                    dense[slot].extend([x[:, :valid], current[slot][row]])
                page.layers[0, slot] = stored
            pages.append(page)
        requests.append(_Request([], 1, frozenset(), pages=pages, position=length - 1))
        k, v = [torch.cat(parts, 1).float().repeat_interleave(4, 0) for parts in dense]
        expected.append(((q[row].float() @ k.transpose(-1, -2)) * 0.11).softmax(-1) @ v)
    cache = _BatchCache(requests, 16, 1)
    cache.native = True
    monkeypatch.setattr("gptqmodel_torch.dispatch.paged_attn", lambda *a: pytest.fail("unfused fallback"))
    monkeypatch.setattr(SealedRows, "read", lambda *a: pytest.fail("materialized page"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = cache.attend(q, *current, 0, None, 0.11)
    torch.cuda.current_stream().wait_stream(stream)
    tol = 0.002 if dtype == torch.float16 else 0.016
    torch.testing.assert_close(result.float(), torch.stack(expected), atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("exponent", [125, 127])
def test_cuda_paged_decode_finite_bf16_average(exponent):
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    from gptqmodel_torch.paged_kv_cuda import decode

    keys = torch.zeros(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.full_like(keys, 2.0 ** exponent)
    pages = [(keys, values), (keys, values)]
    actual = decode(keys[:, :1], pages, 1, 1.0)
    # Uniform softmax across 17 tokens. Exercise both warp and final reductions.
    reference = values[:, :1].double().expand(-1, 17, -1).mean(1, keepdim=True)
    torch.testing.assert_close(actual.double(), reference, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("width", [64, 128])
def test_cuda_k4v4_storage_matches_separate_fields(width):
    torch.manual_seed(42)
    data = torch.randn(3, 16, width, device="cuda", dtype=torch.bfloat16)
    codec = PageCodec(SealKVConfig(), data.device)
    # Asymmetric policies retain separate allocations. Their key uses
    # the same four-bit encoding and provides an independent layout.
    reference = PageCodec(SealKVConfig(bits=KVBitsConfig(4, 3)), data.device).pack(data, 0)
    packed = codec.pack(data, 0)
    assert reference.storage is None
    assert packed.storage.nbytes == packed.nbytes == reference.nbytes
    for actual, expected in zip(packed.fields, reference.fields, strict=True):
        assert actual.untyped_storage().data_ptr() == packed.storage.data_ptr()
        assert torch.equal(actual, expected)
    assert torch.equal(packed.read(), reference.read())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
def test_cuda_page_table_reuse_and_fork():
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    from gptqmodel_torch.paged_kv_cuda import decode

    torch.manual_seed(91)
    codec = PageCodec(SealKVConfig(), "cuda")
    q = torch.randn(4, 1, 64, device="cuda", dtype=torch.float16)
    layers = {(i, slot): q.new_empty(2, 16, 64).normal_() for i in range(2) for slot in range(2)}
    packed = codec.pack_page(layers)
    assert len({x.storage.untyped_storage().data_ptr() for x in packed.values()}) == 1
    for name, rows in packed.items():
        assert torch.equal(rows.read(), codec.pack(layers[name], name[1]).read())
    tail = (layers[0, 0], layers[0, 1])
    tables = {}

    def run(branch, length):
        pages = [(packed[branch, 0], packed[branch, 1]), tail]
        result = decode(q, pages, length, None, tables, 0)
        torch.testing.assert_close(result, decode(q, pages, length, None))
        return tables[0]

    first = run(0, 1)
    assert run(0, 2) is first
    second = run(1, 3)
    assert second is not first
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run(1, 4) is not second
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
def test_cuda_paged_decode_respects_negative_query_view():
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    from gptqmodel_torch.paged_kv_cuda import decode

    page = torch.ones(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    tail = -page
    query = torch._neg_view(page[:, :1])
    # Logits are -64 for the first page and +64 for the last token.
    actual = decode(query, [(page, page), (tail, tail)], 1, 1.0)
    assert torch.equal(actual, tail[:, :1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
def test_finite_padding_mask_preserves_page_mass(device):
    from gptqmodel_torch.paged_kv import paged_attn

    query = torch.zeros(1, 1, 64, device=device)
    key = torch.zeros(1, 17, 64, device=device)
    value = torch.arange(17, device=device, dtype=query.dtype).view(1, 17, 1).expand_as(key)
    mask = torch.full((1, 1, 17), torch.finfo(query.dtype).min, device=device)
    spans = [(key[:, i:i + 16], value[:, i:i + 16], mask[..., i:i + 16]) for i in (0, 16)]
    expected = (query @ key.transpose(-1, -2) + mask).softmax(-1) @ value
    torch.testing.assert_close(paged_attn(query, spans, 1.0), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_unmasked_large_equal_scores_preserve_page_mass(device, dtype):
    from gptqmodel_torch.paged_kv import paged_attn

    query = torch.full((1, 1, 64), 4096., device=device, dtype=dtype)
    key = query.expand(1, 17, 64).contiguous()
    value = torch.zeros_like(key)
    value[:, -1] = 1
    spans = [(key[:, :16], value[:, :16], None), (key[:, 16:], value[:, 16:], None)]
    torch.testing.assert_close(paged_attn(query, spans, None), torch.full_like(query, 1 / 17))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("masked", [False, True])
def test_paged_attention_autocast_preserves_finite_scores(device, masked):
    from gptqmodel_torch.paged_kv import paged_attn

    query = torch.full((1, 1, 64), 64., device=device, dtype=torch.float16)
    key = query.expand(1, 17, 64).contiguous()
    value = torch.zeros_like(key)
    value[:, -1] = 1
    mask = torch.arange(17, device=device) > 0
    spans = [(key[:, i:i + 16], value[:, i:i + 16], mask[i:i + 16] if masked else None) for i in (0, 16)]
    with torch.autocast(device, dtype=torch.float16):
        actual = paged_attn(query, spans, None)
    torch.testing.assert_close(actual, torch.full_like(query, 1 / (16 if masked else 17)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_single_page_finite_constant_values(device, dtype):
    page = _Page()
    keys = torch.zeros(1, 16, 64, device=device, dtype=dtype)
    values = torch.full_like(keys, 2.0 ** 125)
    page.layers[0, 0], page.layers[0, 1] = keys, values
    cache = _BatchCache([_Request([], 1, frozenset(), pages=[page], position=15)], 16, 1)
    cache.native = True
    query = keys[:, :1].unsqueeze(0)
    value = values[:, :1].unsqueeze(0)
    actual = cache.attend(query, query, value, 0, None, None)
    torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("width", [64, 128])
def test_single_page_cuda_bf16_normalized_tail(width):
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    from gptqmodel_torch.paged_kv_cuda import decode_single

    torch.manual_seed(42)
    q = torch.randn(8, 2, width, device="cuda", dtype=torch.bfloat16)[:, :1]
    key = torch.randn(2, 16, width, device="cuda", dtype=q.dtype)
    value = torch.randn_like(key)
    for length in range(1, 17):
        k, v = key[:, :length], value[:, :length]
        actual = decode_single(q, k, v, 0.17)
        scores = q.double().reshape(2, 4, width) @ k.double().transpose(-1, -2)
        expected = ((scores * 0.17).softmax(-1) @ v.double()).reshape_as(q)
        torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=0.005)
        huge = torch.full_like(value, 2.0 ** 125)[:, :length]
        assert torch.equal(decode_single(q, k, huge, None), torch.full_like(q, 2.0 ** 125))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = decode_single(q, key, value, 0.17)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result.double(), expected, atol=1e-5, rtol=0.005)

    assert decode_single(q, key[:, :3].contiguous(), value[:, :3], None) is None
    assert decode_single(q, key, torch._neg_view(value), None) is None
    assert decode_single(q.requires_grad_(), key, value, None) is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("lengths", [(1,), (7,), (16,), (1, 7, 16)])
def test_single_page_dispatch_reads_only_valid_prefix(lengths):
    torch.manual_seed(91)
    q = torch.randn(len(lengths), 8, 1, 64, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(len(lengths), 2, 16, 64, device="cuda", dtype=q.dtype)
    values = torch.randn_like(keys)
    requests, expected = [], []
    for i, length in enumerate(lengths):
        page = _Page()
        for slot, tensor in enumerate((keys, values)):
            data = tensor[i].clone()
            data[:, length - 1:] = torch.nan
            page.layers[0, slot] = data
        requests.append(_Request([], 1, frozenset(), pages=[page], position=length - 1))
        scores = q[i].double().reshape(2, 4, 64) @ keys[i, :, :length].double().transpose(-1, -2)
        expected.append(((scores * 0.125).softmax(-1) @ values[i, :, :length].double()).reshape_as(q[i]))
    cache = _BatchCache(requests, 16, 1)
    cache.native = True
    current = [torch.stack([x[i, :, n-1:n] for i, n in enumerate(lengths)]) for x in (keys, values)]
    actual = cache.attend(q, *current, 0, None, None)
    torch.testing.assert_close(actual.double(), torch.stack(expected), atol=1e-5, rtol=0.005)
