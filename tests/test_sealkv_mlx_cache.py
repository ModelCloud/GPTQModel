# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV MLX cache materialisation against the Torch reference layer."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig


mx = pytest.importorskip("mlx.core")

from gptqmodel import KVCacheConfig
from gptqmodel.utils.sealkv import KVBitsConfig, SealKVConfig
from gptqmodel.utils.sealkv_mlx_cache import SealKVMlxCache, make_sealkv_mlx_cache
from gptqmodel.utils.turboquant import make_kv_quant_cache
from tests.accelerator_gates import mlx_metal_skip_reason


def _torch_layer(config, head_dim):
    model_config = LlamaConfig(head_dim=head_dim, num_attention_heads=2, num_hidden_layers=1)
    return make_kv_quant_cache(model_config, config).layers[0]


def _step(layer, cache, key, value):
    expected = layer._stage(key, value)
    layer._chunks = expected
    layer._seq_len += key.shape[-2]
    expected = layer._materialize(expected)
    actual = cache.update_and_fetch(
        mx.array(key.numpy()), mx.array(value.numpy())
    )
    mx.eval(actual[0], actual[1])
    return expected, actual


@pytest.mark.parametrize(
    "kb,vb,codebook",
    [(bits, bits, book) for book in ("cptc", "1mad") for bits in (2, 3, 4)]
    + [(2, 2, "cptc-rate2"), (3, 2, "cptc-rate3")],
)
def test_mlx_sealkv_cache_matches_torch(kb, vb, codebook):
    config = SealKVConfig(
        bits=KVBitsConfig(kb, vb), seed=3, codebook=codebook,
    )
    head_dim = 64
    layer = _torch_layer(config, head_dim)
    cache = SealKVMlxCache(config, head_dim, dtype=mx.float32)

    key = torch.randn(1, 2, 128, head_dim)
    value = torch.randn(1, 2, 128, head_dim)
    expected, actual = _step(layer, cache, key, value)
    np.testing.assert_array_equal(np.array(actual[0]), key.numpy())
    np.testing.assert_array_equal(np.array(actual[1]), value.numpy())

    key = torch.randn(1, 2, 400, head_dim)
    value = torch.randn(1, 2, 400, head_dim)
    expected, actual = _step(layer, cache, key, value)
    np.testing.assert_array_equal(np.array(actual[0]), expected[0].numpy())
    np.testing.assert_array_equal(np.array(actual[1]), expected[1].numpy())

    for _ in range(4):
        key = torch.randn(1, 2, 1, head_dim)
        value = torch.randn(1, 2, 1, head_dim)
        expected, actual = _step(layer, cache, key, value)
        np.testing.assert_array_equal(np.array(actual[0]), expected[0].numpy())
        np.testing.assert_array_equal(np.array(actual[1]), expected[1].numpy())

    assert cache.size() == 128 + 400 + 4
    assert cache.nbytes > 0
    assert not cache.empty()
    assert not cache.is_trimmable()


def test_mlx_sealkv_cache_head_dim_width():
    config = SealKVConfig(bits=KVBitsConfig(4, 2), seed=1)
    head_dim = 32
    layer = _torch_layer(config, head_dim)
    cache = SealKVMlxCache(config, head_dim, dtype=mx.float32)
    key = torch.randn(1, 1, 128, head_dim)
    value = torch.randn(1,1,128,head_dim)
    _step(layer, cache, key, value)
    key = torch.randn(1,1,300,head_dim)
    value = torch.randn(1,1,300,head_dim)
    expected, actual = _step(layer, cache, key, value)
    np.testing.assert_allclose(
        np.array(actual[0]), expected[0].numpy(), rtol=1e-6, atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(actual[1]), expected[1].numpy(), rtol=1e-6, atol=1e-6,
    )


@pytest.mark.parametrize("width", [8, 64])
def test_mlx_sealkv_residual_scale_survives_fp32_variance_range(width):
    if reason := mlx_metal_skip_reason():
        pytest.skip(reason)
    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(4, 4)), width, dtype=mx.float32)
    amplitudes = np.array([0.0, 1.0, 2.0**-85, 2.0**65], dtype=np.float32)
    rows = np.empty((1, len(amplitudes), 16, width), dtype=np.float32)
    rows[..., 0::2, :] = amplitudes[None, :, None, None]
    rows[..., 1::2, :] = -rows[..., 0::2, :]
    x = mx.array(rows)
    record = cache._seal({"k": x, "v": -x})

    # Only one rotated channel is nonzero, with magnitude sqrt(width) * amplitude.
    expected = (torch.from_numpy(amplitudes).double() * ((1 - 1 / width)**0.5 / 2)).bfloat16().float()
    scale = np.array(record["k_scale"].astype(mx.float32))
    np.testing.assert_array_equal(scale, np.broadcast_to(expected.numpy()[None, :, None, None], scale.shape))
    decoded = np.array(cache._read(record, "k", 4))
    np.testing.assert_array_equal(decoded[:, 0], 0)
    assert np.any(decoded[:, 1] != 0)
    np.testing.assert_array_equal(decoded[:, 2:], decoded[:, 1:2] * amplitudes[None, 2:, None, None])


def test_mlx_sealkv_update_does_not_commit_failed_evaluation(monkeypatch):
    from gptqmodel.utils import sealkv_mlx_cache

    cache = SealKVMlxCache(
        SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"),
        64,
        dtype=mx.float32,
    )
    keys, values = (
        mx.random.normal((1, 1, 8, 64), dtype=mx.float32)
        for _ in range(2)
    )

    def fail_evaluation(*arrays):
        raise RuntimeError("injected Metal evaluation failure")

    with monkeypatch.context() as patch:
        patch.setattr(sealkv_mlx_cache.mx, "eval", fail_evaluation)
        with pytest.raises(RuntimeError, match="injected Metal evaluation failure"):
            cache.update_and_fetch(keys, values)

    assert cache._chunks == []
    assert cache.offset == 0

    actual = cache.update_and_fetch(keys, values)
    mx.eval(*actual)
    assert cache.size() == 8
    assert len(cache._chunks) == 1
    assert not cache.empty()

    chunks = tuple(cache._chunks)
    offset = cache.offset
    key, value = (
        mx.random.normal((1, 1, 1, 64), dtype=mx.float32)
        for _ in range(2)
    )
    with monkeypatch.context() as patch:
        patch.setattr(sealkv_mlx_cache.mx, "eval", fail_evaluation)
        with pytest.raises(RuntimeError, match="injected Metal evaluation failure"):
            cache.update_and_fetch(key, value)

    assert tuple(cache._chunks) == chunks
    assert cache.offset == offset

    actual = cache.update_and_fetch(key, value)
    mx.eval(*actual)
    assert cache.size() == 9
    assert len(cache._chunks) == 1


def test_mlx_sealkv_fused_seal_preserves_packed_fields():
    from gptqmodel.quantization.mlx_llvq import llvq_rotate_mlx
    from gptqmodel.utils.sealkv_mlx import encode
    from gptqmodel.utils.turboquant_mlx import _pack_codes

    mx.random.seed(313)
    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"), 128, dtype=mx.bfloat16)
    shape = (2, 2, 8, 16, 128)
    block = {name: mx.random.normal(shape, dtype=mx.bfloat16) for name in ("k", "v")}
    actual = cache._seal(block)
    for name, bits in (("k", 3), ("v", 2)):
        source = block[name].astype(mx.float32).reshape(-1, 128)
        rotated = llvq_rotate_mlx(source, mx.ones((128,)), width=128, blocks=1).reshape(shape) * cache.signs
        mean = rotated.mean(axis=-2, keepdims=True)
        amax = mx.abs(mean).max(axis=-1, keepdims=True)
        step = (amax / 7).astype(mx.bfloat16)
        min_step = mx.array(2.0 ** -133, dtype=mx.bfloat16)
        step = mx.where((amax > 0) & (step.astype(mx.float32) == 0), min_step, step)
        step_f32 = step.astype(mx.float32)
        denominator = mx.where(step_f32 == 0, 1.0, step_f32)
        levels = mx.where(
            step_f32 == 0,
            0,
            mx.clip(mx.round(mean / denominator), -8, 7),
        ).astype(mx.int32)
        residual = rotated - levels.astype(mx.float32) * step_f32
        rho = mx.std(residual, axis=-1, keepdims=True)
        safe_rho = mx.where(rho == 0, 1.0, rho)
        expected = {
            "codes": encode(2.0 * residual / safe_rho, bits, cache.book),
            "mean": _pack_codes(levels + 8, 4),
            "scale": (rho / 2.0).astype(mx.bfloat16),
            "step": step,
        }
        for field, tensor in expected.items():
            observed = actual[f"{name}_{field}"]
            assert observed.dtype == tensor.dtype
            np.testing.assert_array_equal(
                np.array(observed.astype(mx.float32)), np.array(tensor.astype(mx.float32)),
            )


@pytest.mark.parametrize("kb,codebook", [(2, "cptc-rate2"), (3, "cptc-rate3")])
@pytest.mark.parametrize("spans", [1, 2, 4, 9])
def test_mlx_sealkv_direct_replay_preserves_packed_history(kb, codebook, spans):
    mx.random.seed(193)
    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(kb, 2), codebook=codebook), 128, dtype=mx.bfloat16)
    seq = 128 + (spans + 8) * 16 + 256
    key, value = (mx.random.normal((2, 2, seq, 128), dtype=mx.bfloat16) for _ in range(2))
    cache.update_and_fetch(key, value)
    sink, middle, tail = cache._chunks
    groups = [
        {field: array[:, :, i:i + 1 if i < spans - 1 else None] for field, array in middle.items()}
        for i in range(spans)
    ]
    cache._chunks = [sink, *groups, tail]
    mx.eval(*cache.state)
    token_k, token_v = (mx.random.normal((2, 2, 1, 128), dtype=mx.bfloat16) for _ in range(2))
    staged = cache._stage(token_k, token_v)
    expected = [
        mx.concatenate([cache._read(chunk, name, bits) for chunk in staged], axis=-2)
        for name, bits in (("k", kb), ("v", 2))
    ]
    decoded = cache.update_and_fetch(token_k, token_v)
    assert cache.size() == seq + 1
    assert len(cache._chunks) <= 6
    assert cache.nbytes == sum(array.nbytes for chunk in staged for array in chunk.values())
    for actual, reference in zip(decoded, expected):
        np.testing.assert_array_equal(
            np.array(actual.astype(mx.float32)), np.array(reference.astype(mx.float32)),
        )


@pytest.mark.parametrize(
    "kb,codebook,dtype,group",
    [
        (2, "cptc-rate2", mx.bfloat16, 4),
        (3, "cptc-rate3", mx.bfloat16, 4),
        (3, "cptc-rate3", mx.float16, 4),
        (3, "cptc-rate3", mx.float16, 2),
        (3, "cptc-rate3", mx.bfloat16, 1),
    ],
)
def test_mlx_sealkv_packed_attention_matches_replay_across_a_seal(kb, codebook, dtype, group, monkeypatch):
    from gptqmodel.utils import sealkv_mlx_attention
    from gptqmodel.utils.sealkv_mlx import replay

    tile_kernel = sealkv_mlx_attention._packed_tile_kernel
    modes = []

    def record_mode(matrix, storage_tile):
        modes.append((matrix, storage_tile))
        return tile_kernel(matrix, storage_tile)

    monkeypatch.setattr(sealkv_mlx_attention, "_packed_tile_kernel", record_mode)

    mx.random.seed(305)
    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(kb, 2), codebook=codebook), 128, dtype=dtype)
    context = 32768 if group == 4 else 4096
    keys, values = (mx.random.normal((2, 2, context, 128), dtype=dtype) for _ in range(2))
    cache.update_and_fetch(keys, values)
    reference = copy(cache)
    q = mx.random.normal((2, 2 * group, 1, 128), dtype=dtype)
    k, v = (mx.random.normal((2, 2, 1, 128), dtype=dtype) for _ in range(2))
    scale = 128**-0.5
    actual = cache.attend_packed(q, k, v, scale)
    expected_matrix = group == 4 and dtype == mx.bfloat16
    assert modes == [(expected_matrix, 96 if expected_matrix else 48), (False, 48)]
    dk, dv = reference.update_and_fetch(k, v)
    expected = mx.fast.scaled_dot_product_attention(q, dk, dv, scale=scale)
    assert cache.size() == reference.size() == context + 1
    assert cache.nbytes == reference.nbytes
    assert actual.dtype == dtype
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32)), rtol=0.002, atol=0.002,
    )
    dense = []
    for name, bits in (("k", kb), ("v", 2)):
        spans = []
        for chunk in reference._chunks:
            if name in chunk:
                spans.append(chunk[name].astype(mx.float32))
            else:
                fields = [chunk[f"{name}_{field}"] for field in ("codes", "mean", "scale", "step")]
                fp32 = replay(*fields, cache.book, cache.signs, bits=bits)
                spans.append(fp32.reshape(2, 2, -1, 128))
        dense.append(mx.concatenate(spans, axis=-2))
    grouped_q = q.astype(mx.float32).reshape(2, 2, group, 128)
    scores = (grouped_q @ dense[0].swapaxes(-1, -2)) * scale
    oracle = (mx.softmax(scores, axis=-1) @ dense[1]).reshape(q.shape)
    np.testing.assert_allclose(np.array(actual.astype(mx.float32)), np.array(oracle), rtol=0.002, atol=0.002)
    for observed, ref in zip(cache.keys_and_values(), (dk, dv)):
        np.testing.assert_array_equal(np.array(observed.astype(mx.float32)), np.array(ref.astype(mx.float32)))


def test_mlx_sealkv_packed_attention_does_not_commit_failed_evaluation(monkeypatch):
    from gptqmodel.utils import sealkv_mlx_cache

    cache = SealKVMlxCache(
        SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"),
        128,
        dtype=mx.bfloat16,
    )
    keys, values = (
        mx.random.normal((1, 1, 4096, 128), dtype=mx.bfloat16)
        for _ in range(2)
    )
    cache.update_and_fetch(keys, values)
    mx.eval(*cache.state)
    chunks = cache._chunks
    offset = cache.offset
    query = mx.zeros((1, 4, 1, 128), dtype=mx.bfloat16)
    key, value = (
        mx.zeros((1, 1, 1, 128), dtype=mx.bfloat16)
        for _ in range(2)
    )

    def fail_evaluation(*arrays):
        raise RuntimeError("injected Metal evaluation failure")

    monkeypatch.setattr(sealkv_mlx_cache.mx, "eval", fail_evaluation)
    with pytest.raises(RuntimeError, match="injected Metal evaluation failure"):
        cache.attend_packed(query, key, value, 128**-0.5)

    assert cache._chunks is chunks
    assert cache.offset == offset


@pytest.mark.parametrize(
    "dtype,group,packed_tokens,key_bits,expected",
    [
        (mx.bfloat16, 4, 32368, 3, (False, 41)),
        (mx.bfloat16, 4, 32384, 2, (True, 52)),
        (mx.bfloat16, 4, 32384, 3, (True, 53)),
        (mx.bfloat16, 4, 65136, 3, (True, 53)),
        (mx.bfloat16, 4, 65152, 3, (True, 64)),
        (mx.bfloat16, 1, 32384, 3, (False, 41)),
        (mx.bfloat16, 2, 32384, 3, (False, 41)),
        (mx.float16, 4, 32384, 3, (False, 41)),
    ],
)
def test_mlx_sealkv_packed_tile_dispatch_boundaries(
    monkeypatch, dtype, group, packed_tokens, key_bits, expected,
):
    from gptqmodel.utils import sealkv_mlx_attention

    monkeypatch.setattr(sealkv_mlx_attention, "_SCALAR_TILE", 41)
    monkeypatch.setattr(sealkv_mlx_attention, "_MATRIX_TILE_K2_32K", 52)
    monkeypatch.setattr(sealkv_mlx_attention, "_MATRIX_TILE_K3_32K", 53)
    monkeypatch.setattr(sealkv_mlx_attention, "_MATRIX_TILE_LONG", 64)

    assert sealkv_mlx_attention._packed_tile_mode(dtype, group, packed_tokens, key_bits) == expected


@pytest.mark.parametrize("protected", ["sink", "tail"])
def test_mlx_sealkv_long_fp16_preserves_wide_protected_values(protected):
    if mx.default_device() != mx.gpu:
        pytest.skip("requires native Metal attention")

    from gptqmodel.utils.sealkv_mlx import unrotate

    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"), 128, dtype=mx.float16)
    sink = mx.zeros((1, 1, cache.sink_size, 128), dtype=mx.float16)
    tail = mx.zeros((1, 1, cache.window - 1, 128), dtype=mx.float16)
    token = mx.zeros((1, 1, 1, 128), dtype=mx.float16)
    wide = mx.full(token.shape, 8192, dtype=mx.float16)
    assert mx.max(mx.abs(unrotate(wide, cache.signs))).item() > 65504
    block = mx.zeros((1, 1, 1, cache.block_size, 128), dtype=mx.float16)
    packed_tokens = 32384
    packed = {
        name: mx.repeat(value, packed_tokens // cache.block_size, axis=-3)
        for name, value in cache._seal({"k": block, "v": block}).items()
    }
    cache._chunks = [
        {"k": sink, "v": mx.concatenate((wide, sink[..., 1:, :]), axis=-2) if protected == "sink" else sink},
        packed,
        {"k": tail, "v": tail},
    ]
    cache.offset = cache.sink_size + packed_tokens + cache.window - 1

    query = mx.zeros((1, 4, 1, 128), dtype=mx.float16)
    actual = cache.attend_packed(query, token, wide if protected == "tail" else token, 128**-0.5)

    # Zero queries give uniform attention. One protected row contributes
    # 8192 / 32768 per channel, although its rotated DC term exceeds FP16.
    assert cache.offset == 32768
    assert actual.dtype == mx.float16
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)), np.full(query.shape, 0.25, dtype=np.float32),
        rtol=0, atol=2**-11,
    )


def test_mlx_sealkv_long_fp16_preserves_wide_packed_values():
    if mx.default_device() != mx.gpu:
        pytest.skip("requires native Metal attention")

    from gptqmodel.utils.sealkv_mlx import replay, unrotate

    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"), 128, dtype=mx.float16)
    sink = mx.zeros((1, 1, cache.sink_size, 128), dtype=mx.float16)
    tail = mx.zeros((1, 1, cache.window - 1, 128), dtype=mx.float16)
    token = mx.zeros((1, 1, 1, 128), dtype=mx.float16)
    zero_block = mx.zeros((1, 1, 1, cache.block_size, 128), dtype=mx.float16)
    wide_block = mx.full(zero_block.shape, 8192, dtype=mx.float16)
    zero = cache._seal({"k": zero_block, "v": zero_block})
    wide = cache._seal({"k": zero_block, "v": wide_block})
    packed_tokens = 32384
    zero_blocks = packed_tokens // cache.block_size - 1
    packed = {
        name: mx.concatenate((value, mx.repeat(zero[name], zero_blocks, axis=-3)), axis=-3)
        for name, value in wide.items()
    }
    cache._chunks = [{"k": sink, "v": sink}, packed, {"k": tail, "v": tail}]
    context = cache.sink_size + packed_tokens + cache.window
    cache.offset = context - 1

    def replay_values(block):
        fields = [block[f"v_{field}"] for field in ("codes", "mean", "scale", "step")]
        return replay(*fields, cache.book, cache.signs, bits=2, dtype=mx.float32)

    # Standalone FP32 replay uses a separate kernel from packed attention.
    wide_values = replay_values(wide)
    assert mx.max(mx.abs(unrotate(wide_values, cache.signs))).item() > 65504
    value_sum = wide_values.reshape(-1, 128).sum(axis=0)
    value_sum = value_sum + zero_blocks * replay_values(zero).reshape(-1, 128).sum(axis=0)
    expected = (value_sum / context).astype(mx.float16)

    query = mx.zeros((1, 4, 1, 128), dtype=mx.float16)
    actual = cache.attend_packed(query, token, token, 128**-0.5)
    assert cache.offset == context
    assert actual.dtype == mx.float16
    oracle = np.broadcast_to(np.array(expected.astype(mx.float32)), query.shape)
    assert np.isfinite(oracle).all()
    np.testing.assert_allclose(np.array(actual.astype(mx.float32)), oracle, rtol=2e-3, atol=2e-3)


class _Args:
    head_dim = 64
    hidden_size = 256
    num_attention_heads = 4
    sliding_window = None


class _Layer:
    use_sliding = False


class _Model:
    args = _Args()
    layers = [_Layer(), _Layer()]


def test_make_sealkv_mlx_cache_per_layer():
    config = SealKVConfig()
    caches = make_sealkv_mlx_cache(_Model(), config)
    assert len(caches) == 2
    assert all(isinstance(cache, SealKVMlxCache) for cache in caches)
    assert all(cache.head_dim == 64 for cache in caches)


def test_make_sealkv_mlx_cache_rejects_sliding_window():
    config = SealKVConfig()

    class Args:
        head_dim = 64
        sliding_window = 512

    class Model:
        args = Args()
        layers = [_Layer()]

    with pytest.raises(ValueError, match="sliding-window"):
        make_sealkv_mlx_cache(Model(), config)


def test_mlx_generate_builds_sealkv_prompt_cache(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    class Args:
        head_dim = 64
        hidden_size = 256
        num_attention_heads = 4
        sliding_window = None

    class Layer:
        use_sliding = False

    class Model:
        args = Args()
        layers = [Layer(), Layer()]

        def parameters(self):
            return {}

    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(mlx_utils, "generate", fake_generate)
    result = mlx_utils.mlx_generate(
        Model(), None, prompt=[1, 2, 3], kv=SealKVConfig(), max_new_tokens=1,
    )
    assert result == "ok"
    cache = captured["prompt_cache"]
    assert len(cache) == 2
    assert all(isinstance(item, SealKVMlxCache) for item in cache)


def test_configure_kv_accepts_sealkv_on_mlx_runtime():
    from gptqmodel.models.base import BaseQModel

    holder = SimpleNamespace(
        _mlx_runtime=True,
        _runtime_generate=object(),
        state_quant=None,
        kv_config=None,
    )
    config = SealKVConfig()
    BaseQModel.configure_kv(holder, KVCacheConfig(quantization=config))
    assert holder.kv_config.quantization is config

    from gptqmodel.utils.turboquant import TurboQuantConfig

    turbo = TurboQuantConfig()
    BaseQModel.configure_kv(holder, KVCacheConfig(quantization=turbo))
    assert holder.kv_config.quantization is turbo

    with pytest.raises(TypeError):
        BaseQModel.configure_kv(holder, object())


def test_mlx_sealkv_cache_runs_through_llama_attention():
    from mlx_lm.models.llama import Model, ModelArgs

    args = ModelArgs(
        model_type="llama", hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=128, head_dim=32,
        max_position_embeddings=512,
    )
    model = Model(args)
    cache = [
        SealKVMlxCache(SealKVConfig(), 32, dtype=mx.float32)
        for _ in range(len(model.layers))
    ]
    tokens = (mx.arange(416) % args.vocab_size)[None, :]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 416, 128)
    assert np.isfinite(np.array(logits)).all()
    assert all(len(layer._chunks) >= 3 for layer in cache)
    logits = model(mx.array([[8]]), cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 1, 128)
    assert np.isfinite(np.array(logits)).all()


@pytest.mark.parametrize("config,bits,book", [
    (SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2"), 2, "cptc-rate2"),
    (SealKVConfig.qk_balanced_rate2(), 2, "cptc-rate2"),
    (SealKVConfig.qk_balanced_rate3(), 3, "cptc-rate3"),
    (SealKVConfig.qk_balanced_rate4(), 4, "cptc"),
])
def test_mlx_qwen3_generate_sealkv(monkeypatch, config, bits, book):
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from gptqmodel.utils import mlx as mlx_utils

    args = ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        rms_norm_eps=1e-5, vocab_size=128, head_dim=128, rope_theta=1000000.0,
        max_position_embeddings=8192, tie_word_embeddings=True,
    )
    mx.random.seed(18)
    original = Model(args)
    original.set_dtype(mx.bfloat16)
    source_attention = original.layers[0].self_attn
    source_attention.k_norm.weight = mx.linspace(0.5, 2, 128).astype(mx.bfloat16)
    original_gain = source_attention.k_norm.weight
    packed_calls = []
    attend_packed = SealKVMlxCache.attend_packed

    def record_packed_call(cache, *args):
        packed_calls.append(cache.size())
        return attend_packed(cache, *args)

    def generate(model, prompt_cache, **kwargs):
        prompt = (mx.arange(4096) % args.vocab_size)[None, :]
        mx.eval(model(prompt, cache=prompt_cache))
        reference = [copy(cache) for cache in prompt_cache]
        token = mx.array([[4]])
        cache_config = prompt_cache[0].config
        assert (cache_config.bits.key, cache_config.bits.value, cache_config.codebook) == (bits, bits, book)
        if config.balance:
            attn = model.layers[0].self_attn
            assert mx.any(attn.k_norm.weight != original_gain).item()
            dense = copy(original)
            dense.model = copy(original.model)
            layer = copy(original.layers[0])
            layer.self_attn = attn._upstream if bits == 2 else attn
            dense.model.layers = [layer]
        else:
            dense = original
        expected = dense(token, cache=reference)
        actual = model(token, cache=prompt_cache)
        expected, actual = (np.array(x.astype(mx.float32)) for x in (expected, actual))
        np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))
        assert np.linalg.norm(actual - expected) < 0.01 * np.linalg.norm(expected)
        return "ok"

    monkeypatch.setattr(SealKVMlxCache, "attend_packed", record_packed_call)
    monkeypatch.setattr(mlx_utils, "generate", generate)
    assert mlx_utils.mlx_generate(original, None, prompt=[1], kv=config, max_new_tokens=1) == "ok"
    assert packed_calls == ([4096] if bits == 2 else [])
    assert original.layers[0].self_attn is source_attention
    assert source_attention.k_norm.weight is original_gain


@pytest.mark.parametrize('fit,strength,damping', [(True, 4, 1), ("per-token", 8, 0.25), ("four-token", 8, 1)])
def test_value_contrast_scale_matches_double_precision_fit(fit, strength, damping):
    from gptqmodel.utils.sealkv_mlx import _window_codes
    from gptqmodel.utils.sealkv_mlx_cache import _value_contrast_scale

    rng = np.random.default_rng(36)
    packed = mx.array(rng.integers(0, 256, (2, 16, 64), dtype=np.uint8))
    cache = SealKVMlxCache(SealKVConfig.value_contrast_rate2(), 256, mx.bfloat16)
    residual, values = [rng.normal(size=(2, 16, 256)).astype("float32") for _ in range(2)]
    values[..., :2] *= 5  # Separate the two leading modes from the noise floor.
    scale = mx.full((2, 16, 1), 0.5, dtype=mx.bfloat16)
    actual = _value_contrast_scale(mx.array(residual), packed, scale, mx.array(values), cache.book, fit)
    codes = np.array(cache.book[_window_codes(packed, 2, 256) & 1023]).astype("float64")
    centered = values.astype("float64") - values.astype("float64").mean(axis=1, keepdims=True)
    basis = np.linalg.eigh(centered @ centered.transpose(0, 2, 1)).eigenvectors[:, :, -2:]
    metric = np.eye(16) + strength * (basis @ basis.transpose(0, 2, 1))
    system = metric * (codes @ codes.transpose(0, 2, 1)) + damping * np.eye(16) * (codes**2).sum(-1, keepdims=True)
    rhs = ((metric @ (residual - 0.5 * codes)) * codes).sum(-1, keepdims=True)
    expected = np.maximum(0, 0.5 + np.linalg.solve(system, rhs))
    # A small final scale can be the difference of two terms near 0.5.
    # Bound absolute error at the starting scale's BF16 precision as well.
    fitted = np.array(actual.astype(mx.float32))
    np.testing.assert_allclose(fitted, expected, rtol=2**-7, atol=2**-9)
    error = residual - fitted * codes
    initial = residual - 0.5 * codes
    objective = (error * (metric @ error) + damping * ((fitted - 0.5) * codes)**2).sum((1, 2))
    assert np.all(objective <= (initial * (metric @ initial)).sum((1, 2)))


def _reference_value_scales(residual, codes, grouped):
    width = residual.shape[-1]
    if grouped:
        codes = codes.reshape(-1, 4, width)
        residual = residual.reshape(codes.shape)
        gram = codes @ codes.swapaxes(-1, -2)
        metric = np.eye(4) + np.ones((4, 4))
        rhs = np.sum(codes * (metric @ residual), axis=-1, keepdims=True)
        return np.maximum(np.linalg.solve(metric * gram, rhs), 0)
    return np.maximum(np.sum(residual * codes, axis=-1, keepdims=True) / np.sum(codes**2, axis=-1, keepdims=True), 0)


@pytest.mark.parametrize('mode,width', [("per-token", 256), ("four-token", 256), ("four-token", 16)])
def test_value_scale_presets_seal_prefill_and_decode(mode, width):
    from gptqmodel.utils.sealkv_mlx import _window_codes, center, unrotate

    config = SealKVConfig.value_contrast_rate2(value_scales=mode)
    cache = SealKVMlxCache(config, width, dtype=mx.bfloat16)
    current = SealKVMlxCache(SealKVConfig.value_contrast_rate2(), width, dtype=mx.bfloat16)
    rng = np.random.default_rng(713)
    k, v = (mx.array(rng.normal(size=(1, 2, 417, width)).astype("float32")).astype(mx.bfloat16) for _ in range(2))

    for start, end, block_start, block_end in [(0, 416, 128, 160), (416, 417, 160, 176)]:
        for obj in (cache, current):
            mx.eval(obj.update_and_fetch(k[..., start:end, :], v[..., start:end, :]))
        record, control = cache._chunks[-2], current._chunks[-2]
        assert cache.nbytes == current.nbytes
        assert cache.offset == current.offset == end
        for field in set(control) - {"k_scale", "v_scale"}:
            assert mx.array_equal(record[field], control[field]).item()
        packed = record["v_codes"]
        rows = v[..., block_start:block_end, :].reshape(1, 2, -1, 16, width)
        residual, _, _ = center(unrotate(rows, cache.signs))
        codes = np.array(cache.book[_window_codes(packed, 2, width)]).astype("float64")
        expected = _reference_value_scales(np.array(residual).astype("float64"), codes, mode == "four-token")
        actual = record["v_scale"]
        assert actual.dtype == mx.bfloat16
        assert not mx.array_equal(actual, control["v_scale"]).item()
        replayed = cache.keys_and_values()[1]
        assert replayed.shape[-2] == end and replayed.dtype == mx.bfloat16
        np.testing.assert_allclose(np.array(actual.astype(mx.float32)), expected.reshape(actual.shape), rtol=2**-7, atol=1e-7)


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
@pytest.mark.parametrize("grouped", [False, True])
def test_value_scale_fit_zero_codes_and_cpu_parity(device, grouped):
    from gptqmodel.utils.sealkv_mlx import _window_codes
    from gptqmodel.utils.sealkv_mlx_fit import fit_value_scales

    if not mx.is_available(device):
        pytest.skip(f"MLX {device} unavailable")
    rng = np.random.default_rng(82)
    residual = mx.array(rng.normal(size=(2, 16, 128)).astype("float32"))
    packed = mx.array(rng.integers(0, 256, (2, 16, 32), dtype=np.uint8))
    book = mx.array(rng.normal(size=1024).astype("float32"))
    codes = np.array(book[_window_codes(packed, 2, 128)]).astype("float64")
    expected = _reference_value_scales(np.array(residual).astype("float64"), codes, grouped)
    original = mx.default_device()
    try:
        mx.set_default_device(device)
        actual = fit_value_scales(residual, packed, book, grouped=grouped)
        zero = fit_value_scales(residual, packed, mx.zeros_like(book), grouped=grouped)
        assert mx.array_equal(zero, mx.zeros_like(zero)).item()
        np.testing.assert_allclose(np.array(actual.astype(mx.float32)), expected.reshape(actual.shape), rtol=2**-7, atol=1e-7)
    finally:
        mx.set_default_device(original)


def test_value_contrast_hybrid_preserves_recurrent_caches():
    from mlx_lm.models.cache import ArraysCache
    from mlx_lm.models.qwen3_5_moe import Model, ModelArgs

    model = Model(ModelArgs("qwen3_5_moe", {
        "hidden_size": 32, "head_dim": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 12, "vocab_size": 64, "intermediate_size": 64, "num_experts": 2,
        "num_experts_per_tok": 1, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
    }))
    config = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", dynamic={
        r"+:language_model\.model\.layers\.3\.self_attn$": {"two_direction_fit": "per-token"},
        r"+:language_model\.model\.layers\.7\.self_attn$": {"two_direction_fit": "four-token"},
    })
    caches = make_sealkv_mlx_cache(model, config, mx.float32)
    assert len(caches) == 12
    for i, cache in enumerate(caches):
        if i % 4 == 3:
            assert isinstance(cache, SealKVMlxCache)
            assert cache.config.two_direction_fit == {3: "per-token", 7: "four-token"}.get(i, False)
        else:
            assert isinstance(cache, ArraysCache)
    tokens = mx.zeros((1, 400), dtype=mx.int32)
    prompt_logits = model(tokens, cache=caches)
    mx.eval(prompt_logits)
    logits = model(tokens[:, :1], cache=caches)
    assert logits.shape == (1, 1, 64)
    assert mx.all(mx.isfinite(logits)).item()


def test_value_contrast_metal_eigenvectors_span_leading_subspace():
    from gptqmodel.utils.sealkv_mlx_fit import top_two

    rng = np.random.default_rng(93)
    blocks = rng.normal(size=(64, 16, 256)).astype("float32")
    blocks -= blocks.mean(axis=1, keepdims=True)
    gram = blocks @ blocks.transpose(0, 2, 1)
    basis = np.array(top_two(mx.array(gram)))
    reference = np.linalg.eigh(gram).eigenvectors[:, :, -2:]
    # Signs and ordering can vary. Compare the projectors directly.
    np.testing.assert_allclose(basis @ basis.transpose(0, 2, 1),
                               reference @ reference.transpose(0, 2, 1), atol=3e-4)
    flat = np.array(top_two(mx.zeros((1, 16, 16))))[0]
    np.testing.assert_array_equal(flat @ flat.T, np.diag([0.] * 14 + [1., 1.]))

def test_dynamic_balance_only_selected_qwen3_attention():
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from gptqmodel.models.ports.qwen3.mlx_attention import with_sealkv_attn

    model = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
        rms_norm_eps=1e-5, vocab_size=128, head_dim=128, rope_theta=1000000.0,
        max_position_embeddings=8192, tie_word_embeddings=True,
    ))
    for layer in model.layers:
        layer.self_attn.k_norm.weight = mx.linspace(0.5, 2, 128)
    policy = SealKVConfig(dynamic={r"+:model\.layers\.1\.self_attn$": {"balance": True}})
    view = with_sealkv_attn(model, policy)
    for i, layer in enumerate(view.layers):
        changed = mx.any(layer.self_attn.k_norm.weight != model.layers[i].self_attn.k_norm.weight).item()
        assert changed == (i == 1)
