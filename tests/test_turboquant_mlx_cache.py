# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TurboQuant MLX cache parity against the Torch reference layer."""


import numpy as np
import pytest
import torch

from gptqmodel import KVBitsConfig


mx = pytest.importorskip("mlx.core")

from gptqmodel.utils import turboquant as tq
from gptqmodel.utils import turboquant_mlx as mq
from gptqmodel.utils.turboquant import TurboQuantConfig, TurboQuantLayer
from gptqmodel.utils.turboquant_mlx import (
    TurboQuantMlxCache,
    make_turboquant_mlx_cache,
)


def _torch_layer(config, head_dim=64):
    layer = TurboQuantLayer.__new__(TurboQuantLayer)
    layer.state = tq._TurboQuantState(config)
    layer._chunks = []
    layer._seq_len = 0
    layer._mu_k = None
    layer._center_applied = None
    layer.dtype = None
    layer.device = None
    layer.is_initialized = False
    layer.head_dim = head_dim
    return layer


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_mlx_turboquant_pack_matches_torch(bits):
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(
        0, 1 << bits, (3, 5, 17), dtype=torch.int64, generator=generator,
    )
    expected = tq._pack_codes(codes, bits)
    actual = mq._pack_codes(mx.array(codes.numpy()), bits)
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected.numpy())
    unpacked = mq._unpack_codes(mx.array(expected.numpy()), bits, 17)
    mx.eval(unpacked)
    np.testing.assert_array_equal(np.array(unpacked), codes.numpy())


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("codebook", ["beta", "gaussian"])
def test_mlx_turboquant_quantize_matches_torch(bits, codebook):
    head_dim = 64
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 5, head_dim, generator=generator)
    centroids, bounds = tq._lloyd_max_centroids(head_dim, bits, codebook)
    signs = torch.tensor(tq._sign_values(head_dim, 0), dtype=torch.float32)
    torch_centroids = torch.tensor(centroids)
    torch_bounds = torch.tensor(bounds)
    mlx_centroids = mx.array(centroids)
    mlx_bounds = mx.array(bounds)
    mlx_signs = mx.array(signs.numpy())

    indices, rms, _ = tq._quantize_mse(x, torch_bounds, signs)
    mlx_indices, mlx_rms, _ = mq._quantize_mse(
        mx.array(x.numpy()), mlx_bounds, mlx_signs,
    )
    mx.eval(mlx_indices, mlx_rms)
    np.testing.assert_array_equal(np.array(mlx_indices), indices.numpy())
    np.testing.assert_allclose(np.array(mlx_rms), rms.numpy(), rtol=1e-6, atol=1e-6)

    expected = tq._dequantize_mse(
        indices, rms, torch_centroids, signs,
    ).numpy()
    actual = mq._dequantize_mse(
        mlx_indices, mlx_rms, mlx_centroids, mlx_signs,
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_mlx_turboquant_prod_matches_torch(bits):
    head_dim = 64
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 5, head_dim, generator=generator)
    centroids, bounds = tq._lloyd_max_centroids(head_dim, bits, "beta")
    signs = torch.tensor(tq._sign_values(head_dim, 0), dtype=torch.float32)
    qjl_signs = torch.tensor(tq._sign_values(head_dim, 1), dtype=torch.float32)
    torch_centroids = torch.tensor(centroids)
    mlx_centroids = mx.array(centroids)
    mlx_bounds = mx.array(bounds)
    mlx_signs = mx.array(signs.numpy())
    mlx_qjl_signs = mx.array(qjl_signs.numpy())

    indices, rms, residual_norm, qjl = tq._quantize_prod(
        x, torch_centroids, torch.tensor(bounds), signs, qjl_signs,
    )
    mlx_indices, mlx_rms, mlx_residual, mlx_qjl = mq._quantize_prod(
        mx.array(x.numpy()), mlx_centroids, mlx_bounds,
        mlx_signs, mlx_qjl_signs,
    )
    mx.eval(mlx_indices, mlx_rms, mlx_residual, mlx_qjl)
    np.testing.assert_array_equal(np.array(mlx_indices), indices.numpy())
    np.testing.assert_array_equal(np.array(mlx_qjl), qjl.numpy())
    np.testing.assert_allclose(
        np.array(mlx_residual), residual_norm.numpy(), rtol=1e-6, atol=1e-6,
    )

    expected = tq._dequantize_prod(
        indices, rms, residual_norm, qjl,
        torch_centroids, signs, qjl_signs,
    ).numpy()
    actual = mq._dequantize_prod(
        mlx_indices, mlx_rms, mlx_residual, mlx_qjl,
        mlx_centroids, mlx_signs, mlx_qjl_signs,
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("key_bits,value_bits", [(2, 2), (3, 4), (4, 2)])
@pytest.mark.parametrize("use_qjl", [False, True])
@pytest.mark.parametrize("center_keys", [False, True])
def test_mlx_turboquant_cache_matches_torch(
    key_bits, value_bits, use_qjl, center_keys,
):
    config = TurboQuantConfig(bits=KVBitsConfig(key_bits, value_bits), use_qjl=use_qjl,
        seed=2, codebook="beta", center_keys=center_keys,
        center_min_tokens=4,
    )
    head_dim = 64
    layer = _torch_layer(config, head_dim)
    cache = TurboQuantMlxCache(config, head_dim, dtype=mx.float32)

    for length in (6, 5, 1):
        generator = torch.Generator().manual_seed(length)
        key = torch.randn(2, 3, length, head_dim, generator=generator)
        value = torch.randn(2, 3, length, head_dim, generator=generator)
        expected = layer.update(key, value)
        actual = cache.update_and_fetch(
            mx.array(key.numpy()), mx.array(value.numpy()),
        )
        mx.eval(actual[0], actual[1])
        np.testing.assert_allclose(
            np.array(actual[0]), expected[0].numpy(), rtol=1e-6, atol=1e-6,
        )
        np.testing.assert_allclose(
            np.array(actual[1]), expected[1].numpy(), rtol=1e-6, atol=1e-6,
        )

    assert cache.size() == 12
    assert cache.nbytes > 0
    assert not cache.empty()
    assert not cache.is_trimmable()


def test_mlx_turboquant_cache_short_first_chunk_disables_centering():
    config = TurboQuantConfig(bits=KVBitsConfig(4, 4), use_qjl=True, center_keys=True,
        center_min_tokens=16,
    )
    head_dim = 32
    layer = _torch_layer(config, head_dim)
    cache = TurboQuantMlxCache(config, head_dim, dtype=mx.float32)
    key = torch.randn(1, 2, 4, head_dim)
    value = torch.randn(1, 2, 4, head_dim)
    expected = layer.update(key, value)
    actual = cache.update_and_fetch(
        mx.array(key.numpy()), mx.array(value.numpy()),
    )
    mx.eval(actual[0], actual[1])
    np.testing.assert_allclose(
        np.array(actual[0]), expected[0].numpy(), rtol=1e-6, atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(actual[1]), expected[1].numpy(), rtol=1e-6, atol=1e-6,
    )


def test_mlx_turboquant_cache_does_not_commit_failed_evaluation(monkeypatch):
    config = TurboQuantConfig(bits=KVBitsConfig(4, 4), use_qjl=True, center_keys=True,
        center_min_tokens=4,
    )
    head_dim = 32
    cache = TurboQuantMlxCache(config, head_dim, dtype=mx.float32)
    key = torch.randn(1, 2, 8, head_dim)
    value = torch.randn(1, 2, 8, head_dim)
    mlx_key = mx.array(key.numpy())
    mlx_value = mx.array(value.numpy())
    original_eval = mq.mx.eval
    evaluation_calls = []

    def fail_evaluation(*arrays):
        evaluation_calls.append(arrays)
        raise RuntimeError("injected Metal evaluation failure")

    monkeypatch.setattr(mq.mx, "eval", fail_evaluation)
    with pytest.raises(RuntimeError, match="injected Metal evaluation failure"):
        mq.mx.eval(cache.update_and_fetch(mlx_key, mlx_value))

    assert evaluation_calls
    assert cache._chunks == []
    assert cache.offset == 0
    assert cache._mu_k is None
    assert cache._center_applied is None

    monkeypatch.setattr(mq.mx, "eval", original_eval)
    actual = cache.update_and_fetch(mlx_key, mlx_value)
    mx.eval(*actual)
    assert cache.size() == 8
    assert len(cache._chunks) == 1
    assert cache._mu_k is not None
    assert cache._center_applied is True
    assert not cache.empty()
    assert actual[0].shape == key.shape
    assert actual[1].shape == value.shape
    assert np.isfinite(np.array(actual[0])).all()
    assert np.isfinite(np.array(actual[1])).all()

    chunks = tuple(cache._chunks)
    offset = cache.offset
    mu_k = cache._mu_k
    center_applied = cache._center_applied
    evaluation_calls.clear()
    monkeypatch.setattr(mq.mx, "eval", fail_evaluation)
    with pytest.raises(RuntimeError, match="injected Metal evaluation failure"):
        mq.mx.eval(cache.update_and_fetch(mlx_key, mlx_value))

    assert evaluation_calls
    assert tuple(cache._chunks) == chunks
    assert cache.offset == offset
    assert cache._mu_k is mu_k
    assert cache._center_applied is center_applied

    monkeypatch.setattr(mq.mx, "eval", original_eval)
    actual = cache.update_and_fetch(mlx_key, mlx_value)
    mx.eval(*actual)
    assert cache.size() == 16
    assert len(cache._chunks) == 2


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


def test_make_turboquant_mlx_cache_per_layer():
    caches = make_turboquant_mlx_cache(_Model(), TurboQuantConfig())
    assert len(caches) == 2
    assert all(isinstance(cache, TurboQuantMlxCache) for cache in caches)


def test_make_turboquant_mlx_cache_rejects_sliding_window():
    class Args:
        head_dim = 64
        sliding_window = 512

    class Model:
        args = Args()
        layers = [_Layer()]

    with pytest.raises(ValueError, match="sliding-window"):
        make_turboquant_mlx_cache(Model(), TurboQuantConfig())


def test_mlx_generate_builds_turboquant_prompt_cache(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    class Model:
        args = _Args()
        layers = [_Layer(), _Layer()]

        def parameters(self):
            return {}

    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(mlx_utils, "generate", fake_generate)
    result = mlx_utils.mlx_generate(
        Model(), None, prompt=[1, 2, 3], kv=TurboQuantConfig(), max_new_tokens=1,
    )
    assert result == "ok"
    cache = captured["prompt_cache"]
    assert len(cache) == 2
    assert all(isinstance(item, TurboQuantMlxCache) for item in cache)


def test_mlx_turboquant_cache_runs_through_llama_attention():
    from mlx_lm.models.llama import Model, ModelArgs

    args = ModelArgs(
        model_type="llama", hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=128, head_dim=32,
        max_position_embeddings=512,
    )
    model = Model(args)
    cache = [
        TurboQuantMlxCache(TurboQuantConfig(), 32, dtype=mx.float32)
        for _ in range(len(model.layers))
    ]
    tokens = mx.array([[1, 2, 3, 4]])
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 4, 128)
    assert np.isfinite(np.array(logits)).all()

    logits = model(mx.array([[5, 6, 7, 8]]), cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 4, 128)
    assert np.isfinite(np.array(logits)).all()
