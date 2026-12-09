# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV MLX cache materialisation against the Torch reference layer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel.utils.sealkv import SealKVConfig, SealKVLayer
from gptqmodel.utils.sealkv_mlx_cache import SealKVMlxCache, make_sealkv_mlx_cache


def _torch_layer(config, head_dim):
    layer = SealKVLayer.__new__(SealKVLayer)
    layer.state = SimpleNamespace(config=config)
    layer.head_dim = head_dim
    layer.device = torch.device("cpu")
    layer.dtype = None
    layer._chunks = []
    layer._seq_len = 0
    layer.is_initialized = False
    layer.cuda_backend = None
    layer.mlx_backend = None
    return layer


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


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("codebook", ["cptc", "1mad"])
def test_mlx_sealkv_cache_matches_torch(bits, codebook):
    config = SealKVConfig(
        key_bits=bits, value_bits=bits, seed=3, codebook=codebook,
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
    config = SealKVConfig(key_bits=4, value_bits=2, seed=1)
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


def test_enable_kv_quant_accepts_sealkv_on_mlx_runtime():
    from gptqmodel.models.base import BaseQModel

    holder = SimpleNamespace(
        _mlx_runtime=True,
        _runtime_generate=object(),
        state_quant=None,
        kv_quant=None,
    )
    config = SealKVConfig()
    BaseQModel.enable_kv_quant(holder, config)
    assert holder.kv_quant is config

    from gptqmodel.utils.turboquant import TurboQuantConfig

    turbo = TurboQuantConfig()
    BaseQModel.enable_kv_quant(holder, turbo)
    assert holder.kv_quant is turbo

    with pytest.raises(TypeError):
        BaseQModel.enable_kv_quant(holder, object())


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
    tokens = mx.array([[1, 2, 3, 4]])
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 4, 128)
    assert np.isfinite(np.array(logits)).all()

    logits = model(mx.array([[5, 6, 7, 8]]), cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 4, 128)
    assert np.isfinite(np.array(logits)).all()
