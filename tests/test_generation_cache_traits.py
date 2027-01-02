# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cache allocation, sharing and generation policy constraints."""

from types import SimpleNamespace

import pytest

from gptqmodel.models.ports.runtime.cache import (
    DummyLayer,
    DynamicCache,
    LayerCacheTraits,
    StaticCache,
    resolve_layer_cache_traits,
)
from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin
from gptqmodel_torch.cache_traits import MODEL_CACHE, CacheOwner, CacheTraits


@pytest.mark.parametrize("label", ["moe", "unregistered_hybrid"])
@pytest.mark.parametrize("static", [False, True])
def test_storage_is_independent_of_compute_label(label, static):
    config = SimpleNamespace(
        num_hidden_layers=3,
        layer_types=[label] * 3,
        layer_cache_traits=(
            LayerCacheTraits(storage="full_attention"),
            LayerCacheTraits(storage="hybrid_sliding", window=4, state_count=2),
            LayerCacheTraits(storage="full_attention", reuse_from=0),
        ),
    )
    config.get_text_config = lambda decoder: config
    cache = StaticCache(config, max_cache_len=32) if static else DynamicCache(config=config)
    assert not isinstance(cache.layers[0], DummyLayer)
    assert (cache.layers[1].max_cache_len if static else cache.layers[1].sliding_window) == 4
    assert cache.layers[1].number_of_states == 2
    assert isinstance(cache.layers[2], DummyLayer)
    assert cache.supports_beam_reorder


def test_malformed_checkpoint_cache_plan_does_not_truncate():
    config = SimpleNamespace(layer_types=["full_attention"] * 2, per_layer_config=[None] * 2,
                             kv_sharing_modes=["store"])
    with pytest.raises(ValueError):
        resolve_layer_cache_traits(config)


@pytest.mark.parametrize("source", [-1, 0, 1])
def test_cache_sharing_rejects_future_or_incompatible_source(source):
    config = SimpleNamespace(num_hidden_layers=2, layer_cache_traits=(
        LayerCacheTraits(storage="sliding_attention", window=16),
        LayerCacheTraits(storage="full_attention", reuse_from=source),
    ))
    with pytest.raises(ValueError, match="producer"):
        resolve_layer_cache_traits(config)


@pytest.mark.parametrize("policy", ["static", "quantized", "offloaded"])
def test_model_owned_cache_rejects_ignored_runtime_policy(policy):
    model = SimpleNamespace(cache_traits=MODEL_CACHE)
    request = SimpleNamespace(cache_implementation=policy, use_cache=True)
    with pytest.raises(ValueError, match="Model-owned"):
        GenerationMixin._prepare_cache_for_generation(model, request, {}, None, 1, 2)
    request.cache_implementation = None
    kwargs = {}
    GenerationMixin._prepare_cache_for_generation(model, request, kwargs, None, 1, 2)
    assert not kwargs


def test_cache_offload_independent_of_static_allocation():
    traits = CacheTraits(owner=CacheOwner.RUNTIME, static=True)
    traits.validate("static", static=True)
    with pytest.raises(ValueError, match="offloading"):
        traits.validate("offloaded_static", static=True)
