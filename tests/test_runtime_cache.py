# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned KV caches match the framework and stay interoperable with it."""

import torch
import transformers.cache_utils as framework
from transformers import PreTrainedConfig

from gptqmodel.models.ports.runtime import cache


def test_package_cache_classes_are_owned_and_accept_framework_instances():
    for name in cache.__all__:
        value = getattr(cache, name)
        framework_value = getattr(framework, name)
        if not isinstance(value, type):
            assert value == framework_value
            continue
        assert value is not framework_value, name
        assert issubclass(framework_value, value), name


def test_dynamic_cache_update_matches_framework():
    torch.manual_seed(0)
    keys = [torch.randn(2, 4, 3, 8) for _ in range(2)]
    values = [torch.randn(2, 4, 3, 8) for _ in range(2)]
    ours = cache.DynamicCache()
    theirs = framework.DynamicCache()
    for index, (key, value) in enumerate(zip(keys, values, strict=True)):
        our_key, our_value = ours.update(key, value, index)
        their_key, their_value = theirs.update(key, value, index)
        torch.testing.assert_close(our_key, their_key)
        torch.testing.assert_close(our_value, their_value)
    assert len(ours) == len(theirs) == 2
    assert ours.get_seq_length() == theirs.get_seq_length() == 3
    assert isinstance(ours, framework.Cache)
    assert isinstance(theirs, cache.Cache)


def test_custom_cache_subclasses_resolve_to_nearest_framework_base():
    class CustomDynamicCache(cache.DynamicCache):
        pass

    class CustomCache(cache.Cache):
        pass

    dynamic = CustomDynamicCache()
    assert isinstance(dynamic, framework.Cache)
    assert isinstance(dynamic, framework.DynamicCache)

    plain = CustomCache(layers=[])
    assert isinstance(plain, framework.Cache)
    assert not isinstance(plain, framework.DynamicCache)


def test_static_cache_matches_framework_for_package_config():
    config = PreTrainedConfig(
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=4,
        max_position_embeddings=16,
    )
    ours = cache.StaticCache(config=config, max_cache_len=8)
    theirs = framework.StaticCache(config=config, max_cache_len=8)
    assert len(ours) == len(theirs) == 2
    assert ours.get_seq_length() == theirs.get_seq_length() == 0
    key = torch.randn(1, 4, 2, 4)
    value = torch.randn(1, 4, 2, 4)
    our_key, our_value = ours.update(key, value, 0)
    their_key, their_value = theirs.update(key, value, 0)
    torch.testing.assert_close(our_key, their_key)
    torch.testing.assert_close(our_value, their_value)


def test_encoder_decoder_cache_wraps_package_and_framework_caches():
    for dynamic_cls in (cache.DynamicCache, framework.DynamicCache):
        encoder = dynamic_cls()
        decoder = dynamic_cls()
        wrapped = cache.EncoderDecoderCache(encoder, decoder)
        assert isinstance(wrapped, framework.EncoderDecoderCache)
        assert isinstance(wrapped, cache.EncoderDecoderCache)
        assert wrapped.self_attention_cache is encoder
        assert wrapped.cross_attention_cache is decoder
