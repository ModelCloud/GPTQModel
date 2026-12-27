# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Cache-wide cropping must tolerate untouched sliding-window layers."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.runtime import cache


def _mixed_dynamic_cache():
    config = SimpleNamespace(
        layer_types=["full_attention", "sliding_attention"],
        per_layer_config=[
            SimpleNamespace(sliding_window=None),
            SimpleNamespace(sliding_window=128),
        ],
    )
    config.get_text_config = lambda decoder=True: config
    return cache.DynamicCache(config=config)


@pytest.mark.parametrize("layer_cls", [cache.DynamicSlidingWindowLayer, cache.DynamicSlidingWindowCompressedLayer])
@pytest.mark.parametrize("tokens_to_remove", [0, -1, -128])
def test_uninitialized_sliding_window_layer_crop_is_noop(layer_cls, tokens_to_remove):
    layer = layer_cls(sliding_window=128)

    layer.crop(tokens_to_remove)

    assert layer.get_seq_length() == 0
    assert layer.keys is None
    assert layer.values is None
    assert not layer.is_initialized


@pytest.mark.parametrize("tokens_to_remove", [0, -1, -128])
def test_reset_sliding_window_layer_crop_is_noop(tokens_to_remove):
    layer = cache.DynamicSlidingWindowLayer(4)
    states = torch.randn(2, 3, 5, 8)
    layer.update(states, states)
    assert layer.get_seq_length() == 5

    layer.reset()
    assert layer.get_seq_length() == 0
    assert layer.keys is None
    assert layer.values is None

    layer.crop(tokens_to_remove)

    assert layer.get_seq_length() == 0
    assert layer.keys is None
    assert layer.values is None
    keys, values = layer.update(states[:, :, :2], states[:, :, :2])
    assert keys.shape[-2] == 2
    assert values.shape[-2] == 2
    assert layer.get_seq_length() == 2


def test_positive_crop_on_uninitialized_sliding_window_layer_still_rejected():
    layer = cache.DynamicSlidingWindowLayer(128)

    with pytest.raises(ValueError, match="positive value"):
        layer.crop(1)

    assert layer.get_seq_length() == 0
    assert layer.keys is None


def test_cache_wide_crop_tolerates_untouched_sliding_window_layer():
    cache_obj = _mixed_dynamic_cache()
    assert [type(layer) for layer in cache_obj.layers] == [
        cache.DynamicLayer,
        cache.DynamicSlidingWindowLayer,
    ]

    cache_obj.crop(0)
    assert [layer.get_seq_length() for layer in cache_obj.layers] == [0, 0]

    states = torch.randn(1, 2, 3, 4)
    cache_obj.update(states, states, 0)
    cache_obj.crop(0)
    assert [layer.get_seq_length() for layer in cache_obj.layers] == [3, 0]
    assert cache_obj.layers[1].keys is None

    cache_obj.reset()
    cache_obj.crop(0)
    assert [layer.get_seq_length() for layer in cache_obj.layers] == [0, 0]


def test_initialized_sliding_window_layer_crop_still_removes_tokens():
    layer = cache.DynamicSlidingWindowLayer(8)
    states = torch.randn(1, 2, 5, 4)
    layer.update(states, states)

    layer.crop(-2)

    assert layer.get_seq_length() == 3
    assert layer.keys.shape[-2] == 3
    torch.testing.assert_close(layer.keys, states[:, :, :3])
    torch.testing.assert_close(layer.values, states[:, :, :3])
