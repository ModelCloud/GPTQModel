# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned mask builders reproduce the framework's masks exactly."""

import pytest
import torch
import transformers.masking_utils as framework
from transformers.cache_utils import DynamicCache
from transformers.configuration_utils import PreTrainedConfig

from gptqmodel.models.ports.runtime import masking as package


class _Config(PreTrainedConfig):
    model_type = "masking_parity_probe"

    def __init__(self, attn="eager", sliding_window=None):
        super().__init__()
        self._attn_implementation = attn
        self._attn_implementation_internal = attn
        self.sliding_window = sliding_window
        self.sliding_window_pattern = None
        self.layer_types = None


EMBEDS = torch.randn(2, 5, 8)


def _compare(name, *args, **kwargs):
    expected = getattr(framework, name)(*args, **kwargs)
    actual = getattr(package, name)(*args, **kwargs)
    if expected is None or actual is None:
        assert actual is expected, name
        return
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), name
        assert torch.equal(actual, expected), name
        assert actual.dtype == expected.dtype, name
        return
    assert type(actual) is type(expected), name


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_causal_mask_without_padding(attn):
    config = _Config(attn)
    _compare("create_causal_mask", config, EMBEDS, None, None)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_causal_mask_with_padding(attn):
    config = _Config(attn)
    padding = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    _compare("create_causal_mask", config, EMBEDS, padding, None)


def test_causal_mask_with_float_mask():
    config = _Config("eager")
    additive = torch.zeros(2, 1, 5, 5)
    additive[:, :, :, -2:] = torch.finfo(torch.float32).min
    _compare("create_causal_mask", config, EMBEDS, additive, None)


def test_causal_mask_with_cache():
    config = _Config("eager")
    cache = DynamicCache()
    cache.update(torch.randn(2, 2, 3, 4), torch.randn(2, 2, 3, 4), 0)
    _compare("create_causal_mask", config, EMBEDS, None, cache)


def test_causal_mask_skips_when_length_is_one():
    config = _Config("eager")
    _compare("create_causal_mask", config, EMBEDS[:, :1], None, None)


def test_sliding_window_mask():
    config = _Config("eager", sliding_window=3)
    _compare("create_sliding_window_causal_mask", config, EMBEDS, None, None)


def test_bidirectional_mask():
    config = _Config("eager")
    encoder = torch.randn(2, 4, 8)
    _compare("create_bidirectional_mask", config, EMBEDS, None, encoder)


def test_chunked_mask():
    config = _Config("eager")
    config.attention_chunk_size = 2
    blocks = torch.zeros(2, 5, dtype=torch.long)
    _compare("create_chunked_causal_mask", config, EMBEDS, None, None, block_sequence_ids=blocks)


def test_recurrent_mask():
    config = _Config("eager")
    _compare("create_recurrent_attention_mask", config, EMBEDS, None)


def test_find_first_full_attention_index_without_cache():
    assert package.find_first_full_attention_index(None) == framework.find_first_full_attention_index(None)


def test_registry_matches_the_framework_keys():
    assert set(package.ALL_MASK_ATTENTION_FUNCTIONS) == set(framework.ALL_MASK_ATTENTION_FUNCTIONS)
    assert set(package.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING) == set(
        framework.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING
    )
