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
        from gptqmodel.models.ports.runtime.attention import resolve_attention

        self.resolved_attn = attn
        self.attention_plan = resolve_attention(attn)
        self._attn_implementation_internal = attn
        self.sliding_window = sliding_window
        self.sliding_window_pattern = None
        self.layer_types = None


EMBEDS = torch.randn(2, 5, 8)


def _compare(name, *args, **kwargs):
    expected = getattr(framework, name.replace("recurrent_attn_mask", "recurrent_attention_mask"))(*args, **kwargs)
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


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("cross_attention", [False, True])
def test_bidirectional_padding_mask_broadcasts_over_queries(attn, cross_attention):
    config = _Config(attn)
    memory = torch.randn(2, 7, 8) if cross_attention else None
    keys = memory.size(1) if memory is not None else EMBEDS.size(1)
    padding = torch.arange(keys) < torch.tensor([[3], [0]])
    expected = framework.create_bidirectional_mask(config, EMBEDS, padding, memory)
    actual = package.create_bidirectional_padding_mask(config, EMBEDS, padding, memory)
    assert actual.shape == (2, 1, 1, keys)
    torch.testing.assert_close(actual.expand_as(expected), expected, atol=0, rtol=0)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()

    # Prebuilt, query-dependent masks keep their layout.
    prepared = expected.clone()
    prepared[:, :, 0, :] = True if prepared.dtype == torch.bool else 0
    assert package.create_bidirectional_padding_mask(config, EMBEDS, prepared, memory) is prepared


def test_chunked_mask():
    config = _Config("eager")
    config.attention_chunk_size = 2
    blocks = torch.zeros(2, 5, dtype=torch.long)
    _compare("create_chunked_causal_mask", config, EMBEDS, None, None, block_sequence_ids=blocks)


def test_recurrent_mask():
    config = _Config("eager")
    _compare("create_recurrent_attn_mask", config, EMBEDS, None)


def test_find_first_full_attention_index_without_cache():
    assert package.find_first_full_attn_index(None) == framework.find_first_full_attention_index(None)


def test_registry_matches_the_framework_keys():
    assert set(package.ALL_MASK_ATTN_FUNCTIONS) == set(framework.ALL_MASK_ATTENTION_FUNCTIONS)
    assert set(package.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING) == set(
        framework.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING
    )
