# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned cache primitives match the Transformers 5.26 release."""

import torch
import transformers.cache_utils as framework

from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
from gptqmodel.models.ports.runtime import cache as package


def _tiny_config():
    return Qwen3Config(
        vocab=64, hidden_size=16, intermediate_size=32, layers_hidden=2,
        attention_heads=2, key_value_heads=1, head_dim=8, max_position_embeddings=16,
    )


def _layer_state(cache, layers=2):
    return {
        "length": cache.get_seq_length(),
        "keys": [cache.layers[i].keys.clone() for i in range(layers)],
        "values": [cache.layers[i].values.clone() for i in range(layers)],
    }


def test_public_surface_is_complete():
    missing = {name for name in dir(framework) if not name.startswith("_") and not hasattr(package, name)}
    assert not missing, f"package cache is missing: {sorted(missing)}"


@torch.no_grad()
def test_dynamic_cache_matches():
    torch.manual_seed(0)
    reference = framework.DynamicCache()
    candidate = package.DynamicCache()
    for _ in range(2):
        for layer in range(2):
            key = torch.randn(2, 1, 1, 8)
            value = torch.randn(2, 1, 1, 8)
            ref = reference.update(key, value, layer)
            cand = candidate.update(key, value, layer)
            torch.testing.assert_close(ref[0], cand[0])
            torch.testing.assert_close(ref[1], cand[1])
        assert reference.get_mask_sizes(1, 0) == candidate.get_mask_sizes(1, 0)

    ref_state, cand_state = _layer_state(reference), _layer_state(candidate)
    assert ref_state["length"] == cand_state["length"] == 2
    for ref, cand in zip(ref_state["keys"], cand_state["keys"]):
        torch.testing.assert_close(ref, cand)

    reference.crop(-1)
    candidate.crop(-1)
    assert reference.get_seq_length() == candidate.get_seq_length() == 1

    reference.batch_repeat_interleave(2)
    candidate.batch_repeat_interleave(2)
    torch.testing.assert_close(reference.layers[0].keys, candidate.layers[0].keys)
    assert reference.batch_size == candidate.batch_size

    indices = torch.tensor([0, 0, 1, 1])
    reference.batch_select_indices(indices)
    candidate.batch_select_indices(indices)
    torch.testing.assert_close(reference.layers[0].keys, candidate.layers[0].keys)


@torch.no_grad()
def test_static_cache_matches():
    torch.manual_seed(0)
    config = _tiny_config()
    reference = framework.StaticCache(config=config, max_cache_len=4)
    candidate = package.StaticCache(config=config, max_cache_len=4)
    reference.early_initialization(1, 2, 8, torch.float32, torch.device("cpu"))
    candidate.early_initialization(1, 2, 8, torch.float32, torch.device("cpu"))
    assert reference.get_seq_length() == candidate.get_seq_length()
    assert len(reference.layers) == len(candidate.layers)
    for ref, cand in zip(reference.layers, candidate.layers):
        assert ref.keys.shape == cand.keys.shape
        assert ref.values.shape == cand.values.shape
        assert ref.keys.dtype == cand.keys.dtype


@torch.no_grad()
def test_encoder_decoder_cache_matches():
    torch.manual_seed(0)
    self_keys = [torch.randn(1, 1, 1, 8) for _ in range(2)]
    self_values = [torch.randn(1, 1, 1, 8) for _ in range(2)]
    cross_keys = [torch.randn(1, 1, 2, 8) for _ in range(2)]
    cross_values = [torch.randn(1, 1, 2, 8) for _ in range(2)]
    reference = framework.EncoderDecoderCache(framework.DynamicCache(), framework.DynamicCache())
    candidate = package.EncoderDecoderCache(package.DynamicCache(), package.DynamicCache())
    for cache in (reference, candidate):
        for index in range(2):
            cache.self_attention_cache.update(self_keys[index], self_values[index], 0)
            cache.cross_attention_cache.update(cross_keys[index], cross_values[index], 0)
    assert reference.get_seq_length() == candidate.get_seq_length() == 2
    torch.testing.assert_close(
        reference.self_attention_cache.layers[0].keys, candidate.self_attention_cache.layers[0].keys
    )
    torch.testing.assert_close(
        reference.cross_attention_cache.layers[0].keys, candidate.cross_attention_cache.layers[0].keys
    )


def test_kv_sharing_dict_matches():
    reference = framework.KVSharingDict()
    candidate = package.KVSharingDict()
    tensor = torch.arange(4)
    reference[3] = (tensor,)
    candidate[3] = (tensor,)
    assert list(reference) == list(candidate)
    torch.testing.assert_close(reference[3][0], candidate[3][0])


def test_layer_types_from_config_matches():
    config = _tiny_config()
    ref_types, ref_kwargs = framework.get_layer_types_and_kwargs(config)
    cand_types, cand_kwargs = package.get_layer_types_and_kwargs(config)
    assert ref_types == cand_types
    assert ref_kwargs == cand_kwargs
