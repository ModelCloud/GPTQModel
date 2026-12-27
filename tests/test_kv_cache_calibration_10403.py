# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""KV calibration per-layer accounting must include dummy cache slots as zero."""

import pytest
import torch

from gptqmodel import KVBitsConfig, SealKVConfig, TurboQuantConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
from gptqmodel.models.ports.runtime import DummyLayer
from gptqmodel.utils.sealkv import SealKVLayer
from gptqmodel.utils.turboquant import TurboQuantLayer, make_kv_quant_cache
from scripts import calibrate_kv_cache as calibrate


def _config(layer_types):
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=1024,
    )
    config.layer_types = list(layer_types)
    return config


_POLICIES = [
    pytest.param(TurboQuantConfig(key_bits=4, value_bits=4), TurboQuantLayer, id="turboquant"),
    pytest.param(SealKVConfig(bits=KVBitsConfig(4, 2)), SealKVLayer, id="sealkv"),
]


@pytest.mark.parametrize("policy, packed_layer_cls", _POLICIES)
def test_quant_bytes_counts_empty_dummy_slots_as_zero(policy, packed_layer_cls):
    cache = make_kv_quant_cache(_config(["full_attention", "dummy"]), policy)

    assert [type(layer) for layer in cache.layers] == [packed_layer_cls, DummyLayer]
    assert calibrate._quant_bytes(cache) == (0, [0, 0])
    assert cache.storage_bytes() == 0


@pytest.mark.parametrize("policy, packed_layer_cls", _POLICIES)
def test_quant_bytes_retains_dummy_indices_and_matches_cache_total(policy, packed_layer_cls):
    cache = make_kv_quant_cache(_config(["dummy", "full_attention", "dummy", "full_attention"]), policy)
    assert [type(layer) for layer in cache.layers] == [
        DummyLayer,
        packed_layer_cls,
        DummyLayer,
        packed_layer_cls,
    ]

    generator = torch.Generator().manual_seed(7)
    keys = torch.randn((1, 2, 5, 32), generator=generator, dtype=torch.float32)
    values = torch.randn((1, 2, 5, 32), generator=generator, dtype=torch.float32)
    for layer_idx in (1, 3):
        cache.update(keys, values, layer_idx)

    total, per_layer = calibrate._quant_bytes(cache)

    expected = [0, cache.layers[1].storage_bytes(), 0, cache.layers[3].storage_bytes()]
    assert per_layer == expected
    assert per_layer[1] > 0 and per_layer[3] > 0
    assert total == sum(expected) == cache.storage_bytes()
    assert [type(layer) for layer in cache.layers] == [
        DummyLayer,
        packed_layer_cls,
        DummyLayer,
        packed_layer_cls,
    ]


def test_quant_bytes_without_dummy_layers_is_unchanged():
    cache = make_kv_quant_cache(
        _config(["full_attention", "full_attention"]),
        TurboQuantConfig(key_bits=4, value_bits=4),
    )
    generator = torch.Generator().manual_seed(11)
    keys = torch.randn((1, 2, 3, 32), generator=generator, dtype=torch.float32)
    values = torch.randn((1, 2, 3, 32), generator=generator, dtype=torch.float32)
    cache.update(keys, values, 0)
    cache.update(keys, values, 1)

    total, per_layer = calibrate._quant_bytes(cache)
    assert per_layer == [layer.storage_bytes() for layer in cache.layers]
    assert total == cache.storage_bytes() == sum(per_layer)
