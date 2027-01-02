# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the package-owned paged-attention cache."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers.generation.continuous_batching.cache import (
    PagedAttentionCache as FrameworkPagedAttentionCache,
)

from gptqmodel.models.ports.runtime import masking
from gptqmodel.models.ports.runtime.generation_config import ContinuousBatchingConfig
from gptqmodel.models.ports.runtime.paged_attention_cache import (
    FULL_ATTN,
    SLIDING_ATTN,
    DistributedHelper,
    PagedAttnCache,
    RequestState,
)
from gptqmodel_torch.kv_policy import BatchConfig, KVCacheConfig


def _config(
    *,
    layer_types=("full_attention",),
    num_key_value_heads=1,
    num_attention_heads=2,
    head_dim=4,
    hidden_size=8,
    vocab_size=32,
    sliding_window=None,
    kv_lora_rank=None,
):
    return SimpleNamespace(
        num_hidden_layers=len(layer_types),
        layer_types=list(layer_types),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        sliding_window=sliding_window,
        kv_lora_rank=kv_lora_rank,
        resolved_attn="eager",
    )


def _cb_config(**overrides):
    values = {
        "tokens_per_page": 4,
        "num_blocks": 4,
        "max_batch_tokens": 8,
        "max_memory_percent": 0.9,
        "max_blocks_per_request": 4,
        "allow_block_sharing": True,
        "use_async_batching": False,
        "return_logprobs": False,
    }
    values.update(overrides)
    values["kv"] = KVCacheConfig(backend="paged", tokens_per_page=values.pop("tokens_per_page"))
    values["batching"] = BatchConfig(batch=None, max_batch_tokens=values.pop("max_batch_tokens"))
    return ContinuousBatchingConfig(**values)


def _cache(config=None, cb_config=None, dtype=torch.float32):
    config = config or _config()
    cb_config = cb_config or _cb_config()
    return PagedAttnCache(config, cb_config, "cpu", DistributedHelper(None, None), dtype=dtype)


@pytest.mark.parametrize("parent", [
    "model.layers.*.self_attn", "layers.*.attn", "h.*.attn", "layers.*.global_attn", "layers.*.mixer",
])
@pytest.mark.parametrize(("names", "style", "expected"), [
    (("k", "v"), "colwise", 2),
    (("fused_qkv",), "colwise", 2),
    (("k_proj", "v_proj"), "colwise", 2),
    (("k",), "colwise", 4),
    (("k", "v"), "colwise_gather_output", 4),
    (("fused_qkv",), "colwise_gather_output", 4),
])
def test_paged_cache_per_rank_kv_heads(monkeypatch, parent, names, style, expected):
    plan = {f"{parent}.{name}": style for name in names}
    helper = DistributedHelper(None, None, tp_plan=plan)
    helper.tp_size = 2
    monkeypatch.setattr(helper, "tp_all_reduce_min", lambda value: value)
    config = _config(num_key_value_heads=4, num_attention_heads=8, hidden_size=32)
    cache = PagedAttnCache(config, _cb_config(), "cpu", helper, dtype=torch.float32)
    allocator = cache.cache_allocators[FULL_ATTN]
    assert allocator.kv_heads == expected
    assert allocator.cache_tensor.shape[-2:] == (expected, config.head_dim)


def test_construction_builds_allocators_pool_and_cache_tensor():
    config = _config(layer_types=("full_attention", "full_attention"))
    cache = _cache(config)

    assert list(cache.cache_allocators) == [FULL_ATTN]
    allocator = cache.cache_allocators[FULL_ATTN]
    assert allocator.kv_heads == config.num_key_value_heads
    assert cache.layer_to_allocator == {0: allocator, 1: allocator}
    assert cache.max_batch_tokens == 8
    assert cache.num_sectors == 4
    assert cache.num_blocks == 4
    assert cache.cache_tensor.dtype == torch.uint8
    assert cache.cache_tensor.numel() == (cache.num_sectors + 2) * cache.bytes_per_sector
    assert cache.pool.num_free_sectors == 4
    assert cache.allow_block_sharing is True
    assert cache.use_prefix_sharing is True
    assert cache.read_cache_limit is None
    assert cache.max_decode_fast_path_length == 16


def test_full_attention_allocator_and_update_round_trip():
    cache = _cache()
    allocator = cache.cache_allocators[FULL_ATTN]
    state = RequestState(request_id="req", initial_tokens=[1, 2, 3], position_offset=3)

    assert cache.can_store_request_tokens(state, 1)
    assert len(allocator.block_table["req"]) == 1
    assert allocator.get_seqlen_k(past_length=3, query_length=1) == 4

    read_index = [[]]
    write_index = [[]]
    cache.extend_read_and_write_indices("req", past_length=3, query_length=1, read_index=read_index, write_index=write_index)
    assert len(read_index[0]) == 4
    assert len(write_index[0]) == 1

    keys = torch.full((1, 1, 1, 4), 3.0)
    values = torch.full((1, 1, 1, 4), 7.0)
    kwargs = {
        "cu_seq_lens_k": {FULL_ATTN: torch.tensor([0, 4])},
        "max_length_k": {FULL_ATTN: 4},
        "read_index": [torch.tensor(read_index[0], dtype=torch.long)],
        "write_index": [torch.tensor(write_index[0], dtype=torch.long)],
    }
    out_keys, out_values = cache.update(keys, values, layer_idx=0, kwargs=kwargs)

    assert out_keys.shape == (1, 1, 4, 4)
    assert out_values.shape == (1, 1, 4, 4)
    assert torch.equal(out_keys[0, 0, :3], torch.zeros(3, 4))
    assert torch.equal(out_keys[0, 0, 3], torch.full((4,), 3.0))
    assert torch.equal(out_values[0, 0, 3], torch.full((4,), 7.0))
    assert kwargs["cu_seq_lens_k"].dtype == torch.int32
    assert kwargs["max_length_k"] == 4


def test_update_write_only_path_returns_new_states():
    cache = _cache()
    state = RequestState(request_id="req", initial_tokens=[1, 2, 3], position_offset=3)
    assert cache.can_store_request_tokens(state, 1)
    write_index = [[]]
    cache.extend_read_and_write_indices("req", past_length=3, query_length=1, read_index=None, write_index=write_index)

    keys = torch.arange(4, dtype=torch.float32).view(1, 1, 1, 4)
    values = keys + 10
    kwargs = {
        "cu_seq_lens_k": {FULL_ATTN: torch.tensor([0, 4])},
        "max_length_k": {FULL_ATTN: 4},
        "read_index": [torch.empty(0, dtype=torch.long)],
        "write_index": [torch.tensor(write_index[0], dtype=torch.long)],
    }
    out_keys, out_values = cache.update(keys, values, layer_idx=0, kwargs=kwargs)

    assert out_keys.shape == keys.shape
    assert out_values.shape == values.shape
    assert torch.equal(out_keys, keys)
    assert torch.equal(out_values, values)


def test_sliding_attention_allocator_and_prefix_sharing_disabled():
    config = _config(layer_types=("sliding_attention",), sliding_window=3)
    cache = _cache(config, _cb_config(tokens_per_page=2, num_blocks=2))

    allocator = cache.cache_allocators[SLIDING_ATTN]
    assert allocator.get_seqlen_k(past_length=5, query_length=1) == 3
    assert cache.read_cache_limit == 3
    assert cache.max_decode_fast_path_length == 0
    assert cache.use_prefix_sharing is False


def test_free_blocks_and_reset_restore_capacity():
    cache = _cache()
    state = RequestState(request_id="req", initial_tokens=[1, 2, 3], position_offset=3)
    assert cache.can_store_request_tokens(state, 1)
    assert cache.compute_free_capacity() < 1.0

    cache.free_blocks("req")
    assert cache.compute_free_capacity() == 1.0

    assert cache.can_store_request_tokens(state, 1)
    cache.reset()
    assert cache.compute_free_capacity() == 1.0
    assert cache.pool.num_free_sectors == cache.num_sectors


def test_paged_cache_has_native_identity():
    framework_cache = object.__new__(FrameworkPagedAttentionCache)
    package_cache = _cache()

    assert isinstance(package_cache, PagedAttnCache)
    assert not issubclass(FrameworkPagedAttentionCache, PagedAttnCache)
    assert not isinstance(framework_cache, PagedAttnCache)
    assert not isinstance(package_cache, FrameworkPagedAttentionCache)


def test_paged_attention_cache_module_does_not_import_transformers():
    path = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel"
        / "models"
        / "ports"
        / "runtime"
        / "paged_attention_cache.py"
    )
    tree = ast.parse(path.read_text())
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    assert not [name for name in imports if name == "transformers" or name.startswith("transformers.")]


def test_masking_accepts_package_paged_cache():
    cache = _cache()
    config = SimpleNamespace(resolved_attn="eager", layer_types=None, is_causal=True)
    embeds = torch.randn(1, 2, 8)

    assert masking.create_causal_mask(config, embeds, None, cache) is None


def test_paged_allocation_uses_explicit_window_instead_of_global_default():
    from gptqmodel.models.ports.runtime.cache import LayerCacheTraits

    config = _config(sliding_window=64)
    config.layer_cache_traits = (LayerCacheTraits(storage=SLIDING_ATTN, window=3),)
    cache = _cache(config, _cb_config(tokens_per_page=2, num_blocks=2))
    assert cache.read_cache_limit == 3
    assert cache.cache_allocators[SLIDING_ATTN].get_seqlen_k(past_length=8, query_length=1) == 3
