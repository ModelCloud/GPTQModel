# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Issue #10508: runtime-owned per-layer KV cache storage snapshots."""

from __future__ import annotations

import dataclasses
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import KVBitsConfig, SealKVConfig, TurboQuantConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.models.ports.runtime import (
    CacheLayerStorageSnapshot,
    CacheStorageSnapshot,
    DummyLayer,
    DynamicCache,
    DynamicCompressedLayer,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    LinearAttentionLayer,
    StaticLayer,
    snapshot_cache_storage,
)
from gptqmodel.models.ports.runtime.cache import Fp8QuantizedLayer, StaticCompressedLayer
from gptqmodel.utils.sealkv import SealKVLayer
from gptqmodel.utils.turboquant import TurboQuantLayer, make_kv_quant_cache
from scripts import calibrate_kv_cache as calibrate


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _llama_config(layer_types: list[str]) -> LlamaConfig:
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


def _dense_layer(keys=None, values=None) -> DynamicLayer:
    layer = DynamicLayer()
    layer.keys = keys
    layer.values = values
    layer.is_initialized = keys is not None or values is not None
    return layer


@pytest.mark.parametrize("device", _devices())
def test_snapshot_compact_dense_unpopulated_dummy_and_static_layers(device):
    dyn = DynamicLayer()
    key = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float16)
    val = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float16)
    dyn.update(key, val)

    empty_dyn = DynamicLayer()
    dummy = DummyLayer()

    static = StaticLayer(max_cache_len=16)
    static.update(key, val)

    cache = SimpleNamespace(layers=[dyn, empty_dyn, dummy, static])
    snap = snapshot_cache_storage(cache)

    dyn_bytes = dyn.keys.numel() * dyn.keys.element_size() + dyn.values.numel() * dyn.values.element_size()
    static_bytes = static.keys.numel() * static.keys.element_size() + static.values.numel() * static.values.element_size()

    assert isinstance(snap, CacheStorageSnapshot)
    assert isinstance(snap.slots, tuple)
    assert snap.slots == (
        CacheLayerStorageSnapshot(index=0, kind="dense_kv", dense_retained_bytes=dyn_bytes, dense_logical_bytes=dyn_bytes),
        CacheLayerStorageSnapshot(index=1, kind="dense_kv", dense_retained_bytes=0, dense_logical_bytes=0),
        CacheLayerStorageSnapshot(index=2, kind="dummy", dense_retained_bytes=0, dense_logical_bytes=0, packed_bytes=0),
        CacheLayerStorageSnapshot(index=3, kind="dense_kv", dense_retained_bytes=static_bytes, dense_logical_bytes=static_bytes),
    )
    assert snap.dense_retained_bytes == dyn_bytes + static_bytes
    assert snap.dense_logical_bytes == dyn_bytes + static_bytes
    assert snap.packed_bytes == 0
    assert snap.actual_bytes == dyn_bytes + static_bytes
    assert snap.logical_bytes == dyn_bytes + static_bytes
    assert snap.per_layer_actual_bytes == (dyn_bytes, 0, 0, static_bytes)
    assert snap.per_layer_logical_bytes == (dyn_bytes, 0, 0, static_bytes)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("window", [1, 2])
def test_snapshot_sliding_window_long_prefill_windows_1_and_2(device, window):
    key = torch.randn(1, 2, 4096, 64, device=device, dtype=torch.float16)
    val = torch.randn(1, 2, 4096, 64, device=device, dtype=torch.float16)
    layer = DynamicSlidingWindowLayer(window)
    layer.update(key, val)

    snap = snapshot_cache_storage(SimpleNamespace(layers=[layer]))
    [slot] = snap.slots

    assert slot.index == 0
    assert slot.kind == "dense_kv"
    assert slot.packed_bytes == 0
    if window == 1:
        assert slot.dense_logical_bytes == 0
        assert slot.dense_retained_bytes == 0
    else:
        assert slot.dense_logical_bytes == 512
        assert slot.dense_retained_bytes == 2_097_152
    assert snap.actual_bytes == slot.dense_retained_bytes
    assert snap.logical_bytes == slot.dense_logical_bytes


@pytest.mark.parametrize("device", _devices())
def test_snapshot_shared_offset_views_across_layers_and_kv(device):
    backing = torch.zeros(1, 2, 64, 16, device=device, dtype=torch.float16)
    backing_bytes = backing.untyped_storage().nbytes()

    k0 = backing[:, :, :8, :]
    v0 = backing[:, :, 8:16, :]
    k1 = backing[:, :, 16:32, :]
    v1 = backing[:, :, 32:48, :]

    cache = SimpleNamespace(layers=[_dense_layer(k0, v0), _dense_layer(k1, v1)])
    snap = snapshot_cache_storage(cache)

    slot0_logical = k0.numel() * k0.element_size() + v0.numel() * v0.element_size()
    slot1_logical = k1.numel() * k1.element_size() + v1.numel() * v1.element_size()

    assert snap.slots == (
        CacheLayerStorageSnapshot(index=0, kind="dense_kv", dense_retained_bytes=backing_bytes, dense_logical_bytes=slot0_logical),
        CacheLayerStorageSnapshot(index=1, kind="dense_kv", dense_retained_bytes=0, dense_logical_bytes=slot1_logical),
    )
    assert snap.dense_retained_bytes == backing_bytes
    assert snap.dense_logical_bytes == slot0_logical + slot1_logical
    assert snap.per_layer_dense_retained_bytes == (backing_bytes, 0)
    assert snap.per_layer_dense_logical_bytes == (slot0_logical, slot1_logical)


@pytest.mark.parametrize(
    ("policy", "packed_cls"),
    [
        pytest.param(TurboQuantConfig(key_bits=4, value_bits=4), TurboQuantLayer, id="turboquant"),
        pytest.param(SealKVConfig(bits=KVBitsConfig(4, 2)), SealKVLayer, id="sealkv"),
    ],
)
def test_snapshot_interleaved_dummy_and_packed_layers(policy, packed_cls):
    cache = make_kv_quant_cache(
        _llama_config(["dummy", "full_attention", "dummy", "full_attention"]),
        policy,
    )
    assert [type(layer) for layer in cache.layers] == [DummyLayer, packed_cls, DummyLayer, packed_cls]

    empty_snap = snapshot_cache_storage(cache)
    assert [slot.kind for slot in empty_snap.slots] == ["dummy", "packed_kv", "dummy", "packed_kv"]
    assert empty_snap.actual_bytes == 0
    assert empty_snap.logical_bytes == 0
    assert empty_snap.packed_bytes == 0
    assert cache.storage_bytes() == 0

    gen = torch.Generator().manual_seed(10508)
    keys = torch.randn((1, 2, 5, 32), generator=gen, dtype=torch.float32)
    vals = torch.randn((1, 2, 5, 32), generator=gen, dtype=torch.float32)
    cache.update(keys, vals, 1)
    cache.update(keys, vals, 3)

    snap = snapshot_cache_storage(cache)
    expected = (0, cache.layers[1].storage_bytes(), 0, cache.layers[3].storage_bytes())
    assert expected[1] > 0 and expected[3] > 0
    assert [slot.index for slot in snap.slots] == [0, 1, 2, 3]
    assert [slot.kind for slot in snap.slots] == ["dummy", "packed_kv", "dummy", "packed_kv"]
    assert snap.dense_retained_bytes == 0
    assert snap.dense_logical_bytes == 0
    assert snap.packed_bytes == sum(expected) == cache.storage_bytes()
    assert snap.actual_bytes == sum(expected)
    assert snap.logical_bytes == sum(expected)
    assert snap.per_layer_packed_bytes == expected
    assert snap.per_layer_actual_bytes == expected
    assert snap.per_layer_logical_bytes == expected

    # Shared codebook bytes remain excluded from packed_bytes.
    state_bytes = sum(
        value.numel() * value.element_size()
        for value in vars(cache._state).values()
        if isinstance(value, torch.Tensor)
    )
    assert snap.packed_bytes == cache.layers[1].storage_bytes() + cache.layers[3].storage_bytes()
    assert state_bytes >= 0


def test_snapshot_is_immutable_and_holds_no_cache_or_tensor_refs():
    cache = DynamicCache()
    key = torch.randn(1, 2, 4, 8, dtype=torch.float16)
    val = torch.randn(1, 2, 4, 8, dtype=torch.float16)
    cache.update(key, val, 0)

    cache_ref = weakref.ref(cache)
    layer_ref = weakref.ref(cache.layers[0])
    key_ref = weakref.ref(cache.layers[0].keys)
    val_ref = weakref.ref(cache.layers[0].values)

    snap = snapshot_cache_storage(cache)
    expected_bytes = key.numel() * key.element_size() + val.numel() * val.element_size()

    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.slots = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.slots[0].dense_retained_bytes = 0

    del cache, key, val
    gc.collect()

    assert cache_ref() is None
    assert layer_ref() is None
    assert key_ref() is None
    assert val_ref() is None
    assert snap.dense_retained_bytes == expected_bytes


def test_snapshot_rejects_unsupported_cache_layer_representations():
    class _DynamicSub(DynamicLayer):
        pass

    class _TurboSub(TurboQuantLayer):
        pass

    unsupported_slots = [
        LinearAttentionLayer(),
        DynamicCompressedLayer(),
        StaticCompressedLayer(max_cache_len=8),
        Fp8QuantizedLayer(),
        SimpleNamespace(keys=None, values=None),
        _DynamicSub(),
        object.__new__(_TurboSub),
        None,
    ]
    for slot in unsupported_slots:
        with pytest.raises(TypeError, match="Unsupported cache layer representation"):
            snapshot_cache_storage(SimpleNamespace(layers=[slot]))

    with pytest.raises(TypeError, match="iterable `\\.layers`"):
        snapshot_cache_storage(object())


@pytest.mark.parametrize("policy_name", ["dense", "turbo_k4v4", "sealkv_k4v2"])
@pytest.mark.parametrize("distinct_output_cache", [False, True], ids=["inplace", "distinct"])
def test_measure_model_releases_passed_and_returned_caches_before_next_forward(
    monkeypatch, policy_name, distinct_output_cache
):
    config = _llama_config(["full_attention", "full_attention"])
    model = LlamaForCausalLM(config).to(device="cpu", dtype=torch.float32).eval()
    passed_refs: list[weakref.ref] = []
    returned_refs: list[weakref.ref] = []
    live_during_forward: list[tuple[list[bool], list[bool]]] = []

    class _DistinctModel:
        def __init__(self):
            self.config = model.config

        def __call__(self, *args, cache=None, use_cache=False, **kwargs):
            if cache is not None:
                live_during_forward.append(
                    (
                        [ref() is not None for ref in passed_refs],
                        [ref() is not None for ref in returned_refs],
                    )
                )
            if cache is not None and distinct_output_cache:
                fresh = real_make_cache(config, calibrate._policy(policy_name))
                returned_refs.append(weakref.ref(fresh))
                output = model(*args, cache=fresh, use_cache=use_cache, **kwargs)
                return SimpleNamespace(logits=output.logits, cache=fresh)
            return model(*args, cache=cache, use_cache=use_cache, **kwargs)

    budget = SimpleNamespace(kv_cache=None, weights_bytes=0, max_context_tokens=lambda: None)
    stub = SimpleNamespace(model=_DistinctModel(), budget=lambda: budget, kv_quant=None)
    monkeypatch.setattr(calibrate, "GPTQModel", SimpleNamespace(load=lambda *args, **kwargs: stub))

    real_make_cache = calibrate.make_kv_quant_cache

    def recording_make_cache(*args, **kwargs):
        cache = real_make_cache(*args, **kwargs)
        passed_refs.append(weakref.ref(cache))
        return cache

    monkeypatch.setattr(calibrate, "make_kv_quant_cache", recording_make_cache)

    rows = calibrate._measure_model(Path("tiny"), policy_name, [16, 8], device="cpu", dtype=torch.float32)

    assert len(rows) == 2
    assert len(passed_refs) == 2
    if distinct_output_cache:
        assert len(returned_refs) == 2
        assert live_during_forward == [([True], []), ([False, True], [False])]
    else:
        assert live_during_forward == [([True], []), ([False, True], [])]

    expected_keys = {
        "model",
        "model_path",
        "dtype",
        "policy",
        "tokens",
        "actual_cache_bytes",
        "actual_cache_per_token",
        "logical_cache_bytes",
        "dense_estimate_bytes",
        "actual_vs_dense_estimate",
        "logical_vs_dense_estimate",
        "turboquant_predicted_bytes",
        "policy_prediction_error_bytes",
        "per_layer_actual",
        "per_layer_logical",
        "per_layer_dense_estimate",
        "per_layer_max_abs_delta",
        "per_layer_logical_max_abs_delta",
        "weights_bytes",
        "device_free_bytes_after_forward",
        "forward_allocated_delta_bytes",
        "forward_free_delta_bytes",
        "budget_policy_repr",
        "budget_max_context_tokens",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert row["actual_cache_bytes"] == sum(row["per_layer_actual"])
        assert row["logical_cache_bytes"] == sum(row["per_layer_logical"])
        assert row["actual_cache_bytes"] > 0
        assert row["forward_allocated_delta_bytes"] is None
        assert row["forward_free_delta_bytes"] is None

    gc.collect()
    assert [ref() for ref in passed_refs] == [None, None]
    assert [ref() for ref in returned_refs] == [None] * len(returned_refs)
