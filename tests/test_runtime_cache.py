# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned KV caches match reference numerics and keep native type identity."""

from types import SimpleNamespace

import pytest
import torch
import transformers.cache_utils as framework
from transformers import PreTrainedConfig

from gptqmodel.models.ports.runtime import (
    cache,
    cache_layer_kind,
    cache_layers_restorable,
    is_exact_cache_class,
)
from gptqmodel.models.ports.runtime.attention import resolve_attn
from gptqmodel.models.ports.runtime.masking import create_sliding_window_causal_mask


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ),
]


def _expected_tail(tensor: torch.Tensor, count: int) -> torch.Tensor:
    return tensor[..., -count:, :] if count > 0 else tensor[..., :0, :]


_EXPECTED_LAYER_KINDS = {
    "DynamicLayer": "dynamic",
    "DynamicSlidingWindowLayer": "dynamic_sliding_window",
    "DynamicCompressedLayer": "dynamic_compressed",
    "DynamicSlidingWindowCompressedLayer": "dynamic_sliding_window_compressed",
    "StaticLayer": "static",
    "StaticSlidingWindowLayer": "static_sliding_window",
    "StaticCompressedLayer": "static_compressed",
    "StaticSlidingWindowCompressedLayer": "static_sliding_window_compressed",
    "QuantoQuantizedLayer": "quanto_quantized",
    "HQQQuantizedLayer": "hqq_quantized",
    "Fp8QuantizedLayer": "fp8_quantized",
    "LinearAttnLayer": "linear_attention",
    "LinearAttnAndFullAttnLayer": "linear_attention_and_full_attention",
    "LinearAttnAndSlidingWindowAttnLayer": "linear_attention_and_sliding_window_attention",
    "LinearAttnAndStaticFullAttnLayer": "linear_attention_and_static_full_attention",
    "LinearAttnAndStaticSlidingWindowAttnLayer": "linear_attention_and_static_sliding_window_attention",
    "DummyLayer": "dummy",
}


def test_package_cache_classes_are_owned_and_reject_framework_instances():
    for name in cache.__all__:
        value = getattr(cache, name)
        if name in {"CacheLayerStorageSnapshot", "CacheStorageSnapshot", "snapshot_cache_storage"}:
            assert value.__module__ == cache.__name__
            continue
        framework_value = getattr(framework, name.replace("Attn", "Attention"))
        if not isinstance(value, type):
            assert value == framework_value
            continue
        assert value is not framework_value, name
        assert not issubclass(framework_value, value), name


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
    assert not isinstance(ours, framework.Cache)
    assert not isinstance(theirs, cache.Cache)


def test_custom_cache_subclasses_retain_native_identity():
    class CustomDynamicCache(cache.DynamicCache):
        pass

    class CustomCache(cache.Cache):
        pass

    dynamic = CustomDynamicCache()
    assert not isinstance(dynamic, framework.Cache)
    assert not isinstance(dynamic, framework.DynamicCache)

    plain = CustomCache(layers=[])
    assert not isinstance(plain, framework.Cache)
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


def test_encoder_decoder_cache_wraps_package_caches():
    encoder = cache.DynamicCache()
    decoder = cache.DynamicCache()
    wrapped = cache.EncoderDecoderCache(encoder, decoder)
    assert not isinstance(wrapped, framework.EncoderDecoderCache)
    assert isinstance(wrapped, cache.EncoderDecoderCache)
    assert wrapped.self_attention_cache is encoder
    assert wrapped.cross_attention_cache is decoder


@pytest.mark.parametrize("window", [1, 2, 128])
@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_sliding_window_update_matches_mask_length(window, device):
    torch.manual_seed(0)
    prefill_length = 4096
    head_dim = 8
    retained = window - 1
    layer = cache.DynamicSlidingWindowLayer(window)
    prefill = torch.randn(1, 2, prefill_length, head_dim, dtype=torch.float16, device=device)

    keys, values = layer.update(prefill, prefill)
    assert keys.shape[-2] == prefill_length
    assert values.shape[-2] == prefill_length
    torch.testing.assert_close(keys, prefill, rtol=0, atol=0)
    torch.testing.assert_close(values, prefill, rtol=0, atol=0)
    assert layer.keys.shape[-2] == retained
    assert layer.values.shape[-2] == retained
    if retained == 0:
        assert layer.keys.untyped_storage().nbytes() == 0
        assert layer.values.untyped_storage().nbytes() == 0

    past = _expected_tail(prefill, retained)
    for step in range(4):
        expected_kv_length, expected_kv_offset = layer.get_mask_sizes(1)
        assert expected_kv_length == window
        assert expected_kv_offset == prefill_length + step - window + 1

        new = torch.randn(1, 2, 1, head_dim, dtype=torch.float16, device=device)
        expected_returned = torch.cat([past, new], dim=-2)
        keys, values = layer.update(new, new)
        assert keys.shape[-2] == expected_kv_length
        assert values.shape[-2] == expected_kv_length
        torch.testing.assert_close(keys, expected_returned, rtol=0, atol=0)
        torch.testing.assert_close(values, expected_returned, rtol=0, atol=0)
        assert layer.keys.shape[-2] == retained
        assert layer.values.shape[-2] == retained
        if retained == 0:
            assert layer.keys.untyped_storage().nbytes() == 0
            assert layer.values.untyped_storage().nbytes() == 0
        past = _expected_tail(expected_returned, retained)


@pytest.mark.parametrize("window", [1, 2, 128])
@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_sliding_window_record_past_crop_matches_mask_length(window, device):
    torch.manual_seed(1)
    head_dim = 8
    retained = window - 1
    prefill_length = max(window + 4, 16)
    layer = cache.DynamicSlidingWindowLayer(window)
    layer.activate_past_recording()
    prefill = torch.randn(1, 2, prefill_length, head_dim, dtype=torch.float16, device=device)

    keys, values = layer.update(prefill, prefill)
    assert keys.shape[-2] == prefill_length
    assert values.shape[-2] == prefill_length
    assert layer.keys.shape[-2] == prefill_length

    speculative = torch.randn(1, 2, 3, head_dim, dtype=torch.float16, device=device)
    full_before_crop = torch.cat([prefill, speculative], dim=-2)
    keys, values = layer.update(speculative, speculative)
    assert keys.shape[-2] == layer.get_mask_sizes(3)[0] == window + 2
    torch.testing.assert_close(keys, _expected_tail(full_before_crop, window + 2), rtol=0, atol=0)
    torch.testing.assert_close(values, _expected_tail(full_before_crop, window + 2), rtol=0, atol=0)
    assert layer.keys.shape[-2] == full_before_crop.shape[-2]

    layer.crop(-2)
    expected_after_rollback = full_before_crop[..., :-2, :]
    assert layer.get_seq_length() == prefill_length + 1
    assert layer.keys.shape[-2] == retained
    assert layer.values.shape[-2] == retained
    torch.testing.assert_close(layer.keys, _expected_tail(expected_after_rollback, retained), rtol=0, atol=0)
    torch.testing.assert_close(layer.values, _expected_tail(expected_after_rollback, retained), rtol=0, atol=0)
    if retained == 0:
        assert layer.keys.untyped_storage().nbytes() == 0
        assert layer.values.untyped_storage().nbytes() == 0

    expected_kv_length, expected_kv_offset = layer.get_mask_sizes(1)
    assert expected_kv_length == window
    assert expected_kv_offset == prefill_length - window + 2
    new = torch.randn(1, 2, 1, head_dim, dtype=torch.float16, device=device)
    full_after_new = torch.cat([expected_after_rollback, new], dim=-2)
    keys, values = layer.update(new, new)
    assert keys.shape[-2] == expected_kv_length
    torch.testing.assert_close(keys, _expected_tail(full_after_new, window), rtol=0, atol=0)
    torch.testing.assert_close(values, _expected_tail(full_after_new, window), rtol=0, atol=0)

    cumulative = layer.get_seq_length()
    layer.crop(0)
    assert layer.get_seq_length() == cumulative
    assert layer.keys.shape[-2] == retained
    assert layer.values.shape[-2] == retained
    if retained == 0:
        assert layer.keys.untyped_storage().nbytes() == 0
        assert layer.values.untyped_storage().nbytes() == 0
    assert layer.get_mask_sizes(1)[0] == window
    final = torch.randn(1, 2, 1, head_dim, dtype=torch.float16, device=device)
    keys, values = layer.update(final, final)
    assert keys.shape[-2] == window


@pytest.mark.parametrize("window", [1, 2, 128])
@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_sliding_window_decode_mask_matches_update(window, device):
    config = SimpleNamespace(
        attention_plan=resolve_attn("eager"),
        sliding_window=window,
        layer_types=["sliding_attention"],
        per_layer_config=[SimpleNamespace(sliding_window=window)],
        num_hidden_layers=1,
    )
    config.get_text_config = lambda decoder=True: config
    dynamic = cache.DynamicCache(config=config)
    prefill = torch.randn(1, 2, 8, 4, dtype=torch.float16, device=device)
    dynamic.update(prefill, prefill, 0)
    assert dynamic.layers[0].keys.shape[-2] == min(8, window - 1)

    embed = torch.zeros(1, 2, 8, dtype=torch.float16, device=device)
    mask = create_sliding_window_causal_mask(config, embed, None, dynamic, layer_idx=0)
    assert mask is not None
    kv_length, _ = dynamic.get_mask_sizes(2, 0)
    assert mask.shape[-2:] == (2, kv_length)
    if window == 1:
        assert torch.equal(mask[..., 0, 0], torch.zeros_like(mask[..., 0, 0]))
        assert mask[..., 0, 1].lt(0).all()
        assert mask[..., 1, 0].lt(0).all()
        assert torch.equal(mask[..., 1, 1], torch.zeros_like(mask[..., 1, 1]))

    new = torch.randn(1, 2, 2, 4, dtype=torch.float16, device=device)
    keys, values = dynamic.update(new, new, 0)
    assert keys.shape[-2] == mask.shape[-1]
    assert values.shape[-2] == mask.shape[-1]
    if window == 1:
        torch.testing.assert_close(keys, new, rtol=0, atol=0)
        torch.testing.assert_close(values, new, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_sliding_window_compressed_layer_retains_zero_tokens(device):
    prefill = torch.randn(1, 2, 5, 4, dtype=torch.float16, device=device)
    layer = cache.DynamicSlidingWindowCompressedLayer(sliding_window=1)
    keys, values = layer.update(prefill, prefill)
    assert keys.shape[-2] == 5
    assert layer.keys.shape[-2] == 0
    assert layer.values.shape[-2] == 0
    assert layer.keys.untyped_storage().nbytes() == 0
    assert layer.values.untyped_storage().nbytes() == 0
    assert layer.get_mask_sizes(1) == (1, 5)

    layer = cache.DynamicSlidingWindowCompressedLayer(sliding_window=1)
    layer.activate_past_recording()
    new = torch.randn(1, 2, 1, 4, dtype=torch.float16, device=device)
    keys, values = layer.update(prefill, prefill)
    assert keys.shape[-2] == 5
    assert layer.keys.shape[-2] == 5
    keys, values = layer.update(new, new)
    assert keys.shape[-2] == 1
    assert layer.keys.shape[-2] == 6
    layer.crop(0)
    assert layer.keys.shape[-2] == 0
    assert layer.values.shape[-2] == 0
    assert layer.keys.untyped_storage().nbytes() == 0
    assert layer.get_seq_length() == 6
    assert layer.get_mask_sizes(1) == (1, 6)
    keys, values = layer.update(new, new)
    assert keys.shape[-2] == 1
    layer.crop(-1)
    assert layer.keys.shape[-2] == 0
    assert layer.get_seq_length() == 6


def test_cache_layer_kind_only_matches_native_classes():
    for name, kind in _EXPECTED_LAYER_KINDS.items():
        package_cls = getattr(cache, name)
        framework_cls = getattr(framework, name.replace("Attn", "Attention"))
        assert cache_layer_kind(package_cls) == kind, name
        assert cache_layer_kind(framework_cls) is None, name


@pytest.mark.parametrize("plan", [
    {"layers.*.self_attn.k": "colwise", "layers.*.global_attn.v": "colwise"},
    {"layers.*.attn.k": "colwise", "layers.*.attn.v": "colwise_gather_output"},
    {"layers.*.mlp.k": "colwise", "layers.*.mlp.v": "colwise"},
])
def test_cache_requires_matching_kv_projections(plan):
    from gptqmodel.models.ports.runtime.distributed_parallel import get_kv_heads_per_rank

    assert get_kv_heads_per_rank(plan, [4, 8], 2) == [4, 8]


@pytest.mark.parametrize("projections", [("k", "v"), ("fused_qkv",)])
def test_static_cache_per_layer_kv_heads(projections):
    from gptqmodel.models.ports.runtime.distributed_parallel import get_kv_heads_per_rank

    layers = [cache.StaticLayer(max_cache_len=5) for _ in range(2)]
    storage = cache.Cache(layers=layers)
    plan = {f"layers.*.self_attn.{projection}": "colwise" for projection in projections}
    counts = get_kv_heads_per_rank(tp_plan=plan, kv_heads=[4, 8], tp_size=2)
    assert get_kv_heads_per_rank(plan, 3, 2) is None
    assert get_kv_heads_per_rank(dict.fromkeys(plan, "colwise_gather_output"), 4, 2) == 4
    args = {"batch_size": 1, "kv_heads": counts, "dtype": torch.float32, "device": torch.device("cpu")}
    with pytest.raises(ValueError, match="head_dim.*length 1"):
        storage.early_initialization(head_dim=[8], **args)
    storage.early_initialization(head_dim=[8, 16], **args)
    assert [layer.kv_heads for layer in layers] == [2, 4]
    assert [layer.keys.shape for layer in layers] == [(1, 2, 5, 8), (1, 4, 5, 16)]


def test_static_cache_distinct_head_dims():
    layer = cache.StaticLayer(max_cache_len=5)
    layer.lazy_initialization(torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 4))
    assert (layer.key_head_dim, layer.value_head_dim) == (8, 4)
    assert layer.keys.shape == (1, 2, 5, 8)
    assert layer.values.shape == (1, 2, 5, 4)


def test_cache_layer_kind_accepts_instances_and_rejects_subclasses():
    assert cache_layer_kind(cache.DynamicLayer()) == "dynamic"
    assert cache_layer_kind(framework.DynamicLayer()) is None
    assert cache_layer_kind(cache.StaticLayer(max_cache_len=4)) == "static"
    assert cache_layer_kind(framework.StaticLayer(max_cache_len=4)) is None

    class PackageDynamicSubclass(cache.DynamicLayer):
        pass

    class FrameworkDynamicSubclass(framework.DynamicLayer):
        pass

    spoof = type("DynamicLayer", (), {"__module__": "transformers.cache_utils"})
    assert cache_layer_kind(PackageDynamicSubclass) is None
    assert cache_layer_kind(PackageDynamicSubclass()) is None
    assert cache_layer_kind(FrameworkDynamicSubclass) is None
    assert cache_layer_kind(FrameworkDynamicSubclass()) is None
    assert cache_layer_kind(spoof) is None
    assert cache_layer_kind(object) is None


def test_is_exact_cache_class_matches_only_native_classes():
    class PackageDynamicCacheSubclass(cache.DynamicCache):
        pass

    class FrameworkDynamicCacheSubclass(framework.DynamicCache):
        pass

    for cls in (cache.DynamicCache, cache.StaticCache):
        assert is_exact_cache_class(cls, cls)
    assert is_exact_cache_class(cache.DynamicCache(), cache.DynamicCache)
    assert not is_exact_cache_class(framework.DynamicCache(), cache.DynamicCache)
    assert not is_exact_cache_class(framework.StaticCache, cache.StaticCache)
    assert not is_exact_cache_class(PackageDynamicCacheSubclass, cache.DynamicCache)
    assert not is_exact_cache_class(PackageDynamicCacheSubclass(), cache.DynamicCache)
    assert not is_exact_cache_class(FrameworkDynamicCacheSubclass, cache.DynamicCache)
    assert not is_exact_cache_class(FrameworkDynamicCacheSubclass(), cache.DynamicCache)


def test_cache_layers_restorable_checks_factory_and_live_layers():
    dynamic = cache.DynamicCache()
    assert cache_layers_restorable(dynamic, frozenset({"dynamic"}))
    assert not cache_layers_restorable(dynamic, frozenset({"static"}))

    class CustomDynamicLayer(cache.DynamicLayer):
        pass

    custom_factory = cache.DynamicCache()
    custom_factory.layer_class_to_replicate = CustomDynamicLayer
    assert not cache_layers_restorable(custom_factory, frozenset({"dynamic"}))

    sliding = cache.DynamicCache()
    sliding.layer_class_to_replicate = cache.DynamicSlidingWindowLayer
    assert not cache_layers_restorable(sliding, frozenset({"dynamic"}))

    framework_dynamic = framework.DynamicCache()
    assert not cache_layers_restorable(framework_dynamic, frozenset({"dynamic"}))
    framework_dynamic.layer_class_to_replicate = framework.DynamicSlidingWindowLayer
    assert not cache_layers_restorable(framework_dynamic, frozenset({"dynamic"}))


@pytest.mark.parametrize("device", _DEVICES)
def test_fp8_batch_expansion_and_selection_preserve_history(device):
    layer = cache.Fp8QuantizedLayer()
    keys = torch.tensor([1., -1.], device=device).reshape(2, 1, 1, 1)
    values = -2 * keys
    layer.update(keys, values)
    layer.batch_repeat_interleave(2)
    layer.batch_select_indices(torch.tensor([3, 1, 2]))
    rows = torch.tensor([1, 0, 1])
    k, v = keys[rows], values[rows]
    actual = layer.update(-k, -v)
    torch.testing.assert_close(actual[0], torch.cat((k, -k), dim=2))
    torch.testing.assert_close(actual[1], torch.cat((v, -v), dim=2))
    assert layer.get_seq_length() == 2


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("kind", [cache.LinearAttnLayer, cache.LinearAttnAndFullAttnLayer,
                                  cache.LinearAttnAndSlidingWindowAttnLayer])
def test_linear_batch_transforms_preserve_rollback(kind, device):
    layer = kind(sliding_window=8)
    history = cache.Cache(layers=[layer])
    layer.activate_past_recording(2)
    x = torch.tensor([1., 2.], device=device).view(2, 1, 1, 1)
    for state in (x, x + 3):
        if kind is not cache.LinearAttnLayer:
            layer.update(state, -state)
        layer.update_conv_state(state.flatten(2))
        layer.update_recurrent_state(state)
    history.batch_repeat_interleave(2)
    history.batch_select_indices(torch.tensor([3, 0, 2]))
    expected = x[[1, 0, 1]]
    torch.testing.assert_close(layer.recurrent_states[0], expected + 3)
    history.crop(-1)
    torch.testing.assert_close(layer.recurrent_states[0], expected)
    torch.testing.assert_close(layer.conv_states[0], expected.flatten(2))
    if kind is not cache.LinearAttnLayer:
        torch.testing.assert_close(layer.keys, expected)
        torch.testing.assert_close(layer.values, -expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("kind", [cache.DynamicCompressedLayer, cache.DynamicSlidingWindowCompressedLayer,
                                  cache.StaticCompressedLayer, cache.StaticSlidingWindowCompressedLayer])
def test_compressed_history_follows_batch_before_crop(device, kind):
    layer = kind(max_cache_len=8, sliding_window=2)
    layer.activate_past_recording()
    x = torch.arange(1., 9., device=device).reshape(2, 4, 1)
    layer.update(x[:, None], -x[:, None])
    counts = torch.arange(5, device=device).expand(2, -1)
    groups = x.reshape(2, 2, 2, 1)
    layer.update_compressed_states(groups.mean(2), counts, 4, 2, tail=torch.zeros_like(x[:, :2]), groups=groups)
    rows = torch.tensor([1, 0])
    layer.reorder_cache(rows)
    if isinstance(layer, cache.DynamicCompressedLayer):
        layer.batch_repeat_interleave(2)
        layer.batch_select_indices(torch.tensor([2, 0, 1]))
        rows = torch.tensor([0, 1, 1])
    layer.crop(-1)
    expected = x[rows]
    torch.testing.assert_close(layer.compression_tails["indexer"][:, 0], expected[:, 2])
    if isinstance(layer, cache.StaticSlidingWindowCompressedLayer):
        torch.testing.assert_close(layer.keys[:, 0], expected[:, 1:3])
        torch.testing.assert_close(layer.values[:, 0], -expected[:, 1:3])
