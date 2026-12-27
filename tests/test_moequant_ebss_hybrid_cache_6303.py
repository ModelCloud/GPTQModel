# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EBSS must run on hybrid caches whose layers lack `batch_select_indices` (#6303).

#6238 batched the beam step and gated it on
`callable(getattr(cache, "batch_select_indices", None))`. That checks the
`Cache` object, not its layers: transformers 5.x builds a plain
`DynamicCache(config=...)` for hybrid models (Mamba / GatedDeltaNet +
attention, conv-state LFM2-MoE), and `Cache.batch_select_indices` forwards to
`self.layers[i].batch_select_indices(...)`, which `LinearAttentionLayer` and
the `Static*` layers do not implement. Every such model therefore raised
`AttributeError: 'LinearAttentionLayer' object has no attribute
'batch_select_indices'` on the first beam step, before any quantization.

`reorder_cache` is the beam-search API every shipped layer implements and it
duplicates rows with the same `index_select(0, idx)`.
"""

from __future__ import annotations

import pytest
import torch
from transformers import PretrainedConfig
from transformers.cache_utils import DynamicCache

import gptqmodel.utils.ebss as ebss_module
from gptqmodel.quantization.config import EBSSConfig
from gptqmodel.utils.ebss import generate_ebss_calibration


VOCAB = 32
EXPERTS = 4
HEAD_DIM = 4
HIDDEN = 8


class _HybridConfig(PretrainedConfig):
    model_type = "ebss_hybrid_probe"


def _hybrid_config() -> _HybridConfig:
    return _HybridConfig(
        layer_types=["linear_attention", "full_attention"],
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        hidden_size=HIDDEN,
        conv_kernel_size=4,
        linear_key_head_dim=HEAD_DIM,
        linear_value_head_dim=HEAD_DIM,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        vocab_size=VOCAB,
    )


def _hybrid_cache(batch_size: int) -> DynamicCache:
    """A cache shaped like the ones hybrid MoE models build in transformers 5.x."""

    cache = DynamicCache(config=_hybrid_config())
    linear, dynamic = cache.layers[0], cache.layers[1]
    linear.conv_states[0] = torch.zeros(batch_size, HIDDEN, 4)
    linear.recurrent_states[0] = torch.zeros(batch_size, HIDDEN, HIDDEN)
    linear.is_conv_states_initialized[0] = True
    linear.is_recurrent_states_initialized[0] = True
    keys = torch.zeros(batch_size, 2, 1, HEAD_DIM)
    dynamic.update(keys, keys.clone(), 1)
    return cache


class _Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k = 2
        self.num_experts = EXPERTS
        self.proj = torch.nn.Linear(HIDDEN, EXPERTS, bias=False)

    def forward(self, hidden):
        return self.proj(hidden)


class _HybridMoE(torch.nn.Module):
    """Minimal MoE shell whose cache is a hybrid `DynamicCache`."""

    def __init__(self):
        super().__init__()
        self.config = _hybrid_config()
        self.router = _Router()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, input_ids, use_cache=False, past_key_values=None):
        rows, length = input_ids.shape
        hidden = self.embed(input_ids)
        self.router(hidden.reshape(rows * length, HIDDEN))
        cache = past_key_values if past_key_values is not None else _hybrid_cache(rows)
        return type(
            "Output",
            (),
            {
                "logits": self.head(hidden),
                "past_key_values": cache,
            },
        )()


def test_hybrid_cache_is_accepted_for_batched_reorder():
    from gptqmodel.utils.ebss import _cache_reorder_api

    assert _cache_reorder_api(_hybrid_cache(2)) == "reorder"


def test_attention_only_cache_keeps_the_batch_select_fast_path():
    from transformers.cache_utils import DynamicLayer

    class _Plain(torch.nn.Module):
        pass

    from gptqmodel.utils.ebss import _cache_reorder_api

    cache = DynamicCache()
    cache.layers.append(DynamicLayer())
    assert callable(cache.layers[0].batch_select_indices)
    assert _cache_reorder_api(cache) == "batch"


def test_legacy_tuple_cache_is_rejected():
    from gptqmodel.utils.ebss import _cache_reorder_api

    assert _cache_reorder_api((None, None)) is None
    assert _cache_reorder_api(None) is None


def test_static_cache_reorders_through_the_beam_api():
    """`Static*` layers have `reorder_cache` only, like the linear ones."""

    from transformers.cache_utils import StaticCache

    from gptqmodel.utils.ebss import _cache_reorder_api

    config = _hybrid_config()
    config.layer_types = ["full_attention", "full_attention"]
    cache = StaticCache(config=config, max_cache_len=16)

    assert all(
        not callable(getattr(layer, "batch_select_indices", None))
        for layer in cache.layers
    )
    assert _cache_reorder_api(cache) == "reorder"


def test_generate_ebss_calibration_runs_on_a_hybrid_cache():
    """The reported crash: `AttributeError: ... no attribute 'batch_select_indices'`."""

    model = _HybridMoE()
    config = EBSSConfig(num_sentences=1, seq_len=3, width=3, temperature=1.0, seed=0)

    sentences = generate_ebss_calibration(model, config)

    assert len(sentences) == 1
    assert len(sentences[0]) == 3
    assert all(0 <= token < VOCAB for token in sentences[0])


def test_batched_step_is_actually_used(monkeypatch):
    """Guard against a silent fallback that would hide the regression."""

    calls = []
    from gptqmodel.utils.ebss import _cache_reorder_api as original

    def spy(cache):
        api = original(cache)
        calls.append(api)
        return api

    monkeypatch.setattr(ebss_module, "_cache_reorder_api", spy)
    model = _HybridMoE()
    generate_ebss_calibration(
        model, EBSSConfig(num_sentences=1, seq_len=3, width=3, temperature=1.0, seed=0)
    )

    assert "reorder" in calls


class _DegradingCache:
    """A cache that loses reorder support on the first batched step."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.layers = [object()]

    def reorder_cache(self, indices):
        return None


def _make_degrading_model():
    class _Model(_HybridMoE):
        def forward(self, input_ids, use_cache=False, past_key_values=None):
            rows, length = input_ids.shape
            hidden = self.embed(input_ids)
            self.router(hidden.reshape(rows * length, HIDDEN))
            if past_key_values is None:
                cache = _hybrid_cache(rows)
            else:
                # Support is gone, so the next beam step must not silently
                # continue with a context-free forward.
                cache = _DegradingCache(rows)
            return type("Output", (), {"logits": self.head(hidden), "past_key_values": cache})()

    return _Model()


def test_cache_that_loses_reorder_support_raises_instead_of_dropping_context():
    """The batched path cannot fall back: its candidates store `cache=None`."""

    model = _make_degrading_model()

    with pytest.raises(ValueError, match="changed reorder support mid-generation"):
        generate_ebss_calibration(
            model,
            EBSSConfig(num_sentences=1, seq_len=4, width=3, temperature=1.0, seed=0),
        )
