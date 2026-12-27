# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""KV-cache context bounds must follow the budget and window saturation.

Without a declared model context limit, a growing cache is bounded by the
budget rather than by an arbitrary search sentinel, and a sliding-only cache
that already fits at its plateau has no finite budget-derived maximum.
"""

from types import SimpleNamespace

import torch

from gptqmodel.utils.kv_cache import estimate_kv_cache
from gptqmodel.utils.resource_budget import DeviceBudget, ResourceBudget


def _config(layer_types, *, sliding_window=None, **overrides):
    base = {
        "hidden_size": 128,
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": list(layer_types),
    }
    if sliding_window is not None:
        base["sliding_window"] = sliding_window
    base.update(overrides)
    return SimpleNamespace(**base)


def _resource_budget(estimate, *, free_bytes, layer_devices):
    return ResourceBudget(
        devices=(
            DeviceBudget(
                index=0,
                free_bytes=free_bytes,
                total_bytes=24 * 1024 ** 3,
                weights_bytes=0,
            ),
        ),
        kv_cache=estimate,
        layer_devices=tuple(layer_devices),
        reserve_fraction=0.0,
    )


def test_full_attention_context_is_not_clamped_to_the_search_sentinel():
    estimate = estimate_kv_cache(
        _config(["full_attention", "full_attention"]),
        dtype=torch.float16,
    )
    budget = 1 << 30

    assert estimate.kv_bytes_per_token == 512
    assert estimate.max_context_tokens(budget) == 2_097_152
    assert estimate.kv_bytes_for(2_097_152) <= budget
    assert estimate.kv_bytes_for((1 << 20) + 1) <= budget
    assert estimate.kv_bytes_for((1 << 21) + 1) > budget
    assert estimate.max_context_tokens(budget, batch_size=2) == 1_048_576
    assert estimate.context_batch_plan(budget, batches=(1, 2)) == (
        (1, 2_097_152),
        (2, 1_048_576),
    )


def test_sliding_only_stack_has_no_finite_limit_once_the_window_saturates():
    estimate = estimate_kv_cache(
        _config(["sliding_attention", "sliding_attention"], sliding_window=4096),
        dtype=torch.float16,
    )
    budget = 1 << 30
    plateau = 4096 * 512

    assert estimate.kv_bytes_for(4096) == plateau
    assert estimate.kv_bytes_for(4097) == plateau
    assert estimate.kv_bytes_for((1 << 20) + 1) == plateau
    assert estimate.max_context_tokens(plateau) is None
    assert estimate.max_context_tokens(1 << 20) == 2048
    assert estimate.max_context_tokens(budget) is None
    assert estimate.max_context_tokens(1 << 30, batch_size=4) is None
    assert estimate.context_batch_plan(1 << 30, batches=(1, 2, 4)) is None


def test_sliding_only_stack_below_the_plateau_keeps_a_finite_limit():
    estimate = estimate_kv_cache(
        _config(["sliding_attention", "sliding_attention"], sliding_window=4096),
        dtype=torch.float16,
    )
    budget = 2048 * 512

    assert estimate.max_context_tokens(budget) == 2048
    assert estimate.max_context_tokens(budget, batch_size=2) == 1024
    assert estimate.kv_bytes_for(2048) <= budget < estimate.kv_bytes_for(2049)
    assert estimate.context_batch_plan(budget, batches=(1, 2)) == (
        (1, 2048),
        (2, 1024),
    )


def test_saturated_window_respects_a_declared_context_limit():
    estimate = estimate_kv_cache(
        _config(
            ["sliding_attention", "sliding_attention"],
            sliding_window=4096,
            max_position_embeddings=8192,
        ),
        dtype=torch.float16,
    )
    budget = 1 << 30

    assert estimate.context_limit == 8192
    assert estimate.max_context_tokens(budget) == 8192
    assert estimate.max_context_tokens(budget, batch_size=2) == 8192
    assert estimate.context_batch_plan(budget, batches=(1, 2)) == (
        (1, 8192),
        (2, 8192),
    )


def test_mixed_sliding_and_full_stack_uses_a_budget_derived_bound():
    estimate = estimate_kv_cache(
        _config(["sliding_attention", "full_attention"], sliding_window=4096),
        dtype=torch.float16,
    )
    budget = 1 << 30
    context = estimate.max_context_tokens(budget)

    assert context is not None
    assert context > (1 << 20)
    assert estimate.kv_bytes_for(context) <= budget
    assert estimate.kv_bytes_for(context + 1) > budget


def test_resource_budget_keeps_full_attention_beyond_the_search_sentinel():
    estimate = estimate_kv_cache(
        _config(["full_attention", "full_attention"]),
        dtype=torch.float16,
    )
    budget = _resource_budget(
        estimate,
        free_bytes=1 << 30,
        layer_devices=(0, 0),
    )

    assert budget.max_context_tokens() == 2_097_152
    assert budget.context_batch_plan(batches=(1, 2)) == (
        (1, 2_097_152),
        (2, 1_048_576),
    )
    assert budget.format_plan() is not None


def test_resource_budget_reports_unknown_when_sliding_cache_is_saturated():
    estimate = estimate_kv_cache(
        _config(["sliding_attention", "sliding_attention"], sliding_window=4096),
        dtype=torch.float16,
    )
    budget = _resource_budget(
        estimate,
        free_bytes=1 << 30,
        layer_devices=(0, 0),
    )

    assert budget.max_context_tokens() is None
    assert budget.context_batch_plan() is None
    assert budget.format_plan() is None


def test_saturated_sliding_shard_does_not_hide_a_growing_shard():
    estimate = estimate_kv_cache(
        _config(
            [
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "full_attention",
            ],
            sliding_window=4096,
        ),
        dtype=torch.float16,
    )
    budget = ResourceBudget(
        devices=(
            DeviceBudget(
                index=0,
                free_bytes=1 << 30,
                total_bytes=24 * 1024 ** 3,
                weights_bytes=0,
            ),
            DeviceBudget(
                index=1,
                free_bytes=1 << 30,
                total_bytes=24 * 1024 ** 3,
                weights_bytes=0,
            ),
        ),
        kv_cache=estimate,
        layer_devices=(0, 0, 1, 1),
        reserve_fraction=0.0,
    )

    assert budget.max_context_tokens() == 2_097_152
    assert budget.context_batch_plan(batches=(1, 2)) == (
        (1, 2_097_152),
        (2, 1_048_576),
    )
