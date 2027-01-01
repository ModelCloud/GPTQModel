# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU parity tests for the package-owned continuous-batching runtime."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
from transformers.generation.configuration_utils import (
    ContinuousBatchingConfig as FrameworkContinuousBatchingConfig,
)
from transformers.generation.configuration_utils import (
    GenerationConfig as FrameworkGenerationConfig,
)
from transformers.generation.continuous_batching.cache import (
    PagedAttentionCache as FrameworkPagedAttentionCache,
)
from transformers.generation.continuous_batching.cb_logits_processors import (
    ContinuousBatchingLogitsProcessorList as FrameworkContinuousBatchingLogitsProcessorList,
)
from transformers.generation.continuous_batching.continuous_api import (
    BackgroundThreadStatus as FrameworkBackgroundThreadStatus,
)
from transformers.generation.continuous_batching.continuous_api import (
    ContinuousBatchingManager as FrameworkContinuousBatchingManager,
)
from transformers.generation.continuous_batching.continuous_api import (
    ContinuousBatchProcessor as FrameworkContinuousBatchProcessor,
)
from transformers.generation.continuous_batching.continuous_api import (
    ContinuousMixin as FrameworkContinuousMixin,
)
from transformers.generation.continuous_batching.continuous_api import (
    OutputRouter as FrameworkOutputRouter,
)
from transformers.generation.continuous_batching.distributed import (
    DistributedHelper as FrameworkDistributedHelper,
)
from transformers.generation.continuous_batching.initialization import (
    resolve_continuous_batching_config as framework_resolve_continuous_batching_config,
)
from transformers.generation.continuous_batching.initialization import (
    update_cb_config_after_cache_creation as framework_update_cb_config_after_cache_creation,
)
from transformers.generation.continuous_batching.input_outputs import (
    ContinuousBatchingIOs as FrameworkContinuousBatchingIOs,
)
from transformers.generation.continuous_batching.model_runner import (
    ModelRunner as FrameworkModelRunner,
)
from transformers.generation.continuous_batching.model_runner import (
    infer_max_single_request_tokens as framework_infer_max_single_request_tokens,
)
from transformers.generation.continuous_batching.offloading_manager import (
    OffloadingManager as FrameworkOffloadingManager,
)
from transformers.generation.continuous_batching.offloading_manager import (
    contiguous_runs as framework_contiguous_runs,
)
from transformers.generation.continuous_batching.requests import (
    FutureBatch as FrameworkFutureBatch,
)
from transformers.generation.continuous_batching.requests import (
    FutureRequestState as FrameworkFutureRequestState,
)
from transformers.generation.continuous_batching.requests import (
    GenerationOutput as FrameworkGenerationOutput,
)
from transformers.generation.continuous_batching.requests import (
    RequestState as FrameworkRequestState,
)
from transformers.generation.continuous_batching.requests import (
    RequestStatus as FrameworkRequestStatus,
)
from transformers.generation.continuous_batching.requests import (
    create_warmup_future_states as framework_create_warmup_future_states,
)
from transformers.generation.continuous_batching.scheduler import (
    FIFOScheduler as FrameworkFIFOScheduler,
)
from transformers.generation.continuous_batching.scheduler import (
    PrefillFirstScheduler as FrameworkPrefillFirstScheduler,
)
from transformers.generation.continuous_batching.utils import (
    WorkloadHints as FrameworkWorkloadHints,
)
from transformers.generation.continuous_batching.utils import (
    aligned_divide as framework_aligned_divide,
)
from transformers.generation.continuous_batching.utils import (
    attn_mask_is_needed as framework_attn_mask_is_needed,
)
from transformers.generation.continuous_batching.utils import (
    build_attention_mask as framework_build_attention_mask,
)
from transformers.generation.continuous_batching.utils import (
    drain_queue as framework_drain_queue,
)
from transformers.generation.continuous_batching.utils import (
    exact_div as framework_exact_div,
)
from transformers.generation.continuous_batching.utils import (
    find_head_dim as framework_find_head_dim,
)
from transformers.generation.continuous_batching.utils import (
    find_num_key_value_heads as framework_find_kv_heads,
)
from transformers.generation.continuous_batching.utils import (
    is_psutil_available as framework_is_psutil_available,
)
from transformers.generation.continuous_batching.utils import (
    pad_to_interval as framework_pad_to_interval,
)
from transformers.generation.continuous_batching.utils import (
    pad_to_pow2 as framework_pad_to_pow2,
)
from transformers.generation.logits_process import (
    LogitsProcessorList as FrameworkLogitsProcessorList,
)
from transformers.generation.logits_process import (
    RepetitionPenaltyLogitsProcessor as FrameworkRepetitionPenaltyLogitsProcessor,
)
from transformers.generation.logits_process import (
    TemperatureLogitsWarper as FrameworkTemperatureLogitsWarper,
)
from transformers.generation.logits_process import (
    TopKLogitsWarper as FrameworkTopKLogitsWarper,
)
from transformers.generation.logits_process import (
    TopPLogitsWarper as FrameworkTopPLogitsWarper,
)
from transformers.utils import get_available_devices as framework_get_available_devices

from gptqmodel.capabilities import EAGER, FEATURE, FLASH2
from gptqmodel.models.ports.runtime import (
    generation_config,
    generation_primitives,
    paged_attention_cache,
)
from gptqmodel.models.ports.runtime.continuous_batching import (
    cb_logits_processors,
    continuous_api,
    distributed,
    initialization,
    input_outputs,
    model_runner,
    offloading_manager,
    requests,
    scheduler,
    utils,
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
    attn_implementation="eager",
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
        resolved_attn=attn_implementation,
        _attn_implementation=attn_implementation,  # Transformers oracle only
        compile_config=None,
    )


def _take_batching(values):
    return BatchConfig(
        batch=values.pop("max_requests_per_batch"),
        max_batch_tokens=values.pop("max_batch_tokens"),
    )


def _framework_fields(config):
    values = vars(config).copy()
    values["batching"] = _take_batching(values)
    values["kv"] = KVCacheConfig(backend="paged", tokens_per_page=values.pop("page_size"))
    for name in ("block_size", "max_cached_graphs", "use_default_compile_configs"):
        assert values.pop(name, None) is None
    return values


def _package_batch_config(**values):
    return generation_config.ContinuousBatchingConfig(
        kv=KVCacheConfig(backend="paged", tokens_per_page=values.pop("page_size")),
        batching=_take_batching(values),
        **values,
    )


def _cb_kwargs(**overrides):
    values = {
        "page_size": 4,
        "num_blocks": 16,
        "max_batch_tokens": 64,
        "max_memory_percent": 0.9,
        "max_blocks_per_request": 4,
        "max_requests_per_batch": 8,
        "allow_block_sharing": True,
        "use_async_batching": False,
        "return_logprobs": False,
        "q_padding_interval_size": 0,
        "kv_padding_interval_size": 0,
    }
    values.update(overrides)
    return values


def _cache_pair(config=None, **cb_overrides):
    config = config or _config()
    values = _cb_kwargs(**cb_overrides)
    package_cb = _package_batch_config(**values)
    framework_cb = FrameworkContinuousBatchingConfig(**values)
    package_cache = paged_attention_cache.PagedAttnCache(
        config,
        package_cb,
        "cpu",
        distributed.DistributedHelper(None, None),
        dtype=torch.float32,
    )
    framework_cache = FrameworkPagedAttentionCache(
        config,
        framework_cb,
        "cpu",
        FrameworkDistributedHelper(None, None),
        dtype=torch.float32,
    )
    return package_cache, framework_cache, package_cb, framework_cb, config


def _make_logits_processors():
    package = cb_logits_processors.ContinuousBatchingLogitsProcessorList(
        generation_primitives.LogitsProcessorList(
            [
                generation_primitives.TemperatureLogitsWarper(0.7),
                generation_primitives.TopKLogitsWarper(3),
                generation_primitives.TopPLogitsWarper(0.9),
            ]
        ),
        per_request_processors=True,
    )
    framework = FrameworkContinuousBatchingLogitsProcessorList(
        FrameworkLogitsProcessorList(
            [
                FrameworkTemperatureLogitsWarper(0.7),
                FrameworkTopKLogitsWarper(3),
                FrameworkTopPLogitsWarper(0.9),
            ]
        ),
        per_request_processors=True,
    )
    return package, framework


def _assert_nested_equal(package_value, framework_value):
    if isinstance(package_value, torch.Tensor):
        assert isinstance(framework_value, torch.Tensor)
        assert package_value.dtype == framework_value.dtype
        assert package_value.shape == framework_value.shape
        assert torch.equal(package_value, framework_value)
    elif isinstance(package_value, dict):
        assert isinstance(framework_value, dict)
        assert set(package_value) == set(framework_value)
        for key in package_value:
            _assert_nested_equal(package_value[key], framework_value[key])
    elif isinstance(package_value, (list, tuple)):
        assert type(package_value) is type(framework_value)
        assert len(package_value) == len(framework_value)
        for package_item, framework_item in zip(package_value, framework_value):
            _assert_nested_equal(package_item, framework_item)
    else:
        assert package_value == framework_value


def test_request_state_lifecycle_matches_framework():
    kwargs = {
        "request_id": "req",
        "initial_tokens": [1, 2, 3],
        "max_new_tokens": 2,
        "eos_token_id": 99,
        "record_timestamps": True,
        "streaming": True,
        "logit_processor_kwargs": {"temperature": 0.5},
    }
    package = requests.RequestState(**kwargs)
    framework = FrameworkRequestState(**kwargs)
    assert repr(package) == repr(framework)

    for state in (package, framework):
        state.status = type(state.status).DECODING

    assert package.update_and_check_completion(42, -0.5) == framework.update_and_check_completion(42, -0.5)
    assert package.generated_tokens == framework.generated_tokens == [42]
    assert package.tokens_to_process == framework.tokens_to_process == [42]
    assert package.logprobs == framework.logprobs == [-0.5]
    assert package.status.name == framework.status.name == "DECODING"
    assert len(package.timestamps) == len(framework.timestamps) == 1

    assert package.update_and_check_completion(99, -1.0) == framework.update_and_check_completion(99, -1.0)
    assert package.status.name == framework.status.name == "FINISHED"
    assert package.generated_tokens == framework.generated_tokens == [42, 99]
    assert package.logprobs == framework.logprobs == [-0.5, -1.0]
    assert package.lifespan[1] >= package.lifespan[0]
    assert framework.lifespan[1] >= framework.lifespan[0]
    assert repr(package) == repr(framework)

    package_output = package.to_generation_output()
    framework_output = framework.to_generation_output()
    assert package_output.request_id == framework_output.request_id
    assert package_output.prompt_ids == framework_output.prompt_ids
    assert package_output.generated_tokens == framework_output.generated_tokens
    assert package_output.logprobs == framework_output.logprobs
    assert package_output.error == framework_output.error
    assert package_output.status.name == framework_output.status.name
    assert len(package_output.timestamps) == len(framework_output.timestamps)


def test_request_state_fork_config_and_equivalent_request_match_framework():
    kwargs = {
        "request_id": "req",
        "initial_tokens": [1, 2],
        "max_new_tokens": 5,
        "eos_token_id": [7, 8],
        "streaming": True,
        "record_timestamps": True,
        "logit_processor_kwargs": {"top_k": 2},
    }
    package = requests.RequestState(**kwargs)
    framework = FrameworkRequestState(**kwargs)
    for state in (package, framework):
        state._status = type(state.status).DECODING
        state.generated_tokens = [3, 4]
        state.logprobs = [-0.1, -0.2]
        state.tokens_to_process = [4]
        state.position_offset = 4

    package_config = package.get_request_config()
    framework_config = framework.get_request_config()
    assert package_config == framework_config
    package_config["logit_processor_kwargs"]["top_k"] = 99
    assert package.logit_processor_kwargs["top_k"] == 2

    package_fork = package.fork("fork")
    framework_fork = framework.fork("fork")
    assert package_fork.request_id == framework_fork.request_id == "fork"
    assert package_fork.generated_tokens == framework_fork.generated_tokens == [3, 4]
    assert package_fork.tokens_to_process == framework_fork.tokens_to_process == [4]
    assert package_fork.remaining_prefill_tokens == framework_fork.remaining_prefill_tokens
    assert package_fork.status.name == framework_fork.status.name
    assert package_fork.lifespan[1] == framework_fork.lifespan[1] == -1

    package_equivalent = package.create_equivalent_initial_request()
    framework_equivalent = framework.create_equivalent_initial_request()
    assert package_equivalent.request_id == framework_equivalent.request_id
    assert package_equivalent.initial_tokens == framework_equivalent.initial_tokens == [1, 2, 3, 4]
    assert package_equivalent.max_new_tokens == framework_equivalent.max_new_tokens == 3
    assert package_equivalent.generated_tokens == framework_equivalent.generated_tokens == []
    assert package_equivalent.logprobs == framework_equivalent.logprobs == [-0.1, -0.2]
    assert package_equivalent._true_initial_tokens == framework_equivalent._true_initial_tokens == 2
    assert package_equivalent.remaining_prefill_tokens == framework_equivalent.remaining_prefill_tokens == [1, 2, 3, 4]
    assert package_equivalent.status.name == framework_equivalent.status.name == "PENDING"


def test_create_warmup_future_states_matches_framework():
    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_states = requests.create_warmup_future_states(2, requests.RequestStatus.PREFILLING, 2, 1, package_cache)
    framework_states = framework_create_warmup_future_states(
        2, FrameworkRequestStatus.PREFILLING, 2, 1, framework_cache
    )
    assert len(package_states) == len(framework_states) == 2
    for package_future, framework_future in zip(package_states, framework_states):
        assert package_future.state.request_id == framework_future.state.request_id
        assert package_future.state.tokens_to_process == framework_future.state.tokens_to_process
        assert package_future.state.position_offset == framework_future.state.position_offset == 1
        assert package_future.state.status.name == framework_future.state.status.name == "PREFILLING"
        assert package_future.has_new_token == framework_future.has_new_token is True
        assert package_future.query_length == framework_future.query_length == 2
    assert package_cache.compute_free_capacity() == pytest.approx(framework_cache.compute_free_capacity())


def test_future_request_state_and_batch_match_framework():
    package_state = requests.RequestState("req", [1, 2])
    framework_state = FrameworkRequestState("req", [1, 2])
    package_future = requests.FutureRequestState(package_state, True, {"full_attention": 1}, 2)
    framework_future = FrameworkFutureRequestState(framework_state, True, {"full_attention": 1}, 2)
    assert package_future.has_new_token == framework_future.has_new_token is True
    assert package_future.complete_blocks == framework_future.complete_blocks
    assert package_future.query_length == framework_future.query_length == 2

    package_batch = requests.FutureBatch([package_future], token_budget=8, cache_budget=12)
    framework_batch = FrameworkFutureBatch([framework_future], token_budget=8, cache_budget=12)
    assert package_batch.token_budget == framework_batch.token_budget == 8
    assert package_batch.cache_budget == framework_batch.cache_budget == 12
    assert len(package_batch.requests) == len(framework_batch.requests) == 1


def _install_scheduler_requests(scheduler, state_cls, status_cls):
    decoding = state_cls("decode", [1, 2, 3, 4], max_new_tokens=3)
    decoding._status = status_cls.DECODING
    decoding.tokens_to_process = [9]
    decoding.position_offset = 4
    decoding.generated_tokens = [9]
    scheduler.active_requests[decoding.request_id] = decoding

    prefill = state_cls("prefill", [5, 6, 7], max_new_tokens=2)
    prefill._status = status_cls.PREFILLING
    prefill.remaining_prefill_tokens = [5, 6, 7]
    prefill.tokens_to_process = []
    scheduler.active_requests[prefill.request_id] = prefill

    fresh = state_cls("wait_fresh", [10, 11, 12], max_new_tokens=2)
    offloaded = state_cls("wait_offload", [20, 21], max_new_tokens=2)
    offloaded.is_cpu_offloaded = True
    scheduler.add_waiting_request(fresh)
    scheduler.add_waiting_request(offloaded)


def _snapshot_schedule(result):
    scheduled, decode_fast_path, num_q_tokens, max_kv_read = result
    if scheduled is None:
        return None, decode_fast_path, num_q_tokens, max_kv_read
    rows = []
    for future in scheduled:
        state = future.state
        rows.append(
            (
                state.request_id,
                state.status.name,
                future.query_length,
                future.has_new_token,
                future.complete_blocks,
                tuple(state.tokens_to_process),
                tuple(state.remaining_prefill_tokens),
                state.position_offset,
            )
        )
    return rows, decode_fast_path, num_q_tokens, max_kv_read


def _scheduler_snapshot(scheduler):
    return (
        list(scheduler.active_requests),
        list(scheduler.waiting_requests),
        list(scheduler.waiting_requests_order),
        [state.request_id for state, _ in scheduler.starved_requests],
    )


@pytest.mark.parametrize(
    ("package_scheduler_cls", "framework_scheduler_cls"),
    [
        (scheduler.FIFOScheduler, FrameworkFIFOScheduler),
        (scheduler.PrefillFirstScheduler, FrameworkPrefillFirstScheduler),
    ],
)
def test_scheduler_matches_framework(package_scheduler_cls, framework_scheduler_cls):
    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_scheduler = package_scheduler_cls(package_cache, safety_margin=0.15, max_requests_per_batch=8)
    framework_scheduler = framework_scheduler_cls(framework_cache, safety_margin=0.15, max_requests_per_batch=8)
    _install_scheduler_requests(package_scheduler, requests.RequestState, requests.RequestStatus)
    _install_scheduler_requests(framework_scheduler, FrameworkRequestState, FrameworkRequestStatus)

    package_result = package_scheduler.schedule_batch(token_budget=8, cache_budget=100)
    framework_result = framework_scheduler.schedule_batch(token_budget=8, cache_budget=100)

    assert _snapshot_schedule(package_result) == _snapshot_schedule(framework_result)
    assert _scheduler_snapshot(package_scheduler) == _scheduler_snapshot(framework_scheduler)
    assert package_cache.compute_free_capacity() == pytest.approx(framework_cache.compute_free_capacity())


def test_scheduler_cancellation_and_finish_match_framework():
    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_scheduler = scheduler.FIFOScheduler(package_cache, safety_margin=0.15, max_requests_per_batch=8)
    framework_scheduler = FrameworkFIFOScheduler(framework_cache, safety_margin=0.15, max_requests_per_batch=8)
    _install_scheduler_requests(package_scheduler, requests.RequestState, requests.RequestStatus)
    _install_scheduler_requests(framework_scheduler, FrameworkRequestState, FrameworkRequestStatus)
    package_scheduler.schedule_batch(token_budget=8, cache_budget=100)
    framework_scheduler.schedule_batch(token_budget=8, cache_budget=100)

    for request_id in ("prefill", "wait_fresh"):
        package_scheduler.set_request_cancellation(request_id)
        framework_scheduler.set_request_cancellation(request_id)
    package_cancelled = package_scheduler.clear_cancelled_requests()
    framework_cancelled = framework_scheduler.clear_cancelled_requests()
    assert sorted(state.request_id for state in package_cancelled) == sorted(
        state.request_id for state in framework_cancelled
    )
    assert _scheduler_snapshot(package_scheduler) == _scheduler_snapshot(framework_scheduler)
    assert package_cache.compute_free_capacity() == pytest.approx(framework_cache.compute_free_capacity())

    package_scheduler.finish_request("decode")
    framework_scheduler.finish_request("decode")
    assert _scheduler_snapshot(package_scheduler) == _scheduler_snapshot(framework_scheduler)
    assert package_cache.compute_free_capacity() == pytest.approx(framework_cache.compute_free_capacity())


def test_continuous_batching_logits_processors_match_framework():
    package_processors, framework_processors = _make_logits_processors()
    assert package_processors.tensors_required == framework_processors.tensors_required == 3
    assert package_processors.supported_keys == framework_processors.supported_keys
    assert package_processors.ignored_keys == framework_processors.ignored_keys
    assert package_processors.do_processing is framework_processors.do_processing is True

    for kwargs in ({"temperature": 0.5, "top_k": 2, "top_p": 0.8}, {}, {"top_k": 4}):
        package_processors.check_kwargs(kwargs)
        framework_processors.check_kwargs(kwargs)
    with pytest.raises(ValueError):
        package_processors.check_kwargs({"unknown": 1})
    with pytest.raises(ValueError):
        framework_processors.check_kwargs({"unknown": 1})
    with pytest.raises(TypeError):
        package_processors.check_kwargs({"temperature": 1})
    with pytest.raises(TypeError):
        framework_processors.check_kwargs({"temperature": 1})

    package_defaults = torch.empty((3, 1), dtype=torch.int32)
    framework_defaults = torch.empty((3, 1), dtype=torch.int32)
    package_processors.fill_defaults(package_defaults)
    framework_processors.fill_defaults(framework_defaults)
    assert torch.equal(package_defaults, framework_defaults)

    package_states = [
        requests.FutureRequestState(
            requests.RequestState("a", [1], logit_processor_kwargs={"temperature": 0.5, "top_k": 2, "top_p": 0.8}),
            True,
            {},
            1,
        ),
        requests.FutureRequestState(
            requests.RequestState("b", [2], logit_processor_kwargs={}),
            True,
            {},
            1,
        ),
    ]
    framework_states = [
        FrameworkFutureRequestState(
            FrameworkRequestState("a", [1], logit_processor_kwargs={"temperature": 0.5, "top_k": 2, "top_p": 0.8}),
            True,
            {},
            1,
        ),
        FrameworkFutureRequestState(
            FrameworkRequestState("b", [2], logit_processor_kwargs={}),
            True,
            {},
            1,
        ),
    ]
    package_args = torch.zeros((3, 4), dtype=torch.int32)
    framework_args = torch.zeros((3, 4), dtype=torch.int32)
    package_processors.prepare_tensor_args(package_states, package_args)
    framework_processors.prepare_tensor_args(framework_states, framework_args)
    assert torch.equal(package_args, framework_args)

    scores = torch.tensor(
        [
            [0.1, 0.4, -0.2, 0.7, 0.3, -1.0],
            [-0.5, 0.2, 0.9, 0.0, 0.1, 0.6],
        ],
        dtype=torch.float32,
    )
    package_scores = package_processors(torch.tensor([1, 2]), scores.clone(), package_args)
    framework_scores = framework_processors(torch.tensor([1, 2]), scores.clone(), framework_args)
    assert torch.allclose(package_scores, framework_scores)

    package_processors.clear()
    framework_processors.clear()
    assert package_processors.do_processing is framework_processors.do_processing is False
    assert package_processors.tensors_required == framework_processors.tensors_required == 0


def test_continuous_batching_logits_processor_filtering_matches_framework():
    package = cb_logits_processors.ContinuousBatchingLogitsProcessorList(
        generation_primitives.LogitsProcessorList([generation_primitives.RepetitionPenaltyLogitsProcessor(1.2)])
    )
    framework = FrameworkContinuousBatchingLogitsProcessorList(
        FrameworkLogitsProcessorList([FrameworkRepetitionPenaltyLogitsProcessor(1.2)])
    )
    assert package.do_processing is framework.do_processing is False
    assert len(package.logits_processor) == len(framework.logits_processor) == 0

    package_kept = cb_logits_processors.ContinuousBatchingLogitsProcessorList(
        generation_primitives.LogitsProcessorList([generation_primitives.RepetitionPenaltyLogitsProcessor(1.2)]),
        drop_unsupported_processors=False,
    )
    framework_kept = FrameworkContinuousBatchingLogitsProcessorList(
        FrameworkLogitsProcessorList([FrameworkRepetitionPenaltyLogitsProcessor(1.2)]),
        drop_unsupported_processors=False,
    )
    assert package_kept.do_processing is framework_kept.do_processing is True
    assert len(package_kept.logits_processor) == len(framework_kept.logits_processor) == 1


def _prepare_prompt_states(cache, state_cls, prompts):
    states = []
    for request_id, tokens in prompts:
        state = state_cls(request_id=request_id, initial_tokens=list(tokens), max_new_tokens=4)
        state.tokens_to_process = list(tokens)
        assert cache.can_store_request_tokens(state, len(tokens))
        states.append(state)
    return states


def _assert_model_kwargs_equal(package_kwargs, framework_kwargs):
    assert set(package_kwargs) == set(framework_kwargs)
    for key in package_kwargs:
        if key == "cache":
            continue
        _assert_nested_equal(package_kwargs[key], framework_kwargs[key])


def test_input_outputs_prefill_decode_and_block_table_match_framework():
    config = _config(attn_implementation="paged|eager")
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(config=config)
    package_processors, framework_processors = _make_logits_processors()
    package_io = input_outputs.ContinuousBatchingIOs(
        package_cache, config, package_cb, torch.device("cpu"), torch.float32, package_processors
    )
    framework_io = FrameworkContinuousBatchingIOs(
        framework_cache, config, framework_cb, torch.device("cpu"), torch.float32, framework_processors
    )

    package_states = _prepare_prompt_states(package_cache, requests.RequestState, [("a", [1, 2, 3]), ("b", [4, 5])])
    framework_states = _prepare_prompt_states(
        framework_cache, FrameworkRequestState, [("a", [1, 2, 3]), ("b", [4, 5])]
    )
    package_futures = [
        requests.FutureRequestState(state, True, {}, len(state.tokens_to_process)) for state in package_states
    ]
    framework_futures = [
        FrameworkFutureRequestState(state, True, {}, len(state.tokens_to_process)) for state in framework_states
    ]
    package_io.prepare_batch_tensors(package_futures, package_processors, False, 5, 0, False)
    framework_io.prepare_batch_tensors(framework_futures, framework_processors, False, 5, 0, False)
    _assert_model_kwargs_equal(package_io.get_model_kwargs(), framework_io.get_model_kwargs())

    for package_state, framework_state, token in zip(package_states, framework_states, (7, 8)):
        package_state.tokens_to_process = [token]
        framework_state.tokens_to_process = [token]
        assert package_cache.can_store_request_tokens(package_state, 1)
        assert framework_cache.can_store_request_tokens(framework_state, 1)
    package_decode_futures = [requests.FutureRequestState(state, True, {}, 1) for state in package_states]
    framework_decode_futures = [FrameworkFutureRequestState(state, True, {}, 1) for state in framework_states]
    max_kv_read = sum(state.position_offset for state in package_states)
    assert max_kv_read == sum(state.position_offset for state in framework_states)
    package_io.prepare_batch_tensors(package_decode_futures, package_processors, False, 2, max_kv_read, False)
    framework_io.prepare_batch_tensors(framework_decode_futures, framework_processors, False, 2, max_kv_read, False)
    _assert_model_kwargs_equal(package_io.get_model_kwargs(), framework_io.get_model_kwargs())

    # Decode fast path with block tables uses a fresh cache.
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(config=config)
    package_io = input_outputs.ContinuousBatchingIOs(
        package_cache, config, package_cb, torch.device("cpu"), torch.float32, package_processors
    )
    framework_io = FrameworkContinuousBatchingIOs(
        framework_cache, config, framework_cb, torch.device("cpu"), torch.float32, framework_processors
    )
    package_state = requests.RequestState("decode", [1, 2, 3], max_new_tokens=4)
    framework_state = FrameworkRequestState("decode", [1, 2, 3], max_new_tokens=4)
    for state, cache in ((package_state, package_cache), (framework_state, framework_cache)):
        state.position_offset = 3
        state.tokens_to_process = [9]
        assert cache.can_store_request_tokens(state, 1)
    package_future = requests.FutureRequestState(package_state, True, {}, 1)
    framework_future = FrameworkFutureRequestState(framework_state, True, {}, 1)
    package_io.prepare_batch_tensors([package_future], package_processors, True, 1, 0, False)
    framework_io.prepare_batch_tensors([framework_future], framework_processors, True, 1, 0, False)
    package_kwargs = package_io.get_model_kwargs()
    framework_kwargs = framework_io.get_model_kwargs()
    assert package_kwargs["block_table"] is not None
    _assert_model_kwargs_equal(package_kwargs, framework_kwargs)


def test_input_outputs_padding_matches_framework():
    config = _config(attn_implementation="paged|eager")
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(config=config)
    package_processors, framework_processors = _make_logits_processors()
    package_io = input_outputs.ContinuousBatchingIOs(
        package_cache, config, package_cb, torch.device("cpu"), torch.float32, package_processors
    )
    framework_io = FrameworkContinuousBatchingIOs(
        framework_cache, config, framework_cb, torch.device("cpu"), torch.float32, framework_processors
    )
    package_states = _prepare_prompt_states(package_cache, requests.RequestState, [("a", [1, 2, 3]), ("b", [4, 5])])
    framework_states = _prepare_prompt_states(
        framework_cache, FrameworkRequestState, [("a", [1, 2, 3]), ("b", [4, 5])]
    )
    package_futures = [
        requests.FutureRequestState(state, True, {}, len(state.tokens_to_process)) for state in package_states
    ]
    framework_futures = [
        FrameworkFutureRequestState(state, True, {}, len(state.tokens_to_process)) for state in framework_states
    ]
    package_io.prepare_batch_tensors(package_futures, package_processors, False, 8, 8, True)
    framework_io.prepare_batch_tensors(framework_futures, framework_processors, False, 8, 8, True)
    _assert_model_kwargs_equal(
        package_io.get_model_kwargs(use_padding=True),
        framework_io.get_model_kwargs(use_padding=True),
    )


def test_input_outputs_prepare_batch_update_with_logprobs_matches_framework():
    config = _config(attn_implementation="paged|eager")
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(config=config, return_logprobs=True)
    package_processors, framework_processors = _make_logits_processors()
    package_io = input_outputs.ContinuousBatchingIOs(
        package_cache, config, package_cb, torch.device("cpu"), torch.float32, package_processors
    )
    framework_io = FrameworkContinuousBatchingIOs(
        framework_cache, config, framework_cb, torch.device("cpu"), torch.float32, framework_processors
    )
    package_io.num_request_in_batch = 2
    framework_io.num_request_in_batch = 2
    package_io.output_ids[0, :2] = torch.tensor([7, 8], dtype=torch.int32)
    framework_io.output_ids[0, :2] = torch.tensor([7, 8], dtype=torch.int32)
    logprobs = torch.tensor([-0.25, -1.5], dtype=torch.float32)
    package_io.output_ids[1, :2] = logprobs.view(torch.int32)
    framework_io.output_ids[1, :2] = logprobs.view(torch.int32)
    package_io.requests_in_batch = [requests.FutureRequestState(requests.RequestState("a", [1]), True, {}, 1)]
    framework_io.requests_in_batch = [FrameworkFutureRequestState(FrameworkRequestState("a", [1]), True, {}, 1)]
    package_requests, package_tokens, package_logprobs = package_io.prepare_batch_update()
    framework_requests, framework_tokens, framework_logprobs = framework_io.prepare_batch_update()
    assert package_tokens == framework_tokens == [7, 8]
    assert package_logprobs == pytest.approx(framework_logprobs)
    assert [future.state.request_id for future in package_requests] == [
        future.state.request_id for future in framework_requests
    ]


@pytest.mark.parametrize(
    ("size", "interval_size", "max_value"),
    [(0, 4, 10), (1, 4, 10), (4, 4, 10), (5, 4, 10), (11, 4, 10), (5, 0, 10)],
)
def test_pad_to_interval_matches_framework(size, interval_size, max_value):
    assert utils.pad_to_interval(size, interval_size, max_value) == framework_pad_to_interval(
        size, interval_size, max_value
    )


@pytest.mark.parametrize(
    ("value", "max_value", "min_value"),
    [(0, 10, 0), (1, 10, 0), (3, 10, 0), (9, 10, 0), (17, 10, 0), (3, 10, 8)],
)
def test_pad_to_pow2_matches_framework(value, max_value, min_value):
    assert utils.pad_to_pow2(value, max_value, min_value) == framework_pad_to_pow2(value, max_value, min_value)


@pytest.mark.parametrize(
    ("x", "divide_by", "align_to"),
    [(1, 1, 32), (33, 1, 32), (64, 4, 8), (0, 3, 4), (5, 2, 8)],
)
def test_aligned_divide_matches_framework(x, divide_by, align_to):
    assert utils.aligned_divide(x, divide_by, align_to) == framework_aligned_divide(x, divide_by, align_to)


def test_drain_queue_matches_framework():
    package_queue = queue.Queue()
    framework_queue = queue.Queue()
    for item in (1, None, 2, 3):
        package_queue.put(item)
        framework_queue.put(item)
    assert utils.drain_queue(package_queue) == framework_drain_queue(framework_queue) == [1, 2, 3]
    assert utils.drain_queue(package_queue) == framework_drain_queue(framework_queue) == []


def test_attn_mask_is_needed_matches_framework():
    for implementation in ("paged|eager", "sdpa", "eager", "flash_attention_2"):
        config = _config(attn_implementation=implementation)
        assert utils.attn_mask_is_needed(config) == framework_attn_mask_is_needed(config)


def test_build_attention_mask_matches_framework():
    package_mask = torch.zeros((1, 1, 8, 10), dtype=torch.float32)
    framework_mask = torch.zeros_like(package_mask)
    utils.build_attn_mask(package_mask, [0, 4, 8], [0, 8, 10], sliding_window=4)
    framework_build_attention_mask(framework_mask, [0, 4, 8], [0, 8, 10], sliding_window=4)
    assert torch.equal(package_mask, framework_mask)

    package_mask.zero_()
    framework_mask.zero_()
    utils.build_attn_mask(package_mask, [0, 3, 5], [0, 5, 8], sliding_window=1)
    framework_build_attention_mask(framework_mask, [0, 3, 5], [0, 5, 8], sliding_window=1)
    assert torch.equal(package_mask, framework_mask)


def test_config_and_device_helpers_match_framework():
    for config in (
        SimpleNamespace(num_key_value_heads=2, num_attention_heads=4, head_dim=8, hidden_size=32),
        SimpleNamespace(num_attention_heads=4, head_dim=None, hidden_size=32),
    ):
        assert utils.find_kv_heads(config) == framework_find_kv_heads(config)
        assert utils.find_head_dim(config) == framework_find_head_dim(config)
    for a, b in ((8, 2), (0, 3), (5, 5)):
        assert utils.exact_div(a, b) == framework_exact_div(a, b)
    with pytest.raises(ValueError):
        utils.exact_div(9, 2)
    with pytest.raises(ValueError):
        framework_exact_div(9, 2)
    assert utils.is_psutil_available() == framework_is_psutil_available()
    assert utils.get_available_devices() == framework_get_available_devices()


@pytest.mark.parametrize("device_type", ["cpu", "meta"])
def test_resolve_continuous_batching_config_matches_framework(device_type):
    config = _config()
    values = _cb_kwargs(
        max_requests_per_batch=None,
        max_blocks_per_request=None,
        q_padding_interval_size=0,
        kv_padding_interval_size=0,
        max_memory_percent=None,
        use_async_batching=None,
        use_cuda_graph=None,
        default_compile_level=0,
    )
    package_cb = _package_batch_config(**values)
    framework_cb = FrameworkContinuousBatchingConfig(**values)
    package_hints = utils.WorkloadHints(max_prompt_length=10, max_generated_length=6, num_requests=4)
    framework_hints = FrameworkWorkloadHints(max_prompt_length=10, max_generated_length=6, num_requests=4)
    package_resolved = initialization.resolve_continuous_batching_config(
        config,
        package_cb,
        package_hints,
        has_logit_processors=True,
        device=torch.device(device_type),
    )
    framework_resolved = framework_resolve_continuous_batching_config(
        config,
        framework_cb,
        framework_hints,
        has_logit_processors=True,
        device=torch.device(device_type),
    )
    assert package_resolved.__dict__ == _framework_fields(framework_resolved)

    assert (
        initialization.update_cb_config_after_cache_creation(package_resolved, num_blocks=12, max_batch_tokens=2)
        is None
    )
    assert (
        framework_update_cb_config_after_cache_creation(framework_resolved, num_blocks=12, max_batch_tokens=2) is None
    )
    assert package_resolved.__dict__ == _framework_fields(framework_resolved)
    assert package_resolved.batching.batch == 2
    assert package_cb.batching == BatchConfig(batch=None, max_batch_tokens=64)


def test_resolve_decode_fast_path_on_cpu_matches_framework():
    config = _config()
    values = _cb_kwargs(
        max_requests_per_batch=4,
        max_blocks_per_request=32,
        q_padding_interval_size=0,
        kv_padding_interval_size=0,
        max_memory_percent=None,
        use_async_batching=None,
        use_cuda_graph=None,
        default_compile_level=0,
    )
    package_resolved = initialization.resolve_continuous_batching_config(
        config,
        _package_batch_config(**values),
        None,
        has_logit_processors=False,
        device=torch.device("cpu"),
    )
    framework_resolved = framework_resolve_continuous_batching_config(
        config,
        FrameworkContinuousBatchingConfig(**values),
        None,
        has_logit_processors=False,
        device=torch.device("cpu"),
    )
    assert package_resolved.max_blocks_per_request == framework_resolved.max_blocks_per_request == 0


def test_contiguous_runs_and_offloading_disabled_match_framework():
    for indices in ([], [3], [1, 2, 3], [1, 3, 4, 7, 8], [5, 4, 3]):
        assert offloading_manager.contiguous_runs(indices) == framework_contiguous_runs(indices)

    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_scheduler = scheduler.FIFOScheduler(package_cache, safety_margin=0.15, max_requests_per_batch=8)
    framework_scheduler = FrameworkFIFOScheduler(framework_cache, safety_margin=0.15, max_requests_per_batch=8)
    package_manager = offloading_manager.OffloadingManager(
        package_cache, package_scheduler, 0.0, 0.8, None, distributed.DistributedHelper(None, None)
    )
    framework_manager = FrameworkOffloadingManager(
        framework_cache,
        framework_scheduler,
        0.0,
        0.8,
        None,
        FrameworkDistributedHelper(None, None),
    )
    assert package_manager._num_cpu_sectors == framework_manager._num_cpu_sectors == 0
    assert package_manager._cpu_pool is None
    assert framework_manager._cpu_pool is None
    package_manager.reset()
    framework_manager.reset()


def test_offload_requests_soft_reset_matches_framework():
    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_scheduler = scheduler.FIFOScheduler(package_cache, safety_margin=0.15, max_requests_per_batch=8)
    framework_scheduler = FrameworkFIFOScheduler(framework_cache, safety_margin=0.15, max_requests_per_batch=8)
    for sched, state_cls, status_cls, cache in (
        (package_scheduler, requests.RequestState, requests.RequestStatus, package_cache),
        (framework_scheduler, FrameworkRequestState, FrameworkRequestStatus, framework_cache),
    ):
        for request_id, prompt in (("a", [1, 2]), ("b", [3, 4])):
            state = state_cls(request_id, prompt, max_new_tokens=4)
            state._status = status_cls.DECODING
            state.position_offset = len(prompt)
            state.tokens_to_process = [9]
            state.generated_tokens = [9]
            assert cache.can_store_request_tokens(state, 1)
            sched.active_requests[request_id] = state
        sched.starved_requests = [
            (sched.active_requests["a"], 1000),
            (sched.active_requests["b"], 1000),
        ]

    package_manager = offloading_manager.OffloadingManager(
        package_cache, package_scheduler, 0.0, 0.8, None, distributed.DistributedHelper(None, None)
    )
    framework_manager = FrameworkOffloadingManager(
        framework_cache,
        framework_scheduler,
        0.0,
        0.8,
        None,
        FrameworkDistributedHelper(None, None),
    )
    assert package_manager.offload_requests() is True
    assert framework_manager.offload_requests() is True
    assert list(package_scheduler.active_requests) == list(framework_scheduler.active_requests) == ["a"]
    assert list(package_scheduler.waiting_requests) == list(framework_scheduler.waiting_requests) == ["b"]
    assert package_scheduler.block_new_requests is framework_scheduler.block_new_requests is True
    package_state = package_scheduler.waiting_requests["b"]
    framework_state = framework_scheduler.waiting_requests["b"]
    assert package_state.initial_tokens == framework_state.initial_tokens == [3, 4, 9]
    assert package_state.max_new_tokens == framework_state.max_new_tokens == 3
    assert package_state._true_initial_tokens == framework_state._true_initial_tokens == 2
    assert package_state.status.name == framework_state.status.name == "PENDING"


def test_infer_max_single_request_tokens_matches_framework():
    package_cache, framework_cache, _, _, _ = _cache_pair()
    package_value = model_runner.infer_max_single_request_tokens(package_cache)
    framework_value = framework_infer_max_single_request_tokens(framework_cache)
    assert package_value == framework_value
    assert package_value > 0


def test_model_runner_constructor_matches_framework_flags():
    config = _config()
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(config=config)
    package_processors, framework_processors = _make_logits_processors()
    package_io = input_outputs.ContinuousBatchingIOs(
        package_cache, config, package_cb, torch.device("cpu"), torch.float32, package_processors
    )
    framework_io = FrameworkContinuousBatchingIOs(
        framework_cache, config, framework_cb, torch.device("cpu"), torch.float32, framework_processors
    )
    package_runner = model_runner.ModelRunner(
        package_processors, package_cb, package_io, package_cache, do_sample=False, return_logprobs=False
    )
    framework_runner = FrameworkModelRunner(
        framework_processors,
        framework_cb,
        framework_io,
        framework_cache,
        do_sample=False,
        return_logprobs=False,
    )
    assert package_runner.pad_inputs is framework_runner.pad_inputs is False
    assert package_runner.use_cuda_graph_varlen is framework_runner.use_cuda_graph_varlen is False
    assert package_runner.use_cuda_graph_decode is framework_runner.use_cuda_graph_decode is False
    assert package_runner.mem_pool is framework_runner.mem_pool is None


def test_model_runner_padding_and_sampling_match_framework():
    package_cache, framework_cache, package_cb, framework_cb, _ = _cache_pair(
        q_padding_interval_size=4, kv_padding_interval_size=8
    )
    package_runner = object.__new__(model_runner.ModelRunner)
    package_runner.pad_inputs = True
    package_runner.cache = package_cache
    package_runner.cb_config = package_cb
    framework_runner = object.__new__(FrameworkModelRunner)
    framework_runner.pad_inputs = True
    framework_runner.cache = framework_cache
    framework_runner.cb_config = framework_cb

    for args in ((5, 9, False), (8, 16, False), (1, 0, True), (5, 0, True)):
        assert package_runner.maybe_pad_inputs(*args) == framework_runner.maybe_pad_inputs(*args)

    package_runner._model_supports_logits_to_keep = None
    framework_runner._model_supports_logits_to_keep = None

    class _Model:
        def _supports_logits_to_keep(self):
            return True

    assert package_runner.supports_logits_to_keep(_Model()) is True
    assert framework_runner.supports_logits_to_keep(_Model()) is True

    scores = torch.tensor(
        [[[0.1, 0.2, 0.3, -1.0], [2.0, 0.0, 1.0, -2.0]]],
        dtype=torch.float32,
    )
    package_runner.do_sample = False
    package_runner.return_logprobs = True
    framework_runner.do_sample = False
    framework_runner.return_logprobs = True
    package_output = torch.zeros((2, 4), dtype=torch.int32)
    framework_output = torch.zeros((2, 4), dtype=torch.int32)
    package_runner._sample(scores, package_output)
    framework_runner._sample(scores, framework_output)
    assert torch.equal(package_output, framework_output)

    package_runner.do_sample = True
    package_runner.return_logprobs = False
    framework_runner.do_sample = True
    framework_runner.return_logprobs = False
    torch.manual_seed(0)
    package_output = torch.zeros((2, 4), dtype=torch.int32)
    package_runner._sample(scores, package_output)
    torch.manual_seed(0)
    framework_output = torch.zeros((2, 4), dtype=torch.int32)
    framework_runner._sample(scores, framework_output)
    assert torch.equal(package_output, framework_output)


def test_distributed_helper_basics_match_framework():
    package_helper = distributed.DistributedHelper(None, None)
    framework_helper = FrameworkDistributedHelper(None, None)
    assert package_helper.dist_on == framework_helper.dist_on is False
    assert package_helper.tp_size == framework_helper.tp_size == 1
    assert package_helper.dp_size == framework_helper.dp_size == 1
    assert package_helper.is_tp_driver is framework_helper.is_tp_driver is True

    package_value = torch.tensor([3.0, 1.0])
    framework_value = torch.tensor([3.0, 1.0])
    assert torch.equal(
        package_helper.tp_all_reduce_min(package_value),
        framework_helper.tp_all_reduce_min(framework_value),
    )
    assert torch.equal(
        package_helper.tp_broadcast_from_rank_0(package_value),
        framework_helper.tp_broadcast_from_rank_0(framework_value),
    )
    assert package_helper.tp_all_reduce_state(5, 1, 0) == framework_helper.tp_all_reduce_state(5, 1, 0)
    assert package_helper.tp_all_reduce_state(5, 1, 0) == (5, 1, 0)
    payload = {"request_id": "a"}
    assert package_helper.tp_broadcast_object_from_rank_0(payload) == payload
    assert framework_helper.tp_broadcast_object_from_rank_0(payload) == payload

    package_helper.maybe_warn_nccl_graph_mixing()
    framework_helper.maybe_warn_nccl_graph_mixing()

    package_helper.set_tp_seed(123, torch.device("cpu"))
    package_random = torch.rand(3)
    framework_helper.set_tp_seed(123, torch.device("cpu"))
    framework_random = torch.rand(3)
    assert torch.equal(package_random, framework_random)

    package_helper.destroy_cpu_comm_group()
    framework_helper.destroy_cpu_comm_group()
    assert package_helper.cpu_comm_group is framework_helper.cpu_comm_group is None


def _manager_config():
    config = _config(attn_implementation="eager")
    config.eos_token_id = 2
    config.get_text_config = lambda *args, **kwargs: config
    return config


def _manager_cb_kwargs(**overrides):
    return _cb_kwargs(
        page_size=4,
        num_blocks=8,
        max_batch_tokens=32,
        max_memory_percent=0.9,
        max_blocks_per_request=4,
        max_requests_per_batch=8,
        allow_block_sharing=True,
        use_async_batching=False,
        return_logprobs=False,
        cpu_offload_space=0.0,
        seed=123,
        **overrides,
    )


class _FakeCausalLM(torch.nn.Module):
    def __init__(self, config, logits_processor_factory):
        super().__init__()
        self.config = config
        self.attn_features = EAGER
        self._supports_flash_attn = False  # Transformers reference only
        self._device_mesh = None
        self.tp_plan = {}
        self._logits_processor_factory = logits_processor_factory
        self.attn_implementations = []

    @property
    def device(self):
        return torch.device("cpu")

    @property
    def dtype(self):
        return torch.float32

    def set_attn_implementation(self, implementation, **kwargs):
        self.attn_implementations.append(implementation)
        self.config.resolved_attn = implementation
        self.config._attn_implementation = implementation  # Transformers oracle only

    def _get_logits_processor(self, generation_config):
        return self._logits_processor_factory()

    def _supports_logits_to_keep(self):
        return False


class _FakeContinuousModel(continuous_api.ContinuousMixin, _FakeCausalLM):
    pass


def _status_snapshot(status):
    return (
        status.local_status,
        status.tp_status,
        status.can_accept_new_requests(),
        None if status.fatal_error is None else str(status.fatal_error),
        status.is_pause_requested(),
        status.is_pause_requested(local=True),
    )


def test_background_thread_status_matches_framework():
    package = continuous_api.BackgroundThreadStatus()
    framework = FrameworkBackgroundThreadStatus()
    assert _status_snapshot(package) == _status_snapshot(framework)

    for status in (package, framework):
        status.request_stop(status.FLUSH_AND_STOP, global_rank=0)
    assert _status_snapshot(package) == _status_snapshot(framework)

    for status in (package, framework):
        status.request_stop(status.HARD_STOP, global_rank=0)
        status.update_with_tp_status(status.HARD_STOP)
    assert _status_snapshot(package) == _status_snapshot(framework)

    for status in (package, framework):
        status.record_fatal_error(RuntimeError("boom"))
        status.mark_as_stopped()
    assert _status_snapshot(package) == _status_snapshot(framework)

    with pytest.raises(ValueError):
        package.request_stop(99, global_rank=0)
    with pytest.raises(ValueError):
        framework.request_stop(99, global_rank=0)

    package_pause = continuous_api.BackgroundThreadStatus()
    framework_pause = FrameworkBackgroundThreadStatus()
    package_acquired = threading.Event()
    framework_acquired = threading.Event()
    package_released = threading.Event()
    framework_released = threading.Event()

    def _acquire(status, acquired):
        status.acquire_pause(threading.Event())
        acquired.set()

    def _pause(status, released):
        status.pause_and_wait()
        released.set()

    package_acquire_thread = threading.Thread(target=_acquire, args=(package_pause, package_acquired))
    framework_acquire_thread = threading.Thread(
        target=_acquire, args=(framework_pause, framework_acquired)
    )
    package_acquire_thread.start()
    framework_acquire_thread.start()
    deadline = time.monotonic() + 5
    while not (package_pause.is_pause_requested() and framework_pause.is_pause_requested()):
        assert time.monotonic() < deadline
        time.sleep(0.005)

    package_pause_thread = threading.Thread(target=_pause, args=(package_pause, package_released))
    framework_pause_thread = threading.Thread(target=_pause, args=(framework_pause, framework_released))
    package_pause_thread.start()
    framework_pause_thread.start()
    while not (package_pause._paused and framework_pause._paused):
        assert time.monotonic() < deadline
        time.sleep(0.005)
    package_acquire_thread.join(timeout=5)
    framework_acquire_thread.join(timeout=5)
    assert package_acquired.is_set() and framework_acquired.is_set()

    package_pause.release_pause()
    framework_pause.release_pause()
    package_pause_thread.join(timeout=5)
    framework_pause_thread.join(timeout=5)
    assert package_released.is_set() and framework_released.is_set()
    assert _status_snapshot(package_pause) == _status_snapshot(framework_pause)

    for status in (package_pause, framework_pause):
        status.mark_as_stopped()
    with pytest.raises(RuntimeError):
        package_pause.acquire_pause(threading.Event())
    with pytest.raises(RuntimeError):
        framework_pause.acquire_pause(threading.Event())


def test_output_router_matches_framework():
    class _FakeLoop:
        def __init__(self):
            self.calls = []

        def call_soon_threadsafe(self, callback, *args):
            self.calls.append((callback, args))

    package_router = continuous_api.OutputRouter()
    framework_router = FrameworkOutputRouter()
    package_loop = _FakeLoop()
    framework_loop = _FakeLoop()
    package_seen = []
    framework_seen = []

    package_router.result_handlers["handled"] = (
        lambda output: package_seen.append(output.request_id),
        package_loop,
    )
    framework_router.result_handlers["handled"] = (
        lambda output: framework_seen.append(output.request_id),
        framework_loop,
    )

    package_outputs = [
        requests.GenerationOutput(request_id="handled", prompt_ids=[1], generated_tokens=[2]),
        requests.GenerationOutput(request_id="queued", prompt_ids=[3], generated_tokens=[4]),
    ]
    framework_outputs = [
        FrameworkGenerationOutput(request_id="handled", prompt_ids=[1], generated_tokens=[2]),
        FrameworkGenerationOutput(request_id="queued", prompt_ids=[3], generated_tokens=[4]),
    ]
    package_router.deliver(package_outputs[0])
    framework_router.deliver(framework_outputs[0])
    assert len(package_loop.calls) == len(framework_loop.calls) == 1
    package_loop.calls[0][0](*package_loop.calls[0][1])
    framework_loop.calls[0][0](*framework_loop.calls[0][1])
    assert package_seen == framework_seen == ["handled"]

    package_router.deliver_batch(package_outputs)
    framework_router.deliver_batch(framework_outputs)
    assert package_router.output_queue.get_nowait().request_id == "queued"
    assert framework_router.output_queue.get_nowait().request_id == "queued"
    assert len(package_loop.calls) == len(framework_loop.calls) == 2
    package_loop.calls[1][0](*package_loop.calls[1][1])
    framework_loop.calls[1][0](*framework_loop.calls[1][1])
    assert package_seen == framework_seen == ["handled", "handled"]

    package_state = requests.RequestState("failed", [1])
    framework_state = FrameworkRequestState("failed", [1])
    package_router.fail_and_deliver(package_state, ValueError("bad request"))
    framework_router.fail_and_deliver(framework_state, ValueError("bad request"))
    package_failed = package_router.output_queue.get_nowait()
    framework_failed = framework_router.output_queue.get_nowait()
    assert package_state.status.name == framework_state.status.name == "FAILED"
    assert package_state.error == framework_state.error == "bad request"
    assert package_failed.error == framework_failed.error == "bad request"
    assert package_failed.status.name == framework_failed.status.name == "FAILED"

def test_continuous_batching_manager_matches_framework():
    package_config = _manager_config()
    framework_config = _manager_config()
    package_gen_config = generation_config.GenerationConfig(
        do_sample=False,
        max_new_tokens=4,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
        num_return_sequences=1,
    )
    framework_gen_config = FrameworkGenerationConfig(
        do_sample=False,
        max_new_tokens=4,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
        num_return_sequences=1,
    )
    package_model = _FakeCausalLM(package_config, generation_primitives.LogitsProcessorList)
    framework_model = _FakeCausalLM(framework_config, FrameworkLogitsProcessorList)
    package_manager = continuous_api.ContinuousBatchingManager(
        package_model,
        package_gen_config,
        _package_batch_config(**_manager_cb_kwargs()),
        utils.WorkloadHints(max_prompt_length=8, max_generated_length=4, num_requests=2),
    )
    framework_manager = FrameworkContinuousBatchingManager(
        framework_model,
        framework_gen_config,
        FrameworkContinuousBatchingConfig(**_manager_cb_kwargs()),
        FrameworkWorkloadHints(max_prompt_length=8, max_generated_length=4, num_requests=2),
    )

    assert package_model.attn_implementations == framework_model.attn_implementations == ["paged|eager"]
    assert package_config.resolved_attn == framework_config._attn_implementation == "paged|eager"
    assert package_manager.continuous_batching_config.__dict__ == _framework_fields(framework_manager.continuous_batching_config)
    assert package_manager.logit_processor.do_processing is framework_manager.logit_processor.do_processing is False
    assert package_manager.is_tp_driver is framework_manager.is_tp_driver is True
    assert package_manager.num_return_sequences == framework_manager.num_return_sequences == 1

    assert package_manager.add_request([1, 2, 3], max_new_tokens=2) == "req_0"
    assert framework_manager.add_request([1, 2, 3], max_new_tokens=2) == "req_0"
    package_state = package_manager.input_queue.get_nowait()
    framework_state = framework_manager.input_queue.get_nowait()
    assert package_state.request_id == framework_state.request_id == "req_0"
    assert package_state.initial_tokens == framework_state.initial_tokens == [1, 2, 3]
    assert package_state.max_new_tokens == framework_state.max_new_tokens == 2
    assert package_state.eos_token_id == framework_state.eos_token_id == 2
    assert package_state.status.name == framework_state.status.name == "PENDING"

    assert package_manager.add_requests([[1, 2], [3, 4, 5]], max_new_tokens=2) == ["req_1", "req_2"]
    assert framework_manager.add_requests([[1, 2], [3, 4, 5]], max_new_tokens=2) == ["req_1", "req_2"]
    package_order = [package_manager.input_queue.get_nowait().initial_tokens for _ in range(2)]
    framework_order = [framework_manager.input_queue.get_nowait().initial_tokens for _ in range(2)]
    assert package_order == framework_order == [[3, 4, 5], [1, 2]]

    package_manager.cancel_request("req_1")
    framework_manager.cancel_request("req_1")
    assert package_manager.cancel_queue.get_nowait() == framework_manager.cancel_queue.get_nowait() == "req_1"

    package_manager.output_router.output_queue.put(
        requests.GenerationOutput(
            request_id="req_0",
            prompt_ids=[1],
            generated_tokens=[2],
            status=requests.RequestStatus.FINISHED,
        )
    )
    framework_manager.output_router.output_queue.put(
        FrameworkGenerationOutput(
            request_id="req_0",
            prompt_ids=[1],
            generated_tokens=[2],
            status=FrameworkRequestStatus.FINISHED,
        )
    )
    package_result = package_manager.get_result()
    framework_result = framework_manager.get_result()
    assert package_result.request_id == framework_result.request_id == "req_0"
    assert package_result.generated_tokens == framework_result.generated_tokens == [2]
    assert package_result.status.name == framework_result.status.name == "FINISHED"


def test_register_result_handler_matches_framework():
    package_manager = object.__new__(continuous_api.ContinuousBatchingManager)
    package_manager.output_router = continuous_api.OutputRouter()
    framework_manager = object.__new__(FrameworkContinuousBatchingManager)
    framework_manager.output_router = FrameworkOutputRouter()

    async def _exercise(manager, output):
        received = []
        manager.register_result_handler(output.request_id, received.append)
        manager.output_router.deliver(output)
        await asyncio.sleep(0)
        return received, output.request_id in manager.output_router.result_handlers

    package_received, package_registered = asyncio.run(
        _exercise(
            package_manager,
            requests.GenerationOutput(
                request_id="async",
                prompt_ids=[1],
                generated_tokens=[2],
                status=requests.RequestStatus.FINISHED,
            ),
        )
    )
    framework_received, framework_registered = asyncio.run(
        _exercise(
            framework_manager,
            FrameworkGenerationOutput(
                request_id="async",
                prompt_ids=[1],
                generated_tokens=[2],
                status=FrameworkRequestStatus.FINISHED,
            ),
        )
    )
    assert [output.request_id for output in package_received] == ["async"]
    assert [output.request_id for output in framework_received] == ["async"]
    assert package_registered is framework_registered is False


def _make_processor_pair(**cb_overrides):
    config = _config(attn_implementation="paged|eager")
    package_cache, framework_cache, package_cb, framework_cb, config = _cache_pair(
        config, seed=123, **cb_overrides
    )
    package_processors, framework_processors = _make_logits_processors()
    package_gen_config = generation_config.GenerationConfig(
        do_sample=False, max_new_tokens=2, eos_token_id=2, pad_token_id=0, bos_token_id=1
    )
    framework_gen_config = FrameworkGenerationConfig(
        do_sample=False, max_new_tokens=2, eos_token_id=2, pad_token_id=0, bos_token_id=1
    )
    package_input = queue.Queue()
    framework_input = queue.Queue()
    package_router = continuous_api.OutputRouter()
    framework_router = FrameworkOutputRouter()
    package_processor = continuous_api.ContinuousBatchProcessor(
        cache=package_cache,
        config=config,
        generation_config=package_gen_config,
        continuous_batching_config=package_cb,
        logit_processor=package_processors,
        input_queue=package_input,
        cancel_queue=queue.Queue(),
        output_router=package_router,
        background_thread_status=continuous_api.BackgroundThreadStatus(),
        model_device=torch.device("cpu"),
        model_dtype=torch.float32,
        scheduler=scheduler.FIFOScheduler(package_cache, safety_margin=0.15, max_requests_per_batch=8),
        distributed_helper=distributed.DistributedHelper(None, None),
    )
    framework_processor = FrameworkContinuousBatchProcessor(
        cache=framework_cache,
        config=config,
        generation_config=framework_gen_config,
        continuous_batching_config=framework_cb,
        logit_processor=framework_processors,
        input_queue=framework_input,
        cancel_queue=queue.Queue(),
        output_router=framework_router,
        background_thread_status=FrameworkBackgroundThreadStatus(),
        model_device=torch.device("cpu"),
        model_dtype=torch.float32,
        scheduler=FrameworkFIFOScheduler(framework_cache, safety_margin=0.15, max_requests_per_batch=8),
        distributed_helper=FrameworkDistributedHelper(None, None),
    )
    return package_processor, framework_processor, package_input, framework_input, package_router, framework_router


def test_continuous_batch_processor_lifecycle_matches_framework():
    (
        package_processor,
        framework_processor,
        package_input,
        framework_input,
        package_router,
        framework_router,
    ) = _make_processor_pair()
    package_input.put(
        requests.RequestState("req", [1, 2, 3], max_new_tokens=2, eos_token_id=2, streaming=True)
    )
    framework_input.put(
        FrameworkRequestState("req", [1, 2, 3], max_new_tokens=2, eos_token_id=2, streaming=True)
    )

    assert package_processor.prepare_next_batch() is True
    assert framework_processor.prepare_next_batch() is True
    _assert_model_kwargs_equal(
        package_processor.inputs_and_outputs.get_model_kwargs(),
        framework_processor.inputs_and_outputs.get_model_kwargs(),
    )

    package_processor.inputs_and_outputs.output_ids[0, 0] = 7
    framework_processor.inputs_and_outputs.output_ids[0, 0] = 7
    package_processor.update_batch()
    framework_processor.update_batch()
    package_state = package_processor.scheduler.active_requests["req"]
    framework_state = framework_processor.scheduler.active_requests["req"]
    assert package_state.status.name == framework_state.status.name == "DECODING"
    assert package_state.generated_tokens == framework_state.generated_tokens == [7]
    assert package_state.tokens_to_process == framework_state.tokens_to_process == [7]
    package_output = package_router.output_queue.get_nowait()
    framework_output = framework_router.output_queue.get_nowait()
    assert package_output.request_id == framework_output.request_id == "req"
    assert package_output.generated_tokens == framework_output.generated_tokens == [7]
    assert package_output.status.name == framework_output.status.name == "DECODING"

    assert package_processor.prepare_next_batch() is True
    assert framework_processor.prepare_next_batch() is True
    _assert_model_kwargs_equal(
        package_processor.inputs_and_outputs.get_model_kwargs(),
        framework_processor.inputs_and_outputs.get_model_kwargs(),
    )

    package_processor.inputs_and_outputs.output_ids[0, 0] = 2
    framework_processor.inputs_and_outputs.output_ids[0, 0] = 2
    package_processor.update_batch()
    framework_processor.update_batch()
    assert "req" not in package_processor.scheduler.active_requests
    assert "req" not in framework_processor.scheduler.active_requests
    package_final = package_router.output_queue.get_nowait()
    framework_final = framework_router.output_queue.get_nowait()
    assert package_final.generated_tokens == framework_final.generated_tokens == [7, 2]
    assert package_final.status.name == framework_final.status.name == "FINISHED"
    assert package_processor.cache.compute_free_capacity() == pytest.approx(
        framework_processor.cache.compute_free_capacity()
    )


def test_continuous_mixin_lifecycle():
    config = _manager_config()
    model = _FakeContinuousModel(config, generation_primitives.LogitsProcessorList)
    model.generation_config = generation_config.GenerationConfig(
        do_sample=False,
        max_new_tokens=2,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
        num_return_sequences=1,
    )
    manager = model.init_continuous_batching(
        continuous_batching_config=_package_batch_config(**_manager_cb_kwargs())
    )
    assert isinstance(manager, continuous_api.ContinuousBatchingManager)
    assert manager.model is model
    assert model.config.resolved_attn == "paged|eager"

    model._cached_continuous_batching_manager = manager
    assert model.init_continuous_batching() is manager
    changed = _manager_cb_kwargs()
    changed["max_requests_per_batch"] = 1
    with pytest.raises(ValueError, match="Batch limits changed"):
        model.init_continuous_batching(continuous_batching_config=_package_batch_config(**changed))
    model.destroy_cached_continuous_batching_manager()
    assert not hasattr(model, "_cached_continuous_batching_manager")

    class _FakeContextManager:
        def __init__(self):
            self.calls = []
            self.warmed_up = False

        def warmup(self):
            self.calls.append("warmup")
            self.warmed_up = True

        def start(self):
            self.calls.append("start")

        def stop(self, **kwargs):
            self.calls.append(("stop", kwargs))

        def destroy(self):
            self.calls.append("destroy")

    model.init_continuous_batching = lambda **kwargs: _FakeContextManager()
    context_model = model
    fake_manager = context_model.init_continuous_batching()
    context_model.init_continuous_batching = lambda **kwargs: fake_manager
    with context_model.continuous_batching_context_manager(
        block=False, timeout=3, persistent_manager=False, warmup=True
    ) as yielded:
        assert yielded is fake_manager
    assert fake_manager.calls == [
        "warmup",
        "start",
        ("stop", {"block": False, "timeout": 3, "keep_for_next_session": False}),
        "destroy",
    ]

    persistent_manager = _FakeContextManager()
    context_model.init_continuous_batching = lambda **kwargs: persistent_manager
    with context_model.continuous_batching_context_manager(
        block=True, timeout=None, persistent_manager=True, warmup=False
    ) as yielded:
        assert yielded is persistent_manager
    assert persistent_manager.calls == [
        "start",
        ("stop", {"block": True, "timeout": None, "keep_for_next_session": True}),
    ]


@pytest.mark.parametrize("progress_bar,level", [(False, logging.INFO), (True, logging.DEBUG), (True, logging.INFO)])
def test_generate_batch_matches_framework(monkeypatch, progress_bar, level):
    progress = MagicMock()
    monkeypatch.setattr(continuous_api, "tqdm", progress)
    monkeypatch.setattr(continuous_api, "logger", logging.Logger("batch-test", level))

    class _FakeResultManager:
        def __init__(self, results):
            self.results = list(results)
            self.added = None

        def add_requests(self, inputs, max_new_tokens=None, record_timestamps=False, **kwargs):
            self.added = (inputs, max_new_tokens, record_timestamps, kwargs)
            return [f"req_{index}" for index in range(len(inputs))]

        def get_result(self, timeout=None):
            return self.results.pop(0) if self.results else None

        def is_running(self):
            return False

    class _PackageHarness(continuous_api.ContinuousMixin):
        def __init__(self, manager, gen_config):
            self._manager = manager
            self.generation_config = gen_config
            self.context_kwargs = None

        @contextmanager
        def continuous_batching_context_manager(self, **kwargs):
            self.context_kwargs = kwargs
            yield self._manager

    class _FrameworkHarness(FrameworkContinuousMixin):
        def __init__(self, manager, gen_config):
            self._manager = manager
            self.generation_config = gen_config
            self.context_kwargs = None

        @contextmanager
        def continuous_batching_context_manager(self, **kwargs):
            self.context_kwargs = kwargs
            yield self._manager

    package_gen_config = generation_config.GenerationConfig(
        do_sample=False, max_new_tokens=2, eos_token_id=2, num_return_sequences=1
    )
    framework_gen_config = FrameworkGenerationConfig(
        do_sample=False, max_new_tokens=2, num_return_sequences=1
    )
    package_manager = _FakeResultManager(
        [
            requests.GenerationOutput(
                request_id="req_1",
                prompt_ids=[3, 4],
                generated_tokens=[9],
                status=requests.RequestStatus.FINISHED,
            ),
            requests.GenerationOutput(
                request_id="req_0",
                prompt_ids=[1, 2],
                generated_tokens=[8],
                status=requests.RequestStatus.FINISHED,
            ),
        ]
    )
    framework_manager = _FakeResultManager(
        [
            FrameworkGenerationOutput(
                request_id="req_1",
                prompt_ids=[3, 4],
                generated_tokens=[9],
                status=FrameworkRequestStatus.FINISHED,
            ),
            FrameworkGenerationOutput(
                request_id="req_0",
                prompt_ids=[1, 2],
                generated_tokens=[8],
                status=FrameworkRequestStatus.FINISHED,
            ),
        ]
    )
    package_harness = _PackageHarness(package_manager, package_gen_config)
    framework_harness = _FrameworkHarness(framework_manager, framework_gen_config)

    limits = BatchConfig(batch=2, max_batch_tokens=16)
    package_results = package_harness.generate_batch(
        [[1, 2], [3, 4]],
        max_new_tokens=3,
        record_timestamps=True,
        progress_bar=progress_bar,
        warmup=False,
        batching=limits,
    )
    if progress_bar and level > logging.DEBUG:
        progress.assert_called_once_with(total=2, desc="Solving 2 requests", unit="request")
        assert progress.return_value.__enter__.return_value.update.call_args_list == [call(1), call(1)]
        progress.return_value.__exit__.assert_called_once()
    else:
        progress.assert_not_called()
    framework_results = framework_harness.generate_batch(
        [[1, 2], [3, 4]],
        max_new_tokens=3,
        record_timestamps=True,
        progress_bar=False,
        warmup=False,
    )
    assert list(package_results) == list(framework_results) == ["req_0", "req_1"]
    assert [output.generated_tokens for output in package_results.values()] == [[8], [9]]
    assert [output.generated_tokens for output in framework_results.values()] == [[8], [9]]
    assert package_harness.context_kwargs["continuous_batching_config"].batching is limits
    assert package_manager.added == framework_manager.added
    assert package_harness.context_kwargs["warmup"] is framework_harness.context_kwargs["warmup"] is False
    assert package_harness.context_kwargs["block"] is framework_harness.context_kwargs["block"] is True
    assert package_harness.context_kwargs["timeout"] == framework_harness.context_kwargs["timeout"] == 5
    package_hints = package_harness.context_kwargs["workload_hints"]
    framework_hints = framework_harness.context_kwargs["workload_hints"]
    assert vars(package_hints) == vars(framework_hints)
    with pytest.raises(ValueError, match="Set batching once"):
        package_harness.generate_batch([], batching=BatchConfig(), continuous_batching_config=_package_batch_config(**_cb_kwargs()))
    with pytest.raises(TypeError, match="BatchConfig"):
        package_harness.generate_batch([], **{"max_requests_per_batch": 4})
    assert package_harness.generate_batch([], progress_bar=False) == {}
    assert framework_harness.generate_batch([], progress_bar=False) == {}


@pytest.mark.parametrize("features, expected", [
    (EAGER, "paged|eager"),
    (EAGER | FLASH2, "flash_attention_2"),
    (EAGER | FLASH2 | {FEATURE.ATTN_FLASH3}, "flash_attention_3"),
])
def test_auto_flash_switch_respects_port_versions(monkeypatch, features, expected):
    monkeypatch.setattr(continuous_api, "is_flash_attn_3_available", lambda **kwargs: True)
    monkeypatch.setattr(continuous_api, "is_flash_attn_2_available", lambda **kwargs: True)
    changes = []
    model = SimpleNamespace(
        config=SimpleNamespace(resolved_attn="eager"),
        dtype=torch.float16,
        attn_features=features,
        set_attn_implementation=changes.append,
    )
    manager = SimpleNamespace()
    continuous_api.ContinuousBatchingManager.switch_to_cb_friendly_attn(manager, model)
    assert changes == [expected]
    assert manager._original_attn_impl == "eager"
