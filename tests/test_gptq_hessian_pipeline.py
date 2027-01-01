# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Focused Hessian pipeline tests for stream-safe reuse and factor caching."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import HessianConfig, QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ, SharedHessianFactorCache


def _task(*, chunk_size=3, staging_dtype=torch.float32, qcfg=None, out_features=4):
    module = torch.nn.Linear(8, out_features, bias=False)
    config = qcfg or QuantizeConfig(
        hessian=HessianConfig(
            chunk_size=chunk_size,
            staging_dtype=staging_dtype,
        )
    )
    return GPTQ(module, config)


def test_hessian_accumulation_matches_float64_oracle():
    torch.manual_seed(4)
    task = _task(chunk_size=3)
    samples = torch.randn(11, 8, dtype=torch.float16)
    task.add_batch(samples, torch.empty(0))
    actual = task.finalize_hessian()

    samples64 = samples.to(torch.float64)
    oracle = 2.0 * (samples64.T @ samples64) / samples64.shape[0]
    normalized_error = torch.linalg.vector_norm(actual.to(torch.float64) - oracle) / torch.linalg.vector_norm(oracle)

    assert torch.isfinite(actual).all()
    assert float(normalized_error) <= 1e-6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unchunked_capture_keeps_hessian_and_codes_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator().manual_seed(8628)
    layer = torch.nn.Linear(32, 8, bias=False, device=device)
    layer.weight.data.copy_(torch.randn(8, 32, generator=generator) * 0.2)
    batches = [torch.randn(96, 32, generator=generator) for _ in range(2)]
    batches[0][:, :16] += 0.7 * batches[0][:, 16:]
    inputs = torch.cat(batches).double()
    oracle = 2 * (inputs.T @ inputs) / len(inputs)
    cfg = QuantizeConfig(bits=4, group_size=8, desc_act=False, offload=OffloadConfig(enabled=False))
    packets = []
    for enabled in (False, True):
        task = GPTQ(layer, cfg)
        task.quantizer.configure(perchannel=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            for batch in batches:
                task.add_batch(batch.to(device), None)
        actual = task.finalize_hessian().cpu().double()
        assert (actual - oracle).norm() / oracle.norm() <= 1e-6
        packets.append(task.quantize(blocksize=8)[:4])
    for expected, actual in zip(*packets):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bf16_activations_never_stage_to_fp16_range():
    """A bf16 activation above fp16's max must not become inf during staging."""

    torch.manual_seed(6)
    task = _task(chunk_size=64, staging_dtype=torch.float16)
    samples = torch.randn(64, 8, dtype=torch.bfloat16)
    samples[:, 3] = samples[:, 3] * 1e5

    assert task.preferred_staging_dtype(samples.dtype, samples.device) != torch.float16

    task.add_batch(samples, torch.empty(0))
    actual = task.finalize_hessian()

    samples64 = samples.to(torch.float64)
    oracle = 2.0 * (samples64.T @ samples64) / samples64.shape[0]
    normalized_error = torch.linalg.vector_norm(actual.to(torch.float64) - oracle) / torch.linalg.vector_norm(oracle)

    assert torch.isfinite(actual).all()
    assert float(normalized_error) <= 1e-6


def test_shared_factor_cache_is_single_flight_on_cpu():
    cache = SharedHessianFactorCache(generation=3, cohort="attn")
    calls = 0

    def producer():
        nonlocal calls
        calls += 1
        return torch.arange(4, dtype=torch.float32), 0.01, torch.ones(4)

    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda _: cache.get_or_compute(("factor", 8), producer), range(8)))

    assert calls == 1
    assert all(torch.equal(values[0][0], value[0]) for value in values[1:])


def test_shared_factor_cache_does_not_retain_failed_build():
    cache = SharedHessianFactorCache(generation=3, cohort="attn")
    calls = 0

    def producer():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("factor build failed")
        return torch.eye(2), 0.01, torch.ones(2)

    with pytest.raises(RuntimeError, match="factor build failed"):
        cache.get_or_compute(("factor", 2), producer)
    factor, _, _ = cache.get_or_compute(("factor", 2), producer)

    assert calls == 2
    assert torch.equal(factor, torch.eye(2))


def test_free_detaches_shared_factor_caches_from_lingering_tasks():
    tasks = {}
    factor_refs = []

    for group_index in range(2):
        cache = SharedHessianFactorCache(generation=group_index, cohort=f"group-{group_index}")
        factor = torch.full((4, 4), float(group_index + 1))
        cache.get_or_compute(
            ("factor", group_index),
            lambda factor=factor: (factor, 0.01, torch.ones(4)),
        )
        factor_refs.append(weakref.ref(factor))
        for member_index in range(3):
            task = _task()
            task.attach_shared_hessian_cache(cache)
            tasks[f"group-{group_index}-{member_index}"] = task
        del factor

    del cache
    for task in tasks.values():
        task.free()
    gc.collect()

    assert all(factor_ref() is None for factor_ref in factor_refs)


def test_quantize_releases_deferred_sources_before_inverse():
    task = _task(chunk_size=None)
    task.quantizer.configure(perchannel=True)
    task.H = torch.eye(task.columns)
    task.nsamples = 1
    task.finalize_hessian = lambda target_device=None: task.H

    class _PendingEvent:
        synchronized = False

        def synchronize(self):
            self.synchronized = True

    event = _PendingEvent()
    task._deferred_hessian_sources.append((torch.ones(2), event))

    task.quantize(blocksize=4)

    assert event.synchronized
    assert task._deferred_hessian_sources == []


def test_cuda_producer_event_is_synchronized_at_cpu_consumption_boundary():
    task = _task(chunk_size=None)

    class _FakeEvent:
        synchronized = False

        def synchronize(self):
            self.synchronized = True

    event = _FakeEvent()
    task._hessian_ready_event = event

    task._wait_hessian_ready(torch.device("cpu"))

    assert event.synchronized


@pytest.mark.parametrize("ordering", ["natural", "desc_act", "act_group_aware"])
def test_shared_cached_quantization_matches_uncached_and_factors_once(monkeypatch, ordering):
    torch.manual_seed(9)
    config = QuantizeConfig(
        bits=4,
        group_size=3,
        desc_act=ordering == "desc_act",
        act_group_aware=ordering == "act_group_aware",
    )
    weights = [torch.nn.Linear(8, 6, bias=False) for _ in range(2)]
    cached = [_task(chunk_size=None, qcfg=config, out_features=6) for _ in range(2)]
    uncached = [_task(chunk_size=None, qcfg=config, out_features=6) for _ in range(2)]
    for source, target in zip(weights, cached):
        target.module.weight.data.copy_(source.weight.data)
    for source, target in zip(weights, uncached):
        target.module.weight.data.copy_(source.weight.data)
    for task in cached + uncached:
        task.quantizer.configure(perchannel=True)

    samples = torch.randn(24, 8)
    for task in cached + uncached:
        task.add_batch(samples, torch.empty(0))
    cache = SharedHessianFactorCache(generation=11, cohort="qkv")
    for task in cached:
        task.attach_shared_hessian_cache(cache)

    original_cholesky = torch.linalg.cholesky
    original_cholesky_ex = torch.linalg.cholesky_ex
    calls = 0
    probe_calls = 0

    def counted_cholesky(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_cholesky(*args, **kwargs)

    def counted_cholesky_ex(*args, **kwargs):
        nonlocal probe_calls
        probe_calls += 1
        return original_cholesky_ex(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky", counted_cholesky)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", counted_cholesky_ex)
    cached_results = [task.quantize() for task in cached]
    cached_factor_calls = calls
    cached_probe_calls = probe_calls
    uncached_results = [task.quantize() for task in uncached]
    uncached_factor_calls = calls - cached_factor_calls
    uncached_probe_calls = probe_calls - cached_probe_calls

    assert cached_probe_calls == 1
    assert cached_factor_calls == 1
    assert uncached_probe_calls == 2
    assert uncached_factor_calls == 2
    for cached_result, uncached_result in zip(cached_results, uncached_results):
        for cached_value, uncached_value in zip(cached_result[:4], uncached_result[:4]):
            if isinstance(cached_value, torch.Tensor):
                assert torch.equal(cached_value, uncached_value)
            else:
                assert cached_value == uncached_value
        assert cached_result[6] == uncached_result[6]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_hessian_chunk_does_not_call_device_synchronize(monkeypatch):
    device = torch.device("cuda")
    task = _task(chunk_size=2, staging_dtype=torch.float32)
    task.module.to(device)
    samples = torch.randn(7, 8, device=device, dtype=torch.float16)

    def forbidden(*args, **kwargs):
        raise AssertionError("Hessian chunk path must use events, not device synchronize")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    _, hessian, _ = task.process_batch(samples)
    assert hessian is not None
    torch.cuda.current_stream(device).synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_workspace_reuse_across_streams():
    device = torch.device("cuda")
    task = _task(chunk_size=2, staging_dtype=torch.float32)
    task.module.to(device)
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    # Produce each input on its consumer stream. The two forwards still
    # overlap and exercise workspace reuse without racing input generation.
    captures = []
    for stream in (stream_a, stream_b):
        with torch.cuda.stream(stream):
            sample = torch.randn(7, 8, device=device, dtype=torch.float16)
            _, hessian, _ = task.process_batch(sample)
            captures.append((hessian, sample))
    stream_a.synchronize()
    stream_b.synchronize()

    for actual, sample in captures:
        assert actual is not None
        oracle_input = sample.reshape(-1, 8).to(torch.float32)
        oracle = oracle_input.T @ oracle_input
        torch.testing.assert_close(actual, oracle, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_embedding_hessian_materialization_waits_for_prior_stream():
    device = torch.device("cuda")
    task = GPTQ(torch.nn.Embedding(8, 4, device=device), QuantizeConfig())
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)

    first = torch.tensor([[0, 1, 1, 3]], dtype=torch.long)
    second = torch.tensor([[1, 4]], dtype=torch.long)

    with torch.cuda.stream(stream_a):
        task.add_batch(first.to(device), None)
        # Keep the first materialization in flight while the second stream
        # appends a batch and tries to consume the prior diagonal.
        torch.cuda._sleep(50_000_000)
        task.materialize_global_hessian(target_device=device)

    with torch.cuda.stream(stream_b):
        task.add_batch(second.to(device), None)
        task.materialize_global_hessian(target_device=device)

    stream_a.synchronize()
    stream_b.synchronize()

    expected = 2.0 * torch.tensor([1, 3, 0, 1, 1, 0, 0, 0], device=device) / 6.0
    torch.testing.assert_close(task.finalize_hessian(target_device=device), expected)


class _CountingHessianEvent:
    def __init__(self):
        self.synchronizations = 0

    def synchronize(self):
        self.synchronizations += 1


def test_shared_capture_preserves_readiness_until_last_owner_releases():
    leader = _task()
    follower = _task()
    follower.share_hessian_state_from(leader)
    state = leader._hessian_state
    partial_event = _CountingHessianEvent()
    final_event = _CountingHessianEvent()
    source_event = _CountingHessianEvent()
    leader.H = torch.eye(leader.columns)
    leader._device_hessian_partial_ready[torch.device("cpu")] = partial_event
    leader._hessian_ready_event = final_event
    leader._deferred_hessian_sources = [(torch.ones(2, 2), source_event)]

    assert follower._device_hessian_partial_ready is leader._device_hessian_partial_ready
    assert follower._hessian_ready_event is final_event
    assert follower._deferred_hessian_sources is leader._deferred_hessian_sources
    leader.free()
    assert follower.H is not None
    assert follower._device_hessian_partial_ready[torch.device("cpu")] is partial_event
    assert source_event.synchronizations == 0

    follower.free()
    assert source_event.synchronizations == 1
    assert state.hessian is None
    assert not state.device_partial_ready
    assert state.ready_event is None
    assert not state.deferred_sources


def test_capture_snapshot_waits_for_partial_event_and_preserves_capture():
    task = _task(chunk_size=3)
    rows = torch.arange(88, dtype=torch.float32).reshape(11, 8) / 17
    task.add_batch(rows, torch.empty(0))
    event = _CountingHessianEvent()
    task._device_hessian_partial_ready[torch.device("cpu")] = event
    partial = task._device_hessian_partials[torch.device("cpu")]
    before = partial.clone()

    actual = task.snapshot_hessian(torch.device("cpu"))
    rows64 = rows.to(torch.float64)
    oracle = 2.0 * (rows64.T @ rows64) / rows64.shape[0]
    normalized_error = torch.linalg.vector_norm(actual.to(torch.float64) - oracle) / torch.linalg.vector_norm(oracle)
    assert float(normalized_error) <= 1e-6
    assert event.synchronizations == 1
    assert task.H is None
    assert task.nsamples == rows.shape[0]
    assert torch.equal(partial, before)
    assert task._hessian_dirty


def test_capture_snapshot_waits_for_materialized_hessian_event():
    task = _task()
    task.H = torch.eye(task.columns)
    event = _CountingHessianEvent()
    task._hessian_ready_event = event

    snapshot = task.snapshot_hessian(torch.device("cpu"))

    assert event.synchronizations == 1
    assert torch.equal(snapshot, torch.eye(task.columns))
    assert task._hessian_ready_event is event
