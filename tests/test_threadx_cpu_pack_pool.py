# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tests for the GIL-aware CPU packing process pool in ``utils.threadx``."""

import os

import pytest

from gptqmodel.utils import threadx
from gptqmodel.utils.threadx import (
    CpuProcessPool,
    cpu_pack_enabled,
    cpu_pack_threads,
    cpu_pack_workers,
    cpu_parallel_map,
    get_cpu_process_pool,
    shutdown_cpu_process_pool,
)


def _square(value: int) -> int:
    return value * value


def _fail_on_three(value: int) -> int:
    if value == 3:
        raise ValueError(f"boom: {value}")
    return value


def _worker_thread_count(_value: int) -> int:
    import torch

    return torch.get_num_threads()


def _order_key(value: int) -> tuple:
    return (value, os.getpid())


@pytest.fixture(autouse=True)
def _clean_pool():
    shutdown_cpu_process_pool(wait=True)
    yield
    shutdown_cpu_process_pool(wait=True)


def test_workers_env_override(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "5")
    assert cpu_pack_workers() == 5
    assert cpu_pack_enabled() is True

    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "0")
    assert cpu_pack_workers() == 0
    assert cpu_pack_enabled() is False

    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "1")
    assert cpu_pack_workers() == 1
    assert cpu_pack_enabled() is False


def test_workers_default_disabled_without_gil(monkeypatch):
    monkeypatch.delenv("GPTQMODEL_CPU_PACK_WORKERS", raising=False)
    monkeypatch.setattr(threadx, "has_gil_disabled", lambda: True)
    assert cpu_pack_workers() == 0


def test_workers_default_leaves_headroom(monkeypatch):
    monkeypatch.delenv("GPTQMODEL_CPU_PACK_WORKERS", raising=False)
    monkeypatch.setattr(threadx, "has_gil_disabled", lambda: False)
    assert cpu_pack_workers(total=8) == 2
    assert cpu_pack_workers(total=2) == 0
    assert cpu_pack_workers(total=36) == 8
    assert cpu_pack_workers(total=128) == 8


def test_worker_threads_keep_the_pool_near_the_core_count(monkeypatch):
    monkeypatch.delenv("GPTQMODEL_CPU_PACK_WORKERS", raising=False)
    monkeypatch.setattr(threadx, "has_gil_disabled", lambda: False)
    for total in (8, 16, 36, 64, 128):
        workers = cpu_pack_workers(total=total)
        threads = cpu_pack_threads(workers, total=total)
        assert workers >= 2
        assert threads >= 1
        # The ceil keeps the pool near the core count instead of far above it.
        assert workers * threads < total + workers

    assert cpu_pack_threads(8, total=36) == 5
    assert cpu_pack_threads(2, total=8) == 4
    assert cpu_pack_threads(2, total=128) == 8
    assert cpu_pack_threads(1, total=36) == 1


def test_get_cpu_process_pool_sizes_worker_intraop_teams():
    pool = get_cpu_process_pool(workers=2)
    assert pool is not None
    expected = cpu_pack_threads(2)
    assert pool.intraop_threads == expected
    assert pool.map(_worker_thread_count, [0, 1]) == [expected, expected]


def test_parallel_map_matches_serial_and_preserves_order():
    items = list(range(24))
    parallel = cpu_parallel_map(_square, items, workers=3)
    assert parallel == [value * value for value in items]


def test_parallel_map_runs_in_separate_processes():
    items = list(range(16))
    results = cpu_parallel_map(_order_key, items, workers=3)
    # Results keep their input slot even though workers complete out of order.
    assert [value for value, _pid in results] == items
    pids = {pid for _value, pid in results}
    assert os.getpid() not in pids
    assert 1 < len(pids) <= 3


def test_parallel_map_serial_when_disabled(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "0")
    assert cpu_parallel_map(_order_key, [1, 2], workers=0) == [(1, os.getpid()), (2, os.getpid())]


def test_pool_propagates_worker_errors():
    with CpuProcessPool(workers=2) as pool:
        with pytest.raises(ValueError, match="boom"):
            pool.map(_fail_on_three, [1, 2, 3, 4])


def test_pool_caps_intraop_threads():
    with CpuProcessPool(workers=2, intraop_threads=1) as pool:
        assert pool.map(_worker_thread_count, [0, 1]) == [1, 1]


def test_get_cpu_process_pool_reuses_instance():
    pool = get_cpu_process_pool(workers=2)
    assert pool is not None
    assert get_cpu_process_pool(workers=2) is pool
    shutdown_cpu_process_pool(wait=True)
    assert get_cpu_process_pool(workers=1) is None


def test_pool_context_manager_shuts_down():
    with CpuProcessPool(workers=2) as pool:
        assert pool.map(_square, [1, 2, 3]) == [1, 4, 9]
    assert pool._pool is None


def test_shutdown_cancels_inflight_prewarm_before_pool_publication(monkeypatch):
    import threading

    from gptqmodel.utils import cptc_cpu

    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "2")
    entered = threading.Event()
    release = threading.Event()
    spawn_attempts = 0
    real_pool_cls = threadx.CpuProcessPool

    def spy_pool(*args, **kwargs):
        nonlocal spawn_attempts
        spawn_attempts += 1
        return real_pool_cls(*args, **kwargs)

    def gated_cpu_ops():
        entered.set()
        release.wait(timeout=10.0)
        return None

    monkeypatch.setattr(cptc_cpu, "cpu_ops", gated_cpu_ops)
    monkeypatch.setattr(threadx, "CpuProcessPool", spy_pool)

    assert threadx.prewarm_cpu_process_pool(warm_cptc_encoder=True) is True
    assert entered.wait(timeout=10.0)
    prewarm_thread = threadx._PREWARM_THREAD
    assert prewarm_thread is not None

    # Early teardown while prewarm is still in flight must prevent pool publication.
    shutdown_cpu_process_pool(wait=False)
    release.set()
    prewarm_thread.join(timeout=10.0)

    assert not prewarm_thread.is_alive()
    assert spawn_attempts == 0
    assert threadx._CPU_PROCESS_POOL is None


def test_cptc_yaqa_failed_calibration_shuts_down_pool_and_allows_retry(monkeypatch, tmp_path):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel import CalibrationConfig, CPTCConfig, GPTQModel
    from tests.tiny_tokenizer import write_tiny_tokenizer

    monkeypatch.setenv("GPTQMODEL_CPU_PACK_WORKERS", "2")
    shutdown_cpu_process_pool(wait=True)
    assert threadx._CPU_PROCESS_POOL is None

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)

    qcfg = CPTCConfig(yaqa=True, offload_to_disk=False, device="cpu")
    model = GPTQModel.load(str(tmp_path), qcfg, dtype=torch.float32)

    # First attempt rejects all samples before the looper runs; worker pool must not leak.
    with pytest.raises(ValueError, match="empty after"):
        model.quantize(CalibrationConfig(dataset=[[1, 2]], min_length=10))
    if threadx._PREWARM_THREAD is not None:
        threadx._PREWARM_THREAD.join(timeout=60)
    assert threadx._CPU_PROCESS_POOL is None
    assert not model.quantized

    # Reusing the same loaded model on a valid calibration dataset succeeds and cleans up workers.
    valid_sample = list(range(4, 20))
    model.quantize(CalibrationConfig(dataset=[valid_sample], batch_size=1, min_length=4))
    assert model.quantized
    if threadx._PREWARM_THREAD is not None:
        threadx._PREWARM_THREAD.join(timeout=60)
    assert threadx._CPU_PROCESS_POOL is None
