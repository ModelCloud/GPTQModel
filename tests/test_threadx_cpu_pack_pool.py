# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tests for the GIL-aware CPU packing process pool in ``utils.threadx``."""

import os
import time

import pytest

from gptqmodel.utils import threadx
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config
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


def _barrier_order_key(task: tuple) -> tuple:
    value, directory, parties = task
    marker = os.path.join(directory, f"{os.getpid()}.pid")
    with open(marker, "w", encoding="utf-8"):
        pass
    deadline = time.monotonic() + 15.0
    while len(os.listdir(directory)) < parties:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.005)
    return (value, os.getpid())


@pytest.fixture(autouse=True)
def _clean_pool():
    saved_kernel = get_kernel_config()
    configure_kernel(None)
    shutdown_cpu_process_pool(wait=True)
    try:
        yield
    finally:
        shutdown_cpu_process_pool(wait=True)
        configure_kernel(saved_kernel)


def test_workers_config_override():
    configure_kernel(KernelConfig(cpu_pack_workers=5))
    assert cpu_pack_workers() == 5
    assert cpu_pack_enabled() is True

    configure_kernel(KernelConfig(cpu_pack_workers=0))
    assert cpu_pack_workers() == 0
    assert cpu_pack_enabled() is False

    configure_kernel(KernelConfig(cpu_pack_workers=1))
    assert cpu_pack_workers() == 1
    assert cpu_pack_enabled() is False


def test_start_method_comes_from_kernel_config():
    from gptqmodel import _RETIRED_KERNEL_ENV_VARS

    assert "GPTQMODEL_CPU_PACK_WORKERS" in _RETIRED_KERNEL_ENV_VARS
    assert "GPTQMODEL_CPU_PACK_START_METHOD" in _RETIRED_KERNEL_ENV_VARS
    assert KernelConfig().cpu_pack_start_method is None
    configure_kernel(KernelConfig(cpu_pack_start_method="spawn"))
    assert threadx._cpu_pack_default_start_method() == "spawn"
    assert threadx._cpu_pack_default_start_method("fork") == "fork"
    with pytest.raises(ValueError):
        KernelConfig(cpu_pack_start_method="bogus")
    with pytest.raises(ValueError):
        KernelConfig(cpu_pack_workers=-1)


def test_workers_default_disabled_without_gil(monkeypatch):
    monkeypatch.setattr(threadx, "has_gil_disabled", lambda: True)
    assert cpu_pack_workers() == 0


def test_workers_default_leaves_headroom(monkeypatch):
    monkeypatch.setattr(threadx, "has_gil_disabled", lambda: False)
    assert cpu_pack_workers(total=8) == 2
    assert cpu_pack_workers(total=2) == 0
    assert cpu_pack_workers(total=36) == 8
    assert cpu_pack_workers(total=128) == 8


def test_worker_threads_keep_the_pool_near_the_core_count(monkeypatch):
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


def test_parallel_map_runs_in_separate_processes(tmp_path):
    items = list(range(16))
    tasks = [(value, str(tmp_path), 3) for value in items]
    results = cpu_parallel_map(_barrier_order_key, tasks, workers=3)
    # Results keep their input slot even though workers complete out of order.
    assert [value for value, _pid in results] == items
    pids = {pid for _value, pid in results}
    assert os.getpid() not in pids
    assert len(pids) == 3


def test_parallel_map_serial_when_disabled():
    configure_kernel(KernelConfig(cpu_pack_workers=0))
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
