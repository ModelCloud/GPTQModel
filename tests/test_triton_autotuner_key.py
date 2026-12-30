# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The autotuner cache key must separate dtype, strides and K divisibility.

A config benchmarked for one dtype or one K alignment must never be reused
for another because the tile may be incompatible with the new shape.
"""

import threading

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from gptqmodel.nn_modules.triton_utils.custom_autotune import CustomizedTritonAutoTuner  # noqa: E402


class _Config:
    pre_hook = None

    def __init__(self, name, block_k):
        self.name = name
        self.num_warps = 1
        self.num_stages = 1
        self.kwargs = {"BLOCK_SIZE_K": block_k}

    def __repr__(self):
        return self.name


class _FakeFn:
    def run(self, *args, **kwargs):
        return None


def _tuner(configs, *, key=("M", "N", "K")):
    return CustomizedTritonAutoTuner(
        _FakeFn(), ["x", "M", "N", "K"], configs, list(key), None,
        nearest_power_of_two=True,
    )


def test_dtype_change_is_a_new_cache_entry(monkeypatch):
    fp16_cfg = _Config("fp16", 64)
    bf16_cfg = _Config("bf16", 128)
    tuner = _tuner([fp16_cfg, bf16_cfg])

    def bench(self, *args, config, **meta):
        x = args[0]
        best = fp16_cfg if x.dtype == torch.float16 else bf16_cfg
        return 1.0 if config is best else 2.0

    monkeypatch.setattr(CustomizedTritonAutoTuner, "_bench", bench)

    fp16 = torch.empty(1, dtype=torch.float16)
    bf16 = torch.empty(1, dtype=torch.bfloat16)
    tuner.run(fp16, 1, 128, 1024)
    assert tuner.best_config is fp16_cfg
    tuner.run(bf16, 1, 128, 1024)
    assert tuner.best_config is bf16_cfg
    assert len(tuner.cache) == 2


def test_rounded_k_collision_keeps_divisibility_classes_apart(monkeypatch):
    bk64 = _Config("bk64", 64)
    bk128 = _Config("bk128", 128)
    tuner = _tuner([bk64, bk128])

    def bench(self, *args, config, **meta):
        k = args[3]
        block = config.kwargs["BLOCK_SIZE_K"]
        legal = k % block == 0
        if block == 128 and legal:
            return 1.0
        return 2.0 if legal else 1e9

    monkeypatch.setattr(CustomizedTritonAutoTuner, "_bench", bench)

    x = torch.empty(1, dtype=torch.float16)
    # Both round to key 1024, but only K=1024 is divisible by BLOCK_SIZE_K=128.
    tuner.run(x, 1, 128, 1024)
    assert tuner.best_config is bk128
    tuner.run(x, 1, 128, 1088)
    assert tuner.best_config is bk64
    assert len(tuner.cache) == 2


def test_best_config_and_timings_are_thread_local():
    tuner = _tuner([_Config("a", 32), _Config("b", 64)])
    seen = {}

    def worker():
        tuner.best_config = "worker"
        tuner.bench_time = 1.25
        tuner.configs_timings = {"worker": 1.25}
        seen["best"] = tuner.best_config

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=10)
    assert seen["best"] == "worker"
    assert tuner.best_config is None
    assert tuner.bench_time is None
    assert tuner.configs_timings is None


def test_resource_limit_and_successful_timings_are_comparable(monkeypatch):
    import triton

    large, small = _Config("large", 128), _Config("small", 64)
    tuner = _tuner([large, small])

    def benchmark(kernel, **kwargs):
        kernel()
        return [1.0, 0.9, 1.1]

    def run(*args, BLOCK_SIZE_K, **kwargs):
        if BLOCK_SIZE_K == 128:
            raise triton.OutOfResources(128, 64, "shared memory")

    monkeypatch.setattr(triton.testing, "do_bench", benchmark)
    monkeypatch.setattr(tuner.fn, "run", run)
    tuner.run(torch.empty(1), 1, 128, 1024)
    assert tuner.best_config is small
