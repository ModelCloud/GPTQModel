# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The autotuner cache key must separate dtype, strides and K divisibility.

A config benchmarked for one dtype or one K alignment must never be reused
for another: the reused tile can be slower, and a non-dividing BLOCK_SIZE_K is
illegal for the unmasked K loop in ``quant_matmul_248_kernel``.
"""

import threading

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from gptqmodel.nn_modules.triton_utils.custom_autotune import (  # noqa: E402
    CustomizedTritonAutoTuner,
    matmul248_kernel_config_pruner,
)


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

    fp16 = torch.empty(1, dtype=torch.float16, device="cuda")
    bf16 = torch.empty(1, dtype=torch.bfloat16, device="cuda")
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

    x = torch.empty(1, dtype=torch.float16, device="cuda")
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


@pytest.mark.parametrize("k", [48, 896, 1088, 4096])
def test_pruner_only_emits_tiles_that_divide_k(k):
    import triton

    configs = [
        triton.Config(
            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": block, "GROUP_SIZE_M": 8},
            num_warps=4,
            num_stages=4,
        )
        for block in (32, 64, 128, 256)
    ]
    pruned = list(matmul248_kernel_config_pruner(configs, {"M": 64, "N": 128, "K": k}))
    assert pruned
    for config in pruned:
        assert k % config.kwargs["BLOCK_SIZE_K"] == 0, (k, config)
