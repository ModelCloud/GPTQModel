# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import builtins
import math
import threading
import time
from typing import Dict

import triton


#  code based https://github.com/fpgaminer/GPTQ-triton
"""
Mostly the same as the autotuner in Triton, but with a few changes like using 40 runs instead of 100.
"""


_ARCH_CACHE = {}
_ARCH_CACHE_LOCK = threading.Lock()


def _device_capability(device_index):
    """Return ``(major, minor)`` for a CUDA device, cached per index."""

    with _ARCH_CACHE_LOCK:
        if device_index in _ARCH_CACHE:
            return _ARCH_CACHE[device_index]
    try:
        import torch

        capability = torch.cuda.get_device_capability(device_index)
    except Exception:
        capability = None
    with _ARCH_CACHE_LOCK:
        _ARCH_CACHE[device_index] = capability
    return capability


def _round_to_power_of_two(value):
    """Nearest power of two, matching the historical key reduction."""

    if not isinstance(value, int) or value <= 0:
        return value
    return 2 ** int(math.log2(value) + 0.5)


def _power_of_two_divisor(value):
    """Largest power of two that divides ``value`` (``None`` when unknown).

    A power-of-two tile divides ``value`` exactly when the tile is not larger
    than this low bit, so two shapes with different low bits must not share a
    cached config.
    """

    if not isinstance(value, int) or value <= 0:
        return None
    return value & -value


def _arg_signature(value):
    """Describe one kernel argument without its address or contents."""

    try:
        import torch
    except Exception:  # pragma: no cover - torch is a hard dependency
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        device = value.device
        return (
            "tensor",
            str(value.dtype),
            device.type,
            tuple(value.stride()),
            bool(value.is_contiguous()),
        )
    if isinstance(value, (bool, int, float, str)) or value is None:
        return ("scalar", type(value).__name__, value)
    return ("object", type(value).__name__)


def _current_device_capability():
    """Capability of the device the launch will run on (``None`` on CPU)."""

    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return _device_capability(torch.cuda.current_device())
    except Exception:  # pragma: no cover - best-effort cache disambiguation
        return None


class CustomizedTritonAutoTuner(triton.KernelInterface):
    @property
    def nargs(self):
        return getattr(self._state(), "nargs", None)

    @nargs.setter
    def nargs(self, value):
        self._state().nargs = value

    @property
    def best_config(self):
        return getattr(self._state(), "best_config", None)

    @best_config.setter
    def best_config(self, value):
        self._state().best_config = value

    @property
    def bench_time(self):
        return getattr(self._state(), "bench_time", None)

    @bench_time.setter
    def bench_time(self, value):
        self._state().bench_time = value

    @property
    def configs_timings(self):
        return getattr(self._state(), "configs_timings", None)

    @configs_timings.setter
    def configs_timings(self, value):
        self._state().configs_timings = value

    def _state(self):
        tls = self.__dict__.get("_autotuner_tls")
        if tls is None:
            # ``dict.setdefault`` is a single atomic mapping operation, so two
            # threads cannot end up with different ``threading.local`` objects
            # and overwrite each other's state.
            tls = self.__dict__.setdefault("_autotuner_tls", threading.local())
        return tls

    def __init__(
        self,
        fn,
        arg_names,
        configs,
        key,
        reset_to_zero,
        prune_configs_by: Dict = None,
        nearest_power_of_two: bool = False,
    ):
        if not configs:
            self.configs = [triton.Config({}, num_warps=4, num_stages=2)]
        else:
            self.configs = configs
        self.key_idx = [arg_names.index(k) for k in key]
        self.nearest_power_of_two = nearest_power_of_two
        self.cache = {}
        self._cache_lock = threading.RLock()
        # hook to reset all required tensor to zeros before relaunching a kernel
        self.hook = lambda args: 0
        if reset_to_zero is not None:
            self.reset_idx = [arg_names.index(k) for k in reset_to_zero]

            def _hook(args):
                for i in self.reset_idx:
                    args[i].zero_()

            self.hook = _hook
        self.arg_names = arg_names
        # prune configs
        if prune_configs_by:
            perf_model, top_k = (
                prune_configs_by["perf_model"],
                prune_configs_by["top_k"],
            )
            if "early_config_prune" in prune_configs_by:
                early_config_prune = prune_configs_by["early_config_prune"]
        else:
            perf_model, top_k, early_config_prune = None, None, None
        self.perf_model, self.configs_top_k = perf_model, top_k
        self.early_config_prune = early_config_prune
        self.fn = fn

    def _bench(self, *args, config, nargs, **meta):
        # check for conflicts, i.e. meta-parameters both provided
        # as kwargs and by the autotuner
        conflicts = meta.keys() & config.kwargs.keys()
        if conflicts:
            raise ValueError(
                f"Conflicting meta-parameters: {', '.join(conflicts)}."
                " Make sure that you don't re-define auto-tuned symbols."
            )
        # augment meta-parameters with tunable ones
        current = dict(meta, **config.kwargs)

        def kernel_call():
            if config.pre_hook:
                config.pre_hook(nargs)
            self.hook(args)
            self.fn.run(
                *args,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                **current,
            )

        try:
            # In testings using only 40 reps seems to be close enough and it appears to be what PyTorch uses
            # PyTorch also sets fast_flush to True, but I didn't see any speedup so I'll leave the default
            return triton.testing.do_bench(kernel_call, quantiles=(0.5, 0.2, 0.8), rep=40)
        except triton.OutOfResources:
            return (float("inf"), float("inf"), float("inf"))

    def run(self, *args, **kwargs):
        nargs = dict(zip(self.arg_names, args))
        self.nargs = nargs
        try:
            if len(self.configs) > 1:
                raw_key = tuple(args[i] for i in self.key_idx)

                # This reduces the amount of autotuning by rounding the keys to the nearest power of two
                # In my testing this gives decent results, and greatly reduces the amount of tuning required
                key = raw_key
                if self.nearest_power_of_two:
                    key = tuple(_round_to_power_of_two(x) for x in key)

                # Rounding can collapse inputs whose legality differs: a
                # BLOCK_SIZE_K of 128 is valid for K=1024 but not for K=1088,
                # yet both round to 1024. Key the exact power-of-two
                # divisibility class as well, plus every argument's dtype,
                # device capability, strides and scalar value. Tensor contents
                # and addresses are deliberately excluded so repeat calls hit
                # the cache.
                key = (
                    key,
                    tuple(_power_of_two_divisor(value) for value in raw_key),
                    _current_device_capability(),
                    tuple(_arg_signature(value) for value in args),
                )

                with self._cache_lock:
                    config = self.cache.get(key)
                if config is None:
                    # prune configs
                    pruned_configs = self.prune_configs(kwargs, nargs)
                    bench_start = time.time()
                    timings = {
                        config: self._bench(*args, config=config, nargs=nargs, **kwargs)
                        for config in pruned_configs
                    }
                    bench_end = time.time()
                    self.bench_time = bench_end - bench_start
                    best_config = builtins.min(timings, key=timings.get)
                    with self._cache_lock:
                        # Another thread may have published the same key while
                        # this one benchmarked. Keep the first published config
                        # so every caller observes one cache value.
                        config = self.cache.setdefault(key, best_config)
                    self.hook(args)
                    self.configs_timings = timings
            else:
                config = self.configs[0]
            self.best_config = config
            if config.pre_hook is not None:
                config.pre_hook(nargs)
            return self.fn.run(
                *args,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                **kwargs,
                **config.kwargs,
            )
        finally:
            self.nargs = None

    def prune_configs(self, kwargs, nargs):
        pruned_configs = self.configs
        if self.early_config_prune:
            pruned_configs = self.early_config_prune(self.configs, nargs)
        if self.perf_model:
            top_k = self.configs_top_k
            if isinstance(top_k, float) and top_k <= 1.0:
                top_k = int(len(self.configs) * top_k)
            if len(pruned_configs) > top_k:
                est_timing = {
                    config: self.perf_model(
                        **nargs,
                        **kwargs,
                        **config.kwargs,
                        num_stages=config.num_stages,
                        num_warps=config.num_warps,
                    )
                    for config in pruned_configs
                }
                pruned_configs = sorted(est_timing.keys(), key=lambda x: est_timing[x])[:top_k]
        return pruned_configs

    def warmup(self, *args, **kwargs):
        pass


def autotune(configs, key, prune_configs_by=None, reset_to_zero=None, nearest_power_of_two=False):
    def decorator(fn):
        return CustomizedTritonAutoTuner(
            fn,
            fn.arg_names,
            configs,
            key,
            reset_to_zero,
            prune_configs_by,
            nearest_power_of_two,
        )

    return decorator


def matmul248_kernel_config_pruner(configs, nargs):
    """
    The main purpose of this function is to shrink BLOCK_SIZE_* when the corresponding dimension is smaller.
    """
    m = max(2 ** int(math.ceil(math.log2(nargs["M"]))), 16)
    n = max(2 ** int(math.ceil(math.log2(nargs["N"]))), 16)
    # The kernel tiles the K axis without a predicate, so BLOCK_SIZE_K must
    # divide K exactly. Use the largest power-of-two divisor of K (and never
    # below tl.dot's minimum K tile of 16) instead of rounding K up, which
    # would let a 128-wide tile run against K=1088 and read the next row.
    k = max(nargs["K"] & -nargs["K"], 16)

    used = set()
    for config in configs:
        block_size_m = min(m, config.kwargs["BLOCK_SIZE_M"])
        block_size_n = min(n, config.kwargs["BLOCK_SIZE_N"])
        block_size_k = min(k, config.kwargs["BLOCK_SIZE_K"])
        group_size_m = config.kwargs["GROUP_SIZE_M"]

        if (
            block_size_m,
            block_size_n,
            block_size_k,
            group_size_m,
            config.num_stages,
            config.num_warps,
        ) in used:
            continue

        used.add(
            (
                block_size_m,
                block_size_n,
                block_size_k,
                group_size_m,
                config.num_stages,
                config.num_warps,
            )
        )
        yield triton.Config(
            {
                "BLOCK_SIZE_M": block_size_m,
                "BLOCK_SIZE_N": block_size_n,
                "BLOCK_SIZE_K": block_size_k,
                "GROUP_SIZE_M": group_size_m,
            },
            num_stages=config.num_stages,
            num_warps=config.num_warps,
        )


__all__ = ["autotune"]
