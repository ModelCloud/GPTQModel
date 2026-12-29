# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak memory and latency for bounded Torch linalg fallback scratch."""

from __future__ import annotations

import argparse
import statistics
import time
import weakref
from collections.abc import Callable

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch
from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows


class LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def cuda_peak_bytes(call: Callable[[], object]) -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def cuda_median_ms(call: Callable[[], object], repetitions: int) -> float:
    for _ in range(2):
        result = call()
        del result
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    for index in range(repetitions):
        starts[index].record()
        result = call()
        ends[index].record()
        del result
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


def cpu_median_ms(call: Callable[[], object], repetitions: int) -> float:
    result = call()
    del result
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = call()
        samples.append(time.perf_counter() - started)
        del result
    return statistics.median(samples) * 1000.0


def bench_cpu_range(repetitions: int) -> None:
    torch.set_num_threads(1)
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.full((4096, 8192), 2.0**-70, dtype=dtype)
        with LiveBytesProbe(ignore=(x,)) as probe:
            result = range_safe_vector_norm_rows(x)
        del result
        elapsed = cpu_median_ms(lambda: range_safe_vector_norm_rows(x), repetitions)
        print(
            f"cpu_range dtype={dtype} peak_mib={probe.peak / (1 << 20):.2f} median_ms={elapsed:.2f}",
            flush=True,
        )


def bench_cuda_vnorm(repetitions: int) -> None:
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for shape in ((4096, 8192), (1024, 16384)):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(shape, device="cuda", dtype=dtype)
            for out_dtype in (None, torch.float32, torch.float64):

                def call():
                    return linalg_dispatch("vector_norm", x, ord=2, dim=0, dtype=out_dtype)

                peak = cuda_peak_bytes(call)
                elapsed = cuda_median_ms(call, repetitions)
                print(
                    f"vnorm shape={shape} in={dtype} out={out_dtype} "
                    f"peak_mib={peak / (1 << 20):.2f} median_ms={elapsed:.4f}",
                    flush=True,
                )


def bench_cuda_qr(repetitions: int) -> None:
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for order in (512, 1024, 2048):
        x = torch.randn((order, order), dtype=torch.float64, device="cuda")

        def call():
            return linalg_dispatch("qr", x)

        peak = cuda_peak_bytes(call)
        elapsed = cuda_median_ms(call, repetitions)
        print(
            f"qr_blocked n={order} peak_mib={peak / (1 << 20):.2f} median_ms={elapsed:.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu_range", "cuda_vnorm", "cuda_qr"), nargs="?", default="cuda_vnorm")
    parser.add_argument("--reps", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "cpu_range":
        bench_cpu_range(args.reps or 5)
    elif args.mode == "cuda_vnorm":
        bench_cuda_vnorm(args.reps or 10)
    else:
        bench_cuda_qr(args.reps or 5)


if __name__ == "__main__":
    main()
