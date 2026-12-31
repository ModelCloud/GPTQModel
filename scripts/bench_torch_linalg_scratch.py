# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak memory and latency for bounded Torch linalg fallback scratch."""

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import time
import weakref
from collections.abc import Callable
from functools import partial

import torch
from bench_ab import ab, format_result
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows, supported_device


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


_LEGACY_TILE_ELEMENTS = 1 << 20
_LEGACY_FALLBACK_BYTES = 8 << 20

_NORM_SHAPES = {
    "small": (512, 4096),
    "large": (4096, 8192),
    "square": (4096, 4096),
    "prefill": (8192, 16384),
    "nd": (8, 1024, 4096),
    "nd_small": (16, 64, 4096),
    "vec": (33554432,),
}
_NORM_CASES = (
    ("feature_fp16_l2_f64_small", _NORM_SHAPES["small"], torch.float16, 2, 0, torch.float64),
    ("feature_fp16_l2_f64_large", _NORM_SHAPES["large"], torch.float16, 2, 0, torch.float64),
    ("feature_bf16_l2_f64_large", _NORM_SHAPES["large"], torch.bfloat16, 2, 0, torch.float64),
    ("feature_fp32_l2_f64_large", _NORM_SHAPES["large"], torch.float32, 2, 0, torch.float64),
    ("feature_fp16_l1_f64_large", _NORM_SHAPES["large"], torch.float16, 1, 0, torch.float64),
    ("feature_fp16_l0_f64_large", _NORM_SHAPES["large"], torch.float16, 0, 0, torch.float64),
    ("feature_fp16_linf_f64_large", _NORM_SHAPES["large"], torch.float16, math.inf, 0, torch.float64),
    ("feature_fp16_nlinf_f64_large", _NORM_SHAPES["large"], torch.float16, -math.inf, 0, torch.float64),
    ("feature_fp16_l3_f64_large", (4097, 8191), torch.float16, 3, 0, torch.float64),
    ("feature_fp16_lneg2_f64_large", (4097, 8191), torch.float16, -2, 0, torch.float64),
    ("feature_fp16_l2_f64_prefill", _NORM_SHAPES["prefill"], torch.float16, 2, 0, torch.float64),
    ("feature_fp16_l2_none_large", _NORM_SHAPES["large"], torch.float16, 2, 0, None),
    ("feature_fp16_l2_f32_large", _NORM_SHAPES["large"], torch.float16, 2, 0, torch.float32),
    ("feature_fp16_l1_f32_large", _NORM_SHAPES["large"], torch.float16, 1, 0, torch.float32),
    ("feature_fp32_l2_f32_large", _NORM_SHAPES["large"], torch.float32, 2, 0, torch.float32),
    ("feature_fp64_l2_none_large", _NORM_SHAPES["large"], torch.float64, 2, 0, None),
    ("feature_fp64_l2_f64_large", _NORM_SHAPES["large"], torch.float64, 2, 0, torch.float64),
    ("feature_fp16_l1_f32_small", _NORM_SHAPES["small"], torch.float16, 1, 0, torch.float32),
    ("feature_nd_fp16_l2_f64", _NORM_SHAPES["nd_small"], torch.float16, 2, 0, torch.float64),
    ("last_fp16_l2_f64_large", _NORM_SHAPES["large"], torch.float16, 2, -1, torch.float64),
    ("last_fp32_l2_f64_large", _NORM_SHAPES["large"], torch.float32, 2, -1, torch.float64),
    ("last_fp16_inf_f64_large", _NORM_SHAPES["large"], torch.float16, math.inf, -1, torch.float64),
    ("last_fp16_l0_f64_large", _NORM_SHAPES["large"], torch.float16, 0, -1, torch.float64),
    ("last_fp16_l1_f64_large", _NORM_SHAPES["large"], torch.float16, 1, -1, torch.float64),
    ("last_fp16_nlinf_f64_large", _NORM_SHAPES["large"], torch.float16, -math.inf, -1, torch.float64),
    ("last_fp16_l3_f64_large", _NORM_SHAPES["large"], torch.float16, 3, -1, torch.float64),
    ("last_fp16_l4_f64_large", _NORM_SHAPES["square"], torch.float16, 4, -1, torch.float64),
    ("last_fp32_l2_f64_nonvec", (4096, 8193), torch.float32, 2, -1, torch.float64),
    ("last_fp16_l2_f64_small", _NORM_SHAPES["small"], torch.float16, 2, -1, torch.float64),
    ("last_nd_fp16_l1_f64", _NORM_SHAPES["nd"], torch.float16, 1, -1, torch.float64),
    ("last_nd_fp16_l2_f64", _NORM_SHAPES["nd"], torch.float16, 2, -1, torch.float64),
    ("global_fp16_l2_f64_large", _NORM_SHAPES["square"], torch.float16, 2, None, torch.float64),
    ("global_fp32_l2_f64_large", _NORM_SHAPES["square"], torch.float32, 2, None, torch.float64),
    ("global_fp16_inf_f64_large", _NORM_SHAPES["square"], torch.float16, math.inf, None, torch.float64),
    ("global_fp16_l0_f64_large", _NORM_SHAPES["square"], torch.float16, 0, None, torch.float64),
    ("global_fp16_l1_f64_large", _NORM_SHAPES["square"], torch.float16, 1, None, torch.float64),
    ("global_fp16_l3_f64_large", _NORM_SHAPES["square"], torch.float16, 3, None, torch.float64),
    ("global_fp16_l4_f64_large", _NORM_SHAPES["square"], torch.float16, 4, None, torch.float64),
    ("global_fp16_nlinf_f64_large", _NORM_SHAPES["square"], torch.float16, -math.inf, None, torch.float64),
    ("middle_fp16_l1_f64", (8, 64, 4096), torch.float16, 1, 1, torch.float64),
    ("global_fp16_n1_f64_large", _NORM_SHAPES["square"], torch.float16, -1, None, torch.float64),
    ("global_fp16_l2_f64_small", _NORM_SHAPES["small"], torch.float16, 2, None, torch.float64),
    ("global_fp16_l2_f64_prefill", _NORM_SHAPES["prefill"], torch.float16, 2, None, torch.float64),
    ("global_fp16_l2_f64_1d", _NORM_SHAPES["vec"], torch.float16, 2, None, torch.float64),
    ("global_fp16_l1_f64_1d", _NORM_SHAPES["vec"], torch.float16, 1, None, torch.float64),
    ("global_nd_fp16_l2_f64", _NORM_SHAPES["nd"], torch.float16, 2, None, torch.float64),
    ("global_nd_fp16_l1_f64", _NORM_SHAPES["nd"], torch.float16, 1, None, torch.float64),
)

def _load_legacy_feature(path: str | None):
    global _LEGACY_FEATURE_MODULE
    if not path:
        _LEGACY_FEATURE_MODULE = None
        return None
    module_name = path.rsplit("/", 1)[-1].removesuffix(".so")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load legacy feature module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LEGACY_FEATURE_MODULE = module
    return module


def _legacy_vector_norm_fallback(x, order=2, dim=None, keepdim=False, *, dtype=None, out=None, **kwargs):
    """Reproduce the base commit's vector_norm_fallback for an A/B baseline."""
    if (
        kwargs
        or out is not None
        or type(x) is not torch.Tensor
        or x.device.type != "cuda"
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.dim() != 2
        or type(dim) is not int
        or dim not in (0, -2)
        or x.shape[0] == 0
        or x.shape[1] == 0
        or x.stride(1) != 1
        or x.stride(0) < x.shape[1]
        or type(order) not in (int, float)
        or type(keepdim) is not bool
        or dtype not in (None, torch.float32, torch.float64)
        or x.requires_grad
        or x.is_neg()
        or torch.compiler.is_compiling()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or torch.is_autocast_enabled("cuda")
    ):
        return None
    elements = x.numel()
    if elements * torch.float32.itemsize < _LEGACY_FALLBACK_BYTES:
        return None
    if (
        float(order) == 2.0
        and dtype in (None, torch.float32)
        and supported_device(x, kernel="vector_norm")
        and _LEGACY_FEATURE_MODULE is not None
    ):
        result = _LEGACY_FEATURE_MODULE.feature_norm(x, keepdim)
        return result.to(x.dtype) if dtype is None else result
    if dtype != torch.float64 or elements < 3 * _LEGACY_TILE_ELEMENTS:
        return None
    rows, width = x.shape
    columns = max(1, _LEGACY_TILE_ELEMENTS // max(1, rows))
    tiles = [
        torch.linalg.vector_norm(
            x[:, start : start + columns],
            ord=order,
            dim=0,
            keepdim=False,
            dtype=dtype,
        )
        for start in range(0, width, columns)
    ]
    result = torch.cat(tiles, dim=0)
    return result.reshape(1, width) if keepdim else result


_LEGACY_FEATURE_MODULE = None


def _legacy_dispatch(x, order, dim, dtype):
    """Base-commit dispatch: try_gpu, then old fallback, then Torch."""
    result = try_gpu("vector_norm", x, ord=order, dim=dim, dtype=dtype)
    if result is not None:
        return result
    result = _legacy_vector_norm_fallback(x, order, dim, dtype=dtype)
    if result is not None:
        return result
    return torch.linalg.vector_norm(x, ord=order, dim=dim, dtype=dtype)


def _norm_call(x, order, dim, out_dtype):
    return linalg_dispatch("vector_norm", x, ord=order, dim=dim, dtype=out_dtype)


def bench_cuda_vnorm_memory(repetitions: int, legacy_feature_path: str | None = None) -> None:
    legacy_feature = _load_legacy_feature(legacy_feature_path)
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for name, shape, dtype, order, dim, out_dtype in _NORM_CASES:
        x = torch.randn(shape, device="cuda", dtype=dtype)

        dispatch_call = partial(_norm_call, x, order, dim, out_dtype)
        peak = cuda_peak_bytes(dispatch_call)
        elapsed = cuda_median_ms(dispatch_call, repetitions)
        legacy_peak = legacy_elapsed = None
        if not (
            float(order) == 2.0
            and dim in (0, -2)
            and x.dtype in (torch.float16, torch.bfloat16)
            and out_dtype in (None, torch.float32)
            and legacy_feature is None
        ):
            legacy_call = partial(_legacy_dispatch, x, order, dim, out_dtype)
            legacy_peak = cuda_peak_bytes(legacy_call)
            legacy_elapsed = cuda_median_ms(legacy_call, repetitions)
        base_text = (
            "n/a"
            if legacy_peak is None
            else f"{legacy_peak / (1 << 20):.2f} MiB / {legacy_elapsed:.4f} ms"
        )
        print(
            f"vnorm_mem {name} shape={shape} in={dtype} ord={order} dim={dim} "
            f"out={out_dtype} dispatch={peak / (1 << 20):.2f} MiB / {elapsed:.4f} ms "
            f"legacy={base_text}",
            flush=True,
        )
        del x
        torch.cuda.empty_cache()


def bench_cuda_vnorm_ab(
    rounds: int,
    iters: int,
    legacy_feature_path: str | None = None,
) -> None:
    legacy_feature = _load_legacy_feature(legacy_feature_path)
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for name, shape, dtype, order, dim, out_dtype in _NORM_CASES:
        if (
            float(order) == 2.0
            and dim in (0, -2)
            and dtype in (torch.float16, torch.bfloat16)
            and out_dtype in (None, torch.float32)
            and legacy_feature is None
        ):
            print(f"vnorm_ab {name}: legacy native module not supplied, skipped", flush=True)
            continue
        x = torch.randn(shape, device="cuda", dtype=dtype)
        legacy_call = partial(_legacy_dispatch, x, order, dim, out_dtype)
        candidate_call = partial(_norm_call, x, order, dim, out_dtype)
        result = ab(
            legacy_call,
            candidate_call,
            rounds=rounds,
            iters=iters,
            warmup=5,
            warm_gpu_seconds=0.5,
        )
        print(
            f"vnorm_ab {name} shape={shape} in={dtype} ord={order} dim={dim} "
            f"out={out_dtype} {format_result('legacy->dispatch', result)}",
            flush=True,
        )
        del x
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("cpu_range", "cuda_vnorm", "cuda_qr", "cuda_vnorm_memory", "cuda_vnorm_ab"),
        nargs="?",
        default="cuda_vnorm",
    )
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--legacy-feature-module", default=None)
    args = parser.parse_args()
    if args.mode == "cpu_range":
        bench_cpu_range(args.reps or 5)
    elif args.mode == "cuda_vnorm":
        bench_cuda_vnorm(args.reps or 10)
    elif args.mode == "cuda_qr":
        bench_cuda_qr(args.reps or 5)
    elif args.mode == "cuda_vnorm_memory":
        bench_cuda_vnorm_memory(args.reps or 10, args.legacy_feature_module)
    else:
        bench_cuda_vnorm_ab(args.rounds, args.iters, args.legacy_feature_module)


if __name__ == "__main__":
    main()
