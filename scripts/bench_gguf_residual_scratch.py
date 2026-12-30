#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GGUF residual scratch peaks and latency.

Modes:
    pack          ``tracemalloc`` peak and median latency for the NumPy
                  row-chunked packer, default 4096 x 4096 FP32 source.
    sign-numpy    ``tracemalloc`` peak and latency for the sign-only NumPy
                  decoder on a 4096 x 4096 Q1_0 matrix.
    sign-torch    CUDA peak and event latency for the sign-only Torch decoder
                  on a 4096 x 4096 Q1_0 matrix, FP32 and FP16 outputs.
    fused-q1      CUDA peak and event latency for a Q1_0 fused Torch forward
                  across decode and prefill row counts and activation dtypes.
    cpp-epilogue  Torch-profiler allocation peak and wall latency for the CPU
                  ``GGUFCppKernel`` biased native forward.
    internal-f16  combined NumPy/Torch allocation peak and latency for the
                  FP16 -> FP32 ``internal_gguf.dequantize_to_torch`` path.

Run the same command against the pre-change and post-change trees.
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import statistics
import time
import tracemalloc

import numpy as np
import torch

from gptqmodel.nn_modules.qlinear import gguf as gguf_module
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel, _finish_ggml_output
from gptqmodel.utils import internal_gguf


MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _sign_packed(rows: int, columns: int, *, seed: int = 2026) -> np.ndarray:
    blocks = columns // 128
    rng = np.random.default_rng(seed)
    packed = np.empty((rows, blocks * 18), dtype=np.uint8)
    scales = rng.uniform(-2.0, 2.0, size=(rows, blocks)).astype(np.float16)
    packed.reshape(rows, blocks, 18)[..., :2] = scales.view(np.uint8).reshape(rows, blocks, 2)
    packed.reshape(rows, blocks, 18)[..., 2:] = rng.integers(0, 256, size=(rows, blocks, 16), dtype=np.uint8)
    return packed


def _tracemalloc_peak(fn):
    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        output = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - baseline, output


def _cuda_peak(fn):
    for _ in range(2):
        warm = fn()
        del warm
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, output


def _cuda_latency(fn, *, repeats: int, inner: int) -> float:
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / inner)
    return statistics.median(samples)


def _profiler_peak(fn):
    with torch.profiler.profile(profile_memory=True) as prof:
        output = fn()
    events = []
    for event in prof.events():
        value = getattr(event, "self_cpu_memory_usage", 0)
        if value:
            events.append((event.time_range.start, event.time_range.end, value))
    events.sort(key=lambda item: (item[0], item[1]))
    current = peak = 0
    for _start, _end, value in events:
        current += value
        peak = max(peak, current)
    return peak, output


def _pack(args: argparse.Namespace) -> None:
    qtypes = ["Q4_K", "Q6_K", "Q2_0", "Q8_1", "Q8_0", "Q1_0"] if args.qtypes == "all" else args.qtypes.split(",")
    weight = np.random.default_rng(7).normal(size=(args.rows, args.columns)).astype(np.float32)
    for qtype in qtypes:
        with np.errstate(all="ignore"):
            gguf_module._quantize_gguf_tensor_numpy(weight, qtype)
        peak, packed = _tracemalloc_peak(lambda: gguf_module._quantize_gguf_tensor_numpy(weight, qtype))
        del packed
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            with np.errstate(all="ignore"):
                out = gguf_module._quantize_gguf_tensor_numpy(weight, qtype)
            samples.append((time.perf_counter() - start) * 1000.0)
            del out
        print(
            json.dumps(
                {
                    "mode": "pack",
                    "qtype": qtype,
                    "shape": [args.rows, args.columns],
                    "peak_mib": peak / MIB,
                    "median_ms": statistics.median(samples),
                }
            )
        )


def _sign_numpy(args: argparse.Namespace) -> None:
    packed = _sign_packed(args.rows, args.columns)
    peak, output = _tracemalloc_peak(
        lambda: gguf_module._dequantize_sign_only_numpy(packed, block_size=128, type_size=18)
    )
    del output
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        output = gguf_module._dequantize_sign_only_numpy(packed, block_size=128, type_size=18)
        samples.append((time.perf_counter() - start) * 1000.0)
        del output
    print(
        json.dumps(
            {
                "mode": "sign-numpy",
                "shape": [args.rows, args.columns],
                "peak_mib": peak / MIB,
                "median_ms": statistics.median(samples),
            }
        )
    )


def _sign_torch(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for sign-torch mode")
    torch.cuda.set_device(torch.device(args.device))
    device = torch.device(args.device)
    packed = torch.from_numpy(_sign_packed(args.rows, args.columns)).to(device)
    for dtype_name in ("float32", "float16"):
        dtype = _DTYPES[dtype_name]

        def fn(dtype=dtype):
            return gguf_module._dequantize_sign_only_torch(
                packed, block_size=128, type_size=18, device=device, dtype=dtype
            )

        peak, output = _cuda_peak(fn)
        del output
        latency = _cuda_latency(fn, repeats=args.repeats, inner=5)
        print(
            json.dumps(
                {
                    "mode": "sign-torch",
                    "dtype": dtype_name,
                    "shape": [args.rows, args.columns],
                    "peak_mib": peak / MIB,
                    "median_ms": latency,
                }
            )
        )


def _q1_weight(out_features: int, in_features: int, *, seed: int = 2026) -> torch.Tensor:
    blocks = in_features // 128
    rng = np.random.default_rng(seed)
    packed = np.empty((out_features, blocks * 18), dtype=np.uint8)
    packed.reshape(out_features, blocks, 18)[..., :2] = np.tile(
        np.array([0.01], dtype=np.float16).view(np.uint8), (out_features, blocks, 1)
    )
    packed.reshape(out_features, blocks, 18)[..., 2:] = rng.integers(
        0, 256, size=(out_features, blocks, 16), dtype=np.uint8
    )
    return torch.from_numpy(packed)


def _fused_q1(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for fused-q1 mode")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rows = [int(item) for item in args.row_list.split(",")]
    dtype_names = args.dtype_list.split(",")
    qweight = _q1_weight(args.out_features, args.columns)
    for dtype_name in dtype_names:
        dtype = _DTYPES[dtype_name]
        # One module per activation dtype: the forward-dtype contract locks a
        # module to the dtype of its first call.
        module = GGUFTorchLinear(
            bits="q1_0",
            group_size=-1,
            sym=True,
            desc_act=False,
            in_features=args.columns,
            out_features=args.out_features,
            bias=False,
            register_buffers=True,
        ).eval()
        module.qweight.copy_(qweight)
        module = module.to(device)
        for count in rows:
            x = torch.randn(
                count,
                args.columns,
                dtype=dtype,
                device=device,
                generator=torch.Generator(device=device).manual_seed(11),
            )

            def fn(x=x, module=module):
                return module(x)

            with torch.inference_mode():
                peak, output = _cuda_peak(fn)
                del output
                latency = _cuda_latency(fn, repeats=args.repeats, inner=5)
            print(
                json.dumps(
                    {
                        "mode": "fused-q1",
                        "dtype": dtype_name,
                        "rows": count,
                        "shape": [args.columns, args.out_features],
                        "peak_mib": peak / MIB,
                        "median_ms": latency,
                    }
                )
            )


def _cpp_epilogue(args: argparse.Namespace) -> None:
    ok, error = GGUFCppKernel.cached_validate_once()
    if not ok:
        raise SystemExit(f"GGML CPU backend unavailable: {error}")
    in_features, out_features, rows = args.columns, args.out_features, args.rows
    generator = torch.Generator().manual_seed(1)
    qweight = torch.randint(0, 256, (out_features, in_features // 32 * 34), generator=generator, dtype=torch.uint8)
    blocks = qweight.view(out_features, -1, 34)
    blocks[..., :2] = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    bias = torch.randn(out_features, generator=generator, dtype=torch.float32) * 0.01
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        exact_matmul=False,
    ).eval()
    module.load_state_dict({"qweight": qweight, "bias": bias}, strict=True)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, generator=generator)

    with torch.inference_mode():
        warm = module(x)
        del warm
        peak, output = _profiler_peak(lambda: module(x))
        del output
        # Isolated epilogue allocation: native FP32 output is the input here.
        x_flat = torch.empty(rows, in_features, dtype=torch.bfloat16)
        native = torch.empty(rows, out_features, dtype=torch.float32)
        epilogue_peak, epilogue = _profiler_peak(functools.partial(_finish_ggml_output, module, x_flat, native))
        del epilogue, native, x_flat
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = module(x)
            samples.append((time.perf_counter() - start) * 1000.0)
            del output
    print(
        json.dumps(
            {
                "mode": "cpp-epilogue",
                "shape": [in_features, out_features],
                "rows": rows,
                "forward_peak_mib": peak / MIB,
                "epilogue_peak_mib": epilogue_peak / MIB,
                "median_ms": statistics.median(samples),
            }
        )
    )


def _internal_f16(args: argparse.Namespace) -> None:
    data = np.random.default_rng(17).normal(size=(args.rows, args.columns)).astype(np.float16)
    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        torch_peak, tensor = _profiler_peak(
            lambda: internal_gguf.dequantize_to_torch(
                data,
                internal_gguf.GGMLQuantizationType.F16,
                device="cpu",
                dtype=torch.float32,
            )
        )
        _, numpy_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del tensor
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        tensor = internal_gguf.dequantize_to_torch(
            data,
            internal_gguf.GGMLQuantizationType.F16,
            device="cpu",
            dtype=torch.float32,
        )
        samples.append((time.perf_counter() - start) * 1000.0)
        del tensor
    print(
        json.dumps(
            {
                "mode": "internal-f16",
                "shape": [args.rows, args.columns],
                "numpy_peak_mib": (numpy_peak - baseline) / MIB,
                "torch_peak_mib": torch_peak / MIB,
                "combined_peak_mib": ((numpy_peak - baseline) + torch_peak) / MIB,
                "median_ms": statistics.median(samples),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "pack",
            "sign-numpy",
            "sign-torch",
            "fused-q1",
            "cpp-epilogue",
            "internal-f16",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--qtypes", default="all")
    parser.add_argument("--row-list", default="1,8,512,2048")
    parser.add_argument("--dtype-list", default="bfloat16,float16,float32")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    if args.mode == "pack":
        _pack(args)
    elif args.mode == "sign-numpy":
        _sign_numpy(args)
    elif args.mode == "sign-torch":
        _sign_torch(args)
    elif args.mode == "fused-q1":
        _fused_q1(args)
    elif args.mode == "cpp-epilogue":
        args.columns, args.out_features, args.rows = 2048, 8192, 2048
        _cpp_epilogue(args)
    elif args.mode == "internal-f16":
        _internal_f16(args)
    else:
        args.rows = args.columns = 4096
        _pack(args)
        _sign_numpy(args)
        _sign_torch(args)
        _fused_q1(args)
        args.columns, args.out_features, args.rows = 2048, 8192, 2048
        _cpp_epilogue(args)
        args.rows = args.columns = 4096
        _internal_f16(args)


if __name__ == "__main__":
    main()
