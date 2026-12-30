#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure TritonV2 dense-fallback scratch and latency before/after.

The baseline arm reproduces the pre-tiling ``quant_matmul`` algorithm in this
process, so both arms share the same allocator, GPU clock and runtime.  Peak
memory is the delta of ``torch.cuda.max_memory_allocated`` around one call
after a warm-up; latency uses the alternating protocol in
``scripts/bench_ab.py``.

Run on an idle GPU (check ``nvidia-smi`` first, and keep the GPU quiet):

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_tritonv2_dense_scratch.py --device cuda:0

The script runs an A/A self-check first and refuses to report a biased
measurement unless ``--allow-noisy`` is passed.  Shared GPUs can still shift
individual rounds; compare the reported ``noise`` floor and verdict.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear._numerics import matmul_fp32_reduce
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.nn_modules.triton_utils.dequant import dequant, quant_matmul
from gptqmodel.quantization import FORMAT


MIB = 1024**2

SHAPE_ROWS = {
    "4096x4096": (4096, 4096, (1, 16, 512, 2048)),
    "4096x11008": (4096, 11008, (1, 16, 512, 2048)),
    "4096x14336": (4096, 14336, (1, 16, 512, 2048)),
    "11008x4096": (11008, 4096, (1, 16, 512, 2048)),
    "8192x8192": (8192, 8192, (1, 16, 512, 2048)),
    "8192x28672": (8192, 28672, (1, 16, 512, 2048)),
    "28672x8192": (28672, 8192, (1, 16, 512, 2048)),
}


def _make_module(in_features, out_features, *, dtype, device, seed=0):
    torch.manual_seed(seed)
    module = TritonV2Linear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    ).to(device=device, dtype=dtype).eval()
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(
                -2**31, 2**31, module.qweight.shape,
                device=device, dtype=torch.int32,
            )
        )
        module.qzeros.copy_(
            torch.randint(
                -2**31, 2**31, module.qzeros.shape,
                device=device, dtype=torch.int32,
            )
        )
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    return module


def _old_dense(input, module):
    """Pre-tiling ``quant_matmul`` inference arm."""
    weight = dequant(
        input.dtype,
        module.qweight,
        module.scales,
        module.qzeros,
        module.g_idx,
        module.bits,
        module.pack_dtype_bits,
        module.maxq,
    )
    if (
        module.bias is None
        and input.device.type == "cuda"
        and input.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == input.dtype
        and not (torch.is_grad_enabled() and input.requires_grad)
    ):
        shape = input.shape[:-1] + (weight.shape[-1],)
        output = torch.mm(
            input.reshape(-1, input.shape[-1]), weight, out_dtype=torch.float32
        )
        del weight
        output = output.to(input.dtype)
        return output if output.shape == shape else output.reshape(shape)
    return matmul_fp32_reduce(input, weight, bias=module.bias)


def _new_dense(input, module):
    return quant_matmul(
        input,
        module.qweight,
        module.scales,
        module.qzeros,
        module.g_idx,
        module.bits,
        module.pack_dtype_bits,
        module.maxq,
        bias=module.bias,
    )


def _peak_delta(fn):
    fn()  # warm the kernels and allocator
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _time_pair(label, old_fn, new_fn, *, rounds, iters, warmup):
    old_peak = _peak_delta(old_fn)
    new_peak = _peak_delta(new_fn)
    result = ab(
        old_fn,
        new_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.2,
    )
    print(
        f"{label}: peak old={old_peak / MIB:.1f} MiB "
        f"new={new_peak / MIB:.1f} MiB "
        f"({new_peak / old_peak:.2f}x) | {format_result('latency', result)}"
    )
    return old_peak, new_peak, result


def _parse_rows(value: str) -> list[int] | None:
    if value == "all":
        return None
    return [int(item) for item in value.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--shape",
        action="append",
        choices=sorted(SHAPE_ROWS),
        help="shape to run; repeatable (default: all)",
    )
    parser.add_argument(
        "--rows",
        default="all",
        help="comma-separated row counts overriding the default matrix",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=("float16", "bfloat16"),
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument(
        "--allow-noisy",
        action="store_true",
        help="continue even if the A/A self-check reports an effect",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required for TritonV2 dense-fallback measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(
        f"device={torch.cuda.get_device_name(torch.cuda.current_device())} "
        f"torch={torch.__version__}"
    )

    def self_check_work():
        a = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        b = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        return lambda: torch.mm(a, b)

    check = self_check(
        self_check_work(),
        rounds=max(6, args.rounds),
        iters=max(20, args.iters),
        warm_gpu_seconds=0.2,
    )
    print(format_result("A/A self-check", check))
    if check.is_effect and not args.allow_noisy:
        print("A/A self-check exceeded its noise floor; rerun on an idle GPU.")
        return 1
    if args.self_check_only:
        return 0

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    shapes = args.shape or sorted(SHAPE_ROWS)
    rows_override = _parse_rows(args.rows)
    for shape_name in shapes:
        in_features, out_features, default_rows = SHAPE_ROWS[shape_name]
        rows_list = rows_override or default_rows
        module = _make_module(
            in_features, out_features, dtype=dtype, device=args.device, seed=1,
        )
        for rows in rows_list:
            x = torch.randn(rows, in_features, dtype=dtype, device=args.device)
            with torch.inference_mode():
                _time_pair(
                    f"{shape_name} rows={rows}",
                    lambda x=x, module=module: _old_dense(x, module),
                    lambda x=x, module=module: _new_dense(x, module),
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=args.warmup,
                )
            del x
            torch.cuda.empty_cache()
        module = None
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
