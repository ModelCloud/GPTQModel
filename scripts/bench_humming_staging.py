# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B the Humming activation staging order with same-process alternating arms.

Both arms run the same Humming GEMM. The baseline arm flattens the activation
before making it contiguous/compute-dtype; the candidate arm does that before
flattening. Contiguous fp16 decode/prefill rows are controls; non-viewable 3D
fp32 activations exercise the second full-plane copy that the candidate removes.
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from bench_humming_memory import _make_gptq

from gptqmodel.utils.humming import humming_apply_linear
from scripts.bench_ab import ab, format_result


def _stage_old(x: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    input_2d = x.reshape(-1, x.shape[-1])
    if input_2d.dtype != compute_dtype:
        return input_2d.to(dtype=compute_dtype, memory_format=torch.contiguous_format)
    return input_2d.contiguous()


def _stage_new(x: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    if x.dtype != compute_dtype:
        input_2d = x.to(dtype=compute_dtype, memory_format=torch.contiguous_format)
    else:
        input_2d = x.contiguous()
    return input_2d.reshape(-1, x.shape[-1])


def _forward(module, x: torch.Tensor, stage) -> torch.Tensor:
    inputs = stage(x, module.compute_dtype)
    return humming_apply_linear(
        config=module.humming_config,
        inputs=inputs,
        weight=module.qweight,
        weight_scale=module.scales,
        zero_point=module.qzeros if module.has_zero_point else None,
        bias=module.bias,
        locks=module.locks,
    )


def _device(index: int | None) -> torch.device:
    if index is not None:
        return torch.device("cuda", index)
    return torch.device("cuda", torch.cuda.current_device())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()

    device = _device(args.device)
    torch.cuda.set_device(device)
    print(f"device={torch.cuda.get_device_name(device)} index={device.index}")
    module = _make_gptq(device, args.in_features, args.out_features, True)
    module.post_init()

    for mode in ("contig_fp16", "nonview_fp32"):
        for rows in args.rows:
            if mode == "nonview_fp32" and (rows < 2 or rows % 2):
                continue
            if mode == "contig_fp16":
                x = torch.randn(
                    rows, args.in_features, dtype=torch.float16, device=device
                )
            else:
                batch = 2
                sequence = rows // batch
                backing = torch.randn(
                    sequence,
                    batch,
                    args.in_features,
                    dtype=torch.float32,
                    device=device,
                )
                x = backing.transpose(0, 1)
                if x.reshape(-1, args.in_features).data_ptr() == x.data_ptr():
                    raise SystemExit("nonview_fp32 fixture unexpectedly produced a view")

            _forward(module, x, _stage_old)
            _forward(module, x, _stage_new)
            torch.cuda.synchronize(device)
            baseline = functools.partial(_forward, module, x, _stage_old)
            candidate = functools.partial(_forward, module, x, _stage_new)
            result = ab(
                baseline,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_device=device,
            )
            label = (
                f"K={args.in_features} N={args.out_features} "
                f"{mode} M={rows}"
            )
            print(format_result(label, result))
            del x
            if mode == "nonview_fp32":
                del backing

    del module


if __name__ == "__main__":
    main()
