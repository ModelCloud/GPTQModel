#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check that a calibration-only change leaves linear inference latency intact.

Builds one packed ``TorchLinear`` 4096x4096 BF16 layer and times synchronized
forward calls at small-M decode and large-M prefill row counts.  Run the same
command on the baseline and candidate checkouts.

Usage:
    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_calibration_inference.py --device cuda:0
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from scripts.bench_ab import sample_ms


def _make_module(in_features: int, out_features: int, dtype, device) -> TorchLinear:
    module = TorchLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=torch.int32,
        bias=False,
        register_buffers=True,
    ).to(device=device, dtype=dtype).eval()
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    with torch.no_grad():
        qweight = torch.randint(
            -(2**31), 2**31, module.qweight.shape, generator=generator, dtype=torch.int64
        )
        qzeros = torch.randint(
            -(2**31), 2**31, module.qzeros.shape, generator=generator, dtype=torch.int64
        )
        module.qweight.copy_(qweight.to(torch.int32).to(module.qweight.device))
        module.qzeros.copy_(qzeros.to(torch.int32).to(module.qzeros.device))
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", default="1,8,2048")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dtype = torch.bfloat16
    if device.type == "cuda":
        def sync():
            torch.cuda.synchronize(device)
    else:
        sync = None
    module = _make_module(4096, 4096, dtype, device)
    warm = torch.randn(2048, 4096, device=device, dtype=dtype)
    for _ in range(20):
        module(warm)
    del warm
    for rows in (int(value) for value in args.rows.split(",")):
        hidden = torch.randn(rows, 4096, device=device, dtype=dtype)
        samples = [
            sample_ms(
                lambda: module(hidden),
                iters=args.iters,
                warmup=args.warmup,
                sync=sync,
            )
            for _ in range(5)
        ]
        print(
            f"M={rows} median_ms={statistics.median(samples):.5f} "
            f"min_ms={min(samples):.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
