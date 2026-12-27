# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Time GPT-QModel's per-projection EXL3 kernels (``LinearEXL3``) on MoE expert shapes.

Used to compare codebook decode changes between two builds: run the script once
per checkout (``PYTHONPATH`` pointing at each tree) and diff the JSON rows. Every
call reads a fresh weight (``--copies`` distinct trellises, cycled) after an L2
flush, so the timing reflects HBM-streamed weights as in a real MoE layer.

Example::

    CUDA_VISIBLE_DEVICES=0 python scripts/bench_exl3_linear_decode.py --out new.json
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3


def make_projection(k, n, bits, codebook, gen, device):
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype=torch.int16, device=device, generator=gen)
    sign = lambda m: torch.where(torch.rand(m, device=device, generator=gen) < 0.5, -1.0, 1.0)  # noqa: E731
    marker = torch.tensor(1, dtype=torch.int32, device=device)
    return LinearEXL3(None, k, n, suh=(sign(k) * 0.02).half(), svh=(sign(n) * 0.5).half(), trellis=trellis,
                      mcg=marker if codebook == "mcg" else None, mul1=marker if codebook == "mul1" else None,
                      out_dtype=torch.half)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="k2_3inst,k2_mcg,k2_mul1,k3_3inst,k3_mcg,k3_mul1")
    ap.add_argument("--shapes", default="5120x2304,2304x5120", help="in x out")
    ap.add_argument("--tokens", default="1,4,256")
    ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda:0")
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=device)
    rows = []
    for variant in args.variants.split(","):
        bits, codebook = int(variant[1]), variant.split("_")[1]
        for shape in args.shapes.split(","):
            k, n = (int(v) for v in shape.split("x"))
            gen = torch.Generator(device=device).manual_seed(0)
            mods = [make_projection(k, n, bits, codebook, gen, device) for _ in range(args.copies)]
            for tokens in (int(t) for t in args.tokens.split(",")):
                x = torch.randn(tokens, k, device=device, generator=gen).half()
                for m in mods:
                    m.forward(x, {})
                torch.cuda.synchronize()
                start = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
                end = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
                for i in range(args.iters):
                    flush.neg_()
                    start[i].record()
                    mods[i % len(mods)].forward(x, {})
                    end[i].record()
                torch.cuda.synchronize()
                us = statistics.median(s.elapsed_time(e) * 1000 for s, e in zip(start, end, strict=True))
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for i in range(args.iters):
                        flush.neg_()
                        mods[i % len(mods)].forward(x, {})
                    torch.cuda.synchronize()
                kernels = {ev.key: ev.self_device_time_total / args.iters for ev in prof.key_averages()
                           if ev.device_type.name == "CUDA" and "neg" not in ev.key.lower()
                           and ev.self_device_time_total > 0}
                row = {"variant": variant, "shape": shape, "tokens": tokens, "event_us": round(us, 2),
                       "kernel_us": round(sum(kernels.values()), 2),
                       "top_kernel": max(kernels, key=kernels.get)[:50] if kernels else None}
                rows.append(row)
                print(json.dumps(row), flush=True)
            del mods
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(device), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
