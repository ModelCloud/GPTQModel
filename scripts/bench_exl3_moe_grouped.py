# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Benchmark GPT-QModel's EXL3 routed-expert paths on one MoE layer.

Shapes default to DeepSeek V4.1 Flash (hidden 5120, intermediate 2304, 384
routed experts, top-6). Every expert gets its own random trellis (decode cost
does not depend on the code values) so expert weights stream from HBM like a
real layer. Arms:

* ``grouped``  ``gptqmodel.exllamav3.moe_grouped.grouped_experts_forward``
* ``grouped_exact``  the same with bit-exact fp16 weight decode (decode only)
* ``coop``     the fused ``exl3_moe_coop`` decode op (decode only)
* ``loop``     one ``LinearEXL3`` call per projection per routed expert

Timing: the L2 is flushed (256 MiB in-place negate) before every call. ``event``
is the median CUDA-event time of the arm call alone (includes host launch gaps);
``kernels`` is the profiler's summed device time of the arm's kernels.

Example::

    CUDA_VISIBLE_DEVICES=0 python scripts/bench_exl3_moe_grouped.py --variants k2_mcg,k3_mul1
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from gptqmodel.exllamav3.ext import _runtime_op
from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.exllamav3.moe_grouped import build_grouped_experts, grouped_experts_forward


FLUSH_MARK = "neg"


def make_projection(k, n, bits, codebook, gen, device):
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype=torch.int16, device=device, generator=gen)
    sign = lambda m: torch.where(torch.rand(m, device=device, generator=gen) < 0.5, -1.0, 1.0)  # noqa: E731
    suh = (sign(k) * 0.02).half()
    svh = (sign(n) * 0.5).half()
    marker = torch.tensor(1, dtype=torch.int32, device=device)
    return LinearEXL3(None, k, n, suh=suh, svh=svh, trellis=trellis,
                      mcg=marker if codebook == "mcg" else None, mul1=marker if codebook == "mul1" else None,
                      out_dtype=torch.half)


def routes(tokens, experts, topk, gen, device):
    scores = torch.rand(tokens, experts, device=device, generator=gen)
    idx = scores.topk(topk, dim=1).indices
    w = torch.rand(tokens, topk, device=device, generator=gen) + 0.1
    return idx, (w / w.sum(1, keepdim=True) * 1.5).float()


def grouped_arm(experts, limit, *, exact):
    def run(x, idx, w):
        return grouped_experts_forward(experts, x, idx, w, limit=limit, activation_bound=150.0, exact=exact)
    return run


def loop_arm(mods, limit):
    def run(x, idx, w):
        x16 = x.half()
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in idx.unique(sorted=True).tolist():
            rows, slots = torch.where(idx == e)
            m = mods[e]
            g = m["gate"].forward(x16[rows], {}).float().clamp(max=limit)
            u = m["up"].forward(x16[rows], {}).float().clamp(-limit, limit)
            h = (F.silu(g) * u * w[rows, slots].unsqueeze(-1)).half()
            out.index_add_(0, rows, m["down"].forward(h, {}).float())
        return out
    return run


def coop_arm(mods, K, codebook, hidden, inter, limit, device):
    op = _runtime_op("exl3_moe_coop")
    tables = [torch.tensor([getattr(m[p], leaf).data_ptr() for m in mods], dtype=torch.int64, device=device)
              for p in ("gate", "up", "down") for leaf in ("trellis", "suh", "svh")]

    def run(x, idx, w):
        x16 = x.half().contiguous()
        cap = min(256, max(32, 2 * idx.numel()))
        had_g, had_u = x16.new_empty((2, cap, hidden)).unbind(0)
        gu_g, gu_u = x16.new_empty((2, cap, inter), dtype=torch.float32).unbind(0)
        act = x16.new_empty((cap, inter))
        down = x16.new_empty((cap, hidden), dtype=torch.float32)
        out = x16.new_empty((x.shape[0], hidden), dtype=torch.float32)
        ctr = x16.new_zeros((cap * (inter // 128 + 2) + x.shape[0] * (hidden // 128) + 3,), dtype=torch.int32)
        op(x16, idx.contiguous(), w.half().contiguous(), -1, -1, hidden, *tables, None, None, None,
           float(K), float(K), float(K), codebook == "mcg", codebook == "mul1", 0, limit, True,
           had_g, had_u, gu_g, gu_u, act, down, ctr, out)
        return out
    return run


def time_arm(fn, x, idx, w, flush, iters):
    for _ in range(3):
        fn(x, idx, w)
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.neg_()
        start[i].record()
        fn(x, idx, w)
        end[i].record()
    torch.cuda.synchronize()
    event_us = statistics.median(s.elapsed_time(e) * 1000 for s, e in zip(start, end, strict=True))
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            flush.neg_()
            fn(x, idx, w)
        torch.cuda.synchronize()
    kernels = {}
    for ev in prof.key_averages():
        if ev.device_type.name != "CUDA" or FLUSH_MARK in ev.key.lower() or ev.self_device_time_total <= 0:
            continue
        kernels[ev.key] = ev.self_device_time_total / iters
    top = sorted(kernels.items(), key=lambda kv: -kv[1])[:4]
    return event_us, sum(kernels.values()), [(name[:60], round(t, 1)) for name, t in top]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="k2_mcg,k2_mul1,k2_3inst,k3_mcg,k3_mul1,k3_3inst")
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--intermediate", type=int, default=2304)
    ap.add_argument("--batches", default="1,2,3,4")
    ap.add_argument("--prefill", type=int, default=3072)
    ap.add_argument("--arms", default="grouped,grouped_exact,coop,loop")
    ap.add_argument("--loop-prefill", action="store_true", help="also time the per-expert loop at the prefill size")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda:0")
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=device)
    limit = 10.0
    arms = args.arms.split(",")
    results = {"device": torch.cuda.get_device_name(device), "args": vars(args), "rows": []}
    for variant in args.variants.split(","):
        K, codebook = int(variant[1]), variant.split("_")[1]
        gen = torch.Generator(device=device).manual_seed(0)
        mods = [{p: make_projection(k, n, K, codebook, gen, device)
                 for p, (k, n) in (("gate", (args.hidden, args.intermediate)), ("up", (args.hidden, args.intermediate)),
                                   ("down", (args.intermediate, args.hidden)))} for _ in range(args.experts)]
        experts = build_grouped_experts([m["gate"] for m in mods], [m["up"] for m in mods], [m["down"] for m in mods], device)
        cases = [("decode", int(b)) for b in args.batches.split(",") if b] + ([("prefill", args.prefill)] if args.prefill else [])
        for kind, tokens in cases:
            x = torch.randn(tokens, args.hidden, device=device, generator=gen).bfloat16()
            idx, w = routes(tokens, args.experts, args.topk, gen, device)
            fns = {}
            if "grouped" in arms:
                fns["grouped"] = grouped_arm(experts, limit, exact=False)
            if "grouped_exact" in arms and kind == "decode":
                fns["grouped_exact"] = grouped_arm(experts, limit, exact=True)
            if "coop" in arms and kind == "decode":
                fns["coop"] = coop_arm(mods, K, codebook, args.hidden, args.intermediate, limit, device)
            if "loop" in arms and (kind == "decode" or args.loop_prefill):
                fns["loop"] = loop_arm(mods, limit)
            for name, fn in fns.items():
                iters = args.iters if kind == "decode" else max(3, args.iters // 4)
                event_us, kernel_us, top = time_arm(fn, x, idx, w, flush, iters)
                row = {"variant": variant, "case": f"{kind} T={tokens}", "arm": name,
                       "event_us": round(event_us, 1), "kernel_us": round(kernel_us, 1), "top_kernels": top}
                results["rows"].append(row)
                print(json.dumps(row), flush=True)
        del mods, experts
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
