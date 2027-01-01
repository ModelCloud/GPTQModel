#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GSQ distributed broadcast and reduction scratch.

Loads the baseline copy of ``gsq_distributed`` from ``--baseline-root`` and
alternates baseline and candidate arms in one NCCL process for peak device
memory and latency.  The world-size-one process measures the per-rank scratch
of each call; peak allocation is independent of world size, while latency is
the local collective cost without inter-rank network transfer.

Run from the candidate checkout:

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gsq_distributed_scratch.py \
        --baseline-root /path/to/base-checkout --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import statistics
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from scripts.bench_ab import ab


MIB = 1024 * 1024


def _load_baseline(root: Path, relative: str, name: str):
    path = root / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak_once(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak


def _peak_pair(base_fn, cand_fn, *, runs=3):
    base, cand = [], []
    for round_index in range(runs):
        order = (("base", base_fn), ("cand", cand_fn)) if round_index % 2 == 0 else (
            ("cand", cand_fn), ("base", base_fn))
        for label, fn in order:
            peak = _peak_once(fn)
            (base if label == "base" else cand).append(peak)
    return statistics.median(base), statistics.median(cand)


def _reduction_fixture(device, dtype, size, *, transposed=False):
    if transposed:
        rows = size // 1000
        base = torch.zeros(rows, 1000, dtype=dtype, device=device)
        parameter = torch.nn.Parameter(base.t())
        parameter.grad = torch.ones(rows, 1000, dtype=dtype, device=device).t()
    else:
        parameter = torch.nn.Parameter(torch.zeros(size, dtype=dtype, device=device))
        parameter.grad = torch.ones(size, dtype=dtype, device=device)
    optimizer = torch.optim.SGD([parameter], lr=.125)
    reported = torch.tensor(1.5, dtype=dtype, device=device)
    return parameter, optimizer, reported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    baseline_root = Path(args.baseline_root).resolve()
    base = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_distributed.py",
        "gptqmodel.quantization._baseline_gsq_distributed",
    )
    from gptqmodel.quantization import gsq_distributed as cand

    rendezvous_dir = tempfile.TemporaryDirectory(prefix="gsq-bench-")
    rendezvous = Path(rendezvous_dir.name) / "rendezvous"
    try:
        dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1)
        base_context = base.GSQDistributed(device=device)
        cand_context = cand.GSQDistributed(device=device)

        print("stage,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,"
              "latency_candidate_ms,speedup,noise_pct,verdict,equal")

        def report(stage, shape, base_fn, cand_fn, parity):
            peak_base, peak_cand = _peak_pair(base_fn, cand_fn)
            result = ab(base_fn, cand_fn, rounds=args.rounds, iters=args.iters,
                        warmup=args.warmup, warm_gpu_device=device)
            print(
                f"{stage},{shape},{peak_base:.1f},{peak_cand:.1f},"
                f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
                f"{result.speedup:.3f},{result.noise_floor * 100:.1f},{result.verdict()},"
                f"{parity}", flush=True,
            )

        def reduce_stage(dtype, size, *, transposed=False):
            parameter, optimizer, reported = _reduction_fixture(
                device, dtype, size, transposed=transposed)

            def base_fn():
                return base_context.reduce_update(optimizer, reported, 1)

            def cand_fn():
                return cand_context.reduce_update(optimizer, reported, 1)

            def run(context):
                p, opt, rep = _reduction_fixture(device, dtype, size, transposed=transposed)
                value = context.reduce_update(opt, rep, 1)
                return p.grad, value

            def parity():
                base_grad, base_loss = run(base_context)
                cand_grad, cand_loss = run(cand_context)
                equal = (torch.equal(base_grad, cand_grad)
                         and base_loss.item() == cand_loss.item())
                return equal, _digest(base_grad, base_loss), _digest(cand_grad, cand_loss)

            return base_fn, cand_fn, parity

        for label, dtype, size, transposed in (
            ("reduce_bf16_20m", torch.bfloat16, 20_000_000, False),
            ("reduce_fp32_20m", torch.float32, 20_000_000, False),
            ("reduce_strided_fp32_8m", torch.float32, 8_000_000, True),
        ):
            base_fn, cand_fn, parity = reduce_stage(dtype, size, transposed=transposed)
            equal, base_digest, cand_digest = parity()
            report(label, f"{size} elements" + (" transposed" if transposed else ""),
                   base_fn, cand_fn, equal and base_digest == cand_digest)

        # Non-contiguous quantizer buffer synchronization.
        rows, cols = 4096, 2048
        source = torch.arange(rows * cols, dtype=torch.float32, device=device).reshape(rows, cols)
        module = torch.nn.Module()
        module.register_buffer("strided", source.t(), persistent=False)
        quantizers = {"module": module}

        def base_sync():
            return base_context.sync_quantizers(quantizers)

        def cand_sync():
            return cand_context.sync_quantizers(quantizers)

        def sync_parity():
            before = module.strided.clone()
            base_sync()
            after_base = module.strided.clone()
            module.strided.copy_(before)
            cand_sync()
            after_cand = module.strided.clone()
            return (torch.equal(before, after_base) and torch.equal(before, after_cand),
                    _digest(after_base), _digest(after_cand))

        equal, base_digest, cand_digest = sync_parity()
        report("sync_strided_fp32_8m", "4096x2048 transposed", base_sync, cand_sync,
               equal and base_digest == cand_digest)

        # Compact zero-stride W2 candidate bank through primary_call.
        shape = (4, 2048, 4096)
        expected = torch.arange(4., dtype=torch.float32, device=device).reshape(4, 1, 1).expand(shape)

        def make_bank():
            return {"bank": torch.arange(4., dtype=torch.float32, device=device).reshape(4, 1, 1).expand(shape)}

        def base_primary():
            return base_context.primary_call(make_bank)

        def cand_primary():
            return cand_context.primary_call(make_bank)

        def primary_parity():
            base_bank = base_primary()["bank"]
            cand_bank = cand_primary()["bank"]
            equal = torch.equal(base_bank, expected) and torch.equal(cand_bank, expected)
            return equal, _digest(base_bank), _digest(cand_bank)

        equal, base_digest, cand_digest = primary_parity()
        report("primary_expanded_w2", "4x2048x4096 expanded", base_primary, cand_primary,
               equal and base_digest == cand_digest)

        # Contiguous dense control: both paths should match.
        dense_shape = 8_000_000
        dense = torch.ones(dense_shape, dtype=torch.float32, device=device)

        def dense_call(context):
            return lambda: context.primary_call(lambda: {"dense": dense})

        base_dense = dense_call(base_context)
        cand_dense = dense_call(cand_context)
        report("primary_dense_fp32_8m", f"{dense_shape} elements", base_dense, cand_dense, True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        rendezvous_dir.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
