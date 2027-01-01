#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure CPU packing: serial vs the threadx process pool, on real jobs.

The CPTC YAQA pack step (``quantize_calibrated_weight``) is a pure function of
(weight, spec, Hessian sketch, seed, module name), so a quantize can capture
its per-module pack jobs and replay them:

* serially on the quantizing thread (today's behavior), and
* through :class:`gptqmodel.utils.threadx.CpuProcessPool`.

Both runs must produce byte-identical packed tensors; the script hashes them
and exits non-zero on any mismatch.

Usage:

    export Q3_DEVICE=cpu Q3_METHOD=yaqa
    python scripts/bench_thread_parallel_pack.py --model-dir /tmp/q3moe/fixture_fixed \
        --workers 8 --jobs-file /tmp/pack_jobs.pkl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time

import torch

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


TEXTS = [
    "tiny moe calibration sample one with enough tokens to survive minimum length filtering and trigger expert routing",
    "tiny moe calibration sample two with repeated expert words to exercise the moe path cleanly",
    "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
] * 2


def _digest(results) -> str:
    h = hashlib.sha256()
    for result in results:
        if isinstance(result, torch.Tensor):
            h.update(result.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(result, (tuple, list)):
            for item in result:
                if isinstance(item, torch.Tensor):
                    h.update(item.detach().cpu().contiguous().numpy().tobytes())
                else:
                    h.update(repr(item).encode())
        else:
            h.update(repr(result).encode())
    return h.hexdigest()


def _pack_job(job):
    """Worker entry point: replay one captured pack job."""

    import gptqmodel.quantization.cptc_yaqa as yaqa

    weight, spec, sketch, kwargs = job
    return yaqa.quantize_calibrated_weight(weight, spec, sketch, **kwargs)


def capture(model_dir: str, jobs_file: str) -> list:
    import gptqmodel.quantization.cptc_yaqa as yaqa
    from gptqmodel import BACKEND, CPTCConfig, GPTQModel
    from gptqmodel.quantization.config import CalibrationConfig
    from gptqmodel_torch.tokenization._framework import load_tokenizer

    jobs: list = []
    original = yaqa.quantize_calibrated_weight

    def capture_hook(weight, spec, sketch, **kwargs):
        jobs.append((weight.detach().clone(), spec, sketch, kwargs))
        return original(weight, spec, sketch, **kwargs)

    yaqa.quantize_calibrated_weight = capture_hook
    try:
        tok = load_tokenizer(model_dir)
        calib = [
            {
                "input_ids": tok(text, return_tensors="pt")["input_ids"],
                "attention_mask": tok(text, return_tensors="pt")["attention_mask"],
            }
            for text in TEXTS
        ]
        qcfg = CPTCConfig(bits=4, trellis_depth=8, yaqa=True, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
        model = GPTQModel.load(model_dir, quantization=qcfg, backend=BACKEND.TORCH)
        start = time.perf_counter()
        model.quantize(
            CalibrationConfig(dataset=calib, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
        elapsed = time.perf_counter() - start
    finally:
        yaqa.quantize_calibrated_weight = original

    with open(jobs_file, "wb") as fh:
        pickle.dump(jobs, fh)
    print(json.dumps({"captured_jobs": len(jobs), "quantize_seconds": round(elapsed, 3)}))
    return jobs


def _tree_cpu_seconds() -> float:
    """CPU seconds of this process plus its live descendants (pool workers)."""

    try:
        import psutil
    except Exception:  # pragma: no cover - optional benchmark dependency
        return 0.0
    proc = psutil.Process()
    total = sum(proc.cpu_times()[:2])
    for child in proc.children(recursive=True):
        try:
            total += sum(child.cpu_times()[:2])
        except psutil.Error:
            continue
    return total


def replay(jobs: list, workers: int) -> dict:
    from gptqmodel.utils.threadx import CpuProcessPool

    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) // 2)))
    serial_times = []
    serial = None
    serial_cores = []
    for _ in range(2):
        cpu0 = _tree_cpu_seconds()
        start = time.perf_counter()
        serial = [_pack_job(job) for job in jobs]
        elapsed = time.perf_counter() - start
        serial_times.append(elapsed)
        serial_cores.append(round((_tree_cpu_seconds() - cpu0) / elapsed, 2))
    serial_best = min(serial_times)

    # The pool is built once per quantize and reused across layers, so the
    # steady-state map time is what matters for a real run; keep the one-time
    # startup in its own number.
    startup_start = time.perf_counter()
    pool = CpuProcessPool(workers=workers, intraop_threads=1)
    startup = time.perf_counter() - startup_start
    pool_times = []
    parallel = None
    pool_cores = []
    try:
        pool.map(_pack_job, jobs[: max(1, min(len(jobs), workers))])
        for _ in range(2):
            cpu0 = _tree_cpu_seconds()
            start = time.perf_counter()
            parallel = pool.map(_pack_job, jobs)
            elapsed = time.perf_counter() - start
            pool_times.append(elapsed)
            pool_cores.append(round((_tree_cpu_seconds() - cpu0) / elapsed, 2))
    finally:
        pool.shutdown(wait=True)
    pool_best = min(pool_times)

    serial_digest = _digest(serial)
    parallel_digest = _digest(parallel)
    return {
        "jobs": len(jobs),
        "workers": workers,
        "serial_seconds_best": round(serial_best, 3),
        "pool_seconds_best": round(pool_best, 3),
        "pool_startup_seconds": round(startup, 3),
        "cores_busy_serial": serial_cores,
        "cores_busy_pool": pool_cores,
        "speedup": round(serial_best / pool_best, 2) if pool_best else None,
        "serial_digest": serial_digest[:16],
        "pool_digest": parallel_digest[:16],
        "bit_identical": serial_digest == parallel_digest,
        "serial_seconds_all": [round(t, 3) for t in serial_times],
        "pool_seconds_all": [round(t, 3) for t in pool_times],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("Q3M", "/tmp/q3moe/fixture_fixed"))
    ap.add_argument("--jobs-file", default=os.environ.get("Q3_PACK_JOBS", "/tmp/q3moe/pack_jobs.pkl"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.environ.get("Q3_PACK_REPLAY_ONLY") == "1" and os.path.exists(args.jobs_file):
        with open(args.jobs_file, "rb") as fh:
            jobs = pickle.load(fh)
    else:
        jobs = capture(args.model_dir, args.jobs_file)

    workers = args.workers
    if workers <= 0:
        from gptqmodel.utils.threadx import cpu_pack_workers

        workers = max(2, cpu_pack_workers())
    report = replay(jobs, workers)
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0 if report["bit_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
