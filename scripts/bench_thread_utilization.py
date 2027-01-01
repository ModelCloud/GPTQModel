#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure real CPU-core utilization of one quantize on macOS/Linux.

The quantize runs on the calling thread while a sampler thread records, every
``--interval`` seconds:

* process CPU time (all threads) from ``time.process_time`` and
  ``psutil.Process().cpu_times()``,
* per-thread CPU time from ``psutil.Process().threads()``,
* the main thread's Python stack (``sys._current_frames``) for a coarse
  "which line is on the GIL" histogram.

Reported: ``cores_busy`` = CPU seconds / wall seconds (1.0 == one core), the
busiest threads, and the hottest Python frames of the quantizing thread.

Usage:

    export Q3_METHOD=yaqa Q3_HIDDEN=2048 Q3_MOE_INTER=768 Q3_EXPERTS=4 Q3_DEVICE=cpu
    python scripts/bench_thread_utilization.py --model-dir /tmp/q3moe/fixture_fixed
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
import traceback

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


def _main_thread_frames(ident: int) -> list[str]:
    frame = sys._current_frames().get(ident)
    if frame is None:
        return []
    out: list[str] = []
    while frame is not None:
        code = frame.f_code
        filename = code.co_filename
        if "/gptqmodel" in filename or "/scripts/" in filename:
            rel = filename.rsplit("/gptqmodel", 1)[-1]
            out.append(f"{rel.lstrip('/')}:{frame.f_lineno}:{code.co_name}")
        frame = frame.f_back
    return out


def _thread_name(thread) -> str:
    return getattr(thread, "name", "") or "thread"


class UtilSampler:
    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._main_ident = threading.get_ident()
        self._samples = 0
        self._cpu_start = 0.0
        self._wall_start = 0.0
        self._cpu_end = 0.0
        self._wall_end = 0.0
        self._thread_cpu: collections.Counter[tuple[int, str]] = collections.Counter()
        self._last_thread_cpu: dict[int, tuple[float, str]] = {}
        self._stacks: collections.Counter[str] = collections.Counter()
        self._series: list[float] = []
        self._proc = None

    def start(self) -> None:
        try:
            import psutil
        except Exception:  # pragma: no cover - psutil is a test/bench dependency
            psutil = None
        if psutil is not None:
            self._proc = psutil.Process()
            for t in self._proc.threads():
                self._last_thread_cpu[t.id] = (t.user_time + t.system_time, _thread_name(t))
        self._cpu_start = time.process_time()
        self._wall_start = time.perf_counter()
        self._thread = threading.Thread(target=self._run, name="util-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last_cpu = self._cpu_start
        last_wall = self._wall_start
        while not self._stop.wait(self.interval):
            now_cpu = time.process_time()
            now_wall = time.perf_counter()
            if now_wall > last_wall:
                self._series.append((now_cpu - last_cpu) / (now_wall - last_wall))
            last_cpu, last_wall = now_cpu, now_wall
            self._samples += 1
            stack = _main_thread_frames(self._main_ident)
            if stack:
                self._stacks[stack[0]] += 1
            if self._proc is not None:
                for t in self._proc.threads():
                    cpu = t.user_time + t.system_time
                    name = _thread_name(t)
                    prev, name = self._last_thread_cpu.get(t.id, (cpu, name))
                    if cpu > prev:
                        self._thread_cpu[(t.id, name)] += cpu - prev
                    self._last_thread_cpu[t.id] = (cpu, name)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._cpu_end = time.process_time()
        self._wall_end = time.perf_counter()
        wall = self._wall_end - self._wall_start
        cpu = self._cpu_end - self._cpu_start
        series = self._series
        return {
            "wall_seconds": round(wall, 3),
            "process_cpu_seconds": round(cpu, 3),
            "cores_busy": round(cpu / wall, 3) if wall > 0 else 0.0,
            "cores_busy_p50": round(sorted(series)[len(series) // 2], 3) if series else 0.0,
            "cores_busy_p95": round(sorted(series)[int(len(series) * 0.95)], 3) if series else 0.0,
            "samples": self._samples,
            "threads": [
                {"tid": tid, "name": name, "cpu_seconds": round(sec, 3)}
                for (tid, name), sec in self._thread_cpu.most_common(8)
            ],
            "hot_frames": [
                {"frame": frame, "samples": count}
                for frame, count in self._stacks.most_common(12)
            ],
        }


def _fixture(model_dir: str):
    from gptqmodel_torch.tokenization._framework import load_tokenizer

    tok = load_tokenizer(model_dir)
    texts = [
        "tiny moe calibration sample one with enough tokens to survive minimum length filtering and trigger expert routing",
        "tiny moe calibration sample two with repeated expert words to exercise the moe path cleanly",
        "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
    ] * 2
    return tok, texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("Q3M", "/tmp/q3moe/fixture_fixed"))
    ap.add_argument("--device", default=os.environ.get("Q3_DEVICE", "cpu"))
    ap.add_argument("--method", default=os.environ.get("Q3_METHOD", "yaqa"))
    ap.add_argument("--interval", type=float, default=0.02)
    ap.add_argument("--out", default=os.environ.get("Q3_UTIL_OUT", ""))
    args = ap.parse_args()

    import torch

    from gptqmodel import BACKEND, CPTCConfig, GPTQModel
    from gptqmodel.quantization.config import CalibrationConfig

    tok, texts = _fixture(args.model_dir)
    calib = [
        {
            "input_ids": tok(t, return_tensors="pt")["input_ids"],
            "attention_mask": tok(t, return_tensors="pt")["attention_mask"],
        }
        for t in texts
    ]
    qcfg = CPTCConfig(bits=4, trellis_depth=8, yaqa=(args.method == "yaqa"),
                      offload=OffloadConfig(enabled=False), placement=PlacementConfig(device=args.device))
    model = GPTQModel.load(args.model_dir, quantization=qcfg, backend=BACKEND.TORCH)

    sampler = UtilSampler(interval=args.interval)
    sampler.start()
    start = time.perf_counter()
    model.quantize(CalibrationConfig(dataset=calib, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    elapsed = time.perf_counter() - start
    stats = sampler.stop()
    stats["quantize_seconds"] = round(elapsed, 3)
    stats["torch_num_threads"] = torch.get_num_threads()
    stats["method"] = args.method
    stats["device"] = args.device
    print(json.dumps(stats, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(stats, fh, indent=2)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:  # pragma: no cover
        traceback.print_exc()
        raise SystemExit(130)
