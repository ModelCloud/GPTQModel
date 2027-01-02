#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare ExLlamaV2 act-order staging peak memory and forward latency.

Each round starts one child process for the baseline tree (the same commit
with the change reverted) and one for the candidate tree, alternating which
comes first.  The parent samples the child's per-process GPU memory through
NVML while the child runs ``make_q_matrix`` in a loop, so the peak covers the
transient row-reordering staging buffer (including the baseline's raw
``cudaMalloc``).  The child also times decode and prefill forward rows with
CUDA events.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


_MIB = 1024 * 1024


class _NvmlProcess(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


_NVML = None


def _nvml_process_memory(uuid: str, pid: int) -> int:
    global _NVML
    if _NVML is None:
        lib = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1")
        lib.nvmlInit_v2.restype = ctypes.c_int
        if lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        lib.nvmlDeviceGetHandleByUUID.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
        device = ctypes.c_void_p()
        rc = lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(device))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetHandleByUUID failed: {rc}")
        query = lib.nvmlDeviceGetComputeRunningProcesses_v2
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(_NvmlProcess),
        ]
        query.restype = ctypes.c_int
        _NVML = (query, device)
    query, device = _NVML
    processes = (_NvmlProcess * 128)()
    count = ctypes.c_uint(128)
    rc = query(device, ctypes.byref(count), processes)
    if rc != 0:
        raise RuntimeError(f"nvmlDeviceGetComputeRunningProcesses_v2 failed: {rc}")
    for index in range(count.value):
        if processes[index].pid == pid:
            return int(processes[index].usedGpuMemory)
    return 0


def _worker(args) -> int:
    root = Path(args.repo_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch

    from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from gptqmodel.utils.exllamav2 import (
        exllamav2_free_q_matrix,
        exllamav2_make_q_matrix,
    )
    from gptqmodel.utils.model import gptqmodel_post_init

    markers = Path(args.markers)
    device = torch.device("cuda")
    k, n, groups = args.k, args.n, args.groups
    group_size = k // groups
    labels = torch.arange(k, device=device, dtype=torch.int32) // group_size
    permutation = torch.randperm(
        k, generator=torch.Generator().manual_seed(2026)
    ).to(device)
    g_idx = labels[permutation].cpu()
    qweight = torch.full((k // 8, n), 0x12345678, dtype=torch.int32, device=device)
    qzeros = torch.full(
        (groups, n // 8), 0x22222222, dtype=torch.int32, device=device
    )
    scales = torch.full((groups, n), 0.5, dtype=torch.float16, device=device)
    q_perm = torch.empty((k,), dtype=torch.short, device=device)
    q_invperm = torch.empty_like(q_perm)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()

    (markers / "ready").write_text("ready")
    time.sleep(0.5)
    (markers / "start").write_text("start")
    for _ in range(args.iters):
        handle = exllamav2_make_q_matrix(
            qweight, q_perm, q_invperm, None, None, None, qzeros, scales, g_idx
        )
        exllamav2_free_q_matrix(handle)
    torch.cuda.synchronize()
    (markers / "done").write_text("done")
    torch_peak_mib = (
        torch.cuda.max_memory_allocated() - allocated_before
    ) / _MIB

    latency = {}
    layer = (
        ExllamaV2Linear(
            bits=4,
            group_size=group_size,
            desc_act=True,
            sym=True,
            in_features=k,
            out_features=n,
            bias=False,
            register_buffers=True,
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        layer.qweight.copy_(qweight)
        layer.qzeros.copy_(qzeros)
        layer.scales.copy_(scales)
        layer.g_idx.copy_(g_idx.to(device))
    layer = gptqmodel_post_init(layer).eval()
    a = torch.randn(2048, 2048, dtype=torch.float16, device=device)
    b = torch.randn(2048, 2048, dtype=torch.float16, device=device)
    deadline = time.perf_counter() + 0.5
    while time.perf_counter() < deadline:
        torch.mm(a, b)
        torch.cuda.synchronize()
    del a, b
    for rows in args.rows:
        x = torch.randn((rows, k), dtype=torch.float16, device=device)
        with torch.inference_mode():
            for _ in range(2):
                layer(x)
            torch.cuda.synchronize()
            samples = []
            repeats = 50 if rows <= 16 else (20 if rows <= 512 else 10)
            for _ in range(7):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    layer(x)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / repeats)
        latency[str(rows)] = round(statistics.median(samples), 4)
        del x
    print(
        json.dumps(
            {
                "package": __import__("gptqmodel").__file__,
                "torch_peak_mib": round(torch_peak_mib, 2),
                "latency_ms": latency,
            }
        )
    )
    return 0


def _run_child(args, root: Path, build_root: Path | None, markers: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    if build_root is not None:
        env["GPTQMODEL_EXLLAMAV2_BUILD_ROOT"] = str((build_root / "gptq").resolve())
        env["GPTQMODEL_EXLLAMAV2_AWQ_BUILD_ROOT"] = str((build_root / "awq").resolve())
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--repo-root",
        str(root),
        "--k",
        str(args.k),
        "--n",
        str(args.n),
        "--groups",
        str(args.groups),
        "--iters",
        str(args.iters),
        "--markers",
        str(markers),
        "--rows",
        *[str(row) for row in args.rows],
    ]
    child = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    pid = child.pid
    ready, start, done = (markers / name for name in ("ready", "start", "done"))
    while not ready.exists():
        if child.poll() is not None:
            raise RuntimeError(f"worker exited early: {child.stderr.read()}")
        time.sleep(0.005)
    steady = []
    for _ in range(10):
        steady.append(_nvml_process_memory(args.nvml_uuid, pid))
        time.sleep(0.005)
    baseline_bytes = int(statistics.median(steady))
    while not start.exists():
        if child.poll() is not None:
            raise RuntimeError(f"worker exited early: {child.stderr.read()}")
        time.sleep(0.005)
    peak = baseline_bytes
    while not done.exists():
        if child.poll() is not None and not done.exists():
            raise RuntimeError(f"worker exited early: {child.stderr.read()}")
        peak = max(peak, _nvml_process_memory(args.nvml_uuid, pid))
    stdout, stderr = child.communicate()
    if child.returncode != 0:
        raise RuntimeError(f"worker failed: {stderr}")
    info = json.loads(stdout.strip().splitlines()[-1])
    nvml_peak_mib = (peak - baseline_bytes) / _MIB
    info["nvml_peak_mib"] = round(nvml_peak_mib, 2)
    info["peak_delta_mib"] = round(
        max(nvml_peak_mib, info["torch_peak_mib"]), 2
    )
    return info


def _nvml_uuid() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible")
    return f"GPU-{torch.cuda.get_device_properties(0).uuid}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=11008)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 512, 2048])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--markers", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--baseline-build-root",
        type=Path,
        default=Path("/tmp/gptqmodel-r26-act-order-baseline"),
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.worker:
        return _worker(args)

    if args.baseline_root is None:
        print("--baseline-root is required", file=sys.stderr)
        return 1
    args.nvml_uuid = _nvml_uuid()
    candidate_root = Path.cwd()
    records = []
    for round_index in range(args.rounds):
        order = (
            ("baseline", args.baseline_root, args.baseline_build_root),
            ("candidate", candidate_root, None),
        )
        if round_index % 2:
            order = tuple(reversed(order))
        row = {}
        for arm, root, build_root in order:
            with tempfile.TemporaryDirectory() as tmp:
                markers = Path(tmp)
                row[arm] = _run_child(args, root.resolve(), build_root, markers)
        records.append(row)
        print(
            f"round {round_index + 1}: "
            f"baseline {row['baseline']['peak_delta_mib']:.2f} MiB, "
            f"candidate {row['candidate']['peak_delta_mib']:.2f} MiB"
        )
    for arm in ("baseline", "candidate"):
        peaks = [record[arm]["peak_delta_mib"] for record in records]
        print(
            f"{arm:9} median staging peak {statistics.median(peaks):6.2f} MiB "
            f"package {records[0][arm]['package']}"
        )
    for rows in args.rows:
        key = str(rows)
        base = statistics.median(record["baseline"]["latency_ms"][key] for record in records)
        cand = statistics.median(record["candidate"]["latency_ms"][key] for record in records)
        print(f"forward M={rows:4}  baseline {base:8.4f} ms  candidate {cand:8.4f} ms")
    if args.json is not None:
        args.json.write_text(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
