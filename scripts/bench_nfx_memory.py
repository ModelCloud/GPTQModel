# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure biased dense and default NFX projection memory in isolated Linux workers.

PYTHONPATH=. python scripts/bench_nfx_memory.py cuda --rows 1 512 --n 4096 --k 4096 --json

A disposable process first exercises each exact (format, M, path) to populate
on-disk compilation caches. It exits before a fresh process measures that path.
Construction starts with the input resident. By default it includes generating
a CPU source weight and bias and building the layer. With --checkpoint-dir it
includes eager disk deserialization of a dense or canonical packed checkpoint.
First forward includes lazy layout conversion and loading cached kernels.
Steady forward follows additional warmup calls. Peaks include the output.
End readings follow output release and device synchronization. The CPU RSS
includes the interpreter, shared libraries and retained allocator arenas.
GPU figures cover the PyTorch allocator, excluding driver context and external
allocations. Reserved GPU memory includes free blocks held by the allocator.
Neither cache is purged between phases. JSON prints one record per worker in bytes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


def cpu_memory():
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, rest = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            values[name] = int(rest.split()[0]) * 1024
    return values


def checkpoint_path(args, path):
    return args.checkpoint_dir / f"{args.format}-{args.n}x{args.k}-seed{args.seed}-{path}.pt"


def prepare_checkpoints(args) -> None:
    if all(checkpoint_path(args, path).is_file() for path in ("dense", "default")):
        return

    import torch

    from gptqmodel_nfx.cpu import NfxCpuLinear

    torch.set_num_threads(args.threads)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    dtype = torch.float32 if args.format == "nf28" else torch.float64
    weight = torch.randn(args.n, args.k, generator=generator, dtype=dtype)
    bias = torch.randn(args.n, generator=generator, dtype=dtype)
    for path in ("dense", "default"):
        target = checkpoint_path(args, path)
        if target.exists():
            continue
        state = ({"weight": weight, "bias": bias} if path == "dense"
                 else NfxCpuLinear.from_weight(weight, bias).state_dict())
        with NamedTemporaryFile(dir=args.checkpoint_dir) as tmp:
            torch.save(state, tmp)
            tmp.flush()
            # Link a complete file atomically, even when two launches share a fixture.
            try:
                target.hardlink_to(tmp.name)
            except FileExistsError:
                # Another worker published the same complete fixture first.
                continue


def run_worker(args):
    import torch
    from torch.nn import functional as F

    from gptqmodel_nfx import cpu, cuda, hip

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    gpu = args.backend != "cpu"
    if gpu:
        if not torch.cuda.is_available() or (args.backend == "hip") != bool(torch.version.hip):
            raise RuntimeError(f"{args.backend} requires the matching PyTorch build and an available GPU")
        torch.cuda.set_device(args.device_index)
    device = torch.device("cuda", args.device_index) if gpu else torch.device("cpu")
    dtype = torch.float32 if args.format == "nf28" else torch.float64
    m, = args.rows
    x = torch.randn(m, args.k, generator=torch.Generator().manual_seed(args.seed + 1), dtype=dtype).to(device)
    buffers = []
    layer = None

    def build():
        nonlocal layer, buffers
        if args.checkpoint_dir:
            state = torch.load(checkpoint_path(args, args.path), weights_only=True, map_location="cpu", mmap=False)
            if args.path == "dense":
                buffers = [state["weight"], state["bias"]]
            else:
                layer = cpu.NfxCpuLinear.from_state_dict(state)
            return
        generator = torch.Generator().manual_seed(args.seed)
        weight = torch.randn(args.n, args.k, generator=generator, dtype=dtype)
        bias = torch.randn(args.n, generator=generator, dtype=dtype)
        if args.path == "dense":
            buffers = [weight.to(device), bias.to(device)]
        elif args.backend == "cpu":
            layer = cpu.NfxCpuLinear.from_weight(weight, bias)
        else:
            cls = hip.NfxHipLinear if args.backend == "hip" else cuda.NfxCudaLinear
            layer = cls.from_weight(weight, bias, device=device)

    def forward():
        output = F.linear(x, *buffers) if layer is None else layer(x)
        if output.shape != (m, args.n) or output.dtype != dtype:
            raise RuntimeError("incorrect projection output")
        if gpu:
            torch.cuda.synchronize(device)

    def snapshot():
        result = {}
        if gpu:
            stats = torch.cuda.memory_stats(device)
            result = {
                metric: (stats[f"{metric}_bytes.all.current"], stats[f"{metric}_bytes.all.peak"])
                for metric in ("allocated", "reserved")
            }
        if not gpu or args.host_rss:
            stats = cpu_memory()
            result["host_rss" if gpu else "rss"] = (stats["VmRSS"], stats["VmHWM"])
        return result

    def measure(action):
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        if not gpu or args.host_rss:
            # Reset this worker's RSS high-water mark to its current RSS (Linux >= 4.0).
            Path("/proc/self/clear_refs").write_text("5\n")
        start = snapshot()
        action()
        if gpu:
            torch.cuda.synchronize(device)
        end = snapshot()
        result = {}
        for metric, (resident, high) in end.items():
            before = start[metric][0]
            result[metric] = {
                "start": before, "peak": high, "peak_increment": high - before, "resident": resident,
            }
        result["layer_bytes"] = sum(t.nbytes for t in (buffers if layer is None else layer.buffers()))
        return result

    with torch.inference_mode():
        if args.worker == "prime":
            build()
            forward()
            forward()
            return
        construction = measure(build)
        first = measure(forward)
        for _ in range(args.warmup):
            forward()
        steady = measure(forward)
    return {
        "backend": args.backend, "device_index": args.device_index if gpu else None, "torch": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(device) if gpu else "CPU",
        "seed": args.seed, "threads": args.threads, "warmup": args.warmup,
        "compilation_warmup": "separate_process", "format": args.format, "m": m, "k": args.k, "n": args.n, "path": args.path,
        "source": "checkpoint" if args.checkpoint_dir else "from_weight",
        "construction": construction, "first": first, "steady": steady,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=("cpu", "cuda", "hip"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 512])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--format", choices=("nf28", "nf57", "both"), default="both")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7639)
    parser.add_argument("--checkpoint-dir", type=Path, help="load dense and canonical packed CPU checkpoints from disk; "
                        "missing benchmark fixtures are generated once outside measured workers")
    parser.add_argument("--host-rss", action="store_true",
                        help="also report Linux process RSS during GPU phases, separately from device bytes")
    parser.add_argument("--require-lower", action="store_true",
                        help="exit nonzero if any NFX phase peak equals or exceeds its dense counterpart; "
                             "checks CPU RSS or both GPU allocated and reserved bytes")
    parser.add_argument("--json", action="store_true", help="emit JSON lines in bytes")
    parser.add_argument("--path", choices=("dense", "default"), help=argparse.SUPPRESS)
    parser.add_argument("--worker", choices=("prime", "measure", "prepare"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(*args.rows, args.n, args.k, args.threads) < 1 or args.k % 8 or args.warmup < 0:
        parser.error("M, N, K and threads must be positive, K divisible by 8 and warmup nonnegative")
    if args.require_lower and args.path:
        parser.error("--require-lower requires both dense and default paths")
    if args.checkpoint_dir and args.backend != "cpu":
        parser.error("--checkpoint-dir currently measures CPU checkpoint ingestion")
    if args.worker == "prepare":
        prepare_checkpoints(args)
        return
    if args.worker:
        if not args.path or len(args.rows) != 1 or args.format == "both":
            parser.error("internal worker requires one path, row count and format")
        record = run_worker(args)
        if args.worker == "measure":
            print(json.dumps(record))
        return
    if not args.json and not args.path:
        print("| Format | M | K | N | Path | Phase | Metric | Start MiB | Peak MiB | Peak Δ MiB |"
              " End MiB | Layer+bias MiB |\n|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|")
    failures = []
    for fmt in (("nf28", "nf57") if args.format == "both" else (args.format,)):
        if args.checkpoint_dir:
            prepare_cmd = [sys.executable, str(Path(__file__).resolve()), args.backend, "--format", fmt,
                           "--n", str(args.n), "--k", str(args.k), "--threads", str(args.threads),
                           "--seed", str(args.seed), "--checkpoint-dir", str(args.checkpoint_dir), "--worker", "prepare"]
            subprocess.run(prepare_cmd, check=True)
        for m in args.rows:
            dense = None
            for path in ((args.path,) if args.path else ("dense", "default")):
                cmd = [sys.executable, str(Path(__file__).resolve()), args.backend, "--rows", str(m),
                       "--n", str(args.n), "--k", str(args.k), "--threads", str(args.threads), "--format", fmt,
                       "--device-index", str(args.device_index), "--warmup", str(args.warmup),
                       "--seed", str(args.seed), "--path", path]
                if args.host_rss:
                    cmd.append("--host-rss")
                if args.checkpoint_dir:
                    cmd.extend(["--checkpoint-dir", str(args.checkpoint_dir)])
                prime = subprocess.run([*cmd, "--worker", "prime"], stdout=subprocess.PIPE, text=True)
                if prime.returncode:
                    sys.stderr.write(prime.stdout)
                    raise SystemExit(f"{fmt} M={m} {path} compilation warmup exited with status {prime.returncode}")
                child = subprocess.run([*cmd, "--worker", "measure"], stdout=subprocess.PIPE, text=True)
                if child.returncode:
                    sys.stderr.write(child.stdout)
                    raise SystemExit(f"{fmt} M={m} {path} worker exited with status {child.returncode}")
                record = json.loads(child.stdout.strip().splitlines()[-1])
                if args.require_lower:
                    if path == "dense":
                        dense = record
                    else:
                        for phase in ("construction", "first", "steady"):
                            for metric in (("rss",) if args.backend == "cpu" else ("allocated", "reserved")):
                                nfx_peak = record[phase][metric]["peak"]
                                dense_peak = dense[phase][metric]["peak"]
                                if nfx_peak >= dense_peak:
                                    failures.append(
                                        f"{fmt} M={m} K={args.k} N={args.n} {phase} {metric}: "
                                        f"NFX {nfx_peak} >= dense {dense_peak} bytes"
                                    )
                if args.json or args.path:
                    print(json.dumps(record), flush=True)
                    continue
                for phase in ("construction", "first", "steady"):
                    stats = record[phase]
                    for metric in ("rss", "allocated", "reserved", "host_rss"):
                        if metric in stats:
                            vals = [stats[metric][key] for key in ("start", "peak", "peak_increment", "resident")]
                            cells = " | ".join(f"{val / 2**20:.2f}" for val in [*vals, stats["layer_bytes"]])
                            print(f"| {fmt} | {m} | {args.k} | {args.n} | {path} | {phase} | {metric} | {cells} |",
                                  flush=True)

    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
