#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure ExLlamaV2 dense-fallback peak memory and latency across two trees.

The native extension reconstructs a dense weight tile for prefill above
``MAX_Q_GEMM_ROWS`` and for non-FP16 activations.  This script measures peak
``torch.cuda.max_memory_allocated`` delta and synchronized CUDA-event latency
for GPTQ/AWQ decode and prefill shapes.  Pass ``--baseline-root`` to compare
against an untouched checkout of the same commit; each tree builds and loads
its own JIT extension in a separate process.

Usage:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_exllamav2_dense_scratch.py \
        --baseline-root ../exllamav2-base
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch


_MIB = 1024 * 1024
_K = 4096
_N = 11008
_GROUP = 128

_DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

DEFAULT_SPECS = (
    ("gptq", "fp16", 16),
    ("gptq", "fp16", 64),
    ("gptq", "fp16", 512),
    ("gptq", "fp16", 2048),
    ("gptq", "bf16", 1),
    ("gptq", "bf16", 512),
    ("gptq", "bf16", 2048),
    ("gptq", "fp32", 1),
    ("gptq", "fp32", 512),
    ("awq", "fp16", 64),
    ("awq", "fp16", 2048),
    ("awq", "bf16", 2048),
)


def _parse_spec(text: str):
    kind, dtype_name, rows = text.split(":")
    return kind, dtype_name, int(rows)


def _build(kind: str, dtype: torch.dtype):
    from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
    from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
    from gptqmodel.utils.exllamav2 import ScratchSpace
    from gptqmodel.utils.model import gptqmodel_post_init

    if kind == "gptq":
        layer = (
            ExllamaV2Linear(
                bits=4,
                group_size=_GROUP,
                desc_act=False,
                sym=True,
                in_features=_K,
                out_features=_N,
                bias=False,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        with torch.no_grad():
            layer.qweight.fill_(0x88888888 - 2**32)
            layer.qzeros.zero_()
            layer.scales.fill_(0.5)
            layer.g_idx.zero_()
        return gptqmodel_post_init(layer).eval()

    layer = (
        AwqExllamaV2Linear(
            bits=4,
            group_size=_GROUP,
            desc_act=False,
            sym=True,
            in_features=_K,
            out_features=_N,
            bias=False,
            register_buffers=True,
        )
        .cuda()
        .eval()
    )
    codes = torch.full((_K, _N), 8, dtype=torch.int32, device="cuda")
    zeros = torch.zeros((_K // _GROUP, _N), dtype=torch.int32, device="cuda")
    qweight, qzeros = pack_awq(codes, zeros, 4)
    with torch.no_grad():
        layer.qweight.copy_(qweight)
        layer.qzeros.copy_(qzeros)
        layer.scales.fill_(0.5)
    layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
    return layer.eval()


def _peak_mib(layer, x) -> float:
    with torch.inference_mode():
        layer(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = layer(x)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / _MIB
    del out
    return peak


def _latency_ms(layer, x, *, iters: int, rounds: int) -> float:
    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        torch.cuda.synchronize()
        samples = []
        for _ in range(rounds):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                layer(x)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples)


def _measure(kind: str, dtype_name: str, rows: int, layer) -> dict:
    dtype = _DTYPES[dtype_name]
    x = torch.randn((rows, _K), dtype=dtype, device="cuda")
    peak = _peak_mib(layer, x)
    iters = 20 if rows <= 64 else (8 if rows <= 512 else 4)
    latency = _latency_ms(layer, x, iters=iters, rounds=5)
    del x
    torch.cuda.empty_cache()
    return {
        "kind": kind,
        "dtype": dtype_name,
        "rows": rows,
        "peak_mib": round(peak, 2),
        "ms": round(latency, 4),
    }


def _worker(args) -> int:
    if args.repo_root:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel

    specs = [_parse_spec(text) for text in args.specs]
    layers = {}
    rows = []
    for kind, dtype_name, m in specs:
        key = (kind, dtype_name)
        if key not in layers:
            layers[key] = _build(kind, _DTYPES[dtype_name])
        rows.append(_measure(kind, dtype_name, m, layers[key]))
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "torch": torch.__version__,
                "package": gptqmodel.__file__,
                "rows": rows,
            }
        )
    )
    return 0


def _run_worker(root: Path | None, args, build_root: Path | None = None) -> dict:
    env = dict(os.environ)
    if root is not None:
        env["PYTHONPATH"] = str(root.resolve())
    else:
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    # Preserve the exact GPU selected by the parent.  Importing gptqmodel sets
    # CUDA_DEVICE_ORDER after CUDA initialization, so ordinal inheritance can
    # address a different physical device.
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    if build_root is not None:
        env["GPTQMODEL_EXLLAMAV2_BUILD_ROOT"] = str((build_root / "gptq").resolve())
        env["GPTQMODEL_EXLLAMAV2_AWQ_BUILD_ROOT"] = str((build_root / "awq").resolve())
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--specs",
        *args.specs,
    ]
    if root is not None:
        cmd += ["--repo-root", str(root.resolve())]
    output = subprocess.run(
        cmd,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--baseline-build-root",
        type=Path,
        default=Path("/tmp/gptqmodel-exllamav2-baseline-build"),
    )
    parser.add_argument(
        "--specs",
        nargs="+",
        default=[":".join((k, d, str(m))) for k, d, m in DEFAULT_SPECS],
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)

    candidate = _run_worker(None, args)
    rows = [{"candidate": row} for row in candidate["rows"]]
    if args.baseline_root is not None:
        baseline = _run_worker(args.baseline_root, args, build_root=args.baseline_build_root)
        rows = [
            {"candidate": cand, "baseline": base}
            for cand, base in zip(candidate["rows"], baseline["rows"], strict=True)
        ]
        print(f"baseline package: {baseline['package']} candidate package: {candidate['package']}")
    print(f"device: {candidate['device']} cap {candidate['capability']} torch {candidate['torch']}")
    for row in rows:
        if "baseline" in row:
            b, c = row["baseline"], row["candidate"]
            print(
                f"{c['kind']:4} {c['dtype']:4} M={c['rows']:4}  "
                f"peak {b['peak_mib']:7.2f} -> {c['peak_mib']:7.2f} MiB  "
                f"lat {b['ms']:8.4f} -> {c['ms']:8.4f} ms  "
                f"{b['ms'] / c['ms']:5.2f}x"
            )
        else:
            c = row["candidate"]
            print(
                f"{c['kind']:4} {c['dtype']:4} M={c['rows']:4}  peak {c['peak_mib']:7.2f} MiB  lat {c['ms']:8.4f} ms"
            )
    payload = {"candidate": candidate, "baseline": None}
    if args.baseline_root is not None:
        payload["baseline"] = baseline
    if args.json is not None:
        args.json.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
