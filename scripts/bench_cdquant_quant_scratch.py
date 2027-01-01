#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for CDQuant quantization-time scratch.

The driver alternates ``--base`` and ``--candidate`` worktrees in separate
processes so each arm runs the same commit with only the change reverted.
Every worker measures one round: peak live storage from a Torch dispatch
probe, CUDA ``max_memory_allocated`` above the pre-call baseline, and the
median wall time over ``--iters`` calls.  Payload digests are compared across
arms to prove bitwise parity.

    CUDA_VISIBLE_DEVICES=4 /root/venv/bin/python \
        scripts/bench_cdquant_quant_scratch.py \
        --base /path/to/base-tree --candidate . \
        --device cuda --threads 8 --rounds 4 --iters 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import struct
import subprocess
import sys
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode


DEFAULT_SCENARIOS = (
    "pack_1024x2048_b3,unpack_1024x2048_b3,"
    "encode_1024x2048_g128_b2,decode_1024x2048_g128_b2,"
    "solve_owc_1024x2048,solve_owc_cd_1024x2048,"
    "solve_default_64x512,"
    "forward_decode_m1,forward_decode_m4,forward_decode_m16,"
    "forward_prefill_m512,forward_prefill_m2048"
)
DEFAULT_THREADS = 8


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak bytes of torch-produced storages in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [
            ptr for ptr, (ref, _) in self._refs.items() if ref() is None
        ]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _digest_outputs(outputs) -> str:
    digest = hashlib.sha256()
    for value in outputs:
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().view(torch.uint8).numpy()
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                item = value[key]
                if isinstance(item, torch.Tensor):
                    array = (
                        item.detach().cpu().contiguous().view(torch.uint8).numpy()
                    )
                    digest.update(array.tobytes())
                elif isinstance(item, float):
                    digest.update(struct.pack("<d", item))
                else:
                    digest.update(repr(item).encode())
        elif isinstance(value, float):
            digest.update(struct.pack("<d", value))
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def _worker_scenarios(device_name, forward_dtype_name):
    from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
    from gptqmodel.quantization import cdquant as cdquant_mod
    from gptqmodel.quantization import cdquant_codec as codec
    from gptqmodel.quantization.cdquant import (
        CDQuantQuantResult,
        solve_cdquant_weight,
    )

    device = torch.device(device_name)
    forward_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[forward_dtype_name]
    scenarios = {}

    def register(name, fn, inputs, outputs):
        scenarios[name] = {
            "fn": fn,
            "inputs": tuple(inputs),
            "outputs": outputs,
        }

    torch.manual_seed(101)
    pack_rows, pack_cols, pack_bits = 1024, 2048, 3
    pack_codes = torch.randint(
        0, 1 << pack_bits, (pack_rows, pack_cols), dtype=torch.uint8, device=device
    )
    packed_out = codec.pack_codes(pack_codes, pack_bits)
    register(
        "pack_1024x2048_b3",
        lambda: codec.pack_codes(pack_codes, pack_bits),
        (pack_codes,),
        lambda out: (out,),
    )
    register(
        "unpack_1024x2048_b3",
        lambda: codec.unpack_codes(
            packed_out, pack_rows, pack_cols, pack_bits, check_padding=False
        ),
        (packed_out,),
        lambda out: (out,),
    )

    torch.manual_seed(102)
    rows, cols, group_size, bits = 1024, 2048, 128, 2
    groups = cols // group_size
    weight = torch.randn(rows, cols, dtype=torch.float32, device=device)
    scales = torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    offsets = torch.randn(rows, groups, dtype=torch.float16, device=device)
    register(
        "encode_1024x2048_g128_b2",
        lambda: codec.encode_affine(weight, scales, offsets, group_size, bits),
        (weight, scales, offsets),
        lambda out: (out,),
    )
    decode_codes = torch.randint(
        0, 1 << bits, (rows, cols), dtype=torch.uint8, device=device
    )
    decode_packed = codec.pack_codes(decode_codes, bits)
    register(
        "decode_1024x2048_g128_b2",
        lambda: codec.decode_cdquant_weight(
            decode_packed,
            scales,
            offsets,
            in_features=cols,
            group_size=group_size,
            bits=bits,
            out_features=rows,
            dtype=torch.float32,
            validate=False,
        ),
        (decode_packed, scales, offsets),
        lambda out: (out,),
    )

    torch.manual_seed(303)
    solve_rows, solve_cols = 1024, 2048
    solve_weight = (
        torch.randn(solve_rows, solve_cols, dtype=torch.float64, device=device) * 0.5
    )
    calibration = torch.randn(64, solve_cols, dtype=torch.float64, device=device)
    solve_hessian = calibration.T @ calibration

    def solve_outputs(result):
        return (
            result.codes,
            result.scales,
            result.offsets,
            result.quantized_weight,
            {
                key: result.stats[key]
                for key in (
                    "owc_cd_updates",
                    "cd_updates",
                    "bcd_updates",
                )
            },
        )

    owc_kwargs = {
        "bits": 2,
        "group_size": -1,
        "damping": 0.01,
        "owc_cd": False,
        "cd_steps": 0,
        "bcd_steps": 0,
        "work_dtype": torch.float32,
    }
    register(
        "solve_owc_1024x2048",
        lambda: solve_cdquant_weight(solve_weight, solve_hessian, **owc_kwargs),
        (solve_weight, solve_hessian),
        solve_outputs,
    )
    owc_cd_kwargs = {
        "bits": 2,
        "group_size": 128,
        "damping": 0.01,
        "owc_cd": True,
        "cd_steps": 0,
        "bcd_steps": 0,
        "work_dtype": torch.float32,
    }
    register(
        "solve_owc_cd_1024x2048",
        lambda: solve_cdquant_weight(solve_weight, solve_hessian, **owc_cd_kwargs),
        (solve_weight, solve_hessian),
        solve_outputs,
    )
    torch.manual_seed(505)
    default_weight = (
        torch.randn(64, 512, dtype=torch.float32, device=device) * 0.5
    )
    default_x = torch.randn(128, 512, dtype=torch.float64, device=device)
    default_hessian = default_x.T @ default_x
    default_kwargs = {
        "bits": 2,
        "group_size": 128,
        "damping": 0.01,
        "owc_cd": True,
        "cd_steps": 4,
        "bcd_steps": 4,
        "block_size": 2,
        "seed": 7,
        "work_dtype": torch.float32,
    }
    register(
        "solve_default_64x512",
        lambda: solve_cdquant_weight(
            default_weight, default_hessian, **default_kwargs
        ),
        (default_weight, default_hessian),
        solve_outputs,
    )

    torch.manual_seed(707)
    fwd_in, fwd_out, fwd_bits, fwd_group = 2048, 1024, 2, 128
    fwd_groups = fwd_in // fwd_group
    fwd_codes = torch.randint(
        0, 1 << fwd_bits, (fwd_out, fwd_in), dtype=torch.uint8, device=device
    )
    fwd_scales = (
        torch.rand(fwd_out, fwd_groups, dtype=torch.float16, device=device) + 0.1
    )
    fwd_offsets = torch.randn(
        fwd_out, fwd_groups, dtype=torch.float16, device=device
    )
    result = CDQuantQuantResult(
        codes=codec.pack_codes(fwd_codes, fwd_bits),
        scales=fwd_scales,
        offsets=fwd_offsets,
        quantized_weight=None,
        in_features=fwd_in,
        out_features=fwd_out,
        bits=fwd_bits,
        group_size=fwd_group,
    )
    layer = CDQuantLinear(
        bits=fwd_bits,
        in_features=fwd_in,
        out_features=fwd_out,
        group_size=fwd_group,
        bias=False,
    )
    layer.to(device)
    layer.pack(cdquant_result=result)
    for label, tokens in (
        ("decode_m1", 1),
        ("decode_m4", 4),
        ("decode_m16", 16),
        ("prefill_m512", 512),
        ("prefill_m2048", 2048),
    ):
        x = torch.randn(tokens, fwd_in, dtype=forward_dtype, device=device)
        register(
            f"forward_{label}",
            (lambda x=x: layer(x)),
            (x,),
            lambda out: (out,),
        )
    return scenarios, cdquant_mod


def _measure(fn, inputs, outputs, *, device, iters, warmup):
    is_cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    if is_cuda:
        torch.cuda.synchronize()
        cuda_peak = torch.cuda.max_memory_allocated() - baseline
    else:
        cuda_peak = None
    digest = _digest_outputs(outputs(result))
    del result
    return {
        "peak": int(probe.peak),
        "cuda_peak": None if cuda_peak is None else int(cuda_peak),
        "time": statistics.median(times),
        "digest": digest,
    }


def _worker(args):
    tree = os.path.abspath(args.tree)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    torch.set_num_threads(args.threads)
    scenarios, _ = _worker_scenarios(args.device, args.forward_dtype)
    names = [name.strip() for name in args.scenarios.split(",") if name.strip()]
    results = {}
    for name in names:
        scenario = scenarios[name]
        results[name] = _measure(
            scenario["fn"],
            scenario["inputs"],
            scenario["outputs"],
            device=args.device,
            iters=args.iters,
            warmup=args.warmup,
        )
    print("BENCH_JSON " + json.dumps({"scenarios": results}), flush=True)


def _quartiles(samples):
    ordered = sorted(samples)
    if len(ordered) < 4:
        return ordered[0], ordered[-1]
    n = len(ordered)
    return ordered[n // 4], ordered[(3 * n) // 4]


def _worker_command(args, tree):
    return [
        sys.executable,
        os.path.abspath(__file__),
        "--worker",
        "--tree",
        os.path.abspath(tree),
        "--device",
        args.device,
        "--forward-dtype",
        args.forward_dtype,
        "--threads",
        str(args.threads),
        "--scenarios",
        args.scenarios,
        "--iters",
        str(args.iters),
        "--warmup",
        str(args.warmup),
    ]


def _run_worker(args, tree):
    proc = subprocess.run(
        _worker_command(args, tree),
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON "):
            return json.loads(line[len("BENCH_JSON ") :])["scenarios"]
    raise RuntimeError(
        f"worker {tree!r} failed ({proc.returncode}): {proc.stderr[-2000:]}"
    )


def _driver(args):
    names = [name.strip() for name in args.scenarios.split(",") if name.strip()]
    base_samples = {name: [] for name in names}
    candidate_samples = {name: [] for name in names}
    for round_index in range(args.rounds):
        order = (
            (("base", args.base), ("candidate", args.candidate))
            if round_index % 2 == 0
            else (("candidate", args.candidate), ("base", args.base))
        )
        for arm, tree in order:
            results = _run_worker(args, tree)
            target = base_samples if arm == "base" else candidate_samples
            for name in names:
                target[name].append(results[name])
    report = {}
    for name in names:
        base = base_samples[name]
        cand = candidate_samples[name]
        base_time = statistics.median([row["time"] for row in base])
        cand_time = statistics.median([row["time"] for row in cand])
        base_peak = max(row["peak"] for row in base)
        cand_peak = max(row["peak"] for row in cand)
        base_cuda = max(
            (row["cuda_peak"] for row in base if row["cuda_peak"] is not None),
            default=None,
        )
        cand_cuda = max(
            (row["cuda_peak"] for row in cand if row["cuda_peak"] is not None),
            default=None,
        )
        base_q = _quartiles([row["time"] for row in base])
        cand_q = _quartiles([row["time"] for row in cand])
        noise = max(
            0.03,
            (base_q[1] - base_q[0]) / base_time,
            (cand_q[1] - cand_q[0]) / cand_time,
        )
        ratio = cand_time / base_time
        report[name] = {
            "peak_base": base_peak,
            "peak_candidate": cand_peak,
            "cuda_peak_base": base_cuda,
            "cuda_peak_candidate": cand_cuda,
            "time_base": base_time,
            "time_candidate": cand_time,
            "time_ratio": ratio,
            "noise_floor": noise,
            "within_noise": abs(ratio - 1.0) <= noise,
            "digest_equal": all(
                row["digest"] == base[0]["digest"] for row in cand
            )
            and all(row["digest"] == base[0]["digest"] for row in base),
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all(row["digest_equal"] for row in report.values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--tree", default=".")
    parser.add_argument("--base", default=None)
    parser.add_argument("--candidate", default=".")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--forward-dtype", default=None)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args(argv)
    if args.forward_dtype is None:
        args.forward_dtype = "float16" if args.device != "cpu" else "float32"
    if args.worker:
        _worker(args)
        return 0
    if args.base is None:
        parser.error("--base is required outside worker mode")
    return _driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
