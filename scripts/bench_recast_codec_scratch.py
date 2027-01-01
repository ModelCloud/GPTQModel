#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for ReCast codec, forward and penalty scratch.

The driver alternates ``--base`` and ``--candidate`` worktrees in separate
processes.  Every worker measures peak live storage from a Torch dispatch
probe, CUDA ``max_memory_allocated`` above the pre-call baseline, and the
median wall time over ``--iters`` calls.  Output digests are compared across
arms; the grid penalty scalar is rounded to four decimals because its FP32
sum order can differ across row-chunk boundaries.

    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_recast_codec_scratch.py \
        --base /path/to/base-tree --candidate . \
        --device cuda --threads 8 --rounds 4 --iters 5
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
    "pack_2048x2048_b2,pack_4096x4096_b2,unpack_2048x2048,"
    "decode_2048x2048,encode_2048x2048,"
    "decode_4096x4096,encode_4096x4096,"
    "forward_decode_m1,forward_prefill_m512,"
    "penalty_2048x2048,penalty_4096x4096"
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
            array = (
                value.detach()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .numpy()
            )
            digest.update(array.tobytes())
        elif isinstance(value, float):
            digest.update(struct.pack("<d", value))
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def _worker_scenarios(device_name, forward_dtype_name):
    from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
    from gptqmodel.quantization import FORMAT, recast
    from gptqmodel.quantization import recast_codec as codec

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

    torch.manual_seed(710)
    rows, columns, group_size, bits = 2048, 2048, 128, 2
    groups = columns // group_size
    scales = (
        torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    )
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device)
    codes = torch.randint(
        0, 1 << bits, (rows, columns), dtype=torch.int64, device=device
    )
    packed = codec.pack_recast_codes(codes, bits=bits, mode="signed")
    register(
        "pack_2048x2048_b2",
        lambda: codec.pack_recast_codes(codes, bits=bits, mode="signed"),
        (codes,),
        lambda out: (out,),
    )
    register(
        "unpack_2048x2048",
        lambda: codec.unpack_recast_codes(
            packed, rows, columns, bits, "signed", check_padding=False
        ),
        (packed,),
        lambda out: (out,),
    )
    register(
        "decode_2048x2048",
        lambda: codec.decode_recast_weight(
            packed,
            scales,
            None,
            in_features=columns,
            group_size=group_size,
            bits=bits,
            mode="signed",
            dtype=torch.float32,
            out_features=rows,
            validate=False,
        ),
        (packed, scales),
        lambda out: (out,),
    )
    register(
        "encode_2048x2048",
        lambda: codec.encode_recast_codes(
            weight, scales, None,
            group_size=group_size, bits=bits, mode="signed",
        ),
        (weight, scales),
        lambda out: (out,),
    )

    big_rows = big_columns = 4096
    big_groups = big_columns // group_size
    big_scales = (
        torch.rand(
            big_rows, big_groups, dtype=torch.float16, device=device
        )
        + 0.1
    )
    big_weight = torch.randn(
        big_rows, big_columns, dtype=torch.float32, device=device
    )
    big_codes = torch.randint(
        0, 1 << bits, (big_rows, big_columns), dtype=torch.int64, device=device
    )
    big_packed = codec.pack_recast_codes(big_codes, bits=bits, mode="signed")
    register(
        "pack_4096x4096_b2",
        lambda: codec.pack_recast_codes(big_codes, bits=bits, mode="signed"),
        (big_codes,),
        lambda out: (out,),
    )
    register(
        "decode_4096x4096",
        lambda: codec.decode_recast_weight(
            big_packed,
            big_scales,
            None,
            in_features=big_columns,
            group_size=group_size,
            bits=bits,
            mode="signed",
            dtype=torch.float32,
            out_features=big_rows,
            validate=False,
        ),
        (big_packed, big_scales),
        lambda out: (out,),
    )
    register(
        "encode_4096x4096",
        lambda: codec.encode_recast_codes(
            big_weight, big_scales, None,
            group_size=group_size, bits=bits, mode="signed",
        ),
        (big_weight, big_scales),
        lambda out: (out,),
    )

    in_features, out_features = 2048, 4096
    module = ReCastLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        group_size=128,
        sym=True,
        recast_mode="signed",
        bias=True,
        format=FORMAT.RECAST,
        dtype=forward_dtype,
    )
    module.recast_codes.random_(0, 256)
    module.recast_scales.uniform_(0.25, 1.0)
    module.bias.uniform_(-1, 1)
    module.post_init()
    module = module.to(device)
    for label, tokens in (("m1", 1), ("m512", 512)):
        x = torch.randn(
            tokens, in_features, dtype=forward_dtype, device=device
        )
        register(
            f"forward_{'decode' if label == 'm1' else 'prefill'}_{label}",
            (lambda x=x: module(x)),
            (x,),
            lambda out: (out,),
        )

    for p_rows, p_columns in ((2048, 2048), (4096, 4096)):
        g = 128
        w = torch.randn(
            p_rows, p_columns, dtype=torch.float32, device=device
        ).requires_grad_(True)
        h = torch.rand(p_columns, dtype=torch.float32, device=device) + 0.1
        s = (
            torch.rand(
                p_rows, p_columns // g, dtype=torch.float32, device=device
            )
            * 0.2
            + 0.05
        ).requires_grad_(True)

        def run_penalty(w=w, s=s, h=h, g=g):
            out = torch.utils.checkpoint.checkpoint(
                recast.recast_grid_penalty,
                w,
                s,
                None,
                h,
                bits=2,
                group_size=g,
                mode="signed",
                use_reentrant=False,
            )
            out.backward()
            value = float(out.detach())
            w.grad = None
            s.grad = None
            return out.new_tensor(round(value, 4))

        register(
            f"penalty_{p_rows}x{p_columns}",
            run_penalty,
            (w, h, s),
            lambda out: (out,),
        )
    return scenarios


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
    scenarios = _worker_scenarios(args.device, args.forward_dtype)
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
    parser.add_argument("--iters", type=int, default=5)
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
