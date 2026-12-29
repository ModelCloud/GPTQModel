#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare pre-row-chunk and row-chunked Paro/SINQ wide reductions.

The baseline arm disables the new row chunking in-process, so both arms share
the same allocator, runtime and GPU clock state.  Peak memory is measured on
one call; latency uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle or shared GPU and record the device state in the PR:

    PYTHONPATH=. python scripts/bench_qlinear_row_chunk_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear import paro as paro_module
from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module
from gptqmodel.nn_modules.qlinear import sinq as sinq_module
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops."""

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@contextmanager
def _patched(module, attr, value):
    original = getattr(module, attr)
    setattr(module, attr, value)
    try:
        yield
    finally:
        setattr(module, attr, original)


def _make_paro(cls, in_features, out_features, device, dtype=torch.float16):
    module = cls(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=dtype)
    torch.manual_seed(0)
    codes = torch.randint(0, 16, (in_features, out_features), dtype=torch.int32)
    zeros = torch.randint(0, 16, (in_features // 128, out_features), dtype=torch.int32)
    module.qweight.copy_(pack_awq_columns(codes, 4, order=AWQ_ORDER).to(device=device))
    module.qzeros.copy_(pack_awq_columns(zeros, 4, order=AWQ_ORDER).to(device=device))
    module.scales = torch.rand(module.scales.shape, dtype=torch.float32, device=device) * 0.5 + 0.25
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=128,
        krot=8,
        dtype=dtype,
        device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def _make_sinq(in_features, out_features, rows, device, codebook="uniform"):
    args = SimpleNamespace(
        codebook=codebook,
        tiling_mode="2d",
        in_features=in_features,
        out_features=out_features,
        group_size=128,
        rows=rows,
        dtype=torch.bfloat16,
        bias=False,
    )
    from scripts.bench_sinq_tiled_scratch import build_module

    return build_module(args, device)


def _peak_cuda(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _peak_cpu(fn, ignore=()):
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        fn()
    return probe.peak


def _arm(fn, toggles):
    @contextmanager
    def guard():
        if not toggles:
            yield
            return
        with _patched(*toggles[0]):
            if len(toggles) > 1:
                with _patched(*toggles[1]):
                    yield
            else:
                yield

    def run():
        with guard():
            return fn()

    return run


def _run_case(
    label,
    fn,
    old_toggle,
    new_toggle,
    *,
    device,
    rounds,
    iters,
    warmup,
    ignore=(),
):
    old_fn = _arm(fn, old_toggle)
    new_fn = _arm(fn, new_toggle)
    if device.type == "cpu":
        old_peak = _peak_cpu(old_fn, ignore=ignore)
        new_peak = _peak_cpu(new_fn, ignore=ignore)
        result = ab(
            old_fn,
            new_fn,
            rounds=rounds,
            iters=iters,
            warmup=warmup,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
    else:
        old_peak = _peak_cuda(old_fn)
        new_peak = _peak_cuda(new_fn)
        result = ab(
            old_fn,
            new_fn,
            rounds=rounds,
            iters=iters,
            warmup=warmup,
            warm_gpu_seconds=0.2,
        )
    print(
        f"{label}: peak old={old_peak / MIB:.2f} MiB new={new_peak / MIB:.2f} MiB "
        f"({(old_peak - new_peak) / MIB:+.2f} MiB) | {format_result('latency', result)}"
    )


def _cuda_cases(device):
    def make_paro_arm(module, method, x):
        def fn():
            with torch.inference_mode():
                return method(module, x)

        return fn

    cases = []

    # Dense non-tiled matmul.
    module = _make_paro(ParoLinear, 2048, 8192, device)
    x = torch.randn(2048, 2048, dtype=torch.float16, device=device)
    fn = make_paro_arm(module, lambda m, v: m._dense_matmul_for_dtype(v, torch.float32), x)
    cases.append(
        (
            "paro dense non-tiled 2048x8192 rows=2048",
            fn,
            [(paro_module, "paro_row_chunk_rows", lambda rows, *a, **k: rows)],
            [],
        )
    )

    # Dense output-column tiled matmul.
    module = _make_paro(ParoLinear, 4096, 14336, device)
    x = torch.randn(2048, 4096, dtype=torch.float16, device=device)
    fn = make_paro_arm(module, lambda m, v: m._dense_matmul_for_dtype(v, torch.float32), x)
    cases.append(
        (
            "paro dense tiled 4096x14336 rows=2048",
            fn,
            [(paro_module, "PARO_DENSE_TILED_ROW_CHUNK_MIN_ROWS", 1 << 60)],
            [],
        )
    )

    # Dense batch tiled fallback.
    module = _make_paro(ParoLinear, 4096, 14336, device)
    x = torch.randn(2048, 4096, dtype=torch.float16, device=device)
    fn = make_paro_arm(module, lambda m, v: m._forward_dense_batch(v), x)
    cases.append(
        (
            "paro batch tiled 4096x14336 rows=2048",
            fn,
            [(paro_module, "PARO_BATCH_OUTPUT_CHUNK_BYTES", 1 << 60)],
            [],
        )
    )

    # Triton dense wide epilogue.
    module = _make_paro(ParoTritonLinear, 4096, 14336, device)
    x = torch.randn(2048, 4096, dtype=torch.float16, device=device)
    fn = make_paro_arm(module, lambda m, v: m._forward_triton_dense(v), x)
    cases.append(
        (
            "paro triton dense 4096x14336 rows=2048",
            fn,
            [(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_MIN_TOTAL_ROWS", 1 << 60)],
            [],
        )
    )

    # SINQ 2D tiled forward at prefill row counts.
    for rows in (2048, 8192):
        module = _make_sinq(4096, 4096, rows, device)
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
        fn = make_paro_arm(module, lambda m, v: m(v), x)
        cases.append(
            (
                f"sinq uniform 4096x4096 rows={rows}",
                fn,
                [(sinq_module.SinqLinear, "DECODE_ACT_CHUNK_BYTES", 1 << 60)],
                [],
            )
        )
    return cases


def _cpu_cases():
    cases = []
    module = _make_sinq(512, 512, 16384, torch.device("cpu"))
    x = torch.randn(16384, 512, dtype=torch.bfloat16)

    def sinq_fn(m=module, v=x):
        with torch.no_grad():
            return m(v)

    fn = sinq_fn
    cases.append(
        (
            "sinq uniform 512x512 rows=16384",
            fn,
            [(sinq_module.SinqLinear, "DECODE_ACT_CHUNK_BYTES_CPU", 1 << 60)],
            [],
            (x,),
        )
    )

    module = _make_paro(ParoLinear, 128, 256, torch.device("cpu"))
    x = torch.randn(2048, 128, dtype=torch.float16)
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)

    def paro_fn(m=module, v=x, b=bias):
        return m._dense_matmul_tiled(v, torch.float32, b, 128)

    fn = paro_fn
    cases.append(
        (
            "paro dense tiled 128x256 rows=2048",
            fn,
            [(paro_module, "PARO_DENSE_TILED_CPU_ROW_CHUNK_MIN_ROWS", 1 << 60)],
            [],
            (x,),
        )
    )
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--cuda-only", action="store_true")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="torch intra-op CPU threads (pinned runs avoid host contention)",
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    if args.self_check:
        if torch.cuda.is_available() and not args.cpu_only:
            result = self_check(
                lambda: torch.randn(2048, 2048, dtype=torch.float16, device=args.device)
                @ torch.randn(2048, 2048, dtype=torch.float16, device=args.device),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
        else:
            a = torch.randn(512, 512)
            b = torch.randn(512, 512)
            result = self_check(
                lambda: a @ b,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0,
                sync=lambda: None,
            )
        print(format_result("A/A self-check", result))
        return 0 if not result.is_effect else 1

    if not args.cuda_only:
        for label, fn, old_toggle, new_toggle, ignore in _cpu_cases():
            _run_case(
                label,
                fn,
                old_toggle,
                new_toggle,
                device=torch.device("cpu"),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                ignore=ignore,
            )
    if not args.cpu_only and torch.cuda.is_available():
        device = torch.device(args.device)
        for label, fn, old_toggle, new_toggle in _cuda_cases(device):
            _run_case(
                label,
                fn,
                old_toggle,
                new_toggle,
                device=device,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
