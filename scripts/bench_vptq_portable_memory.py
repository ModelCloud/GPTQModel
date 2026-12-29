#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure VPTQ portable packing/decoding peak scratch and latency.

Run the script from two checkouts (or put one checkout first on ``PYTHONPATH``)
to reproduce the before/after table in ``docs/vptq.md``. Peak memory is the
``torch.cuda.max_memory_allocated`` delta on CUDA or the live-storage peak of
newly allocated tensors on CPU.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.vptq import pack_vptq_indices, unpack_vptq_indices


MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}


class _LiveBytes(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.peak = 0

    def _clean(self):
        for ptr, (ref, _) in list(self._refs.items()):
            if ref() is None:
                del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._clean()

        def walk(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from walk(item)

        for tensor in walk(result):
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._ignore or ptr in self._refs:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self._live())
        return result


def _build_module(args, device):
    module = VPTQLinear(
        bits=4,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=False,
        vector_lens=(-1, args.vector_len),
        num_centroids=(-1, args.num_centroids),
        num_res_centroids=(-1, args.res_centroids),
        npercent=0.0,
        group_size=args.group_size,
        dtype=args.dtype,
        enable_norm=args.norm,
    ).to(device)
    generator = torch.Generator().manual_seed(6101)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.1).to(
                args.dtype
            )
        )
        if module.enable_residual:
            module.res_centroids.weight.copy_(
                (
                    torch.randn(module.res_centroids.weight.shape, generator=generator)
                    * 0.01
                ).to(args.dtype)
            )
        if module.enable_norm:
            module.weight_scale.fill_(1.0)
            module.weight_bias.fill_(0.0)
        main = torch.randint(
            0,
            module.num_centroids,
            (module.group_num, module.num_indices, module.group_size),
            generator=generator,
            dtype=torch.int64,
        )
        residual = None
        if module.enable_residual:
            residual = torch.randint(
                0,
                module.num_res_centroids,
                main.shape,
                generator=generator,
                dtype=torch.int64,
            )
        rows = []
        for group in range(module.group_num):
            rows.append(
                pack_vptq_indices(
                    main[group],
                    module.index_bits,
                    res_indices=None if residual is None else residual[group],
                    res_bits=module.res_index_bits,
                )
            )
        module.indices.copy_(torch.stack(rows))
    module._refresh_codebook_bound()
    module.optimized = True
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("pack", "unpack", "dequant", "forward"),
        default="dequant",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--vector-len", type=int, default=8)
    parser.add_argument("--num-centroids", type=int, default=4096)
    parser.add_argument("--res-centroids", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=-1)
    parser.add_argument("--norm", action="store_true")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--index-dtype", choices=("int32", "int64"), default="int64")
    parser.add_argument("--rows", type=int, default=1, help="Forward token rows.")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    args.dtype = _DTYPES[args.dtype]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")

    module = _build_module(args, device)
    extra = []
    if args.op == "dequant":
        def run():
            return module.dequantize(dtype=args.dtype)
    elif args.op == "forward":
        x = torch.randn(
            args.rows, args.in_features, dtype=args.dtype, device=device
        )
        extra = [x]

        def run():
            return module(x)
    elif args.op == "unpack":
        packed = module.indices
        extra = [packed]

        def run():
            return unpack_vptq_indices(
                packed,
                module.index_bits,
                module.group_size,
                res_bits=module.res_index_bits,
            )
    else:
        index_dtype = _DTYPES[args.index_dtype]
        indices = torch.randint(
            0,
            1 << module.index_bits,
            (module.num_indices, module.group_size),
            generator=torch.Generator().manual_seed(6111),
            dtype=index_dtype,
        ).to(device)
        residual = None
        if module.enable_residual:
            residual = torch.randint(
                0,
                1 << module.res_index_bits,
                indices.shape,
                generator=torch.Generator().manual_seed(6112),
                dtype=index_dtype,
            ).to(device)
        extra = [indices] + ([residual] if residual is not None else [])

        def run():
            return pack_vptq_indices(
                indices,
                module.index_bits,
                res_indices=residual,
                res_bits=module.res_index_bits,
            )

    for _ in range(args.warmup):
        output = run()
        del output
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = run()
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - baseline
        del output
    else:
        state = list(module.buffers()) + list(module.parameters()) + extra
        probe = _LiveBytes(ignore=state)
        with torch.inference_mode(), probe:
            output = run()
        peak_bytes = probe.peak
        del output

    samples = []
    for _ in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = run()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            started = time.perf_counter()
            output = run()
            samples.append((time.perf_counter() - started) * 1000.0)
        del output

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"op={args.op} device={device} shape={args.in_features}x{args.out_features} "
        f"dtype={args.dtype} index_dtype={args.index_dtype} "
        f"peak_mib={peak_bytes / MIB:.2f} "
        f"median_ms={statistics.median(samples):.3f}"
    )


if __name__ == "__main__":
    main()
