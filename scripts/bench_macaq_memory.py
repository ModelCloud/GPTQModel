#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MACaQ Torch fallback peak memory and latency.

Run the same command on the baseline and candidate checkouts to compare the
transient scratch and forward time of one representative MACaQ layer.
"""

from __future__ import annotations

import argparse
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear, MacaqTritonLinear
from gptqmodel.quantization import macaq as macaq_core


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """CPU fallback peak probe: count storages produced by the measured call."""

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
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _build_layer(args, device):
    cls = MacaqTritonLinear if args.backend == "macaq_triton" else MacaqLinear
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    layer = cls(
        bits=4,
        group_size=32,
        in_features=args.in_features,
        out_features=args.out_features,
        had_block=args.had_block,
        bias=True,
        activation_precision=args.precision,
        rotation=args.rotation,
        pre_mode=args.pre_mode,
        dtype=dtype,
        backend=args.backend,
    ).to(device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    layer.W_packed.copy_(
        torch.randint(
            0, 256, layer.W_packed.shape, dtype=torch.uint8, generator=generator
        ).to(device)
    )
    layer.W_scales.fill_(122)
    if layer.pre_scale is not None:
        layer.pre_scale.copy_(
            (torch.rand(args.in_features, generator=generator) + 0.5).to(
                device=device, dtype=dtype
            )
        )
    if layer.BH is not None:
        layer.BH.copy_(
            macaq_core.make_hadamard(
                args.had_block, device=device, dtype=dtype
            )
        )
    layer.bias.copy_(
        (torch.randn(args.out_features, generator=generator) * 0.1).to(
            device=device, dtype=dtype
        )
    )
    layer.post_init()
    layer.eval()
    return layer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", default="macaq_torch", choices=["macaq_torch", "macaq_triton"])
    parser.add_argument("--precision", default="w4a4", choices=["w4a4", "w4a16"])
    parser.add_argument("--rotation", default="hadamard", choices=["hadamard", "none"])
    parser.add_argument("--pre-mode", default="balance", choices=["balance", "none"])
    parser.add_argument("--had-block", type=int, default=32)
    parser.add_argument(
        "--input-layout", default="contiguous", choices=["contiguous", "row-strided"]
    )
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    layer = _build_layer(args, device)
    if args.input_layout == "row-strided":
        storage = torch.randn(
            args.rows * 2, args.in_features, device=device, dtype=dtype
        )
        x = storage[::2]
    else:
        x = torch.randn(
            args.rows, args.in_features, device=device, dtype=dtype
        )

    with torch.inference_mode():
        for _ in range(args.warmup):
            layer(x)
        torch.cuda.synchronize(device) if device.type == "cuda" else None

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            layer(x)
            torch.cuda.synchronize(device)
            peak_bytes = torch.cuda.max_memory_allocated(device) - base
        else:
            probe = _LiveBytesProbe(
                (
                    x,
                    layer.W_packed,
                    layer.W_scales,
                    layer.pre_scale,
                    layer.BH,
                    layer.bias,
                )
            )
            with probe:
                layer(x)
            peak_bytes = probe.peak

        samples = []
        for _ in range(args.iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            layer(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000.0)

    print(
        f"backend={args.backend} precision={args.precision} "
        f"rotation={args.rotation} pre_mode={args.pre_mode} dtype={args.dtype} "
        f"had_block={args.had_block} layout={args.input_layout} "
        f"rows={args.rows} in={args.in_features} out={args.out_features} "
        f"peak={peak_bytes / MIB:.2f} MiB "
        f"median={statistics.median(samples):.4f} ms "
        f"min={min(samples):.4f} ms"
    )


if __name__ == "__main__":
    main()
