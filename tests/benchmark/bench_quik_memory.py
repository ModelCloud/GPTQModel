# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure QUIK codec, forward and quantization transient memory and latency.

Run one tree at a time with the same command.  Peak memory is the live
allocator delta around the measured call, excluding resident inputs; latency is
the median of synchronized rounds after warmup.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization.config import QuikConfig
from gptqmodel.quantization.quik import QUIK, QUIKQuantResult
from gptqmodel.quantization.quik_codec import (
    compute_row_scales,
    decode_quik_weight,
    pack_codes,
    quantize_codes,
    unpack_codes,
)


MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _peak(device, run, ignore=()):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        return peak / MIB
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


def _latency(run, rounds, sync):
    for _ in range(max(2, rounds // 2)):
        run()
    sync()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        run()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def _warm_gpu(device, seconds=1.5):
    if device.type != "cuda":
        return
    a = torch.randn(2048, 2048, dtype=torch.float16, device=device)
    b = torch.randn(2048, 2048, dtype=torch.float16, device=device)
    out = torch.empty_like(a)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        torch.mm(a, b, out=out)
        torch.cuda.synchronize()
    del a, b, out
    torch.cuda.empty_cache()


def _make_module(size, kept, bits, activation_bits, dtype, device, seed=7):
    generator = torch.Generator().manual_seed(seed)
    low_columns = size - kept
    codes = torch.randint(
        -(1 << (bits - 1)),
        1 << (bits - 1),
        (size, low_columns),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    bias = (torch.randn(size, generator=generator) * 0.1).to(device=device, dtype=dtype)
    result = QUIKQuantResult(
        codes=codes,
        scales=scales,
        kept_weight=kept_weight,
        perm=perm,
        inv_perm=inv_perm,
        rows_sum=rows_sum,
        quantized_weight=None,
        in_features=size,
        out_features=size,
        bits=bits,
        kept_columns=kept,
        activation_bits=activation_bits,
    )
    linear = torch.nn.Linear(size, size, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        linear.bias.copy_(bias)
    module = QUIKLinear(
        bits=bits,
        in_features=size,
        out_features=size,
        bias=True,
        kept_columns=kept,
        activation_bits=activation_bits,
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(linear=linear, quik_result=result)
    return module.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--ms", default="1,16,1024,4096,8192")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--json", default="")
    parser.add_argument("--skip-calibrated", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(8)
    _warm_gpu(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    dtype = torch.float16
    size = args.size
    kept = max(1, size // 16)
    bits = 4
    generator = torch.Generator().manual_seed(11)
    codes = torch.randint(
        -(1 << (bits - 1)),
        1 << (bits - 1),
        (size, size - kept),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    qweight = pack_codes(codes, bits)
    weights = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=torch.float32)
    scales32 = compute_row_scales(weights[:, : size - kept], bits, dtype)

    records = []

    def record(name, run, ignore=(), peak_run=None):
        peak = _peak(device, peak_run or run, ignore)
        ms = _latency(run, args.rounds, sync)
        records.append({"name": name, "peak_mib": peak, "ms": ms})
        print(f"{name}: peak={peak:.2f}MiB latency={ms:.3f}ms")

    record("codec_pack", lambda: pack_codes(codes, bits), (codes,))
    record(
        "codec_unpack",
        lambda: unpack_codes(qweight, size, size - kept, bits),
        (qweight,),
    )
    record(
        "codec_decode_f32",
        lambda: decode_quik_weight(
            qweight,
            scales,
            kept_weight,
            perm,
            inv_perm,
            in_features=size,
            out_features=size,
            bits=bits,
            dtype=torch.float32,
        ),
        (qweight, scales, kept_weight, perm, inv_perm),
    )
    record(
        "codec_scales",
        lambda: compute_row_scales(weights[:, : size - kept], bits, dtype),
        (weights,),
    )
    record(
        "codec_codes",
        lambda: quantize_codes(weights[:, : size - kept], scales32, bits),
        (weights, scales32),
    )

    for activation_bits in (16, 4):
        module = _make_module(size, kept, bits, activation_bits, dtype, device)
        buffers = (
            module.quik_qweight,
            module.quik_scales,
            module.quik_kept_weight,
            module.quik_perm,
            module.quik_inv_perm,
            module.quik_rows_sum,
            module.bias,
        )
        for m in [int(value) for value in args.ms.split(",")]:
            x = torch.randn(m, size, generator=generator).to(device=device, dtype=dtype)

            def run(module=module, x=x):
                return module(x)

            with torch.inference_mode():
                record(
                    f"forward_a{activation_bits}_m{m}",
                    run,
                    (x, *buffers),
                )
            del x
        del module

    layer = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_((torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype))
    rtn_cfg = QuikConfig(bits=bits, kept_columns=kept, activation_bits=16, offload=OffloadConfig(enabled=False))

    def rtn():
        return QUIK(layer, rtn_cfg).quantize()

    record("quantize_rtn", rtn, (layer.weight,))

    if not args.skip_calibrated:
        calibration = torch.randn(8, size, generator=generator).to(device=device, dtype=dtype)

        def calibrated():
            task = QUIK(layer, rtn_cfg)
            task.add_batch(calibration, None)
            return task.quantize()

        record("quantize_calibrated", calibrated, (layer.weight, calibration))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)


if __name__ == "__main__":
    main()
