# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak transient memory and latency for AQLM and GPTVQ inference forwards.

Run one scenario per process from a fixed CPU thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        tests/benchmark/bench_aqlm_gptvq_forward_memory.py \
        --device cuda --scenarios aqlm_forward_m1,aqlm_forward_m2048

Use ``--save`` on one tree and ``--load`` on the other to compare every
returned tensor bit for bit.  ``peak_live_mib`` is the peak live storage
reported by TorchDispatchMode (excluding prepared inputs and module buffers);
``cuda_peak_mib`` is ``max_memory_allocated - baseline`` around one call.
"""

from __future__ import annotations

import argparse
import json
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.aqlm_torch import AQLMLinear
from gptqmodel.nn_modules.qlinear.gptvq import GPTVQLinear
from gptqmodel.quantization import gptvq_codec as gptvq_codec
from gptqmodel.quantization.aqlm_codec import (
    decode_aqlm_weight,
    pack_codebook_indices,
)
from gptqmodel.quantization.gptvq import GPTVQQuantResult
from gptqmodel.utils.backend import BACKEND


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _aqlm_module(
    device: torch.device,
    out_features: int,
    in_features: int,
    *,
    codebook_bits: int = 12,
    num_codebooks: int = 2,
    dtype: torch.dtype = torch.float16,
    seed: int = 11,
) -> AQLMLinear:
    generator = torch.Generator().manual_seed(seed)
    codebook_size = 1 << codebook_bits
    codebooks = torch.randn(
        (num_codebooks, codebook_size, 1, 8), generator=generator
    ).to(dtype=dtype, device=device)
    indices = torch.randint(
        0,
        codebook_size,
        (out_features, in_features // 8, num_codebooks),
        generator=generator,
    )
    codes = pack_codebook_indices(indices, codebook_bits).to(device)
    scales = (
        torch.rand((out_features, 1, 1, 1), generator=generator) + 0.5
    ).to(dtype=dtype, device=device)
    module = AQLMLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=num_codebooks,
        nbits_per_codebook=codebook_bits,
        in_group_size=8,
        out_group_size=1,
        dtype=dtype,
        register_buffers=True,
    ).to(device)
    module.codebooks.copy_(codebooks)
    module.codes.copy_(codes)
    module.scales.copy_(scales)
    module._validate_loaded_state()
    return module


def _gptvq_module(
    device: torch.device,
    out_features: int,
    in_features: int,
    *,
    seed: int = 11,
) -> GPTVQLinear:
    generator = torch.Generator().manual_seed(seed)
    groups = gptvq_codec.gptvq_group_count(out_features, in_features)
    packed = torch.randint(
        0,
        256,
        (groups, gptvq_codec.GPTVQ_GROUP_BYTES),
        dtype=torch.uint8,
        generator=generator,
    ).to(device)
    table = torch.randint(
        -127,
        128,
        (groups, gptvq_codec.GPTVQ_CODEBOOK_SIZE, gptvq_codec.GPTVQ_VECTOR_SIZE),
        dtype=torch.int8,
        generator=generator,
    ).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)
    result = GPTVQQuantResult(
        indices=packed,
        codebook=table,
        codebook_scale=scale,
        quantized_weight=None,
        in_features=in_features,
        out_features=out_features,
        bits=2,
        group_size=gptvq_codec.GPTVQ_GROUP_SIZE,
        group_rows=gptvq_codec.GPTVQ_GROUP_ROWS,
        group_columns=gptvq_codec.GPTVQ_GROUP_COLUMNS,
        vector_size=gptvq_codec.GPTVQ_VECTOR_SIZE,
        index_bits=gptvq_codec.GPTVQ_INDEX_BITS,
        layout_version=gptvq_codec.GPTVQ_LAYOUT_VERSION,
        stats={},
    )
    module = GPTVQLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    ).to(device)
    module.pack(None, gptvq_result=result)
    module.post_init()
    return module


def _aqlm_forward_scenario(device, rows, out_features=4096, in_features=4096):
    module = _aqlm_module(device, out_features, in_features)
    x = torch.randn(
        (rows, in_features),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(101),
    ).to(device)

    def run():
        return {"out": module(x)}

    return run, (x, *module.buffers())


def _gptvq_forward_scenario(device, rows, out_features=4096, in_features=4096):
    module = _gptvq_module(device, out_features, in_features)
    x = torch.randn(
        (rows, in_features),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(101),
    ).to(device)

    def run():
        return {"out": module(x)}

    return run, (x, *module.buffers())


def _aqlm_decode_scenario(device, rows=2048, cols=2048):
    generator = torch.Generator().manual_seed(17)
    codebooks = torch.randn((2, 256, 1, 8), generator=generator).to(
        dtype=torch.float16, device=device
    )
    codes = pack_codebook_indices(
        torch.randint(0, 256, (rows, cols // 8, 2), generator=generator), 8
    ).to(device)
    scales = (
        torch.rand((rows, 1, 1, 1), generator=generator) + 0.5
    ).to(dtype=torch.float16, device=device)

    def run():
        return {
            "decoded": decode_aqlm_weight(
                codebooks,
                codes,
                scales,
                out_dtype=torch.float32,
                device=device,
            )
        }

    return run, (codebooks, codes, scales)


def _gptvq_decode_scenario(device, rows, cols):
    generator = torch.Generator().manual_seed(17)
    groups = gptvq_codec.gptvq_group_count(rows, cols)
    packed = torch.randint(
        0, 256, (groups, 512), dtype=torch.uint8, generator=generator
    ).to(device)
    table = torch.randint(
        -127,
        128,
        (groups, gptvq_codec.GPTVQ_CODEBOOK_SIZE, 2),
        dtype=torch.int8,
        generator=generator,
    ).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)

    def run():
        return {
            "decoded": gptvq_codec.decode_gptvq_weight(
                packed,
                table,
                scale,
                out_features=rows,
                in_features=cols,
                dtype=torch.float32,
            )
        }

    return run, (packed, table, scale)


def _measure(device, run, ignore):
    run()  # warm allocator/workspace state
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    if device.type == "cuda":
        torch.cuda.synchronize()
        cuda_peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    else:
        cuda_peak = None
    live_peak = probe.peak / MIB
    del result
    return live_peak, cuda_peak


def _timed(run, device, warmup, runs):
    for _ in range(warmup):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        result = run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        del result
    ordered = sorted(samples)
    return {
        "min_ms": ordered[0] * 1000.0,
        "median_ms": ordered[len(ordered) // 2] * 1000.0,
        "runs": runs,
    }


SCENARIOS = {
    "aqlm_decode_2048": lambda device: _aqlm_decode_scenario(device),
    "aqlm_forward_m1": lambda device: _aqlm_forward_scenario(device, 1),
    "aqlm_forward_m2048": lambda device: _aqlm_forward_scenario(device, 2048),
    "gptvq_decode_1024": lambda device: _gptvq_decode_scenario(device, 1024, 1024),
    "gptvq_decode_2048": lambda device: _gptvq_decode_scenario(device, 2048, 2048),
    "gptvq_forward_m1": lambda device: _gptvq_forward_scenario(device, 1),
    "gptvq_forward_m2048": lambda device: _gptvq_forward_scenario(device, 2048),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--save", default="")
    parser.add_argument("--load", default="")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    reference = (
        torch.load(args.load, map_location="cpu", weights_only=False)
        if args.load
        else None
    )
    saved = {}
    for name in args.scenarios.split(","):
        run, ignore = SCENARIOS[name](device)
        live_peak, cuda_peak = _measure(device, run, ignore)
        timing = _timed(run, device, args.warmup, args.runs)
        outputs = run()
        saved[name] = {
            key: value.detach().cpu() for key, value in outputs.items()
        }
        report = {
            "peak_live_mib": live_peak,
            "cuda_peak_mib": cuda_peak,
            "timing": timing,
        }
        if reference and name in reference:
            report["parity"] = {
                key: _bit_equal(value, reference[name][key])
                for key, value in outputs.items()
            }
        print(json.dumps({name: report}), flush=True)
    if args.save:
        torch.save(saved, args.save)


if __name__ == "__main__":
    main()
