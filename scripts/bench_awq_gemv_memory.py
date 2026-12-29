#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure portable AWQ GEMV/GEMV_FAST scratch and latency.

The baseline arms reproduce the pre-change algorithms in this process so the
two arms share the same runtime, allocator, and device.  Run on an idle device:

    PYTHONPATH=. python scripts/bench_awq_gemv_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear._numerics import (
    fp32_bias_operand,
    fp32_epilogue_context,
)
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastTorchLinear,
    pack_intweight,
)
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model_dequant import (
    _awq_gemv_fast_k_order,
    _dequantize_awq_gemv_fast,
)


MIB = 1024 * 1024
GROUP_SIZE = 128


class _LiveBytesProbe(TorchDispatchMode):
    """Track live CPU tensor storages produced during one measured call."""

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


def _gemv_buffers(out_features: int, in_features: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    qweight = torch.randint(
        0, 2**31, (out_features, in_features // 8),
        generator=generator, dtype=torch.int64,
    ).to(torch.int32)
    qzeros = torch.randint(
        0, 2**31, (out_features, zeros_width),
        generator=generator, dtype=torch.int64,
    ).to(torch.int32)
    scales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    scales[:, :groups] = (
        torch.rand((out_features, groups), generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    return qweight, qzeros, scales


def _gemv_fast_buffers(out_features: int, in_features: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand((groups, out_features), generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    offsets = (
        -scales.float()
        * torch.randint(0, 16, (groups, out_features), generator=generator).float()
    ).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return codes, qweight, qzeros.T.contiguous(), qscales.T.contiguous()


def _baseline_dequantize_awq_gemv_fast(qweight, zeros, scales, bits, group_size):
    if bits != 4:
        raise NotImplementedError
    in_features = qweight.shape[1]
    if in_features % 64:
        raise ValueError
    row_blocks = qweight.shape[0]
    out_features = row_blocks * 4
    packed = qweight.to(torch.int32)
    nibbles = torch.stack(
        [(packed >> shift) & 0xF for shift in (0, 4, 8, 12)],
        dim=-1,
    )
    blocks = in_features // 64
    tiled = nibbles.reshape(row_blocks, blocks, 64, 4)
    lane = torch.arange(row_blocks, device=packed.device).view(-1, 1, 1, 1)
    block = torch.arange(blocks, device=packed.device).view(1, blocks, 1, 1)
    flat = (
        torch.arange(64, device=packed.device).view(1, 1, 64, 1) * 4
        + torch.arange(4, device=packed.device).view(1, 1, 1, 4)
    )
    row_lane = flat // 64
    col_in_block = flat % 64
    order = _awq_gemv_fast_k_order(device=packed.device)
    natural_col = block * 64 + order[col_in_block % 32] + 32 * (col_in_block // 32)
    codes = torch.zeros(
        out_features, in_features, dtype=torch.int32, device=packed.device
    )
    codes[
        (lane * 4 + row_lane).expand_as(tiled), natural_col.expand_as(tiled)
    ] = tiled
    codes = codes.to(torch.float32)
    if group_size is None or int(group_size) <= 0:
        group_size = in_features
    group_size = int(group_size)
    if in_features % group_size == 0:
        num_groups = in_features // group_size
        scale = scales[:num_groups].to(torch.float32).t().contiguous().unsqueeze(-1)
        offset = zeros[:num_groups].to(torch.float32).t().contiguous().unsqueeze(-1)
        return (codes.view(out_features, num_groups, group_size) * scale + offset).view(
            out_features, in_features
        )
    groups = torch.arange(in_features, device=codes.device) // group_size
    return codes * scales.to(torch.float32).t()[:, groups] + zeros.to(torch.float32).t()[
        :, groups
    ]


def _baseline_gemv_torch_forward(module, x):
    out_shape = x.shape[:-1] + (module.out_features,)
    if module.input_rows(x) == 0:
        return module.empty_linear_output(x)
    inputs = x.reshape(-1, x.shape[-1])
    input_dtype = inputs.dtype
    qweight = module.qweight
    qzeros = module.qzeros
    if qweight.dtype != torch.int32:
        qweight = qweight.to(torch.int32)
    if qzeros.dtype != torch.int32:
        qzeros = qzeros.to(torch.int32)
    out_features, words = qweight.shape
    in_features = words * module.pack_factor
    shifts = (
        torch.arange(module.pack_factor, device=qweight.device, dtype=torch.int32)
        * module.bits
    )
    code_mask = (1 << module.bits) - 1
    codes = ((qweight[:, :, None] >> shifts) & code_mask).reshape(
        out_features, in_features
    )
    zeros = ((qzeros[:, :, None] >> shifts) & code_mask).reshape(out_features, -1)
    groups = in_features // module.group_size
    group_index = torch.arange(in_features, device=qweight.device) // module.group_size
    zeros = zeros.index_select(1, group_index)
    scales = module.scales[:, :groups].index_select(1, group_index)
    weight = (
        (codes.to(torch.float32) - zeros.to(torch.float32))
        * scales.to(torch.float32)
    ).t().contiguous()
    if weight.device != inputs.device:
        weight = weight.to(device=inputs.device)
    with fp32_epilogue_context(inputs.device.type):
        output = torch.matmul(inputs.to(torch.float32), weight)
        if module.bias is not None:
            output = output + fp32_bias_operand(module.bias, output.device)
        output = output.to(dtype=input_dtype)
    return output.reshape(out_shape)


def _baseline_gemv_fast_forward(module, x):
    out_shape = x.shape[:-1] + (module.out_features,)
    if module.input_rows(x) == 0:
        return module.empty_linear_output(x)
    inputs = x
    input_dtype = inputs.dtype
    if input_dtype != torch.float16:
        inputs = inputs.to(dtype=torch.float16)
    if not inputs.is_contiguous():
        inputs = inputs.contiguous()
    zeros = module._runtime_zeros().contiguous()
    scales = module.scales.contiguous()
    weight = _baseline_dequantize_awq_gemv_fast(
        module.qweight, zeros, scales, module.bits, module.group_size
    )
    if weight.device != inputs.device:
        weight = weight.to(device=inputs.device)
    with fp32_epilogue_context(inputs.device.type):
        output = torch.matmul(inputs.to(torch.float32), weight.t())
        if module.bias is not None:
            output = output + fp32_bias_operand(module.bias, output.device)
        output = output.to(dtype=input_dtype)
    return output.reshape(out_shape)


def _cuda_peak(fn, device: torch.device) -> tuple[int, torch.Tensor]:
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) - base, out


def _cpu_peak(fn, ignore=()) -> tuple[int, torch.Tensor]:
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        out = fn()
    return probe.peak, out


def _median_ms(fn, *, device: torch.device | None, reps: int) -> float:
    for _ in range(3):
        fn()
    if device is not None:
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(reps):
        if device is not None:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if device is not None:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _ab_latency(
    base_fn, candidate_fn, *, device: torch.device | None, rounds: int, reps: int
) -> tuple[float, float]:
    base_samples = []
    cand_samples = []
    for round_index in range(rounds):
        arms = [(base_fn, base_samples), (candidate_fn, cand_samples)]
        if round_index % 2:
            arms.reverse()
        for fn, samples in arms:
            for _ in range(3):
                fn()
            if device is not None:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            if device is not None:
                torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000.0 / reps)
    return statistics.median(base_samples), statistics.median(cand_samples)


def _make_gemv_module(out_features, in_features, seed, device):
    qweight, qzeros, scales = _gemv_buffers(out_features, in_features, seed)
    module = AwqGEMVTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.qzeros.copy_(qzeros)
        module.scales.copy_(scales)
    return module.to(device)


def _make_gemv_fast_module(out_features, in_features, seed, device):
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(torch.linspace(-1, 1, out_features, dtype=torch.float16))
    return module.to(device), codes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    device = torch.device(args.device)
    in_features, out_features = args.in_features, args.out_features

    if device.type == "cuda":
        codes, qweight, qzeros, scales = _gemv_fast_buffers(
            out_features, in_features, args.seed
        )
        qweight = qweight.to(device)
        qzeros = qzeros.to(device)
        scales = scales.to(device)
        def base_helper():
            return _baseline_dequantize_awq_gemv_fast(
                qweight, qzeros, scales, 4, GROUP_SIZE
            )

        def cand_helper():
            return _dequantize_awq_gemv_fast(
                qweight, qzeros, scales, 4, GROUP_SIZE
            )
        base_peak, base_weight = _cuda_peak(base_helper, device)
        cand_peak, cand_weight = _cuda_peak(cand_helper, device)
        exact_helper = torch.equal(base_weight, cand_weight)
        base_ms, cand_ms = _ab_latency(
            base_helper,
            cand_helper,
            device=device,
            rounds=args.rounds,
            reps=args.reps,
        )
        print(
            f"gemv_fast_dequant shape={out_features}x{in_features} "
            f"peak {base_peak / MIB:.2f} -> {cand_peak / MIB:.2f} MiB "
            f"median {base_ms:.3f} -> {cand_ms:.3f} ms "
            f"bitwise={exact_helper}"
        )

        module, _codes = _make_gemv_fast_module(
            out_features, in_features, args.seed + 1, device
        )
        x = torch.randn(1, in_features, dtype=torch.float16, device=device)
        def base_fwd():
            return _baseline_gemv_fast_forward(module, x)

        def cand_fwd():
            return module(x)
        base_peak, base_out = _cuda_peak(base_fwd, device)
        cand_peak, cand_out = _cuda_peak(cand_fwd, device)
        exact_fwd = torch.equal(base_out, cand_out)
        base_ms, cand_ms = _ab_latency(
            base_fwd,
            cand_fwd,
            device=device,
            rounds=args.rounds,
            reps=args.reps,
        )
        print(
            f"gemv_fast_forward shape={out_features}x{in_features} M=1 "
            f"peak {base_peak / MIB:.2f} -> {cand_peak / MIB:.2f} MiB "
            f"median {base_ms:.3f} -> {cand_ms:.3f} ms "
            f"bitwise={exact_fwd}"
        )

    module = _make_gemv_module(
        out_features, in_features, args.seed + 2, torch.device("cpu")
    )
    x = torch.randn(4, in_features, dtype=torch.float16)
    ignore = (x, module.qweight, module.qzeros, module.scales, module.bias)
    def base_fwd():
        return _baseline_gemv_torch_forward(module, x)

    def cand_fwd():
        return module(x)
    base_peak, base_out = _cpu_peak(base_fwd, ignore)
    cand_peak, cand_out = _cpu_peak(cand_fwd, ignore)
    exact_fwd = torch.equal(base_out, cand_out)
    base_ms, cand_ms = _ab_latency(
        base_fwd, cand_fwd, device=None, rounds=args.rounds, reps=args.reps
    )
    print(
        f"gemv_cpu_forward shape={out_features}x{in_features} M=4 "
        f"peak {base_peak / MIB:.2f} -> {cand_peak / MIB:.2f} MiB "
        f"median {base_ms:.3f} -> {cand_ms:.3f} ms "
        f"bitwise={exact_fwd}"
    )


if __name__ == "__main__":
    main()
