#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GEMV_FAST portable decode/forward scratch and latency.

The baseline arm reproduces the pre-tiling ``_dequantize_awq_gemv_fast``
algorithm and the module forward built on it inside this process, so both arms
share the runtime, allocator, and device.  Run on an idle device:

    PYTHONPATH=. python scripts/bench_awq_gemv_decode_tile.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter
from gptqmodel.nn_modules.qlinear._numerics import (
    fp32_bias_operand,
    fp32_epilogue_context,
)
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    _AWQ_GEMV_FAST_TILE_MAX_ROWS,
    AwqGEMVFastTorchLinear,
    _gemv_fast_input_tile_rows,
    _gemv_fast_output_tile_rows,
    pack_intweight,
)
from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model_dequant import _dequantize_awq_gemv_fast


MIB = 1024 * 1024
GROUP_SIZE = 128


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


def _baseline_dequantize_awq_gemv_fast(
    qweight, zeros, scales, bits: int, group_size: int
) -> torch.Tensor:
    in_features = qweight.shape[1]
    row_blocks = qweight.shape[0]
    out_features = row_blocks * 4
    device = qweight.device
    blocks = in_features // 64
    packed = qweight.to(torch.int32)
    positions = torch.arange(64, device=device, dtype=torch.long)
    src = (positions % 8) * 4 + (positions % 32) // 8 + 32 * (positions // 32)
    weight = torch.empty(
        (out_features, in_features), dtype=torch.float32, device=device
    )
    words = packed.view(row_blocks, blocks, 64)
    for lane in range(4):
        lane_words = words[:, :, lane * 16 : (lane + 1) * 16]
        nibbles = torch.stack(
            [(lane_words >> shift) & 0xF for shift in (0, 4, 8, 12)],
            dim=-1,
        )
        codes = (
            nibbles.reshape(row_blocks, blocks, 64)
            .index_select(-1, src)
            .reshape(row_blocks, in_features)
        )
        weight[lane::4].copy_(codes)
    num_groups = in_features // group_size
    scale = scales[:num_groups].to(torch.float32).t().unsqueeze(-1)
    offset = zeros[:num_groups].to(torch.float32).t().unsqueeze(-1)
    weight.view(out_features, num_groups, group_size).mul_(scale).add_(offset)
    return weight


def _baseline_forward(module: AwqGEMVFastTorchLinear, x: torch.Tensor):
    out_shape = x.shape[:-1] + (module.out_features,)
    if module.input_rows(x) == 0:
        return module.empty_linear_output(x)
    inputs = x.reshape(-1, x.shape[-1])
    input_dtype = inputs.dtype
    qweight, zeros, scales = module._packed_for(inputs.device)
    bias = (
        None
        if module.bias is None
        else fp32_bias_operand(module.bias, inputs.device)
    )
    rows = inputs.shape[0]
    bias_tiled = bias is None or (
        bias.ndim == 1 and bias.shape[0] == module.out_features
    )
    tile_path = (
        bias_tiled
        and module.out_features % 4 == 0
        and rows <= _AWQ_GEMV_FAST_TILE_MAX_ROWS
        and (
            inputs.device.type != "cuda"
            or tuning_family(inputs.device) == "ada"
        )
    )
    with fp32_epilogue_context(inputs.device.type):
        if not tile_path:
            weight = _baseline_dequantize_awq_gemv_fast(
                qweight, zeros, scales, module.bits, module.group_size
            )
            output = torch.matmul(inputs.to(torch.float32), weight.t())
            if bias is not None:
                if bias.dtype == torch.float64 and output.dtype != torch.float64:
                    output = output + bias
                else:
                    output.add_(bias)
            output = output.to(dtype=input_dtype)
        else:
            output = torch.empty(
                (rows, module.out_features),
                dtype=input_dtype,
                device=inputs.device,
            )
            tile_rows = _gemv_fast_output_tile_rows(
                module.out_features, module.in_features
            )
            input_tile_rows = _gemv_fast_input_tile_rows(
                rows, module.in_features, tile_rows
            )
            wide_inputs = (
                inputs.to(torch.float32) if rows <= input_tile_rows else None
            )
            for out_start in range(0, module.out_features, tile_rows):
                out_stop = min(out_start + tile_rows, module.out_features)
                block_start = out_start // 4
                block_stop = out_stop // 4
                weight = _baseline_dequantize_awq_gemv_fast(
                    qweight[block_start:block_stop],
                    zeros[:, out_start:out_stop],
                    scales[:, out_start:out_stop],
                    module.bits,
                    module.group_size,
                )
                weight_t = weight.t()
                bias_tile = None if bias is None else bias[out_start:out_stop]
                for row_start in range(0, rows, input_tile_rows):
                    row_stop = min(row_start + input_tile_rows, rows)
                    x_chunk = (
                        wide_inputs[row_start:row_stop]
                        if wide_inputs is not None
                        else inputs[row_start:row_stop].to(torch.float32)
                    )
                    product = torch.matmul(x_chunk, weight_t)
                    if bias_tile is not None:
                        if (
                            bias_tile.dtype == torch.float64
                            and product.dtype != torch.float64
                        ):
                            product = product + bias_tile
                        else:
                            product.add_(bias_tile)
                    output[row_start:row_stop, out_start:out_stop].copy_(product)
                    del product
                del weight, weight_t
    return finish_adapter(inputs, output, module.adapter).reshape(out_shape)


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live CPU tensor storage during one measured call."""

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


def _peak(fn, device: torch.device):
    if device.type == "cuda":
        with torch.inference_mode():
            fn()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        with torch.inference_mode():
            out = fn()
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) - baseline, out
    probe = _LiveBytesProbe()
    with probe, torch.inference_mode():
        out = fn()
    return probe.peak, out


def _make_module(out_features, in_features, seed, device):
    _codes, qweight, qzeros, scales = _gemv_fast_buffers(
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
    return module.to(device)


def _run_shape(device, out_features, in_features, rows, rounds, iters):
    _codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, 20261231
    )
    qweight, qzeros, scales = (
        qweight.to(device),
        qzeros.to(device),
        scales.to(device),
    )
    def base_decode():
        return _baseline_dequantize_awq_gemv_fast(
            qweight, qzeros, scales, 4, GROUP_SIZE
        )

    def cand_decode():
        return _dequantize_awq_gemv_fast(
            qweight, qzeros, scales, 4, GROUP_SIZE
        )
    base_peak, base_weight = _peak(base_decode, device)
    cand_peak, cand_weight = _peak(cand_decode, device)
    assert torch.equal(base_weight, cand_weight)
    base_ms, cand_ms = _ab_latency(
        base_decode, cand_decode, device, rounds, iters
    )
    print(
        f"decode {out_features}x{in_features} "
        f"peak {base_peak / MIB:.2f} -> {cand_peak / MIB:.2f} MiB "
        f"median {base_ms:.3f} -> {cand_ms:.3f} ms "
        f"speedup {base_ms / cand_ms:.2f}x bitwise=True"
    )
    module = _make_module(out_features, in_features, 20261231 + 1, device)
    for m in rows:
        x = torch.randn(m, in_features, dtype=torch.float16, device=device)

        def base_fwd():
            return _baseline_forward(module, x)

        def cand_fwd():
            return module(x)

        base_peak, base_out = _peak(base_fwd, device)
        cand_peak, cand_out = _peak(cand_fwd, device)
        assert torch.equal(base_out, cand_out)
        base_ms, cand_ms = _ab_latency(
            base_fwd, cand_fwd, device, rounds, iters
        )
        print(
            f"forward M={m} {out_features}x{in_features} "
            f"peak {base_peak / MIB:.2f} -> {cand_peak / MIB:.2f} MiB "
            f"median {base_ms:.3f} -> {cand_ms:.3f} ms "
            f"speedup {base_ms / cand_ms:.2f}x bitwise=True"
        )


def _ab_latency(base_fn, cand_fn, device, rounds, iters):
    sync = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else None
    )
    result = ab(
        base_fn,
        cand_fn,
        rounds=rounds,
        iters=iters,
        warmup=2,
        warm_gpu_seconds=0.2 if device.type == "cuda" else 0,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=sync,
    )
    print(format_result("  latency", result))
    return result.baseline.median, result.candidate.median


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--shape",
        action="append",
        default=None,
        help="out_features:in_features; repeatable (default 4096:4096 and 11008:4096)",
    )
    parser.add_argument(
        "--rows",
        default="1,512",
        help="comma-separated forward row counts (default 1,512)",
    )
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    shapes = args.shape or ["4096:4096", "11008:4096"]
    rows = [int(item) for item in args.rows.split(",") if item]
    for spec in shapes:
        out_features, in_features = (int(part) for part in spec.split(":"))
        _run_shape(
            device, out_features, in_features, rows, args.rounds, args.iters
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
