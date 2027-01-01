#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Alternating A/B for QUIK quantization, codec and replay scratch.

The baseline arm reproduces the pre-change full-plane operations in-process:
the FP32 source clone, a separate decoded replay plane and two FP64 operand
casts in the loss, the pre-deletion working-weight views that pin the full
working plane through scoring, the allocating FP64 rounding chain in
``quantize_codes``, the full-layer INT32 field plane in ``unpack_codes``, and
the FP64 intermediate in ``dequantize_weight``.  The candidate arm calls the
shipped functions.  Both arms run through ``scripts.bench_ab.ab`` so latency
is measured with alternating order and a measured noise floor; peak live
memory is measured with ``torch.cuda.max_memory_allocated`` deltas around one
call, excluding resident inputs.

Run on one GPU, for example:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD /root/venv/bin/python \
        -m scripts.bench_quik_scratch_ab --device cuda:0 --size 4096
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager

import torch

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization import quik_codec
from gptqmodel.quantization.config import QuikConfig
from gptqmodel.quantization.quik import QUIK, QUIKQuantResult, _chunk_rows
from gptqmodel.quantization.quik_codec import (
    compute_row_scales,
    decode_quik_weight,
    pack_codes,
    quantize_codes,
    unpack_codes,
)
from scripts.bench_ab import ab, format_result


MIB = 1 << 20
_BLOCK_SIZE = 128


def _old_unpack_codes(qweight, rows, columns, bits):
    bits = quik_codec._validate_bits(bits)
    rows = quik_codec._validate_nonnegative_int(rows, "rows")
    columns = quik_codec._validate_positive_int(columns, "columns")
    quik_codec._validate_packed_words(qweight, rows, columns, bits)
    shifts = torch.arange(32 - bits, -1, -bits, dtype=torch.int32, device=qweight.device)
    fields = (qweight.unsqueeze(2) << shifts) >> (32 - bits)
    return fields.flatten(1)[:, :columns].to(dtype=torch.int8, memory_format=torch.contiguous_format)


def _old_quantize_codes(weights, scales, bits, *, columns=None):
    bits = quik_codec._validate_bits(bits)
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("QUIK quantization requires a two-dimensional tensor.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 1:
        raise ValueError("QUIK scales must be a one-dimensional tensor.")
    if int(scales.shape[0]) != int(weights.shape[0]):
        raise ValueError("QUIK scales must match the number of weight rows.")
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("QUIK scales must be finite and positive.")
    column_index = None
    columns_count = int(weights.shape[1])
    if columns is not None:
        column_index = columns.to(weights.device)
        columns_count = int(column_index.numel())
    half = 1 << (bits - 1)
    scale64 = scales.to(torch.float64)
    rows = int(weights.shape[0])
    codes = torch.empty((rows, columns_count), dtype=torch.int8, device=weights.device)
    chunk_rows = quik_codec._chunk_rows(columns_count)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = weights[start:stop]
        if column_index is not None:
            block = block.index_select(1, column_index)
        quotient = block.to(torch.float64) / scale64[start:stop].unsqueeze(1)
        codes[start:stop] = torch.round(quotient).clamp(-half, half - 1).to(torch.int8)
    return codes


def _old_quantized_weight_and_loss(codes, scales, kept_weight, perm, weight, source_dtype):
    rows = int(weight.shape[0])
    in_features = int(perm.numel())
    low_columns = int(codes.shape[1])
    kept_columns = int(kept_weight.shape[1])
    device = weight.device
    quantized = torch.empty((rows, in_features), dtype=source_dtype, device=device)
    perm_long = perm.to(device=device, dtype=torch.int64)
    low_index = perm_long[:low_columns].unsqueeze(0)
    kept_index = perm_long[low_columns:].unsqueeze(0)
    chunk_rows = _chunk_rows(in_features)
    total_sq = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        count = stop - start
        dest = quantized[start:stop]
        if low_columns:
            low = codes[start:stop].to(torch.float32) * scales[start:stop].to(torch.float32).unsqueeze(1)
            dest.scatter_(1, low_index.expand(count, -1), low.to(source_dtype))
            del low
        if kept_columns:
            dest.scatter_(1, kept_index.expand(count, -1), kept_weight[start:stop])
        if not bool(torch.isfinite(dest).all()):
            raise ValueError("QUIK quantized weights overflow the storage dtype.")
        diff = dest.to(torch.float64) - weight[start:stop].to(torch.float64)
        diff.pow_(2)
        total_sq.add_(diff.sum())
        del diff
    elements = rows * in_features
    avg_loss = float(total_sq.item()) / float(elements) if elements else float("nan")
    return quantized, avg_loss


def _old_calibrated_payload(
    self,
    weight,
    hessian_holder,
    perm,
    inv_perm,
    kept_columns,
    source_dtype,
    bits,
    activation_bits,
):
    from gptqmodel.quantization.quik import _permuted_float32

    target_device = weight.device
    hessian_perm = hessian_holder[0]
    hessian_holder[0] = None
    del hessian_holder
    perm_long = perm.to(torch.long)
    low_columns = self.columns - kept_columns

    diagonal = hessian_perm.diagonal()
    dead = diagonal == 0
    has_dead = bool(dead.any())
    if has_dead:
        diagonal.masked_fill_(dead, 1.0)
    del diagonal

    factor = None
    if low_columns:
        factor, used_damp = self.hessian_inverse(hessian_perm)
        if factor is None:
            return None
        factor = factor.to(torch.float32)
        self._quik_used_damp = float(used_damp)
        del hessian_perm
        working = _permuted_float32(weight, perm_long, device=target_device)
        if has_dead:
            working.masked_fill_(dead.unsqueeze(0), 0.0)
        del dead
        low_weight = working[:, :low_columns]
        scales = compute_row_scales(low_weight, bits, source_dtype)
        del low_weight
        scale32 = scales.to(torch.float32).unsqueeze(1)
        half = 1 << (bits - 1)
        max_code = half - 1
        codes = torch.empty((self.rows, low_columns), dtype=torch.int8, device=target_device)
        for block_start in range(0, low_columns, _BLOCK_SIZE):
            block_stop = min(block_start + _BLOCK_SIZE, low_columns)
            block_length = block_stop - block_start
            errors = torch.empty((self.rows, block_length), dtype=torch.float32, device=target_device)
            for offset, column in enumerate(range(block_start, block_stop)):
                values = working[:, column]
                code = torch.round(values / scale32[:, 0]).clamp(-half, max_code)
                decoded = code * scale32[:, 0]
                codes[:, column] = code.to(torch.int8)
                error = (values - decoded) / factor[column, column]
                errors[:, offset] = error
                working[:, column] = decoded
                if column + 1 < block_stop:
                    working[:, column + 1 : block_stop] -= error.unsqueeze(1) * factor[
                        column, column + 1 : block_stop
                    ].unsqueeze(0)
            if block_stop < self.columns:
                tail = working[:, block_stop:]
                torch.addmm(
                    tail,
                    errors,
                    factor[block_start:block_stop, block_stop:],
                    beta=1.0,
                    alpha=-1.0,
                    out=tail,
                )
        del factor, errors
    else:
        del hessian_perm
        working = _permuted_float32(weight, perm_long, device=target_device)
        if has_dead:
            working.masked_fill_(dead.unsqueeze(0), 0.0)
        del dead
        scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
        codes = torch.empty((self.rows, 0), dtype=torch.int8, device=target_device)

    if kept_columns:
        kept_weight = working[:, low_columns:].to(source_dtype)
    else:
        kept_weight = torch.empty((self.rows, 0), dtype=source_dtype, device=target_device)
    del working
    return self._make_payload(
        codes,
        scales,
        kept_weight,
        perm,
        inv_perm,
        source_dtype,
        weight,
        activation_bits,
    )


@contextmanager
def _baseline_quantizer():
    import gptqmodel.quantization.quik as quik_mod

    old_clone = QUIK.__dict__["_clone_source_weight"]
    old_qwl = QUIK.__dict__["_quantized_weight_and_loss"]
    old_cal = QUIK.__dict__["_calibrated_payload"]
    old_quantize_codes = quik_mod.quantize_codes

    def old_clone_method(self, source_dtype, target_device):
        del source_dtype
        return self.clone_module(device=target_device)

    QUIK._clone_source_weight = old_clone_method
    QUIK._quantized_weight_and_loss = staticmethod(_old_quantized_weight_and_loss)
    QUIK._calibrated_payload = _old_calibrated_payload
    quik_mod.quantize_codes = _old_quantize_codes
    try:
        yield
    finally:
        QUIK._clone_source_weight = old_clone
        QUIK._quantized_weight_and_loss = old_qwl
        QUIK._calibrated_payload = old_cal
        quik_mod.quantize_codes = old_quantize_codes


def _peak_cuda(device, run, ignore=()):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    result = run()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    del result
    torch.cuda.empty_cache()
    return peak / MIB


def _make_payload(size, kept, bits, dtype, device, activation_bits=16, seed=7):
    generator = torch.Generator().manual_seed(seed)
    low = size - kept
    codes = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (size, low), generator=generator, dtype=torch.int8).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    bias = (torch.randn(size, generator=generator) * 0.1).to(device=device, dtype=dtype)
    return QUIKQuantResult(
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
    ), bias


def _make_module(size, kept, bits, activation_bits, dtype, device):
    result, bias = _make_payload(size, kept, bits, dtype, device, activation_bits=activation_bits)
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
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--ms", default="1,8192")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--quant-iters", type=int, default=3)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("This A/B harness measures CUDA peaks and requires a CUDA device.")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    print(f"device={torch.cuda.get_device_name(device)} index={device.index}")

    size = args.size
    kept = max(1, size // 16)
    bits = 4
    dtype = torch.float16
    generator = torch.Generator().manual_seed(11)
    codes = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (size, size - kept), generator=generator, dtype=torch.int8).to(device)
    weights = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=torch.float32)
    scales32 = compute_row_scales(weights[:, : size - kept], bits, dtype)
    packed = pack_codes(codes, bits)

    records = []

    def record(name, baseline, candidate, baseline_peak_fn=None, candidate_peak_fn=None, iters=None):
        bp = _peak_cuda(device, baseline_peak_fn or baseline)
        cp = _peak_cuda(device, candidate_peak_fn or candidate)
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=iters or args.iters,
            warmup=3,
            warm_gpu_device=device,
        )
        print(f"{name}: peak {bp:.2f} -> {cp:.2f} MiB; " + format_result("", result))
        records.append(
            {
                "name": name,
                "baseline_peak_mib": bp,
                "candidate_peak_mib": cp,
                "baseline_ms": result.baseline.median,
                "candidate_ms": result.candidate.median,
                "speedup": result.speedup,
                "noise_floor": result.noise_floor,
                "verdict": result.verdict(),
            }
        )

    def old_unpack():
        return _old_unpack_codes(packed, size, size - kept, bits)

    def new_unpack():
        return unpack_codes(packed, size, size - kept, bits)

    record("codec_unpack", old_unpack, new_unpack, iters=10)

    def old_qcodes():
        return _old_quantize_codes(weights[:, : size - kept], scales32, bits)

    def new_qcodes():
        return quantize_codes(weights[:, : size - kept], scales32, bits)

    record("codec_codes", old_qcodes, new_qcodes, iters=8)

    module = _make_module(size, kept, bits, 16, dtype, device)

    def old_dequant():
        return decode_quik_weight(
            module.quik_qweight,
            module.quik_scales,
            module.quik_kept_weight,
            module.quik_perm,
            module.quik_inv_perm,
            in_features=module.in_features,
            out_features=module.out_features,
            bits=module.bits,
        ).to(torch.float32)

    def new_dequant():
        return module.dequantize_weight(torch.float32)

    record("dequantize_f32", old_dequant, new_dequant, iters=5)

    layer = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_((torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype))
    qcfg = QuikConfig(bits=bits, kept_columns=kept, activation_bits=16, offload=OffloadConfig(enabled=False))

    def rtn_candidate():
        return QUIK(layer, qcfg).quantize()

    def rtn_baseline():
        with _baseline_quantizer():
            return QUIK(layer, qcfg).quantize()

    record(
        "quantize_rtn",
        rtn_baseline,
        rtn_candidate,
        baseline_peak_fn=rtn_baseline,
        candidate_peak_fn=rtn_candidate,
        iters=args.quant_iters,
    )

    calibration = torch.randn(8, size, generator=generator).to(device=device, dtype=dtype)

    def cal_candidate():
        task = QUIK(layer, qcfg)
        task.add_batch(calibration, None)
        return task.quantize()

    def cal_baseline():
        with _baseline_quantizer():
            task = QUIK(layer, qcfg)
            task.add_batch(calibration, None)
            return task.quantize()

    record(
        "quantize_calibrated",
        cal_baseline,
        cal_candidate,
        baseline_peak_fn=cal_baseline,
        candidate_peak_fn=cal_candidate,
        iters=args.quant_iters,
    )

    for activation_bits in (16, 4):
        fwd = _make_module(size, kept, bits, activation_bits, dtype, device)
        for m in [int(value) for value in args.ms.split(",")]:
            x = torch.randn(m, size, generator=generator).to(device=device, dtype=dtype)
            with torch.inference_mode():
                def forward(fwd=fwd, x=x):
                    return fwd(x)
                record(f"forward_a{activation_bits}_m{m}", forward, forward, iters=10)
            del x
        del fwd

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)


if __name__ == "__main__":
    main()
