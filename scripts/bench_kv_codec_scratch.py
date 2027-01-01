#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure bounded Torch KV codec and paged-stream scratch.

The legacy arms reproduce the previous full-plane seal/encode staging and the
half-batch paged-stream row group.  The candidate arms call the shipped
implementations.  Peak deltas come from
``torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()`` around
one call; latency uses the interleaved ``bench_ab`` protocol.

Run from the repository root:

    python -m scripts.bench_kv_codec_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
from functools import partial

import torch

from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request
from gptqmodel_torch.kv_codec import _encode, seal_rows
from gptqmodel_torch.paged_stream import read_stream
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def _legacy_pack_codes(codes, bits):
    if codes.shape[-1] == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    groups = codes.shape[-1]
    pad = (-groups) % 8
    if pad:
        codes = torch.nn.functional.pad(codes, (0, pad), value=0)
    num_groups = (groups + pad) // 8
    grouped = codes.reshape(*codes.shape[:-1], num_groups, 8)
    if bits <= 4 and codes.device.type == "cuda" and codes.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
        shifts = torch.arange(0, 8 * bits, bits, dtype=torch.int32, device=codes.device)
        shifted = torch.empty_like(grouped, dtype=torch.int32)
        torch.bitwise_left_shift(grouped, shifts, out=shifted)
        packed = shifted.sum(dim=-1, dtype=torch.int32)
        del shifted
        byte_shifts = torch.arange(0, bits * 8, 8, dtype=torch.int32, device=codes.device)
        return torch.bitwise_right_shift(packed.unsqueeze(-1), byte_shifts).reshape(
            *codes.shape[:-1], num_groups * bits
        ).to(torch.uint8)
    grouped = grouped.to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64, device=codes.device) * bits
    packed = torch.bitwise_left_shift(grouped, shifts).sum(dim=-1)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=codes.device) * 8
    return torch.stack(
        [torch.bitwise_right_shift(packed, shift) & 0xFF for shift in byte_shifts],
        dim=-1,
    ).reshape(*codes.shape[:-1], num_groups * bits).to(torch.uint8)


def _legacy_encode(rows, bits, book):
    if not rows.numel():
        return _legacy_pack_codes(rows.long(), bits)
    states = 1 << (10 - bits)
    branches = 1 << bits
    paths = []
    for batch in rows.flatten(0, -2).split(64):
        batch = batch.flip((-1,))
        errors = batch.new_zeros(len(batch), states)
        for x in batch[:, -(10 // bits + 1) :].unbind(-1):
            costs = (book - x[:, None]).square_()
            costs.view(-1, states, branches).add_(errors.unsqueeze(-1))
            errors = costs.reshape(-1, branches, states).amin(1)
            del costs
        boundary = errors.argmin(1, keepdim=True)
        errors.fill_(float("inf")).scatter_(1, boundary, 0)
        back = []
        for x in batch.unbind(-1):
            costs = (book - x[:, None]).square_()
            costs.view(-1, states, branches).add_(errors.unsqueeze(-1))
            errors, choice = costs.reshape(-1, branches, states).min(1)
            del costs
            back.append(choice.byte())
            del choice
        state = boundary
        symbols = []
        for choice in reversed(back):
            symbols.append(state & (branches - 1))
            transition = choice.gather(1, state).long() * states + state
            state = transition >> bits
        paths.append(torch.cat(symbols, dim=1))
    return _legacy_pack_codes(torch.cat(paths).reshape_as(rows), bits)


def _legacy_seal_rows(rows, mean, bits, book, mlx_backend=None):
    amax = mean.abs().amax(-1, keepdim=True)
    step = (amax / 7).bfloat16()
    step = torch.where(
        (amax > 0) & (step.float() == 0),
        step.new_tensor(2.0**-133),
        step,
    )
    step_float = step.float()
    safe_step = torch.where(step_float == 0, torch.ones_like(step_float), step_float)
    levels = torch.where(
        step_float == 0,
        torch.zeros_like(mean, dtype=torch.long),
        (mean / safe_step).round().clamp(-8, 7).long(),
    )
    residual = rows - levels * step_float
    packed_mean = _legacy_pack_codes(levels + 8, 4)
    peak = residual.abs().amax(-1, keepdim=True)
    gain = torch.where(peak > 2.0**48, peak.new_tensor(2.0**-80), 1.0)
    gain = torch.where(peak < 2.0**-32, 2.0**80, gain)
    conditioned = residual * gain
    rho = conditioned.std(-1, correction=0, keepdim=True)
    safe_rho = torch.where(rho == 0, torch.ones_like(rho), rho)
    normalized = 2 * conditioned / safe_rho
    scale = (rho * 0.5 / gain).bfloat16()
    if mlx_backend and normalized.numel():
        codes = mlx_backend.encode_torch(normalized, bits, book)
    else:
        codes = _legacy_encode(normalized, bits, book)
    return codes, packed_mean, step, scale


def _legacy_read_stream(cache, name):
    requests = cache.requests
    if not requests:
        return torch.stack([])
    if len(requests) == 1:
        pieces = [page.layers[name] for page in requests[0].pages if name in page.layers]
        if not pieces:
            return None
        return torch.cat(pieces, dim=0).unsqueeze(0)
    batch = len(requests)
    group_size = max(1, batch // 2)
    result = None
    pending = []
    start = 0
    for request in requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        row = torch.cat(pieces, dim=0)
        if result is None:
            result = row.new_empty((batch,) + row.shape)
        pending.append(row)
        if len(pending) == group_size:
            stop = start + len(pending)
            torch.stack(pending, dim=0, out=result[start:stop])
            start = stop
            pending.clear()
    if pending:
        stop = start + len(pending)
        torch.stack(pending, dim=0, out=result[start:stop])
    return result


def _measure_peak(device, fn):
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    return peak / _MIB


def _report(label, old_peak, new_peak, result, result_bytes):
    print(
        f"{label}: result={result_bytes / _MIB:.2f} MiB peak {old_peak:.2f} -> "
        f"{new_peak:.2f} MiB latency {result.baseline.median:.4f} -> "
        f"{result.candidate.median:.4f} ms ({result.verdict()}, noise {result.noise_floor * 100:.1f}%)"
    )


def _stream_cache(device, batch, page_size, pages, dim, dtype=torch.bfloat16):
    torch.manual_seed(11)
    requests = []
    for _ in range(batch):
        request = _Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=pages * page_size)
        for page in request.pages:
            page.layers[("k",)] = torch.randn(page_size, dim, device=device, dtype=dtype)
        requests.append(request)
    return _BatchCache(requests, page_size, layer_count=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--stream-rounds", type=int, default=8)
    parser.add_argument("--stream-iters", type=int, default=20)
    parser.add_argument("--only", default="", help="run only labels containing this text")
    args = parser.parse_args()
    device = torch.device(args.device)
    sync = partial(torch.cuda.synchronize, device)
    torch.manual_seed(0)

    # SealKV/TurboQuant Torch codec: decode page and prefill batch shapes.
    for label, shape, bits in (
        ("seal page (8x16x128) K2", (8, 16, 128), 2),
        ("seal page (8x16x128) K3", (8, 16, 128), 3),
        ("seal page (8x16x128) K4", (8, 16, 128), 4),
        ("seal prefill (4x8x16x128) K2", (4, 8, 16, 128), 2),
        ("seal prefill (4x8x16x128) K3", (4, 8, 16, 128), 3),
        ("seal prefill (4x8x16x128) K4", (4, 8, 16, 128), 4),
    ):
        if args.only and args.only not in label:
            continue
        rows = torch.randn(shape, device=device)
        mean = rows.mean(-2, keepdim=True)
        book = torch.randn(1024, device=device)
        old = partial(_legacy_seal_rows, rows, mean, bits, book)
        new = partial(seal_rows, rows, mean, bits, book)
        expected = old()
        actual = new()
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.rounds, iters=args.iters, warmup=2, sync=sync)
        _report(label, old_peak, new_peak, result, rows.nbytes)

    # Torch Viterbi encode alone on a prefill-sized batch.
    for bits in (2, 3, 4):
        label = f"encode (4x8x16x128) K{bits}"
        if args.only and args.only not in label:
            continue
        rows = torch.randn(4, 8, 16, 128, device=device)
        book = torch.randn(1024, device=device)
        old = partial(_legacy_encode, rows, bits, book)
        new = partial(_encode, rows, bits, book)
        assert torch.equal(new(), old())
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.rounds, iters=args.iters, warmup=2, sync=sync)
        _report(label, old_peak, new_peak, result, rows.nbytes)

    # Paged stream reads across multiple requests.
    for label, batch, page_size, pages, dim in (
        ("stream B4 S4096 D256", 4, 16, 256, 256),
        ("stream B8 S4096 D512", 8, 16, 256, 512),
        ("stream B16 S4096 D512", 16, 16, 256, 512),
    ):
        if args.only and args.only not in label:
            continue
        cache = _stream_cache(device, batch, page_size, pages, dim)
        name = ("k",)
        old = partial(_legacy_read_stream, cache, name)
        new = partial(read_stream, cache, name)
        assert torch.equal(old(), new())
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.stream_rounds, iters=args.stream_iters, warmup=5, sync=sync)
        result_bytes = batch * pages * page_size * dim * 2
        _report(label, old_peak, new_peak, result, result_bytes)


if __name__ == "__main__":
    main()
