# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Tenstorrent int4/block-float staging scratch and latency.

The CPU probe profiles ``pack_codes_to_words``, ``reference_dequant`` and
``bf16_truncate``; the CUDA probe measures ``linear_out_axis`` peak allocated
memory and median latency for plain and negative-view activations.

    python scripts/bench_tt_int4_memory.py
    python scripts/bench_tt_int4_memory.py --device cuda --repeats 15
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from gptqmodel.utils import tt_int4_kernel as kern


def _profile_cpu(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        result = fn()
    events = profile.events()
    max_event = max((event.cpu_memory_usage or 0) for event in events)
    total = sum(max(0, event.cpu_memory_usage or 0) for event in events)
    return result, max_event, total


def _median_ms(fn, repeats: int) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def _cpu_suite(codes_n: int, words_n: int, repeats: int) -> None:
    generator = torch.Generator().manual_seed(2026)
    codes = torch.randint(0, 16, (codes_n,), dtype=torch.int64, generator=generator)
    words = torch.randint(-(1 << 31), 1 << 31, (words_n,), dtype=torch.int32, generator=generator)
    values = torch.randn(codes_n, dtype=torch.float32, generator=generator)

    print("\nCPU scratch (MiB) and median latency (ms)")
    print(f"{'probe':34s} {'max event':>10s} {'total':>10s} {'median ms':>10s}")
    for dtype in (torch.uint8, torch.int32, torch.int64):
        probe_codes = codes.to(dtype)
        _, max_event, total = _profile_cpu(lambda probe_codes=probe_codes: kern.pack_codes_to_words(probe_codes))
        ms = _median_ms(lambda probe_codes=probe_codes: kern.pack_codes_to_words(probe_codes), repeats)
        print(
            f"pack_codes_to_words({dtype})".ljust(34),
            f"{max_event / 2**20:10.3f} {total / 2**20:10.3f} {ms:10.3f}",
        )

    _, max_event, total = _profile_cpu(lambda: kern.reference_dequant(words, 0.0173, 7))
    ms = _median_ms(lambda: kern.reference_dequant(words, 0.0173, 7), repeats)
    print(
        f"reference_dequant({words_n} words)".ljust(34),
        f"{max_event / 2**20:10.3f} {total / 2**20:10.3f} {ms:10.3f}",
    )

    _, max_event, total = _profile_cpu(lambda: kern.bf16_truncate(values))
    ms = _median_ms(lambda: kern.bf16_truncate(values), repeats)
    print(
        "bf16_truncate(1M floats)".ljust(34),
        f"{max_event / 2**20:10.3f} {total / 2**20:10.3f} {ms:10.3f}",
    )


def _gpu_suite(k: int, n: int, m: int, repeats: int) -> None:
    from gptqmodel.utils.tt_blockfloat_out_cuda import linear_out_axis

    if not torch.cuda.is_available():
        print("\nCUDA probe skipped: no CUDA device")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device="cpu").manual_seed(41)
    codes = torch.randint(0, 256, (k, n // 2), dtype=torch.uint8, generator=generator).to(device)
    exponents = torch.randint(-8, 0, (k, n // 16), dtype=torch.int8, generator=generator).to(device)
    x = torch.randn(m, k, dtype=torch.bfloat16, generator=generator).to(device)
    negative = torch._neg_view(x)

    def run(activation):
        return linear_out_axis(activation, codes, exponents, 4, None)

    positive = run(x)
    negated = run(negative)
    exact_negation = torch.equal(negated, -positive)

    def peak_mib(activation):
        run(activation)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        run(activation)
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2**20

    def median_us(activation):
        run(activation)
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            run(activation)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) * 1e3)
        return statistics.median(samples)

    positive_peak = peak_mib(x)
    negative_peak = peak_mib(negative)
    positive_us = median_us(x)
    negative_us = median_us(negative)

    print(f"\nCUDA linear_out_axis K={k} N={n} M={m} dtype=bfloat16, device={torch.cuda.get_device_name(device)}")
    print(f"exact_negation={exact_negation}")
    print(f"positive_view: peak={positive_peak:.3f} MiB median={positive_us:.3f} us")
    print(f"negative_view: peak={negative_peak:.3f} MiB median={negative_us:.3f} us")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--cpu-codes", type=int, default=1 << 20)
    parser.add_argument("--cpu-words", type=int, default=1 << 16)
    parser.add_argument("--gpu-k", type=int, default=4096)
    parser.add_argument("--gpu-n", type=int, default=4096)
    parser.add_argument("--gpu-m", type=int, default=256)
    args = parser.parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    _cpu_suite(args.cpu_codes, args.cpu_words, args.repeats)
    if args.device != "cpu":
        _gpu_suite(args.gpu_k, args.gpu_n, args.gpu_m, args.repeats)


if __name__ == "__main__":
    main()
