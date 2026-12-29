#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QEP/LPCD and QESC transient scratch and latency.

Usage:
    CUDA_VISIBLE_DEVICES=4 python scripts/bench_qep_qesc_scratch.py \
        --mode qesc-calibrate --device cuda --shape 4096,4096,64,8,1

The same script runs against a base worktree with ``--repo`` so the
before/after table uses one protocol.  CUDA peak is the delta of
``torch.cuda.max_memory_allocated`` after warmups.  CPU peak is the RSS
delta of one un-warmed call, sampled at 0.5 ms.
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import threading
import time
import types

import torch


def _rss_bytes() -> int:
    with open("/proc/self/statm", encoding="ascii") as handle:
        return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


class _RssPeak:
    def __init__(self):
        self._stop = False
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop:
            value = _rss_bytes()
            if value > self.peak:
                self.peak = value
            time.sleep(0.0005)

    def __enter__(self):
        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
        self.base = _rss_bytes()
        self.peak = self.base
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())


def _cuda_peak(fn):
    fn()
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _timed(fn, warmups, repeats):
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _qep_corrected(shape, device):
    from gptqmodel.quantization.qep import corrected_weight

    in_features, out_features = (int(part) for part in shape.split("x"))
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(out_features, in_features, generator=generator).to(device)
    replay = torch.randn(128, in_features, generator=generator).to(device)
    gram = replay.T @ replay
    input_delta = (
        torch.randn(in_features, in_features, generator=generator).to(device) * 0.01
    )
    residual = (
        torch.randn(in_features, out_features, generator=generator).to(device) * 0.01
    )
    return lambda: corrected_weight(
        weight, gram, input_delta, residual, alpha=0.5, beta=0.7, damp=0.03
    )


def _qep_prepare(shape, device):
    from gptqmodel.quantization.qep import QEP

    in_features, out_features = (int(part) for part in shape.split("x"))
    generator = torch.Generator().manual_seed(0)
    hessian = torch.randn(in_features, in_features, generator=generator).to(device)
    hessian = hessian @ hessian.T / in_features
    dxxT = torch.randn(in_features, in_features, generator=generator).to(device) * 0.01
    weight = torch.randn(out_features, in_features, generator=generator).to(device)
    pristine = torch.randn(in_features, out_features, generator=generator).to(device) * 0.01
    product = pristine.clone()

    def run():
        product.copy_(pristine)
        obj = types.SimpleNamespace(
            H=hessian,
            dXXT=dxxT,
            qep=None,
            lpcd=types.SimpleNamespace(perccorr=0.7, percdamp=0.03),
            _gptaq_batch_request_count=4,
            nsamples=4,
            _residual_products={device: product},
            module_copy=None,
        )
        obj._align_gptaq_hessian_device = lambda: None
        obj.clone_module = lambda device=None: weight.clone()
        QEP._prepare_target(obj)
        return obj.module_copy

    return run


def _qesc_calibrate(shape, device):
    from gptqmodel.quantization import qesc

    variant = "frozen_teacher"
    if ":" in shape:
        shape, variant = shape.split(":", 1)
    rows, hidden, experts, top_k, steps = (int(part) for part in shape.split(","))
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(experts, hidden, generator=generator).to("cpu")
    student = torch.randn(rows, hidden, generator=generator).to("cpu")
    logits = torch.randn(rows, experts, generator=generator).to("cpu")
    teacher = (
        torch.randn(rows, hidden, generator=generator).to("cpu")
        if variant == "shared_w"
        else None
    )
    weight = weight.to(device)
    student = student.to(device)
    logits = logits.to(device)
    if teacher is not None:
        teacher = teacher.to(device)
    return lambda: qesc.qesc_calibrate_router(
        logits,
        student,
        weight,
        top_k=top_k,
        steps=steps,
        variant=variant,
        teacher_inputs=teacher,
    )


def _qesc_mask(shape, device):
    from gptqmodel.quantization import qesc

    parts = shape.split(",")
    rows, experts, top_k = int(parts[0]), int(parts[1]), int(parts[2])
    dtype = getattr(torch, parts[3]) if len(parts) > 3 else torch.float64
    logits = torch.randn(rows, experts, dtype=dtype, device=device)
    return lambda: qesc.qesc_teacher_mask(logits, top_k)


def _qesc_capture(shape, device):
    from gptqmodel.quantization import qesc

    batch, seq, hidden, experts, top_k = (int(part) for part in shape.split(","))

    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(experts, hidden))
            self.top_k = top_k

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _Router()

        def forward(self, x):
            return self.router(x.reshape(-1, hidden))

    model = _Model().to(device)
    hidden_states = torch.randn(batch, seq, hidden, device=device)
    mask = torch.ones(batch, seq, dtype=torch.long, device=device)
    mask[:, seq // 2 :] = 0
    return lambda: qesc.collect_qesc_teacher_cache(
        model,
        [{"hidden": hidden_states, "attention_mask": mask}],
        top_k=top_k,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "qep-corrected",
            "qep-prepare",
            "qesc-calibrate",
            "qesc-mask",
            "qesc-capture",
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shape", required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    repo = args.repo or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.abspath(repo))
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    torch.manual_seed(0)
    builders = {
        "qep-corrected": _qep_corrected,
        "qep-prepare": _qep_prepare,
        "qesc-calibrate": _qesc_calibrate,
        "qesc-mask": _qesc_mask,
        "qesc-capture": _qesc_capture,
    }
    fn = builders[args.mode](args.shape, device)
    if device.type == "cuda":
        peak = _cuda_peak(fn)
    else:
        with _RssPeak() as probe:
            fn()
        peak = probe.peak - probe.base
    elapsed = _timed(fn, args.warmups, args.repeats)
    print(f"PEAK_MIB={peak / 2**20:.2f} TIME_MS={elapsed:.2f}")


if __name__ == "__main__":
    main()
