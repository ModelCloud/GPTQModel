#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient memory and latency of legacy GPTQ/RTN quantization scratch.

Run the same command on the baseline and candidate checkouts, with
``PYTHONPATH`` pointing at the checkout under test:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<tree> /root/venv/bin/python \
        scripts/bench_legacy_quant_scratch.py --case rtn --device cuda

Each case reports the peak transient memory, median synchronized wall time,
and a byte digest of the quantized payload.  CUDA peaks are synchronized
``max_memory_allocated`` deltas around one call after a warmup; CPU peaks are
sampled RSS deltas after ``malloc_trim`` so freed arenas do not hide the
measurement.  The shapes match the regression and documentation tables; CPU
shapes are smaller than CUDA shapes to keep a single process short.  The
PairSwap case is documented with ``--dtype float32``; the default FP16 plane
already fits one chunk budget.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import statistics
import threading
import time

import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization.admmq import ADMMQ, _Grid
from gptqmodel.quantization.config import (
    ADMMQConfig,
    FallbackStrategy,
    QuantizeConfig,
    ResCompConfig,
    RTNConfig,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.rescomp import ResComp
from gptqmodel.quantization.rtn import RTN


MIB = 1024 * 1024


def _rss_bytes():
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


class _RssPeak:
    def __init__(self):
        self.peak = 0
        self.base = 0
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
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        self.base = _rss_bytes()
        self.peak = self.base
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())
        return False


def _digest(tensor):
    if tensor is None:
        return "none"
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def _payload_digest(parts):
    return hashlib.sha256("|".join(f"{name}:{_digest(value)}" for name, value in parts).encode()).hexdigest()[:16]


def _layer(rows, cols, dtype, device):
    layer = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    return layer


def _rtn_config():
    return RTNConfig(bits=4, group_size=128, sym=True, offload=OffloadConfig(enabled=False))


def _gptq_config(**overrides):
    base = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "fallback": None,
        "mse": 0,
        "offload": OffloadConfig(enabled=False),
    }
    base.update(overrides)
    return QuantizeConfig(**base)


def _case_rtn(device, dtype):
    torch.manual_seed(101)
    rows, cols = (14336, 4096) if device.type == "cuda" else (4096, 2048)
    layer = _layer(rows, cols, dtype, device)
    config = _rtn_config()

    def fn():
        task = RTN(layer, config)
        out = task.quantize()
        return out[0], out[1], out[2], out[3], getattr(task, "pack_weight", None)

    def digest(out):
        return _payload_digest(
            (
                ("q", out[0]),
                ("scale", out[1]),
                ("zero", out[2]),
                ("g", out[3]),
                ("pack", out[4]),
            )
        )

    return fn, digest


def _case_fallback(device, dtype):
    torch.manual_seed(102)
    rows, cols = (14336, 4096) if device.type == "cuda" else (4096, 2048)
    layer = _layer(rows, cols, dtype, device)
    config = _gptq_config()

    def fn():
        task = GPTQ(layer, qcfg=config)
        task.quantizer.configure(perchannel=True)
        task.nsamples = 0
        return task._fallback_quantize(FallbackStrategy.RTN, 128, target_device=layer.weight.device)

    def digest(out):
        return _payload_digest((("q", out[0]), ("scale", out[1]), ("zero", out[2]), ("g", out[3])))

    return fn, digest


def _case_embed(device, dtype):
    torch.manual_seed(103)
    vocab, dim = (32000, 4096) if device.type == "cuda" else (4096, 2048)
    embedding = nn.Embedding(vocab, dim, dtype=dtype, device=device)
    with torch.no_grad():
        embedding.weight.normal_(0, 0.1)
    config = _gptq_config(desc_act=True)
    diag = ((torch.arange(vocab, dtype=torch.float32) % 7) + 0.5).to(device)

    def fn():
        task = GPTQ(embedding, qcfg=config)
        task.quantizer.configure(perchannel=True)
        task.nsamples = 64
        task._H_diag = diag
        task._hessian_total_samples = 64
        task._hessian_dirty = False
        task._final_hessian_device_hint = device
        return task.quantize()

    def digest(out):
        return _payload_digest((("q", out[0]), ("scale", out[1]), ("zero", out[2]), ("g", out[3])))

    return fn, digest


def _case_pairswap(device, dtype):
    rows, cols = (8192, 2048) if device.type == "cuda" else (131072, 128)
    torch.manual_seed(17)
    weight = (torch.randn(rows, cols) * 0.2).to(device=device, dtype=dtype)
    layer = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    hessian = torch.eye(cols, dtype=dtype, device=device) * cols
    config = ADMMQConfig(
        bits=3,
        group_size=-1,
        sym=False,
        max_iter=1,
        pairswap_mode="always",
        pairswap_rounds=1,
        pairswap_batch=1,
        pairswap_pairs=1,
        pairswap_seed=17,
        grid_search="off",
        mse=0.0,
    )
    solver = ADMMQ(layer, qcfg=config)
    scale = torch.full((rows, 1), 0.1, dtype=dtype, device=device)
    zero = torch.zeros_like(scale)
    grid = _Grid(0, cols, scale, zero, None, None, 7)
    quantized = weight + 0.05 * torch.randn_like(weight)

    def fn():
        return solver._pairswap(weight, quantized.clone(), hessian, [grid])

    def digest(out):
        return _payload_digest((("q", out[0]), ("flips", torch.tensor(out[1], dtype=torch.int64))))

    return fn, digest


def _case_rescomp(device, dtype):
    torch.manual_seed(104)
    rows, cols = (14336, 4096) if device.type == "cuda" else (2048, 1024)
    layer = _layer(rows, cols, dtype, device)
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    calibration = torch.randn(64, cols, dtype=dtype, device=device)
    native = (calibration.float() + 0.1 * torch.randn(64, cols, device=device)).to(dtype)
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.01,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0),
    )

    def fn():
        named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
        task = ResComp(named, config)
        task.quantizer.configure(perchannel=True)
        task.add_batch(calibration, None, batch_index=0)
        out = task.quantize(blocksize=128)
        task.free()
        return out

    def digest(out):
        return _payload_digest((("q", out[0]), ("scale", out[1]), ("zero", out[2]), ("g", out[3])))

    return fn, digest


def _case_rescomp_snapshot(device, dtype):
    torch.manual_seed(105)
    rows, cols = (14336, 4096) if device.type == "cuda" else (4096, 2048)
    layer = _layer(rows, cols, dtype, device)
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    native = torch.randn(2, cols, dtype=dtype, device=device)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.01,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0),
    )
    task = ResComp(named, config)
    working = layer.weight.detach().to(torch.float32)

    def fn():
        return task._capture_original_weight(working)

    def digest(out):
        return _digest(out)

    return fn, digest


CASES = {
    "rtn": _case_rtn,
    "fallback": _case_fallback,
    "embed": _case_embed,
    "pairswap": _case_pairswap,
    "rescomp": _case_rescomp,
    "rescomp_snapshot": _case_rescomp_snapshot,
}


def _measure_cpu(fn, repeats):
    peaks = []
    times = []
    result = None
    for _ in range(repeats):
        with _RssPeak() as probe:
            start = time.perf_counter()
            result = fn()
            elapsed = time.perf_counter() - start
        peaks.append((probe.peak - probe.base) / MIB)
        times.append(elapsed * 1000.0)
    return max(peaks), statistics.median(times), result


def _measure_cuda(fn, repeats):
    fn()
    torch.cuda.synchronize()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.empty_cache()
    peaks = []
    times = []
    result = None
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peaks.append((torch.cuda.max_memory_allocated(device) - baseline) / MIB)
        times.append(elapsed * 1000.0)
    return max(peaks), statistics.median(times), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    fn, digest = CASES[args.case](device, dtype)
    if device.type == "cuda":
        peak, latency, result = _measure_cuda(fn, args.repeats)
    else:
        peak, latency, result = _measure_cpu(fn, args.repeats)
    print(
        f"case={args.case} device={args.device} dtype={args.dtype} "
        f"peak_mib={peak:.2f} median_ms={latency:.2f} "
        f"digest={digest(result)} torch={torch.__version__}"
    )


if __name__ == "__main__":
    main()
