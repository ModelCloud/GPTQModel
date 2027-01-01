#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro processor residual scratch before and after bounded staging.

The candidate arm runs the current checkout.  The baseline arm loads the
pre-change ``paro_processor`` module from ``--baseline-root`` under a private
module name while resolving its unchanged dependencies from this checkout.
Each case exercises one changed processor path on a preallocated fixture so
the peak delta only contains scratch created by the measured call.  Latency
uses the alternating protocol in ``scripts/bench_ab.py``; peak memory also
alternates the arms.
"""

from __future__ import annotations

import argparse
import gc
import sys
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.looper.paro_processor as live_processor_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.paro_processor import ParoProcessor
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.quantization.config import FORMAT
from scripts.bench_ab import ab


def _load_baseline_processor(root: Path):
    path = root / "gptqmodel/looper/paro_processor.py"
    module = types.ModuleType("gptqmodel.looper._base_paro_processor")
    module.__package__ = "gptqmodel.looper"
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class _LiveStorageProbe(TorchDispatchMode):
    """Peak additional live Torch storage created during one call."""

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
            tensors = [result]
        elif isinstance(result, (tuple, list)):
            tensors = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            tensors = []
        self._clean()
        for tensor in tensors:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _cuda_peak_delta(fn) -> int:
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _cpu_live_peak(fn, ignore) -> int:
    probe = _LiveStorageProbe(ignore=ignore)
    with probe:
        fn()
    return probe.peak


def _run_peak(fn, device, ignore=()):
    if device.type == "cuda":
        return _cuda_peak_delta(fn)
    return _cpu_live_peak(fn, ignore)


def _fake_result(weight: torch.Tensor, *, pack_device=None):
    pack_device = weight.device if pack_device is None else pack_device
    pack_weight = torch.empty_like(weight, device=pack_device)
    return SimpleNamespace(
        pseudo_weight=weight,
        pack_weight=pack_weight,
        q_scales=torch.ones((weight.shape[0], 1), dtype=weight.dtype, device=weight.device),
        q_zeros=torch.zeros((weight.shape[0], 1), dtype=torch.int32, device=weight.device),
        pairs=torch.zeros((1, weight.shape[1]), dtype=torch.int16, device=weight.device),
        theta=torch.zeros((1, weight.shape[1] // 2), dtype=weight.dtype, device=weight.device),
        channel_scales=torch.ones((1, weight.shape[1]), dtype=weight.dtype, device=weight.device),
        train_loss=0.0,
        val_loss=0.0,
    )


def _cpu_payloads(result):
    result.pack_weight = result.pack_weight.cpu()
    result.q_scales = result.q_scales.cpu()
    result.q_zeros = result.q_zeros.cpu()
    result.pairs = result.pairs.cpu()
    result.theta = result.theta.cpu()
    result.channel_scales = result.channel_scales.cpu()
    return result


def _quantize_qcfg():
    return SimpleNamespace(
        opt_scope="module",
        opt_stage_cudagraph=True,
        dynamic_get=lambda _name, _field, default=None: default,
        resolve_module_config=lambda _name: SimpleNamespace(
            get=lambda _key=None, default=None, sub_key=None: default
        ),
        runtime_bits=4,
        group_size=128,
        sym=True,
        krot=8,
        opt_pair_ratio=0.25,
        gsq=None,
        opt_train_samples=128,
        opt_validation_samples=32,
        opt_batch_size=16,
        opt_rotation_epochs=1,
        opt_finetune_epochs=1,
        opt_rotation_lr=0.05,
        opt_weight_lr=1e-5,
        opt_quantizer_lr=1e-6,
        opt_seed=0,
        opt_optimizer="sgd",
        opt_weight_decay=0.02,
        opt_betas=(0.8, 0.9),
        opt_eps=1e-8,
        opt_amsgrad=True,
        opt_sgd_momentum=0.85,
        opt_sgd_dampening=0.0,
        opt_sgd_nesterov=True,
        opt_fused_rotation=True,
        opt_best_state_dtype="fp16",
        opt_stage_impl="reference",
        opt_pair_impl="fast",
        opt_quantizer_impl="reference",
        opt_channel_scale_clamp_min=1e-2,
        opt_channel_scale_clamp_max=1e2,
        opt_gradient_checkpointing=False,
        opt_amp=None,
        fallback=None,
        quant_linear_init_kwargs=lambda: {},
    )


def _module_scope_setup(processor_cls, device, shape, dtype, result, source):
    rows, cols = shape
    wrapped = torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=dtype).to_empty(device=device)
    with torch.no_grad():
        wrapped.weight.copy_(source)
    module = NamedModule(wrapped, "self_attn.q_proj", "model.layers.0.self_attn.q_proj", 0)
    processor = object.__new__(processor_cls)
    processor.qcfg = _quantize_qcfg()
    processor.calculate_w_wq_diff = False
    processor.lock = threading.Lock()
    processor._module_qcfg = lambda _module: processor.qcfg
    processor._module_quant_params = lambda *_a, **_k: (4, 128, True)
    processor._module_fallback_requested = lambda _module: False
    processor._stage_learning_rates = lambda _qcfg=None: (0.05, 1e-5, 1e-6)
    processor._fake_optimize = lambda *, weight, **_kwargs: result
    return processor, module


def _pack_setup(processor_cls, shape, dtype):
    rows, cols = shape
    pack_weight = torch.empty((rows, cols), dtype=dtype)
    q_zeros = torch.zeros((rows, 2), dtype=torch.int32)
    q_scales = torch.ones((rows, 2), dtype=dtype)
    pairs = torch.zeros((1, cols), dtype=torch.int16)
    theta = torch.zeros((1, cols // 2), dtype=dtype)
    channel_scales = torch.ones((1, cols), dtype=dtype)

    class _DummyParoLinear(ParoLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.pairs = torch.zeros_like(pairs)
            self.theta = torch.zeros_like(theta)
            self.channel_scales = torch.ones_like(channel_scales)

        def post_init(self):
            return None

    qmodule = _DummyParoLinear()
    processor = object.__new__(processor_cls)
    processor.lock = threading.Lock()
    processor.format = FORMAT.PARO
    processor.qcfg = SimpleNamespace(quant_linear_init_kwargs=lambda: {})
    processor._module_qcfg = lambda _module: processor.qcfg
    processor._resolve_qlinear_kernel = lambda *_a, **_k: _DummyParoLinear
    processor.build_quant_module = lambda *_a, **_k: qmodule
    return processor, qmodule, (pack_weight, q_zeros, q_scales, pairs, theta, channel_scales)


def _run_case(name, base_root, device, rounds, iters, warmup, shape, dtype):
    base_mod = _load_baseline_processor(base_root)
    base_cls = base_mod.ParoProcessor

    if name == "module_original":
        rows, cols = shape
        source = torch.empty((rows, cols), dtype=dtype, device=device)
        # Keep every result tensor preallocated in the weight's own layout so
        # the only new allocation on the measured path is the original-weight
        # clone (and the shared CPU pack copy).
        result = _fake_result(source)
        base_proc, base_module = _module_scope_setup(base_cls, device, shape, dtype, result, source)
        cand_proc, cand_module = _module_scope_setup(ParoProcessor, device, shape, dtype, result, source)
        base_mod.optimize_paro_linear = base_proc._fake_optimize
        live_processor_module.optimize_paro_linear = cand_proc._fake_optimize
        base_weight = base_module.weight.data
        cand_weight = cand_module.weight.data
        inputs = torch.empty((4, cols), dtype=dtype, device=device)

        def base_fn():
            base_module.weight.data = base_weight
            base_proc._quantize_one_module(base_module, inputs)

        def cand_fn():
            cand_module.weight.data = cand_weight
            cand_proc._quantize_one_module(cand_module, inputs)

        reset = None
        base_peak_fn, cand_peak_fn = base_fn, cand_fn
        peak_device = device
        peak_ignore = [source, result.pseudo_weight, result.pack_weight, result.q_scales,
                       result.q_zeros, result.pairs, result.theta, result.channel_scales]
    elif name == "pack_staging":
        rows, cols = shape
        source = torch.empty((rows, cols), dtype=dtype, device=device)
        pseudo = torch.empty((rows, cols), dtype=dtype, device=device)
        result = _fake_result(pseudo)
        result.pack_weight = torch.empty((rows, cols), dtype=torch.float32, device=device)
        result.q_scales = result.q_scales.cpu()
        result.q_zeros = result.q_zeros.cpu()
        result.pairs = result.pairs.cpu()
        result.theta = result.theta.cpu()
        result.channel_scales = result.channel_scales.cpu()
        wrapped = torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=dtype).to_empty(device=device)
        with torch.no_grad():
            wrapped.weight.copy_(source)
        module = NamedModule(wrapped, "self_attn.q_proj", "model.layers.0.self_attn.q_proj", 0)
        base_proc = object.__new__(base_cls)
        cand_proc = object.__new__(ParoProcessor)
        for proc in (base_proc, cand_proc):
            proc.lock = threading.Lock()
            proc.calculate_w_wq_diff = False

        def base_fn():
            base_proc._apply_optimization_result(module, result, source)

        def cand_fn():
            cand_proc._apply_optimization_result(module, result, source)

        reset = None
        base_peak_fn, cand_peak_fn = base_fn, cand_fn
        peak_device = device
        peak_ignore = [source, pseudo, result.pack_weight, result.q_scales, result.q_zeros,
                       result.pairs, result.theta, result.channel_scales]
    elif name == "eora_diff":
        rows, cols = shape
        source = torch.empty((rows, cols), dtype=dtype, device=device)
        pseudo = torch.empty((rows, cols), dtype=dtype, device=device)
        result = _cpu_payloads(_fake_result(pseudo))
        wrapped = torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=dtype).to_empty(device=device)
        with torch.no_grad():
            wrapped.weight.copy_(source)
        module = NamedModule(wrapped, "self_attn.q_proj", "model.layers.0.self_attn.q_proj", 0)
        base_proc = object.__new__(base_cls)
        cand_proc = object.__new__(ParoProcessor)
        for proc in (base_proc, cand_proc):
            proc.lock = threading.Lock()
            proc.calculate_w_wq_diff = True

        def base_fn():
            module.state.clear()
            base_proc._apply_optimization_result(module, result, source)

        def cand_fn():
            module.state.clear()
            cand_proc._apply_optimization_result(module, result, source)

        def base_peak_fn():
            base_proc._apply_optimization_result(module, result, source)

        def cand_peak_fn():
            cand_proc._apply_optimization_result(module, result, source)

        def reset():
            module.state.clear()

        peak_device = device
        peak_ignore = [source, pseudo, result.pack_weight, result.q_scales, result.q_zeros,
                       result.pairs, result.theta, result.channel_scales]
    elif name == "pack_payloads":
        base_proc, base_qmodule, payloads = _pack_setup(base_cls, shape, dtype)
        cand_proc, cand_qmodule, _ = _pack_setup(ParoProcessor, shape, dtype)
        pack_weight, q_zeros, q_scales, pairs, theta, channel_scales = payloads
        wrapped = torch.nn.Linear(shape[1], shape[0], bias=False)
        module = NamedModule(wrapped, "self_attn.q_proj", "model.layers.0.self_attn.q_proj", 0)
        model = SimpleNamespace(model=SimpleNamespace(get_submodule=lambda _name: wrapped))

        # Stub only the unrelated finalization collaborators in both modules.
        for mod in (base_mod, live_processor_module):
            mod.get_resolved_module_config = lambda _module: None
            mod.pack_module = lambda **_kwargs: None
            mod.install_quant_module = lambda *_args, **_kwargs: None

        def fill_state():
            module.state.update({
                "pack_weight": pack_weight,
                "q_zeros": q_zeros,
                "q_scales": q_scales,
                "pairs": pairs,
                "theta": theta,
                "channel_scales": channel_scales,
            })

        def base_fn():
            fill_state()
            base_proc.pack_module(module, model)

        def cand_fn():
            fill_state()
            cand_proc.pack_module(module, model)

        reset = None
        base_peak_fn, cand_peak_fn = base_fn, cand_fn
        peak_device = torch.device("cpu")
        peak_ignore = [pack_weight, q_zeros, q_scales, pairs, theta, channel_scales,
                       base_qmodule.pairs, base_qmodule.theta, base_qmodule.channel_scales,
                       cand_qmodule.pairs, cand_qmodule.theta, cand_qmodule.channel_scales,
                       wrapped.weight.data]
    else:
        raise ValueError(name)

    base_peaks, cand_peaks = [], []
    for round_index in range(rounds):
        order = ("base", "cand") if round_index % 2 == 0 else ("cand", "base")
        for arm in order:
            if reset is not None:
                reset()
                gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            fn = base_peak_fn if arm == "base" else cand_peak_fn
            peak = _run_peak(fn, peak_device, peak_ignore)
            (base_peaks if arm == "base" else cand_peaks).append(peak)
            gc.collect()
    base_med = sorted(base_peaks)[len(base_peaks) // 2]
    cand_med = sorted(cand_peaks)[len(cand_peaks) // 2]

    sync = torch.cuda.synchronize if device.type == "cuda" else None
    latency = ab(
        base_fn,
        cand_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=sync,
    )
    return base_med, cand_med, latency


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--shape", default="4096x14336")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--cases", default="module_original,pack_staging,eora_diff,pack_payloads")
    args = parser.parse_args(argv)
    rows, cols = (int(part) for part in args.shape.split("x"))
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    print(f"device={device} shape={rows}x{cols} dtype={dtype} rounds={args.rounds} iters={args.iters}")
    print("| case | peak before MiB | peak after MiB | saved MiB | latency before ms | latency after ms | noise | verdict |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for name in args.cases.split(","):
        before, after, lat = _run_case(
            name, args.baseline_root, device, args.rounds, args.iters, args.warmup, (rows, cols), dtype
        )
        saved = before - after
        print(
            f"| {name} | {before / 2**20:.2f} | {after / 2**20:.2f} | {saved / 2**20:.2f} | "
            f"{lat.baseline.median:.3f} | {lat.candidate.median:.3f} | "
            f"{lat.noise_floor * 100:.1f}% | {lat.verdict()} |"
        )


if __name__ == "__main__":
    main()
