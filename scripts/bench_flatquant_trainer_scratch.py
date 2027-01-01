#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FlatQuant trainer and processor scratch before/after the bounded change.

Both arms run in one process.  The baseline arm loads the pre-change
``flatquant.py`` and ``flatquant_processor.py`` from a separate checkout, so
peak live storage and alternating latency share the allocator and device clock
state.  Peak live bytes come from the dispatch storage probe in
``bench_flatquant_scratch.py``; CUDA peak is the ``max_memory_allocated`` delta
above resident tensors; latency uses the alternating A/B protocol in
``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from gptqmodel.looper.flatquant_processor import FlatQuantProcessor
from gptqmodel.looper.input_cache import CapturedAttnMasks
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import flatquant as quant
from scripts.bench_ab import ab, format_result
from scripts.bench_flatquant_scratch import _cuda_peak_mib, _live_peak_mib


def _load_baseline(root: Path) -> SimpleNamespace:
    def load(alias: str, relative: str, package: str):
        path = root / relative
        module = types.ModuleType(f"{package}.{alias}")
        module.__package__ = package
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    quant_key = "gptqmodel.quantization.flatquant"
    original = sys.modules.get(quant_key)
    try:
        baseline_quant = load("_base_fq_quant", "gptqmodel/quantization/flatquant.py", "gptqmodel.quantization")
        sys.modules[quant_key] = baseline_quant
        baseline_processor = load(
            "_base_fq_processor", "gptqmodel/looper/flatquant_processor.py", "gptqmodel.looper"
        )
    finally:
        if original is None:
            sys.modules.pop(quant_key, None)
        else:
            sys.modules[quant_key] = original
    return SimpleNamespace(quant=baseline_quant, processor=baseline_processor)


class _Block(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=True)

    def forward(self, x, attention_mask=None, position_ids=None):
        del attention_mask, position_ids
        return self.proj(x)


def _make_processor_case(
    processor_cls,
    *,
    device: torch.device,
    hidden: int,
    rows: int,
    batches: int,
    diag_init: str,
):
    torch.manual_seed(6)
    pristine = _Block(hidden).to(device=device)
    live = nn.Linear(hidden, hidden, bias=True).to(device=device)
    named = NamedModule(live, "proj", "proj", 0)
    named.state["projection_roles"] = ("o",)
    qcfg = types.SimpleNamespace(
        bits=4,
        a_bits=4,
        group_size=128,
        share_qkv=True,
        share_gate_up=True,
        diag_init=diag_init,
        alpha=0.3,
        seed=0,
        transform_init="identity",
        clip_init_logit=4.0,
        lwc=True,
        lac=True,
        epochs=1,
        lr=5e-3,
        clip_lr=5e-2,
        weight_decay=0.0,
        micro_batch=2,
        warmup_steps=0,
        pack_dtype=torch.int32,
    )
    generator = torch.Generator(device="cpu").manual_seed(7)
    inputs = [
        [torch.randn((1, rows, hidden), generator=generator).to(device=device, dtype=torch.float32)]
        for _ in range(batches)
    ]
    with torch.no_grad():
        targets = [pristine(batch[0]) for batch in inputs]
    masks = CapturedAttnMasks()
    resident = []
    for _ in range(batches):
        attention_mask = torch.ones((1, rows), dtype=torch.long, device=device)
        keep = torch.ones(rows, dtype=torch.bool, device=device)
        keep[: rows // 2] = False
        masks.capture(attention_mask, keep)
        resident.extend((attention_mask, keep))
    processor = object.__new__(processor_cls)
    processor.gptq_model = None
    processor.tasks = {"proj": {"module": named, "qcfg": qcfg, "fwd_counter": 1}}
    processor._fq_pristine = {0: pristine}
    processor._fq_layer_state = {
        0: {
            "inputs": inputs,
            "kwargs": [{} for _ in inputs],
            "targets": targets,
            "layer": live,
            "position_ids": None,
            "attention_masks": masks,
        }
    }
    processor._fq_clean_layer_inputs = {0: inputs}
    processor._fq_results = {}
    processor._fq_lock = threading.Lock()
    processor._fq_clean_inputs = None
    processor.lock = threading.Lock()
    processor.qcfg_dynamic = qcfg
    ignore = (
        tuple(pristine.parameters())
        + tuple(live.parameters())
        + tuple(tensor for batch in inputs for tensor in batch)
        + tuple(targets)
        + tuple(resident)
    )
    return processor, named, ignore


def _measure_case(
    name: str,
    base_fn: Callable[[], object],
    cand_fn: Callable[[], object],
    ignore: List[torch.Tensor],
    *,
    device: torch.device,
    args,
    iters: int,
    sync: Callable[[], None],
    warm_device: torch.device | None,
) -> None:
    base_live = _live_peak_mib(base_fn, ignore)
    cand_live = _live_peak_mib(cand_fn, ignore)
    print(f"\n[{name}]")
    print(f"  live peak: before {base_live:.2f} MiB, after {cand_live:.2f} MiB")
    if device.type == "cuda":
        base_cuda = _cuda_peak_mib(base_fn, device)
        cand_cuda = _cuda_peak_mib(cand_fn, device)
        print(f"  CUDA peak: before {base_cuda:.2f} MiB, after {cand_cuda:.2f} MiB")
    result = ab(
        base_fn,
        cand_fn,
        rounds=args.rounds,
        iters=iters,
        warmup=1,
        warm_gpu_seconds=args.warm_gpu_seconds,
        warm_gpu_device=warm_device,
        sync=sync,
    )
    print(f"  latency: {format_result(name, result)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--batches", type=int, default=2)
    args = parser.parse_args(argv)
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    if args.iters < 1:
        parser.error("--iters must be positive")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    warm_device = device if device.type == "cuda" else None
    baseline = _load_baseline(args.baseline_root)

    # Fake quantization forward/backward scratch.
    act_rows = 2048 if device.type == "cuda" else 1024
    act_cols = 4096 if device.type == "cuda" else 1024
    weight_side = 4096 if device.type == "cuda" else 1024
    for dtype in (torch.float32, torch.float16):
        x = torch.randn((act_rows, act_cols), device=device, dtype=dtype, requires_grad=True)

        def base_act(x=x):
            x.grad = None
            output = baseline.quant.fake_quant_activation(x, a_bits=4)
            output.sum().backward()
            return None

        def cand_act(x=x):
            x.grad = None
            output = quant.fake_quant_activation(x, a_bits=4)
            output.sum().backward()
            return None

        _measure_case(
            f"fake_quant_activation_{str(dtype).split('.')[-1]}",
            base_act,
            cand_act,
            [x],
            device=device,
            args=args,
            iters=max(1, args.iters // 2),
            sync=sync,
            warm_device=warm_device,
        )
        del x

        w = torch.randn((weight_side, weight_side), device=device, dtype=dtype, requires_grad=True)

        def base_weight(w=w):
            w.grad = None
            output = baseline.quant.fake_quant_weight(w, bits=4, group_size=128)
            output.sum().backward()
            return None

        def cand_weight(w=w):
            w.grad = None
            output = quant.fake_quant_weight(w, bits=4, group_size=128)
            output.sum().backward()
            return None

        _measure_case(
            f"fake_quant_weight_{str(dtype).split('.')[-1]}",
            base_weight,
            cand_weight,
            [w],
            device=device,
            args=args,
            iters=max(1, args.iters // 2),
            sync=sync,
            warm_device=warm_device,
        )
        del w

    # Trainer construction and one epoch for one projection.
    hidden, rows, batches = args.hidden, args.rows, args.batches
    torch.manual_seed(4)
    block = _Block(hidden).to(device=device)
    generator = torch.Generator(device="cpu").manual_seed(5)
    inputs = [
        [torch.randn((1, rows, hidden), generator=generator).to(device=device, dtype=torch.float32)]
        for _ in range(batches)
    ]
    with torch.no_grad():
        targets = [block(batch[0]) for batch in inputs]
    resident = tuple(block.parameters()) + tuple(t for b in inputs for t in b) + tuple(targets)

    for epochs in (0, 1):
        def base_train(epochs=epochs):
            trainer = baseline.quant.FlatQuantBlockTrainer(
                block,
                [baseline.quant.FlatQuantTargetSpec("proj", 4, 4, 128)],
                device=device,
                seed=0,
                diag_init="ones",
            )
            return trainer.train(
                inputs=inputs,
                targets=targets,
                epochs=epochs,
                lr=1e-2,
                clip_lr=1e-2,
                micro_batch=2,
            )

        def cand_train(epochs=epochs):
            trainer = quant.FlatQuantBlockTrainer(
                block,
                [quant.FlatQuantTargetSpec("proj", 4, 4, 128)],
                device=device,
                seed=0,
                diag_init="ones",
            )
            return trainer.train(
                inputs=inputs,
                targets=targets,
                epochs=epochs,
                lr=1e-2,
                clip_lr=1e-2,
                micro_batch=2,
            )

        _measure_case(
            f"trainer_epochs_{epochs}",
            base_train,
            cand_train,
            list(resident),
            device=device,
            args=args,
            iters=1 if epochs else max(1, args.iters // 2),
            sync=sync,
            warm_device=warm_device,
        )

    # Processor layer optimization, including smoothquant peak collection and replay.
    base_case = _make_processor_case(
        baseline.processor.FlatQuantProcessor,
        device=device,
        hidden=hidden,
        rows=rows,
        batches=batches,
        diag_init="smoothquant",
    )
    cand_case = _make_processor_case(
        FlatQuantProcessor,
        device=device,
        hidden=hidden,
        rows=rows,
        batches=batches,
        diag_init="smoothquant",
    )

    def run_processor(case):
        processor, named, _ = case
        processor._fq_results.clear()
        FlatQuantProcessor._remove_replay(named)
        processor._optimize_and_prepare_layer(0)
        return None

    _measure_case(
        "processor_layer",
        lambda: run_processor(base_case),
        lambda: run_processor(cand_case),
        list(base_case[2]) + list(cand_case[2]),
        device=device,
        args=args,
        iters=1,
        sync=sync,
        warm_device=warm_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
