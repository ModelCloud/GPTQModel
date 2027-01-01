#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure OmniQuant block-trainer scratch memory and latency before/after.

Both arms run in one process.  The baseline arm loads ``omniquant.py`` from a
separate checkout of ``origin/main`` (or any older revision) under a private
module name, so live-storage peaks and alternating A/B latency share the
allocator and GPU clock state.  Peak live bytes come from a ``TorchDispatchMode``
storage probe that ignores resident inputs; CUDA peak is the
``torch.cuda.max_memory_allocated`` delta above resident tensors; latency uses
``scripts/bench_ab.py``.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_omniquant_scratch.py \
        --baseline-root /path/to/base-worktree --device cuda:0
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
from typing import Callable, Iterable


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.omniquant_processor import OmniQuantProcessor, _clone_to
from gptqmodel.quantization.omniquant import OmniQuantBlockTrainer
from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by one measured call."""

    def __init__(self, ignore: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        self._refs: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self) -> None:
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result) -> None:
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn: Callable[[], object], ignore: Iterable[torch.Tensor]) -> float:
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    gc.collect()
    return peak / MIB


def _cuda_peak_mib(fn: Callable[[], object], device: torch.device) -> float:
    warm = fn()
    del warm
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return peak / MIB


def _load_baseline(root: Path) -> types.ModuleType:
    """Load the pre-change ``omniquant`` module under a private name."""

    path = root / "gptqmodel/quantization/omniquant.py"
    package = "gptqmodel.quantization"
    module = types.ModuleType(f"{package}._base_omniquant")
    module.__package__ = package
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def _load_baseline_processor(root: Path) -> types.ModuleType:
    """Load the pre-change processor under ``gptqmodel.looper``."""

    path = root / "gptqmodel/looper/omniquant_processor.py"
    package = "gptqmodel.looper"
    module = types.ModuleType(f"{package}._base_omniquant_processor")
    module.__package__ = package
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class _Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Identity()

    def forward(self, x):
        self.proj(x)
        return x


def _processor_fixture(cls, block, x, output):
    roles = (
        ("q", "self_attn.q"),
        ("k", "self_attn.k"),
        ("v", "self_attn.v"),
        ("o", "self_attn.out"),
        ("gate", "mlp.gate"),
        ("up", "mlp.up"),
        ("down", "mlp.down"),
    )
    qcfg = SimpleNamespace(
        bits=4,
        group_size=128,
        lwc=True,
        let=False,
        alpha=0.5,
        epochs=1,
        lwc_lr=1e-2,
        let_lr=1e-2,
        weight_decay=0.0,
    )
    tasks = {}
    for role, path in roles:
        named = SimpleNamespace(
            layer_index=0,
            state={"projection_roles": (role,)},
            name=path,
            full_name=f"layers.0.{path}",
        )
        tasks[path] = {
            "module": named,
            "qcfg": SimpleNamespace(**vars(qcfg)),
            "fwd_counter": 0,
        }
    inputs = [[x]]
    outputs = [[output]]
    state = {
        "inputs": inputs,
        "targets": outputs,
        "kwargs": [{}],
        "attention_masks": None,
        "position_ids": None,
        "layer": block,
    }
    plan = SimpleNamespace(
        flagged=lambda kind: (
            ("input_layernorm", "post_attn_layernorm") if kind == "norm" else ()
        )
    )
    gptq_model = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ),
        module_plan=lambda: plan,
    )
    processor = object.__new__(cls)
    processor.qcfg = SimpleNamespace(lpcd=None)
    processor.tasks = tasks
    processor.gptq_model = gptq_model
    processor._omni_lock = threading.Lock()
    processor._omni_pristine = {0: block}
    processor._omni_layer_state = {0: state}
    processor._omni_results = {}
    processor._omni_fold_meta = {}
    processor._omni_clean_layer_inputs = {0: inputs}
    return processor


class _Block(nn.Module):
    def __init__(self, hidden: int, mlp: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.out = nn.Linear(hidden, hidden, bias=False)
        self.post_attn_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
        self.mlp.up = nn.Linear(hidden, mlp, bias=False)
        self.mlp.down = nn.Linear(mlp, hidden, bias=False)

    def forward(self, x):
        normed = self.input_layernorm(x)
        value = self.self_attn.v(normed)
        hidden = x + self.self_attn.out(value)
        normed2 = self.post_attn_layernorm(hidden)
        gate = self.mlp.gate(normed2)
        up = self.mlp.up(normed2)
        return hidden + self.mlp.down(torch.nn.functional.silu(gate) * up)


def _measure_case(
    name: str,
    base_fn: Callable[[], object],
    cand_fn: Callable[[], object],
    ignore: list[torch.Tensor],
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
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--mlp", type=int, default=4096)
    parser.add_argument("--seq", type=int, default=32)
    parser.add_argument(
        "--cases",
        choices=("all", "trainer", "processor"),
        default="all",
    )
    parser.add_argument(
        "--processor-dtype",
        choices=("fp32", "fp16"),
        default="fp32",
    )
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
    torch.manual_seed(0)
    block = _Block(args.hidden, args.mlp).to(device)
    x = torch.randn(1, args.seq, args.hidden, device=device)
    inputs = [[x]]
    with torch.no_grad():
        outputs = [[block(x)]]
    targets = {
        path: {"bits": 4, "group_size": 128}
        for path in (
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.gate",
            "mlp.up",
            "mlp.down",
        )
    }
    norm_groups = {
        "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
        "post_attn_layernorm": ("mlp.gate", "mlp.up"),
    }

    if args.cases in ("all", "trainer"):
        for let in (False, True):
            def make_trainer(cls):
                return cls(
                    block,
                    targets=targets,
                    norm_groups=norm_groups,
                    v_out=("self_attn.v", "self_attn.out"),
                    lwc=True,
                    let=let,
                    alpha=0.5,
                    group_size=128,
                )

            def run(cls):
                trainer = make_trainer(cls)
                trainer.train(
                    inputs=inputs,
                    outputs=outputs,
                    epochs=1,
                    lwc_lr=1e-2,
                    let_lr=1e-2,
                    weight_decay=0.0,
                )
                return trainer

            def base_fn():
                return run(baseline.OmniQuantBlockTrainer)

            def cand_fn():
                return run(OmniQuantBlockTrainer)
            ignore = (
                list(block.parameters())
                + list(block.buffers())
                + [x]
            )
            _measure_case(
                f"trainer_lwc{'_let' if let else ''}_{args.hidden}x{args.mlp}_seq{args.seq}",
                base_fn,
                cand_fn,
                ignore,
                device=device,
                args=args,
                iters=1,
                sync=sync,
                warm_device=warm_device,
            )

    if args.cases in ("all", "processor"):
        baseline_processor = _load_baseline_processor(args.baseline_root)
        probe_processor = _processor_fixture(
            OmniQuantProcessor, block, x, outputs[0][0]
        )
        base_peaks = _processor_fixture(
            baseline_processor.OmniQuantProcessor, block, x, outputs[0][0]
        )
        weight_ignore = list(block.parameters()) + list(block.buffers())
        _measure_case(
            f"weight_peaks_{args.hidden}x{args.hidden}",
            lambda: base_peaks._weight_peaks(
                pristine=block, anchor_paths=["self_attn.v"]
            ),
            lambda: probe_processor._weight_peaks(
                pristine=block, anchor_paths=["self_attn.v"]
            ),
            weight_ignore,
            device=device,
            args=args,
            iters=5,
            sync=sync,
            warm_device=warm_device,
        )

        act_dtype = torch.float16 if device.type == "cuda" else torch.float32
        act_x = torch.randn(2, 512, args.hidden, device=device, dtype=act_dtype)
        anchor = _Anchor().to(device)
        anchor_dev = torch.device(device)

        def run_activation(processor_cls):
            processor = object.__new__(processor_cls)
            processor.gptq_model = None
            return processor._collect_activation_peaks(
                pristine=anchor,
                anchor_paths=["proj"],
                clean_inputs=[[act_x]],
                layer_kwargs=[{}],
                attention_masks=None,
                position_ids=None,
                device=anchor_dev,
            )

        _measure_case(
            f"activation_peaks_2x512x{args.hidden}_{str(act_dtype).split('.')[-1]}",
            lambda: run_activation(baseline_processor.OmniQuantProcessor),
            lambda: run_activation(OmniQuantProcessor),
            [act_x],
            device=device,
            args=args,
            iters=5,
            sync=sync,
            warm_device=warm_device,
        )

        if device.type == "cuda":
            clone_x = torch.randn(2048, 2048)
            _measure_case(
                "clone_to_cpu_to_cuda_2048x2048_fp32",
                lambda: baseline_processor._clone_to(clone_x, device),
                lambda: _clone_to(clone_x, device),
                [clone_x],
                device=device,
                args=args,
                iters=2,
                sync=sync,
                warm_device=warm_device,
            )

        proc_dtype = (
            torch.float16 if args.processor_dtype == "fp16" else torch.float32
        )
        proc_block = _Block(args.hidden, args.mlp).to(
            device=device, dtype=proc_dtype
        )
        proc_x = torch.randn(
            1, args.seq, args.hidden, device=device, dtype=proc_dtype
        )
        with torch.no_grad():
            proc_output = proc_block(proc_x)

        def run_optimize(cls):
            processor = _processor_fixture(
                cls, proc_block, proc_x, proc_output
            )
            processor._optimize_and_prepare_layer(0)
            return processor

        optimize_ignore = (
            list(proc_block.parameters())
            + list(proc_block.buffers())
            + [proc_x, proc_output]
        )
        _measure_case(
            f"processor_optimize_{args.hidden}x{args.mlp}_seq{args.seq}_{args.processor_dtype}",
            lambda: run_optimize(baseline_processor.OmniQuantProcessor),
            lambda: run_optimize(OmniQuantProcessor),
            optimize_ignore,
            device=device,
            args=args,
            iters=1,
            sync=sync,
            warm_device=warm_device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
