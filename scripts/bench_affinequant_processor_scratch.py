#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AffineQuant processor, capture and EoRA diff scratch before/after.

The candidate arm runs the current checkout.  The baseline arm loads the
pre-change ``affinequant_processor`` module from ``--baseline-root`` under a
private module name while resolving its unchanged dependencies from this
checkout.  Both arms share the alternating A/B latency harness and live-storage
probe used by ``scripts/bench_affinequant_scratch.py``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

import gptqmodel.looper.affinequant_processor as processor_module
from gptqmodel.looper.affinequant_processor import AffineQuantProcessor, AffineQuantQuantResult
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization.affinequant import AffineQuantTargetResult, fold_bias
from gptqmodel.quantization.affinequant_codec import encode_weight
from gptqmodel.quantization.config import FORMAT
from gptqmodel.utils.backend import BACKEND
from scripts.bench_affinequant_scratch import _measure_case


def _load_baseline_processor(root: Path):
    path = root / "gptqmodel/looper/affinequant_processor.py"
    module = types.ModuleType("gptqmodel.looper._base_affinequant_processor")
    module.__package__ = "gptqmodel.looper"
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def _processor_stub(processor_cls):
    processor = object.__new__(processor_cls)
    processor._aq_pristine = {}
    processor._aq_layer_state = {}
    processor._aq_clean_layer_inputs = {}
    processor._aq_results = {}
    processor._aq_lock = threading.Lock()
    processor.gptq_model = None
    processor.linear_cls = AffineQuantLinear
    processor.tasks = {}
    processor.calculate_w_wq_diff = False
    processor.lock = threading.Lock()
    return processor


class _AnchorBlock(nn.Module):
    def __init__(self, in_features, out_features=1, *, dtype):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=False).to(dtype=dtype)

    def forward(self, x):
        return self.fc(x)


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width, bias=True)
        self.fc2 = nn.Linear(width, width, bias=True)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def _fake_trainer_class(fake_results):
    class FakeTrainer:
        def __init__(self, pristine_block, specs, **kwargs):
            del pristine_block, kwargs
            self.specs = list(specs)

        def train(self, **kwargs):
            del kwargs
            return dict(fake_results)

    return FakeTrainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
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

    baseline_module = _load_baseline_processor(args.baseline_root)
    base_cls = baseline_module.AffineQuantProcessor
    cand_cls = AffineQuantProcessor
    base_proc = _processor_stub(base_cls)
    cand_proc = _processor_stub(cand_cls)

    # Peak scans -----------------------------------------------------------
    width = 4096
    generator = torch.Generator(device="cpu").manual_seed(101)
    for dtype in (torch.float32, torch.bfloat16):
        weight = torch.randn((width, width), generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
        holder = nn.Module()
        holder.fc = nn.Module()
        holder.fc.weight = weight
        _measure_case(
            f"weight_peaks_{width}_{str(dtype).split('.')[-1]}",
            lambda: base_proc._weight_peaks(pristine=holder, anchor_paths=["fc"]),
            lambda: cand_proc._weight_peaks(pristine=holder, anchor_paths=["fc"]),
            [weight],
            device=device,
            args=args,
            iters=max(1, args.iters * 4),
            sync=sync,
            warm_device=warm_device,
        )

    activation_dtype = torch.bfloat16
    activation_block = _AnchorBlock(width, dtype=activation_dtype).to(device=device)
    activation_x = torch.randn((1, 2048, width), generator=generator, dtype=activation_dtype).to(device=device)
    _measure_case(
        f"activation_peaks_{width}",
        lambda: base_proc._collect_activation_peaks(
            pristine=activation_block,
            anchor_paths=["fc"],
            clean_inputs=[[activation_x]],
            layer_kwargs=[{}],
            attention_masks=None,
            position_ids=None,
            device=device,
        ),
        lambda: cand_proc._collect_activation_peaks(
            pristine=activation_block,
            anchor_paths=["fc"],
            clean_inputs=[[activation_x]],
            layer_kwargs=[{}],
            attention_masks=None,
            position_ids=None,
            device=device,
        ),
        [activation_x, *activation_block.parameters()],
        device=device,
        args=args,
        iters=max(1, args.iters * 2),
        sync=sync,
        warm_device=warm_device,
    )

    # Processor result assembly with a precomputed trainer result ----------
    result_width = 2048
    torch.manual_seed(17)
    pristine = _Block(result_width).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(4, result_width, device=device, dtype=torch.bfloat16)
    y = pristine(x).detach()
    fake_results = {}
    for name in ("fc1", "fc2"):
        source = pristine.get_submodule(name)
        source_weight = source.weight.detach().float()
        shift = torch.linspace(-0.01, 0.01, result_width, device=device, dtype=torch.float32)
        fake_results[name] = AffineQuantTargetResult(
            name=name,
            transform=torch.ones(result_width, device=device),
            inverse=torch.ones(result_width, device=device),
            shift=shift,
            transformed_weight=source_weight.clone(),
            folded_bias=fold_bias(
                source.bias.detach().float(),
                source_weight,
                shift.to(torch.float16),
            ),
            stats={"loss": 0.0, "finite": True},
            clipping_bounds=None,
        )
    qcfg = SimpleNamespace(
        bits=4,
        group_size=128,
        sym=False,
        use_matrix=False,
        use_shift=True,
        lwc=True,
        mask_block_size=None,
        alpha=0.5,
        stability_factor=1.0,
        aug_loss=False,
        epochs=0,
        micro_batch=2,
        let_lr=5e-3,
        lwc_lr=1e-2,
        weight_decay=0.0,
        pack_dtype=torch.int32,
    )
    fake_trainer = _fake_trainer_class(fake_results)
    original_current_trainer = processor_module.AffineQuantBlockTrainer
    original_base_trainer = baseline_module.AffineQuantBlockTrainer
    processor_module.AffineQuantBlockTrainer = fake_trainer
    baseline_module.AffineQuantBlockTrainer = fake_trainer

    def _result_run(processor_cls):
        processor = _processor_stub(processor_cls)
        live = _Block(result_width).to(device=device, dtype=torch.bfloat16)
        live.load_state_dict(pristine.state_dict())
        for name, module in (("fc1", live.fc1), ("fc2", live.fc2)):
            named = NamedModule(module, name, "block." + name, 0)
            processor.tasks[name] = {"module": named, "qcfg": qcfg, "fwd_counter": 0}
        ignore = list(pristine.parameters()) + list(live.parameters()) + [x, y]
        for result in fake_results.values():
            for value in (
                result.transform,
                result.inverse,
                result.shift,
                result.transformed_weight,
                result.folded_bias,
            ):
                if torch.is_tensor(value):
                    ignore.append(value)

        def run():
            for name in ("fc1", "fc2"):
                processor_cls._remove_replay(processor.tasks[name]["module"])
            processor._aq_pristine = {0: pristine}
            processor._aq_results = {}
            processor._aq_layer_state = {
                0: {
                    "inputs": [[x]],
                    "kwargs": [{}],
                    "targets": [y],
                    "layer": live,
                    "position_ids": None,
                    "attention_masks": None,
                }
            }
            processor._aq_clean_layer_inputs = {0: [[x]]}
            processor._optimize_and_prepare_layer(0)
            return processor._aq_results

        return run, ignore

    base_result_run, base_result_ignore = _result_run(base_cls)
    cand_result_run, cand_result_ignore = _result_run(cand_cls)
    try:
        _measure_case(
            f"processor_result_{result_width}",
            base_result_run,
            cand_result_run,
            base_result_ignore,
            device=device,
            args=args,
            iters=max(1, args.iters // 2),
            sync=sync,
            warm_device=warm_device,
        )
    finally:
        processor_module.AffineQuantBlockTrainer = original_current_trainer
        baseline_module.AffineQuantBlockTrainer = original_base_trainer

    # EoRA w_wq_diff path --------------------------------------------------
    for diff_width, use_matrix in ((4096, False), (2048, True)):
        generator = torch.Generator(device="cpu").manual_seed(71)
        packed_weight = torch.randn((diff_width, diff_width), generator=generator, dtype=torch.float32)
        grid = encode_weight(packed_weight, bits=4, group_size=128, sym=False)
        inverse = (
            torch.eye(diff_width, dtype=torch.float32)
            if use_matrix
            else torch.linspace(0.25, 1.5, diff_width, dtype=torch.float32)
        )
        result = AffineQuantQuantResult(
            codes=grid.codes.to(device),
            scales=grid.scales.to(device),
            zeros=grid.zeros_packed.to(device),
            inverse=inverse.to(device),
            shift=torch.zeros(diff_width, device=device),
            bias=torch.zeros(diff_width, device=device),
            in_features=diff_width,
            out_features=diff_width,
            bits=4,
            group_size=128,
            sym=False,
            use_matrix=use_matrix,
        )
        replay = AffineQuantLinear(
            bits=4,
            in_features=diff_width,
            out_features=diff_width,
            bias=True,
            group_size=128,
            desc_act=False,
            sym=False,
            pack_dtype=torch.int32,
            dtype=torch.float32,
            backend=BACKEND.AFFINEQUANT_TORCH,
            format=FORMAT.AFFINEQUANT,
            use_matrix=use_matrix,
        )
        replay.pack(linear=None, affinequant_result=result)
        replay = replay.to(device)
        live = nn.Linear(diff_width, diff_width, bias=True).to(device=device, dtype=torch.bfloat16)
        named = NamedModule(live, "fc", "block.fc", 0)
        named.module._aq_replay = replay
        ignore = [
            live.weight,
            result.codes,
            result.scales,
            result.zeros,
            result.inverse,
            result.shift,
            result.bias,
            *replay.buffers(),
        ]

        def _diff_runner(processor_cls):
            processor = _processor_stub(processor_cls)
            processor.calculate_w_wq_diff = True
            processor.draw_progress = lambda *a, **k: None
            processor.record_stat_row = lambda *a, **k: None

            def run():
                processor._aq_results = {"block.fc": result}
                processor.process(named)
                return named.state["w_wq_diff"], named.state["wq"]

            return run

        _measure_case(
            f"w_wq_diff_{diff_width}_{'matrix' if use_matrix else 'diagonal'}",
            _diff_runner(base_cls),
            _diff_runner(cand_cls),
            ignore,
            device=device,
            args=args,
            iters=max(1, args.iters * 2),
            sync=sync,
            warm_device=warm_device,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
