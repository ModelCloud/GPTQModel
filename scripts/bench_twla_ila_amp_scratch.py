#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for the TWLA ILA-AMP validation search.

The baseline arm is loaded from a separate checkout of the pre-change tree and
the candidate arm from this tree, in one process.  Both arms run through
``scripts/bench_ab.py`` with alternating round order.  Peak is the CUDA
allocator delta above the preallocated CPU model.

Example:
    CUDA_VISIBLE_DEVICES=4 python scripts/bench_twla_ila_amp_scratch.py \
        --baseline-root /root/gptqmodel-agents/r19/twla_processor_base \
        --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch import nn

from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024


def _load_baseline_processor(root: Path):
    path = root / "gptqmodel/looper/twla_processor.py"
    module = types.ModuleType("gptqmodel.looper._base_twla_processor")
    module.__package__ = "gptqmodel.looper"
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class _ToyLM(nn.Module):
    def __init__(self, modules, pad_numel: int):
        super().__init__()
        self.layers = nn.ModuleList()
        for module in modules:
            block = nn.Module()
            block.proj = module
            self.layers.append(block)
        self.embed = nn.Embedding(16, 16)
        self.head = nn.Linear(16, 16)
        self.extra = nn.Parameter(torch.zeros(pad_numel))

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        hidden = self.embed(input_ids).mean(dim=1)
        for block in self.layers:
            hidden = hidden + block.proj(hidden)
        logits = self.head(hidden).unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss)


def _make_kernel(seed: int):
    from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
    from gptqmodel.quantization.twla import pack_trits

    kernel = TwlaTorchLinear(
        bits=2,
        in_features=16,
        out_features=16,
        bias=False,
        group_size=16,
        sym=False,
        desc_act=False,
        dtype=torch.float32,
        bias_dtype=torch.float32,
        register_buffers=False,
    )
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(16, 16, generator=generator) * 0.2
    trits = torch.sign(weight) * (weight.abs() > 0.1)
    kernel.pack(
        linear=nn.Linear(16, 16, bias=False),
        qweight=pack_trits(trits),
        scales=torch.full((1, 16), 0.1),
        shifts=torch.zeros((1, 16)),
        g_idx=torch.zeros(16, dtype=torch.int32),
        kotms_enabled=False,
        act_bits=16,
    )
    return kernel


def _make_model(extra_mib: int):
    from gptqmodel.quantization.config import OffloadConfig, TWLAConfig

    torch.manual_seed(1234)
    pad_numel = extra_mib * _MIB // 4
    model = SimpleNamespace(
        model=_ToyLM([_make_kernel(41), _make_kernel(42)], pad_numel)
    )
    cfg = TWLAConfig(
        ila_amp=True,
        ila_amp_candidates=(2, 4, 8),
        ila_amp_avg_bits=4.0,
        ila_amp_rows=2,
        ila_amp_seq_len=4,
        offload=OffloadConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(43)
    input_ids = torch.randint(0, 16, (2, 4), generator=generator)
    return model, cfg, (input_ids, torch.ones_like(input_ids))


def _peak_mib(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    torch.cuda.empty_cache()
    return peak / _MIB


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--extra-mib", type=int, default=64)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("this benchmark needs CUDA")
    torch.cuda.set_device(torch.device(args.device))

    base_module = _load_baseline_processor(args.baseline_root)
    import gptqmodel.looper.twla_processor as cand_module

    model_base, cfg, batch = _make_model(args.extra_mib)
    model_cand, _, _ = _make_model(args.extra_mib)

    def run_base():
        return base_module.apply_ila_amp(model_base, cfg, batch)

    def run_candidate():
        return cand_module.apply_ila_amp(model_cand, cfg, batch)

    base_summary = run_base()
    cand_summary = run_candidate()
    if base_summary["bits"] != cand_summary["bits"]:
        print(
            f"note: selection differs: base={base_summary['bits']} "
            f"candidate={cand_summary['bits']}"
        )
    print(
        "bits:",
        cand_summary["bits"],
        "objective:",
        cand_summary["objective"],
    )

    peak_before = _peak_mib(run_base)
    peak_after = _peak_mib(run_candidate)
    result = ab(
        run_base,
        run_candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=1,
        warm_gpu_seconds=1.0,
    )
    print(
        f"peak {peak_before:.1f} -> {peak_after:.1f} MiB; "
        + format_result("", result).lstrip(": ")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
