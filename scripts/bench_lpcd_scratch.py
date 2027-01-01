#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure alternating LPCD transient scratch and latency before/after.

The baseline arm loads ``gptqmodel/quantization/lpcd.py`` and
``gptqmodel/looper/lpcd_pairs.py`` from a separate checkout of ``origin/main``
(or any pre-change revision). Both arms then run in one process on identical
resident inputs so peak live bytes share the allocator and GPU clock state.
Peak live bytes come from a ``TorchDispatchMode`` storage probe; latency uses
the alternating protocol in ``scripts/bench_ab.py``.

Example::

    CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python \\
        scripts/bench_lpcd_scratch.py --baseline-root /path/to/base-worktree \\
        --device cuda --cases mlp-decode,qk-prefill,vo-prefill
"""

from __future__ import annotations

import argparse
import gc
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper import lpcd_pairs as candidate_pairs
from gptqmodel.quantization import lpcd as candidate_lpcd
from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024
CASES = {
    "mlp-decode": {"mode": "mlp", "hidden": 1024, "intermediate": 2048, "tokens": 128},
    "mlp-prefill": {"mode": "mlp", "hidden": 2048, "intermediate": 4096, "tokens": 512},
    "qk-decode": {"mode": "qk", "heads": 8, "head_dim": 64, "tokens": 128},
    "qk-prefill": {"mode": "qk", "heads": 8, "head_dim": 64, "tokens": 2048},
    "vo-decode": {"mode": "vo", "heads": 8, "head_dim": 64, "tokens": 128},
    "vo-prefill": {"mode": "vo", "heads": 8, "head_dim": 64, "tokens": 2048},
}


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors created by the probed call."""

    def __init__(self, ignore: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        self._refs: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.peak = 0

    def _clean(self) -> None:
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result) -> None:
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                if value.numel() == 0:
                    continue
                storage = value.untyped_storage()
                pointer = storage.data_ptr()
                if pointer not in self._refs and pointer not in self._ignore:
                    self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _load_baseline(root: Path):
    """Load the pre-change LPCD modules under private names."""
    import gptqmodel.quantization as quant_pkg

    lpcd_name = "gptqmodel.quantization._base_lpcd"
    pairs_name = "gptqmodel.looper._base_lpcd_pairs"
    lpcd_path = root / "gptqmodel/quantization/lpcd.py"
    pairs_path = root / "gptqmodel/looper/lpcd_pairs.py"

    lpcd = types.ModuleType(lpcd_name)
    lpcd.__package__ = "gptqmodel.quantization"
    lpcd.__file__ = str(lpcd_path)
    sys.modules[lpcd_name] = lpcd
    exec(compile(lpcd_path.read_text(), str(lpcd_path), "exec"), lpcd.__dict__)

    previous_lpcd = sys.modules.get("gptqmodel.quantization.lpcd")
    previous_attr = getattr(quant_pkg, "lpcd", None)
    sys.modules["gptqmodel.quantization.lpcd"] = lpcd
    setattr(quant_pkg, "lpcd", lpcd)
    try:
        pairs = types.ModuleType(pairs_name)
        pairs.__package__ = "gptqmodel.looper"
        pairs.__file__ = str(pairs_path)
        sys.modules[pairs_name] = pairs
        exec(compile(pairs_path.read_text(), str(pairs_path), "exec"), pairs.__dict__)
    finally:
        if previous_lpcd is None:
            sys.modules.pop("gptqmodel.quantization.lpcd", None)
        else:
            sys.modules["gptqmodel.quantization.lpcd"] = previous_lpcd
        if previous_attr is None:
            if hasattr(quant_pkg, "lpcd"):
                delattr(quant_pkg, "lpcd")
        else:
            quant_pkg.lpcd = previous_attr
    return SimpleNamespace(lpcd=lpcd, pairs=pairs)


def _grid(lpcd_module, weight, generator):
    scales = (torch.rand(weight.shape, generator=generator) * 0.01 + 0.005).to(weight.device)
    zeros = torch.zeros_like(weight, dtype=torch.int64)
    return lpcd_module.GPTQGrid(scales, zeros, 7)


def _build_state(arm, case: dict, device: torch.device):
    generator = torch.Generator().manual_seed(97)
    mode = case["mode"]
    layout = None
    if mode == "mlp":
        hidden, intermediate, tokens = case["hidden"], case["intermediate"], case["tokens"]
        weights = {
            "mlp.up": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(device),
            "mlp.down": (torch.randn(hidden, intermediate, generator=generator) * 0.1).to(device),
            "mlp.gate": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(device),
        }
        grids = {
            name: _grid(arm.lpcd, weights[name], generator)
            for name in ("mlp.up", "mlp.down")
        }
        inputs = torch.randn(tokens, hidden, generator=generator).to(device)
        keep = torch.ones(tokens, dtype=torch.bool, device=device)
        residual = torch.randn(tokens, hidden, generator=generator).to(device)
        target = torch.randn(tokens, hidden, generator=generator).to(device)
        rows = candidate_pairs.ScopeRows(inputs, keep, residual, target)
        layer = types.SimpleNamespace(mlp=types.SimpleNamespace(act_fn=torch.nn.functional.silu))
        names = ("mlp.up", "mlp.down")
        ignore = (
            *weights.values(), inputs, keep, residual, target,
            *(tensor for name in names for tensor in (grids[name].scales, grids[name].zeros)),
        )
    else:
        heads, head_dim, tokens = case["heads"], case["head_dim"], case["tokens"]
        hidden = heads * head_dim
        weights = {
            name: (torch.randn(hidden, hidden, generator=generator) * 0.1).to(device)
            for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out")
        }
        grids = {name: _grid(arm.lpcd, weights[name], generator) for name in weights}
        inputs = torch.randn(tokens, hidden, generator=generator).to(device)
        keep = torch.ones(tokens, dtype=torch.bool, device=device)
        residual = torch.randn(tokens, hidden, generator=generator).to(device)
        target = torch.randn(tokens, hidden, generator=generator).to(device)
        cosine = torch.randn(tokens, head_dim // 2, generator=generator).to(device)
        sine = torch.randn(tokens, head_dim // 2, generator=generator).to(device)
        allowed = torch.tril(torch.ones(tokens, tokens, dtype=torch.bool)).to(device)
        bias = (torch.randn(tokens, tokens, generator=generator) * 0.01).to(device)
        positions = torch.arange(tokens, device=device)
        attn = candidate_pairs.AttnRows(
            cosine, sine, allowed, bias,
            torch.randn(tokens, hidden, generator=generator).to(device),
            torch.randn(tokens, hidden, generator=generator).to(device),
            positions,
        )
        rows = candidate_pairs.ScopeRows(inputs, keep, residual, target, attn)
        layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(
            q_norm=None, k_norm=None, head_dim=head_dim, scaling=head_dim ** -0.5,
            config=types.SimpleNamespace(clip_qkv=None), attn_logit_softcapping=None,
            scale_queries=None,
        ))
        layout = types.SimpleNamespace(
            norm_layout="tokens_heads", interleaved=False, clip_qkv=False, gated_query=False,
        )
        names = (
            ("self_attn.q", "self_attn.k") if mode == "qk"
            else ("self_attn.v", "self_attn.out")
        )
        ignore = (
            *weights.values(), inputs, keep, residual, target, cosine, sine,
            allowed, bias, attn.q, attn.k, positions,
            *(tensor for name in weights for tensor in (grids[name].scales, grids[name].zeros)),
        )
    initial = dict(weights)
    backup = {name: value.clone() for name, value in weights.items()}
    return SimpleNamespace(
        arm=arm, case=case, device=device, weights=weights, grids=grids, rows=rows,
        layer=layer, layout=layout, names=names, initial=initial, backup=backup,
        ignore=ignore,
    )


def _reset(state):
    with torch.no_grad():
        for name, original in state.initial.items():
            state.weights[name] = original
            original.copy_(state.backup[name])


def _run(state):
    _reset(state)
    case = state.case
    biases = dict.fromkeys(state.weights)
    if case["mode"] == "mlp":
        losses = state.arm.pairs._mlp_losses(
            state.layer, state.weights, biases, [(state.rows, state.rows)], nn.Identity(),
        )
    else:
        losses = state.arm.pairs._attn_losses(
            case["mode"], state.layer, state.weights, biases,
            [(state.rows, state.rows)], state.device, state.layout, nn.Identity(),
        )
    config = types.SimpleNamespace(alt_steps=1, gd_steps=2, gd_base_lr=0.1, perccorr=0.5)
    state.arm.lpcd.alternating_projection(
        state.weights, state.grids, state.names, losses, config,
    )


def _live_peak_mib(state):
    _run(state)
    _reset(state)
    gc.collect()
    if state.device.type == "cuda":
        torch.cuda.synchronize(state.device)
        torch.cuda.empty_cache()
    probe = _LiveBytesProbe(state.ignore)
    with probe:
        _run(state)
    _reset(state)
    return probe.peak / MIB


def _cuda_peak_mib(state):
    if state.device.type != "cuda":
        return None
    _run(state)
    _reset(state)
    gc.collect()
    torch.cuda.synchronize(state.device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(state.device)
    before = torch.cuda.memory_allocated(state.device)
    _run(state)
    torch.cuda.synchronize(state.device)
    peak = torch.cuda.max_memory_allocated(state.device) - before
    _reset(state)
    return peak / MIB


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.set_device(device)
    baseline = _load_baseline(Path(args.baseline_root))
    candidate = SimpleNamespace(lpcd=candidate_lpcd, pairs=candidate_pairs)
    selected = [name.strip() for name in args.cases.split(",") if name.strip()]
    unknown = set(selected) - set(CASES)
    if unknown:
        parser.error(f"unknown cases: {sorted(unknown)}")
    for name in selected:
        case = CASES[name]
        base_state = _build_state(baseline, case, device)
        cand_state = _build_state(candidate, case, device)
        base_peak = _live_peak_mib(base_state)
        cand_peak = _live_peak_mib(cand_state)
        base_cuda = _cuda_peak_mib(base_state)
        cand_cuda = _cuda_peak_mib(cand_state)
        result = ab(
            lambda: _run(base_state), lambda: _run(cand_state),
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
            sync=torch.cuda.synchronize if is_cuda else None,
            warm_gpu_seconds=1.5 if is_cuda else 0.0,
            warm_gpu_device=device if is_cuda else None,
        )
        line = (
            f"{name:12s} live {base_peak:7.2f} -> {cand_peak:7.2f} MiB "
            f"(saved {base_peak - cand_peak:7.2f})"
        )
        if base_cuda is not None:
            line += (
                f" | cuda {base_cuda:7.2f} -> {cand_cuda:7.2f} MiB "
                f"(saved {base_cuda - cand_cuda:7.2f})"
            )
        print(line)
        print("  " + format_result(name, result))


if __name__ == "__main__":
    main()
