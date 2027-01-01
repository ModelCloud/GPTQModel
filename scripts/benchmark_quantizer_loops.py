#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A/B benchmark for the batched TWLA and Tetra quantization loops.

The baseline arm is loaded from a separate checkout of ``origin/main`` (or
any pre-change revision) into the same process as the candidate arm, so both
arms share the GPU clock state and the ``scripts/bench_ab.py`` noise floor.

Example:
    python scripts/benchmark_quantizer_loops.py \
        --baseline-root /path/to/main-worktree --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from gptqmodel.quantization import tetra as cand_tetra
from gptqmodel.quantization import tetra_codec as cand_codec
from gptqmodel.quantization import twla as cand_twla
from gptqmodel.quantization.config import Fallback, TetraConfig
from scripts.bench_ab import ab, format_result


def _load_base(root: Path):
    def load(name: str, path: Path):
        module = types.ModuleType(name)
        module.__package__ = "gptqmodel.quantization"
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    base_codec = load(
        "gptqmodel.quantization._base_tetra_codec",
        root / "gptqmodel/quantization/tetra_codec.py",
    )
    current = sys.modules.get("gptqmodel.quantization.tetra_codec")
    sys.modules["gptqmodel.quantization.tetra_codec"] = base_codec
    try:
        base_tetra = load(
            "gptqmodel.quantization._base_tetra",
            root / "gptqmodel/quantization/tetra.py",
        )
    finally:
        sys.modules["gptqmodel.quantization.tetra_codec"] = current
    base_twla = load(
        "gptqmodel.quantization._base_twla",
        root / "gptqmodel/quantization/twla.py",
    )
    return base_twla, base_tetra, base_codec


def _spd(width: int, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(width, width, generator=generator)
    return ((matrix @ matrix.mT) / width + torch.eye(width)).to(device)


def _equal(left, right) -> bool:
    if isinstance(left, dict):
        return all(_equal(left[key], right[key]) for key in left)
    return torch.equal(left, right)


def verify(device, base_twla, base_tetra, base_codec) -> None:
    torch.manual_seed(10637)
    cols, rows, group = 300, 64, 128
    weight = torch.randn(rows, cols, device=device) * 0.02
    hessian = _spd(cols, device, 10637)
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    kwargs = {
        "group_size": group,
        "blocksize": group,
        "e2m_iters": 4,
        "metadata_dtype": torch.float16,
    }
    assert _equal(
        cand_twla.twla_block_quantize(weight, hessian, hinv, **kwargs),
        base_twla.twla_block_quantize(weight, hessian, hinv, **kwargs),
    ), "TWLA Hessian output mismatch"
    assert _equal(
        cand_twla.twla_block_quantize(weight, None, None, **kwargs),
        base_twla.twla_block_quantize(weight, None, None, **kwargs),
    ), "TWLA calibration-free output mismatch"

    cols, rows = 384, 64
    weight = torch.randn(rows, cols, device=device) * 0.02
    hessian = _spd(cols, device, 10638)
    layer = nn.Linear(cols, rows, bias=False, device=device)
    for fallback in (False, True):
        cand_task = cand_tetra.Tetra(layer, TetraConfig(search_effort="fast"))
        base_task = base_tetra.Tetra(layer, TetraConfig(search_effort="fast"))
        for task in (cand_task, base_task):
            task.nsamples = 1 if fallback else 10000
            task.expected_nsamples = 10000.0
            task.fallback = Fallback() if fallback else None
        cand_result, _ = cand_task.quantize_weight(weight, hessian, target_dtype=torch.float32)
        base_result, _ = base_task.quantize_weight(weight, hessian, target_dtype=torch.float32)
        for name in ("codes", "row_scales", "gain_centroids", "tail", "quantized_weight"):
            assert torch.equal(
                getattr(cand_result, name), getattr(base_result, name)
            ), f"Tetra fallback={fallback} {name} mismatch"

    generator = torch.Generator().manual_seed(10639)
    blocks = torch.randn(64, 24, generator=generator).to(device)
    scales = torch.sqrt((blocks * blocks).sum(dim=1))
    centroids = torch.tensor([0.98, 1.02], device=device)
    options = {"scale_ratios": (1.0, 1.18), "shrinks": (1.0, 0.85, 0.7)}
    cand_words, cand_points, cand_gains = cand_codec.tetra_encode_blocks(
        blocks, scales, centroids, cand_codec.tetra_tables(device), **options
    )
    base_words, base_points, base_gains = base_codec.tetra_encode_blocks(
        blocks, scales, centroids, base_codec.tetra_tables(device), **options
    )
    assert torch.equal(cand_words, base_words), "Tetra codec words mismatch"
    assert torch.equal(cand_points, base_points), "Tetra codec points mismatch"
    assert torch.equal(cand_gains, base_gains), "Tetra codec gains mismatch"
    print(f"bit-identical verification passed on {device}")


def benchmark(device, base_twla, base_tetra, args) -> None:
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    warm_seconds = 1.5 if device.type == "cuda" else 0.0
    warm_device = device if device.type == "cuda" else None

    def compare(label, baseline, candidate):
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=1,
            warm_gpu_seconds=warm_seconds,
            warm_gpu_device=warm_device,
            sync=sync,
        )
        print(format_result(label, result))

    torch.manual_seed(10637)
    weight = torch.randn(args.rows, args.cols, device=device) * 0.02
    hessian = _spd(args.cols, device, 10637)
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    twla_kwargs = {
        "group_size": args.group_size,
        "blocksize": args.group_size,
        "e2m_iters": args.e2m_iters,
        "metadata_dtype": torch.float16,
    }
    cand_twla.twla_block_quantize(weight, hessian, hinv, **twla_kwargs)
    compare(
        "TWLA final (hessian+feedback)",
        lambda: base_twla.twla_block_quantize(weight, hessian, hinv, **twla_kwargs),
        lambda: cand_twla.twla_block_quantize(weight, hessian, hinv, **twla_kwargs),
    )
    compare(
        "TWLA calibration-free",
        lambda: base_twla.twla_block_quantize(weight, None, None, **twla_kwargs),
        lambda: cand_twla.twla_block_quantize(weight, None, None, **twla_kwargs),
    )

    tetra_weight = torch.randn(args.tetra_rows, args.tetra_cols, device=device) * 0.02
    tetra_hessian = _spd(args.tetra_cols, device, 10638)
    layer = nn.Linear(args.tetra_cols, args.tetra_rows, bias=False, device=device)
    config = TetraConfig(search_effort=args.tetra_search)

    def run_tetra(module, *, fallback: bool):
        task = module.Tetra(layer, config)
        task.nsamples = 1 if fallback else 10000
        task.expected_nsamples = 10000.0
        if fallback:
            task.fallback = Fallback()
        return task.quantize_weight(tetra_weight, tetra_hessian, target_dtype=torch.float32)

    compare(
        "Tetra fallback (independent blocks)",
        lambda: run_tetra(base_tetra, fallback=True),
        lambda: run_tetra(cand_tetra, fallback=True),
    )
    compare(
        "Tetra Hessian feedback",
        lambda: run_tetra(base_tetra, fallback=False),
        lambda: run_tetra(cand_tetra, fallback=False),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--e2m-iters", type=int, default=4)
    parser.add_argument("--tetra-rows", type=int, default=256)
    parser.add_argument("--tetra-cols", type=int, default=384)
    parser.add_argument("--tetra-search", default="fast")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device)
    base_twla, base_tetra, base_codec = _load_base(Path(args.baseline_root))
    verify(device, base_twla, base_tetra, base_codec)
    benchmark(device, base_twla, base_tetra, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
