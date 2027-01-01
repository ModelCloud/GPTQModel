#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure residual GSQ quantization scratch before and after bounding.

Loads baseline copies of ``gsq_qqq``, ``gsq_scalar``, ``gsq_training_affine``
and ``gsq_batching`` from ``--baseline-root`` (a checkout at the base commit)
and alternates baseline and candidate arms in one process for both peak device
memory and latency.  Shapes cover producer-weight reconstruction, grouped QQQ
candidate decode, affine metric construction, affine refinement, affine
hard-code selection and no-mask Llama collation.

Example:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gsq_residual_scratch.py \
        --baseline-root /root/gptqmodel-agents/r23/gsq_residual_base \
        --device cuda:0 --rounds 6 --iters 10
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import statistics
import sys
from functools import partial
from pathlib import Path

import torch

from gptqmodel.quantization import GSQConfig
from gptqmodel.quantization import gsq_batching as cand_batching
from gptqmodel.quantization import gsq_qqq as cand_qqq
from gptqmodel.quantization import gsq_scalar as cand_scalar
from gptqmodel.quantization import gsq_training_affine as cand_affine
from scripts.bench_ab import ab


MIB = 1024 * 1024


def _load_baseline(root: Path, relative: str, name: str):
    path = root / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _affine_digest(result) -> str:
    digest = hashlib.sha256()
    digest.update(_digest(result.weight, result.scales).encode())
    digest.update(repr((result.before, result.after, result.history)).encode())
    return digest.hexdigest()[:12]


def _peak_once(fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak


def _peak_pair(base_fn, cand_fn, *, runs=3):
    base, cand = [], []
    for round_index in range(runs):
        if round_index % 2 == 0:
            base.append(_peak_once(base_fn))
            cand.append(_peak_once(cand_fn))
        else:
            cand.append(_peak_once(cand_fn))
            base.append(_peak_once(base_fn))
    return statistics.median(base), statistics.median(cand)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--skip-refinement", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    baseline_root = Path(args.baseline_root).resolve()
    base_qqq = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_qqq.py",
        "gptqmodel.quantization._baseline_gsq_qqq",
    )
    base_scalar = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_scalar.py",
        "gptqmodel.quantization._baseline_gsq_scalar",
    )
    base_affine = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_training_affine.py",
        "gptqmodel.quantization._baseline_gsq_training_affine",
    )
    base_batching = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_batching.py",
        "gptqmodel.quantization._baseline_gsq_batching",
    )

    print("stage,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,"
          "latency_candidate_ms,speedup,noise_pct,verdict,digest_equal")

    def report(stage, shape, base_fn, cand_fn, base_digest, cand_digest, *, iters=None):
        peak_base, peak_cand = _peak_pair(base_fn, cand_fn)
        timing = ab(
            base_fn, cand_fn, rounds=args.rounds, iters=iters or args.iters,
            warmup=3, warm_gpu_device=device,
        )
        print(
            f"{stage},{shape},{peak_base:.1f},{peak_cand:.1f},"
            f"{timing.baseline.median:.4f},{timing.candidate.median:.4f},"
            f"{timing.speedup:.3f},{timing.noise_floor * 100:.1f},{timing.verdict()},"
            f"{base_digest == cand_digest}",
            flush=True,
        )

    torch.manual_seed(0)
    rows, columns = 2048, 4096
    codes = torch.randint(0, 16, (rows, columns), device=device, dtype=torch.int32)
    scales = (torch.rand(rows, columns // 128, device=device) * 0.05 + 0.01).to(torch.float16)
    channel = torch.rand(rows, device=device, dtype=torch.float32) + 0.5
    for group_size, scales_arg in ((128, scales), (-1, scales[:, :1])):
        base_fn = partial(base_qqq.qqq_codes_to_packer_weight, codes, scales_arg,
                          group_size=group_size, dtype=torch.float16)
        cand_fn = partial(cand_qqq.qqq_codes_to_packer_weight, codes, scales_arg,
                          group_size=group_size, dtype=torch.float16)
        report("producer_weight", f"{rows}x{columns} group={group_size}",
               base_fn, cand_fn, _digest(base_fn()), _digest(cand_fn()))

    base_fn = partial(base_qqq.qqq_candidate_values, codes, scales,
                      group_size=128, in_features=columns, channel_scales=channel)
    cand_fn = partial(cand_qqq.qqq_candidate_values, codes, scales,
                      group_size=128, in_features=columns, channel_scales=channel)
    report("candidate_values", f"{rows}x{columns} grouped-2d",
           base_fn, cand_fn, _digest(base_fn()), _digest(cand_fn()))

    config = GSQConfig(enabled=True, steps=1, candidates=4, max_candidate_bytes=64 * MIB, seed=7)

    def affine_pair(base_mod, cand_mod, *, rows, width, tokens=None, hessian=None):
        group = 64
        w = (torch.randn(rows, width, device=device) * 0.1).to(torch.float16)
        t = (torch.randn(rows, width, device=device) * 0.1).to(torch.float16)
        s = torch.rand(rows, width // group, device=device, dtype=torch.float32) + 0.5
        z = torch.full_like(s, 8)
        g = (torch.arange(width, device=device) // group).to(torch.int32)
        kwargs = {}
        if tokens is not None:
            kwargs["inputs"] = torch.randn(tokens, width, device=device, dtype=torch.float32)
        if hessian is not None:
            kwargs["hessian"] = torch.eye(width, device=device, dtype=torch.float32)
        base_fn = partial(base_mod.refine_affine_scalar, w, s, z, g,
                          target=t, bits=4, config=config, packing="gptq",
                          scale_dtype=torch.float16, **kwargs)
        cand_fn = partial(cand_mod.refine_affine_scalar, w, s, z, g,
                          target=t, bits=4, config=config, packing="gptq",
                          scale_dtype=torch.float16, **kwargs)
        return base_fn, cand_fn

    base_fn, cand_fn = affine_pair(base_scalar, cand_scalar, rows=1, width=2048, tokens=4096)
    report("affine_metric_inputs", "1x2048 tokens=4096",
           base_fn, cand_fn, _affine_digest(base_fn()), _affine_digest(cand_fn()))

    base_fn, cand_fn = affine_pair(base_scalar, cand_scalar, rows=1, width=2048, hessian=2048)
    report("affine_metric_hessian", "1x2048 hessian=2048",
           base_fn, cand_fn, _affine_digest(base_fn()), _affine_digest(cand_fn()))

    if not args.skip_refinement:
        base_fn, cand_fn = affine_pair(base_scalar, cand_scalar, rows=256, width=4096, hessian=4096)
        report("affine_refine", "256x4096 hessian",
               base_fn, cand_fn, _affine_digest(base_fn()), _affine_digest(cand_fn()),
               iters=max(3, args.iters // 2))
        base_fn, cand_fn = affine_pair(base_scalar, cand_scalar, rows=256, width=4096, tokens=2048)
        report("affine_refine", "256x4096 tokens=2048",
               base_fn, cand_fn, _affine_digest(base_fn()), _affine_digest(cand_fn()),
               iters=max(3, args.iters // 2))

    rows, columns, group, bits = 2048, 4096, 128, 4
    generator = torch.Generator(device=device).manual_seed(23)
    codes_h = torch.randint(0, 2**bits, (rows, columns), generator=generator, device=device)
    scales_h = torch.rand(rows, columns // group, generator=generator, device=device) * 0.5 + 0.5
    zeros_h = torch.randint(0, 2**bits, (rows, columns // group), generator=generator,
                            device=device).float()
    noise_h = torch.randn(5, rows, columns, generator=generator, device=device, dtype=scales_h.dtype)
    base_module = base_affine.GSQAffineTrainingModule(
        codes_h, scales_h, zeros_h, group, bits=bits, noise=noise_h,
    )
    cand_module = cand_affine.GSQAffineTrainingModule(
        codes_h, scales_h, zeros_h, group, bits=bits, noise=noise_h,
    )
    report("affine_hard_codes", f"{rows}x{columns} bits=4",
           base_module.hard_codes, cand_module.hard_codes,
           _digest(base_module.hard_codes()), _digest(cand_module.hard_codes()),
           iters=max(3, args.iters // 2))
    del base_module, cand_module, codes_h, scales_h, zeros_h, noise_h
    torch.cuda.empty_cache()

    length, width, heads = 4096, 16, 8
    hidden = [torch.randn(1, length, width, device=device, dtype=torch.float16) for _ in range(2)]
    cos = torch.randn(1, length, heads, device=device, dtype=torch.float16)
    sin = torch.randn(1, length, heads, device=device, dtype=torch.float16)
    documents = [(hidden[i], {"position_embeddings": (cos, sin)}) for i in range(2)]
    base_fn = partial(base_batching.collate_llama_documents, documents,
                      device=device, implicit_causal=False)
    cand_fn = partial(cand_batching.collate_llama_documents, documents,
                      device=device, implicit_causal=False)

    def collate_digest(result):
        hidden_batch, kwargs, _ = result
        digest = hashlib.sha256()
        digest.update(_digest(hidden_batch, kwargs["attention_mask"],
                              kwargs["position_ids"]).encode())
        for tensor in kwargs["position_embeddings"]:
            digest.update(_digest(tensor).encode())
        return digest.hexdigest()[:12]

    report("collate_documents", "2x4096 no-mask",
           base_fn, cand_fn, collate_digest(base_fn()), collate_digest(cand_fn()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
