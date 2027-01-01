#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GSQ Paro basis/refine and affine-export scratch.

The benchmark loads the baseline copies of ``gsq_paro`` and
``gsq_training_affine`` from ``--baseline-root`` (a checkout at the base
commit) and alternates baseline and candidate arms in one process for both
peak device memory and latency.  The inference sentinel times a
``ParoTritonLinear`` decode and prefill to show the runtime path is unchanged.

Run from the candidate checkout:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gsq_paro_scratch.py \
        --baseline-root /path/to/base-checkout --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import statistics
import sys
from pathlib import Path

import torch

from gptqmodel.quantization.config import GSQConfig
from gptqmodel.quantization.paro.optimization import ParoOptimizationResult
from gptqmodel.utils.paro import build_identity_rotation_buffers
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


def _load_baseline_module(root: Path, relative: str, name: str, package: str):
    path = root / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak_once(fn):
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


def _paro_fixture(out_features, in_features, tokens, *, group=128, krot=8, seed=0,
                  device="cuda", dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=dtype,
    )
    inputs = torch.randn(tokens, in_features, generator=generator).to(device=device, dtype=dtype)
    clean = torch.randn(tokens, in_features, generator=generator).to(device=device, dtype=dtype)
    groups = in_features // group
    pairs = torch.argsort(
        torch.rand(krot, groups, group, generator=generator), dim=-1,
    ).reshape(krot, in_features).to(device=device, dtype=torch.int64)
    theta = (torch.rand(krot, in_features // 2, generator=generator) * 0.2 - 0.1).to(
        device=device, dtype=dtype,
    )
    channel_scales = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(
        device=device, dtype=dtype,
    )
    groups = (in_features + group - 1) // group
    pack_weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=torch.float16,
    )
    pseudo_weight = torch.randn(out_features, in_features, generator=generator).to(
        device=device, dtype=torch.float32,
    )
    q_scales = (torch.rand(out_features, groups, generator=generator) * 0.02 + 0.01).to(
        device=device, dtype=torch.float32,
    )
    q_zeros = torch.randint(0, 16, (out_features, groups), generator=generator).float().to(device)
    result = ParoOptimizationResult(
        pseudo_weight, pack_weight, q_scales, q_zeros, pairs, theta, channel_scales,
        0.0, 0.0, False,
    )
    return weight, inputs, clean, result


def _build_paro_triton(cls, device, in_features=4096, out_features=4096, krot=8):
    module = cls(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=in_features, out_features=out_features, bias=True,
        register_buffers=True, krot=krot,
    ).to(device=device, dtype=torch.float16)
    torch.manual_seed(0)
    module.qweight.copy_(torch.randint(-(2**31), 2**31 - 1, module.qweight.shape, dtype=torch.int32, device=device))
    module.qzeros.copy_(torch.randint(-(2**31), 2**31 - 1, module.qzeros.shape, dtype=torch.int32, device=device))
    module.scales.copy_(
        (torch.rand(module.scales.shape, dtype=torch.float32, device=device) * 0.5 + 0.25).to(module.scales.dtype)
    )
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features, group_size=128, krot=krot, dtype=torch.float16, device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    baseline_root = Path(args.baseline_root).resolve()
    base_paro = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_paro.py",
        "gptqmodel.quantization._baseline_gsq_paro",
    )
    base_affine = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_training_affine.py",
        "gptqmodel.quantization._baseline_gsq_training_affine",
    )
    from gptqmodel.quantization import gsq_paro as cand_paro
    from gptqmodel.quantization import gsq_training_affine as cand_affine

    print("stage,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,latency_candidate_ms,"
          "speedup,noise_pct,verdict,digest_equal")

    def report(stage, shape, base_fn, cand_fn, digest_base, digest_cand, *, iters=None):
        peak_base, peak_cand = _peak_pair(base_fn, cand_fn)
        result = ab(
            base_fn, cand_fn, rounds=args.rounds,
            iters=iters or args.iters, warmup=3,
            warm_gpu_device=device,
        )
        print(
            f"{stage},{shape},{peak_base:.1f},{peak_cand:.1f},"
            f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
            f"{result.speedup:.3f},{result.noise_floor * 100:.1f},{result.verdict()},"
            f"{digest_base == digest_cand}",
            flush=True,
        )

    for tokens in (16, 2048):
        weight, inputs, _, result = _paro_fixture(2048, 4096, tokens, device=device)
        def base_basis(weight=weight, inputs=inputs, result=result):
            return base_paro.paro_gsq_basis(
                weight, inputs, result.pairs, result.theta, result.channel_scales,
                group_size=128, storage_dtype=torch.float16,
            )
        def cand_basis(weight=weight, inputs=inputs, result=result):
            return cand_paro.paro_gsq_basis(
                weight, inputs, result.pairs, result.theta, result.channel_scales,
                group_size=128, storage_dtype=torch.float16,
            )
        digest_base = _digest(*base_basis())
        digest_cand = _digest(*cand_basis())
        report("basis", f"2048x4096 tokens={tokens}", base_basis, cand_basis, digest_base, digest_cand)
        del weight, inputs, result

    for out_features, in_features, tokens, with_teacher in (
        (14336, 4096, 512, False),
        (2048, 4096, 2048, True),
    ):
        weight, inputs, clean, result = _paro_fixture(out_features, in_features, tokens, device=device)
        config = GSQConfig(enabled=True, steps=1, candidates=4, learning_rate=0.1, seed=3)
        teacher_inputs = clean if with_teacher else None
        def base_refine(result=result, weight=weight, inputs=inputs, config=config,
                        teacher_inputs=teacher_inputs):
            return base_paro.refine_paro_export(
                result, teacher=weight, inputs=inputs, group_size=128, config=config,
                storage_dtype=torch.float16, teacher_inputs=teacher_inputs,
            )
        def cand_refine(result=result, weight=weight, inputs=inputs, config=config,
                        teacher_inputs=teacher_inputs):
            return cand_paro.refine_paro_export(
                result, teacher=weight, inputs=inputs, group_size=128, config=config,
                storage_dtype=torch.float16,
                teacher_inputs=teacher_inputs,
            )
        base_out = base_refine()
        cand_out = cand_refine()
        digest_base = _digest(*(base_out[k] for k in ("pack_weight", "pseudo_weight", "q_scales", "q_zeros")))
        digest_cand = _digest(*(cand_out[k] for k in ("pack_weight", "pseudo_weight", "q_scales", "q_zeros")))
        label = "teacher_inputs" if with_teacher else "no_teacher_inputs"
        report(
            "refine_export", f"{out_features}x{in_features} tokens={tokens} {label}",
            base_refine, cand_refine, digest_base, digest_cand, iters=max(5, args.iters // 2),
        )
        del weight, inputs, clean, result, base_out, cand_out
        torch.cuda.empty_cache()

    rows, columns, group = 2048, 4096, 128
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (rows, columns), generator=generator).to(device)
    scales = (torch.rand(rows, columns // group, generator=generator) * .05 + .01).to(
        device=device, dtype=torch.float16,
    )
    zeros = torch.randint(0, 16, (rows, columns // group), generator=generator).float().to(device)
    groups = (torch.arange(columns, device=device) // group).to(torch.int32)
    def base_prepare(codes=codes, scales=scales, zeros=zeros, groups=groups):
        return base_affine.prepare_affine_export(
            codes, scales, zeros, groups, bits=4, packing="awq_gemm", scale_dtype=torch.float16,
        )
    def cand_prepare(codes=codes, scales=scales, zeros=zeros, groups=groups):
        return cand_affine.prepare_affine_export(
            codes, scales, zeros, groups, bits=4, packing="awq_gemm", scale_dtype=torch.float16,
        )
    digest_base = _digest(base_prepare()["weight"])
    digest_cand = _digest(cand_prepare()["weight"])
    report("prepare_affine_export", f"{rows}x{columns}", base_prepare, cand_prepare, digest_base, digest_cand)

    noise = torch.randn(5, rows, columns, generator=generator).to(device=device, dtype=torch.float16)
    def base_construct(codes=codes, scales=scales, zeros=zeros, noise=noise):
        return base_affine.GSQAffineTrainingModule(codes, scales, zeros, group, bits=4, noise=noise)
    def cand_construct(codes=codes, scales=scales, zeros=zeros, noise=noise):
        return cand_affine.GSQAffineTrainingModule(codes, scales, zeros, group, bits=4, noise=noise)
    def module_digest(module):
        return _digest(*(getattr(module, name) for name in ("candidates", "valid", "initial", "logits", "scales", "zeros")))
    base_mod, cand_mod = base_construct(), cand_construct()
    digest_base = module_digest(base_mod)
    digest_cand = module_digest(cand_mod)
    del base_mod, cand_mod
    torch.cuda.empty_cache()
    report(
        "affine_module_construct", f"{rows}x{columns} bits=4",
        base_construct, cand_construct, digest_base, digest_cand, iters=max(3, args.iters // 4),
    )

    if not args.skip_inference:
        from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
        base_triton = _load_baseline_module(
            baseline_root, "gptqmodel/nn_modules/qlinear/paro_triton.py",
            "gptqmodel.nn_modules.qlinear._baseline_paro_triton",
            "gptqmodel.nn_modules.qlinear",
        )
        for name, cls in (("base", base_triton.ParoTritonLinear), ("candidate", ParoTritonLinear)):
            module = _build_paro_triton(cls, device)
            for rows, label in ((1, "decode"), (2048, "prefill")):
                inputs = torch.randn(rows, 4096, device=device, dtype=torch.float16)
                with torch.inference_mode():
                    def forward(inputs=inputs, module=module):
                        return module(inputs)
                    peak = _peak_once(forward)
                    timing = ab(forward, forward, rounds=args.rounds, iters=args.iters,
                                warmup=3, warm_gpu_device=device)
                    digest = _digest(forward())
                print(
                    f"inference_{name},{label},{rows}x4096->4096,{peak:.1f},{peak:.1f},"
                    f"{timing.baseline.median:.4f},{timing.candidate.median:.4f},"
                    f"1.000,{timing.noise_floor * 100:.1f},{timing.verdict()},{digest}",
                    flush=True,
                )
                del inputs
            del module
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
