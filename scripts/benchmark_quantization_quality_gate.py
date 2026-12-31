#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end quality gate: dense vs quantized PPL, KLD and greedy generation.

This is an opt-in measurement, not a unit test. It downloads a small instruct
model, quantizes it with the requested methods on the same fixed WikiText-2
slices, reloads each checkpoint, and compares it with the dense reference:

* PPL from ``model.measure()`` on a fixed window/stride;
* mean KLD, top-k overlap and logit RMSE on the same sampled positions;
* greedy 32-token continuations for three fixed prompts, including the first
  divergent token index.

Usage::

    python scripts/benchmark_quantization_quality_gate.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --device cuda:1 \
        --output artifacts/quantization_quality_gate.json

The script needs the Hugging Face model cache and WikiText-2. Set
``HF_DATASETS_OFFLINE=1`` after the dataset is cached.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.measure import (
    KLDConfig,
    MeasureConfig,
    PPLConfig,
    RMSEConfig,
    TOPKConfig,
)
from gptqmodel.quantization.config import (
    AWQConfig,
    DuQuantConfig,
    GPTQConfig,
    LPCDConfig,
    MDBFConfig,
    NF12Config,
    NVFP4Config,
    OmniQuantConfig,
    QEPConfig,
    RTNConfig,
    SqueezeLLMConfig,
    TesseraQConfig,
)
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
PROMPTS = (
    "What is the capital of France?",
    "Explain in one sentence why the sky is blue.",
    "Write a short greeting.",
)
LPCD_PAIRS = {
    "lpcd_qk4": ("qk",),
    "lpcd_vo4": ("vo",),
    "lpcd_ud4": ("ud",),
    "lpcd_pairs4": ("qk", "vo", "ud"),
}
ALL_CONFIGS = (
    "gptq4", "gptq4_desc_act", "gptq3", "gptq4_asym", "rtn4", "rtn4_asym", "awq4", "awq4_sym", "nf12", "nvfp4",
    "sq4", "sq4_dense", "sq3", "sq3_dense", "sq4_iqr",
    "tesseraq4", "tesseraq2",
    "qep4", "lpcd4", "qep_lpcd4", *LPCD_PAIRS, "mdbf",
    "omniquant4", "omniquant3", "omniquant4_lwc", "omniquant4_let",
    "duquant4", "duquant4_rtn",
)


def _load_wikitext_split(split: str) -> str:
    """Read a WikiText-2 split from the HF cache, then fall back to download."""

    try:
        from datasets import load_dataset

        dataset = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split=split)
        rows = dataset["text"]
    except Exception:
        from datashoal.hf_compat import load_dataset as load_dataset_shoal

        dataset = load_dataset_shoal(
            WIKITEXT_ID, WIKITEXT_CONFIG, split=split, local_only=False
        )
        rows = [row["text"] for row in dataset]
    return "\n\n".join(text for text in rows if text.strip())


def _token_ids(tokenizer, text: str, limit: int) -> torch.Tensor:
    return tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=limit,
    ).input_ids[0]


def _build_config(
    name: str,
    device: str,
    *,
    mdbf_target_bits=1.5,
    mdbf_admm_steps=16,
    mdbf_admm_reg=0.03,
    omniquant_epochs=20,
    omniquant_lwc_lr=5e-3,
    omniquant_let_lr=1e-2,
    omniquant_alpha=0.5,
    tesseraq_thresholds=(0.8, 0.65, 0.5, 0.43, 0.38, 0.34, 0.3, 0.27, 0.24, 0.21, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02, 0.01, 0.005),
    tesseraq_iterations=250,
    tesseraq_batch_size=4,
    duquant_steps=256,
    duquant_shared_rotation=False,
    duquant_block_size=128,
):
    common = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "device": device,
        "calibration_data_device": device,
        "offload_to_disk": False,
    }
    if name == "gptq4":
        return GPTQConfig(**common), BACKEND.GPTQ_TORCH
    if name == "gptq4_asym":
        return GPTQConfig(**{**common, "sym": False}), BACKEND.GPTQ_TORCH
    if name == "gptq4_desc_act":
        return GPTQConfig(**{**common, "desc_act": True}), BACKEND.GPTQ_TORCH
    if name == "gptq3":
        return GPTQConfig(**{**common, "bits": 3}), BACKEND.GPTQ_TORCH
    if name in ("qep4", "lpcd4", "qep_lpcd4"):
        return GPTQConfig(
            **common,
            qep=QEPConfig() if name in ("qep4", "qep_lpcd4") else None,
            lpcd=LPCDConfig() if name in ("lpcd4", "qep_lpcd4") else None,
        ), BACKEND.GPTQ_TORCH
    if name in LPCD_PAIRS:
        lpcd = LPCDConfig(
            enable_residual=False, **{f"enable_{mode}": True for mode in LPCD_PAIRS[name]},
        )
        return GPTQConfig(**common, lpcd=lpcd), BACKEND.GPTQ_TORCH
    if name == "mdbf":
        return MDBFConfig(
            target_bits=mdbf_target_bits, admm_steps=mdbf_admm_steps, admm_reg=mdbf_admm_reg,
            placement=PlacementConfig(device=device), offload_to_disk=False,
        ), BACKEND.MDBF_TORCH
    if name == "awq4":
        # Match AutoAWQ's default `zero_point=True` (asymmetric).
        return AWQConfig(**{**common, "sym": False}), BACKEND.AWQ_TORCH
    if name == "awq4_sym":
        return AWQConfig(**common), BACKEND.AWQ_TORCH
    if name == "rtn4":
        return RTNConfig(**common), BACKEND.GPTQ_TORCH
    if name == "rtn4_asym":
        return RTNConfig(**{**common, "sym": False}), BACKEND.GPTQ_TORCH
    if name in ("omniquant4", "omniquant3", "omniquant4_lwc", "omniquant4_let"):
        bits = 3 if name == "omniquant3" else 4
        return (
            OmniQuantConfig(
                bits=bits,
                group_size=128,
                sym=False,
                desc_act=False,
                placement=PlacementConfig(device=device),
                calibration_data_device=device,
                offload_to_disk=False,
                epochs=omniquant_epochs,
                lwc_lr=omniquant_lwc_lr,
                let_lr=omniquant_let_lr,
                alpha=omniquant_alpha,
                lwc=name != "omniquant4_let",
                let=name != "omniquant4_lwc",
            ),
            BACKEND.GPTQ_TORCH,
        )
    if name == "nf12":
        return (
            NF12Config(
                placement=PlacementConfig(device=device),
                calibration_data_device=device,
                offload_to_disk=False,
            ),
            BACKEND.NF12,
        )
    if name == "nvfp4":
        return (
            NVFP4Config(
                placement=PlacementConfig(device=device),
                calibration_data_device=device,
                offload_to_disk=False,
            ),
            BACKEND.AUTO,
        )
    if name in ("duquant4", "duquant4_rtn"):
        rtn = name == "duquant4_rtn"
        return (
            DuQuantConfig(
                bits=4,
                activation_bits=4,
                group_size=-1,
                desc_act=False,
                sym=False,
                block_size=duquant_block_size,
                max_rotation_steps=0 if rtn else duquant_steps,
                permutation_rounds=0 if rtn else 1,
                alpha=0.6,
                clip_ratio_activation=0.9,
                clip_ratio_weight=0.8,
                rotation_seed=0,
                shared_rotation=duquant_shared_rotation,
                smoothing=not rtn,
                placement=PlacementConfig(device=device),
                calibration_data_device=device,
                offload_to_disk=False,
            ),
            BACKEND.DUQUANT_TORCH,
        )
    if name in ("sq4", "sq4_dense", "sq3", "sq3_dense", "sq4_iqr"):
        bits = 3 if name.startswith("sq3") else 4
        dense = name.endswith("_dense")
        iqr = name.endswith("_iqr")
        return (
            SqueezeLLMConfig(
                bits=bits,
                sensitivity_percent=0.0 if dense else 0.05,
                outlier_mode="iqr" if iqr else "percent",
                outlier_percent=0.0 if dense else 0.4,
                placement=PlacementConfig(device=device),
                calibration_data_device=device,
                offload_to_disk=False,
            ),
            BACKEND.SQUEEZELLM_TORCH,
        )
    if name in ("tesseraq4", "tesseraq2"):
        bits = 4 if name == "tesseraq4" else 2
        return (
            TesseraQConfig(
                **{**common, "bits": bits, "sym": False},
                thresholds=tuple(tesseraq_thresholds),
                rounds=len(tesseraq_thresholds),
                iterations=tesseraq_iterations,
                batch_size=tesseraq_batch_size,
            ),
            BACKEND.GPTQ_TORCH,
        )
    raise ValueError(f"unknown config {name!r}")


def _measure(model, reference, eval_ids: torch.Tensor, args) -> Dict[str, Any]:
    report = model.measure(
        MeasureConfig(
            metrics=(
                PPLConfig(window=args.window, stride=args.stride),
                KLDConfig(positions=args.positions),
                TOPKConfig(k=(1, 5)),
                RMSEConfig(),
            ),
            dataset=[eval_ids],
            reference=reference,
            max_batches=args.max_batches,
            batch=1,
        )
    )
    values = report.values
    return {
        "ppl": float(values["PPL"]),
        "kld": float(values["KLD"]),
        "rmse": float(values["RMSE"]),
        "top1": float(values["TOP_K"][1]),
        "top5": float(values["TOP_K"][5]),
        "positions": int(report.positions),
        "reference_ppl": float(report.reference["PPL"]),
    }


def _generate(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[List[int], str]:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(
        next(model.model.parameters()).device
    )
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    return new_ids, tokenizer.decode(new_ids, skip_special_tokens=True)


def _first_divergence(reference: Sequence[int], candidate: Sequence[int]) -> Optional[int]:
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if left != right:
            return index
    if len(reference) != len(candidate):
        return min(len(reference), len(candidate))
    return None


def _run_config(name: str, dense, tokenizer, calib_ids, eval_ids, args) -> Dict[str, Any]:
    qcfg, backend = _build_config(
        name, args.device, mdbf_target_bits=args.mdbf_target_bits, mdbf_admm_steps=args.mdbf_admm_steps,
        mdbf_admm_reg=args.mdbf_admm_reg, tesseraq_thresholds=args.tesseraq_thresholds,
        tesseraq_iterations=args.tesseraq_iterations, tesseraq_batch_size=args.tesseraq_batch_size,
        omniquant_epochs=args.omniquant_epochs,
        omniquant_lwc_lr=args.omniquant_lwc_lr, omniquant_let_lr=args.omniquant_let_lr,
        omniquant_alpha=args.omniquant_alpha,
        duquant_steps=args.duquant_steps,
        duquant_shared_rotation=args.duquant_shared_rotation,
        duquant_block_size=args.duquant_block_size,
    )
    torch.cuda.empty_cache()
    started = time.perf_counter()
    model = GPTQModel.load(
        args.model,
        quant=qcfg,
        dtypes=DtypeConfig.from_compute(torch.float16),
    )
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    model.quantize(
        CalibrationConfig(
            dataset=[calib_ids],
            concat_size=args.calibration_seq_len,
            batch_size=1,
            sort=None,
        ),
        backend=backend,
    )
    quantize_seconds = time.perf_counter() - started

    if args.save_dir:
        saved = str(Path(args.save_dir) / name)
        Path(saved).mkdir(parents=True, exist_ok=True)
        cleanup_saved = False
    else:
        saved_dir = tempfile.TemporaryDirectory(prefix=f"quality-gate-{name}-")
        saved = saved_dir.name
        cleanup_saved = True
    try:
        started = time.perf_counter()
        model.save(saved)
        save_seconds = time.perf_counter() - started
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = GPTQModel.load(saved, placement=PlacementConfig(device=args.device), dtypes=DtypeConfig.from_compute(torch.float16))

        started = time.perf_counter()
        metrics = _measure(model, dense.model, eval_ids, args)
        measure_seconds = time.perf_counter() - started

        generations = []
        for prompt, baseline in zip(PROMPTS, args.baseline_generations):
            token_ids, text = _generate(model, tokenizer, prompt, args.max_new_tokens)
            generations.append(
                {
                    "prompt": prompt,
                    "token_ids": token_ids,
                    "text": text,
                    "first_divergence": _first_divergence(baseline["token_ids"], token_ids),
                    "exact_match": token_ids == baseline["token_ids"],
                }
            )
    finally:
        if cleanup_saved:
            saved_dir.cleanup()

    metrics.update(
        {
            "name": name,
            "quantization_config": qcfg.to_dict(),
            "load_seconds": load_seconds,
            "quantize_seconds": quantize_seconds,
            "save_seconds": save_seconds,
            "measure_seconds": measure_seconds,
            "generations": generations,
        }
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="artifacts/quantization_quality_gate.json")
    parser.add_argument(
        "--save-dir",
        type=Path,
        help="persist quantized checkpoints under this directory instead of a temporary directory",
    )
    parser.add_argument(
        "--configs",
        default="gptq4,gptq4_desc_act,gptq3,awq4,awq4_sym,rtn4",
        help=(
            "comma-separated configs, or `all`: "
            + ", ".join(ALL_CONFIGS)
        ),
    )
    parser.add_argument("--mdbf-target-bits", type=float, default=1.5)
    parser.add_argument("--mdbf-admm-steps", type=int, default=16)
    parser.add_argument("--mdbf-admm-reg", type=float, default=0.03)
    parser.add_argument("--omniquant-epochs", type=int, default=20)
    parser.add_argument("--omniquant-lwc-lr", type=float, default=5e-3)
    parser.add_argument("--omniquant-let-lr", type=float, default=1e-2)
    parser.add_argument("--omniquant-alpha", type=float, default=0.5)
    parser.add_argument(
        "--tesseraq-thresholds",
        default="0.8,0.65,0.5,0.43,0.38,0.34,0.3,0.27,0.24,0.21,0.18,0.15,0.12,0.10,0.08,0.06,0.04,0.02,0.01,0.005",
        help="comma-separated TesseraQ hardening schedule (one entry per round)",
    )
    parser.add_argument("--tesseraq-iterations", type=int, default=250)
    parser.add_argument("--tesseraq-batch-size", type=int, default=4)
    parser.add_argument("--duquant-steps", type=int, default=256)
    parser.add_argument("--duquant-shared-rotation", action="store_true")
    parser.add_argument("--duquant-block-size", type=int, default=128)
    parser.add_argument("--calibration-text", type=Path, help="local calibration text instead of WikiText-2 train")
    parser.add_argument("--eval-text", type=Path, help="separate local evaluation text instead of WikiText-2 test")
    parser.add_argument("--calibration-tokens", type=int, default=2048)
    parser.add_argument("--calibration-seq-len", type=int, default=512)
    parser.add_argument("--eval-tokens", type=int, default=4096)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--positions", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    args.tesseraq_thresholds = tuple(
        float(part) for part in args.tesseraq_thresholds.split(",") if part.strip()
    )

    torch.manual_seed(0)
    tokenizer = load_tokenizer(args.model)
    if (args.calibration_text is None) != (args.eval_text is None):
        parser.error("provide both --calibration-text and --eval-text for local inputs")
    if args.calibration_text is None:
        train_text = _load_wikitext_split("train")
        test_text = _load_wikitext_split("test")
        text_sources = {"calibration": "WikiText-2 train", "evaluation": "WikiText-2 test"}
    else:
        if args.calibration_text.resolve() == args.eval_text.resolve():
            parser.error("use separate files for calibration and evaluation text")
        train_text = args.calibration_text.read_text(encoding="utf-8")
        test_text = args.eval_text.read_text(encoding="utf-8")
        text_sources = {"calibration": str(args.calibration_text), "evaluation": str(args.eval_text)}
    calib_ids = _token_ids(tokenizer, train_text, args.calibration_tokens)
    eval_ids = _token_ids(tokenizer, test_text, args.eval_tokens)
    print(
        f"model={args.model} calibration_tokens={calib_ids.numel()} "
        f"eval_tokens={eval_ids.numel()} device={args.device}",
        flush=True,
    )

    dense = GPTQModel.load(args.model, placement=PlacementConfig(device=args.device), dtypes=DtypeConfig.from_compute(torch.float16))
    baseline = _measure(dense, dense.model, eval_ids, args)
    baseline_generations = []
    for prompt in PROMPTS:
        token_ids, text = _generate(dense, tokenizer, prompt, args.max_new_tokens)
        baseline_generations.append({"token_ids": token_ids, "text": text})
    args.baseline_generations = baseline_generations
    print(f"dense ppl={baseline['ppl']:.4f}", flush=True)

    results: Dict[str, Any] = {
        "model": args.model,
        "device": args.device,
        "text_sources": text_sources,
        "torch": torch.__version__,
        "calibration_tokens": int(calib_ids.numel()),
        "calibration_seq_len": args.calibration_seq_len,
        "eval_tokens": int(eval_ids.numel()),
        "window": args.window,
        "stride": args.stride,
        "max_batches": args.max_batches,
        "positions": args.positions,
        "dense": baseline,
        "baseline_generations": baseline_generations,
        "runs": {},
    }

    configs = ALL_CONFIGS if args.configs == "all" else tuple(
        part for part in args.configs.split(",") if part
    )
    for name in configs:
        print(f"running {name}", flush=True)
        try:
            results["runs"][name] = _run_config(
                name, dense, tokenizer, calib_ids, eval_ids, args
            )
            run = results["runs"][name]
            print(
                f"{name}: ppl={run['ppl']:.4f} kld={run['kld']:.6f} "
                f"top1={run['top1']:.4f} rmse={run['rmse']:.4f} "
                f"gen_match={sum(g['exact_match'] for g in run['generations'])}/3",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - record unsupported formats
            results["runs"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{name}: ERROR {type(exc).__name__}: {exc}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
