#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for the RPTQ quantizer.

Quantizes one pretrained model with RPTQ and baseline quantizers under the
same calibration windows, reloads each saved checkpoint, and scores all of
them (plus the unquantized model) on the same WikiText-2 test tokens.

Config names:
  dense             unquantized FP16 reference
  rtn               RTN weight-only baseline (symmetric, group_size grid)
  gptq              GPTQ weight-only baseline (symmetric, group_size grid)
  rptq16            RPTQ W4A16 (activation_bits=16)
  rptq4             RPTQ W4A4 (activation_bits=4)
  rptq8             RPTQ W4A8 (activation_bits=8)
  rptq4_block       RPTQ W4A4 with per-cluster (block-diagonal) Hessians
  rptq4_rtn         RPTQ W4A4 with RTN weight encoding (no Hessian)
  rptq4_static      RPTQ W4A4 with static (calibration-range) activation grids

A trailing digit on rtn/gptq selects that weight bit width (e.g. ``gptq4``).
An RPTQ configuration without a bit width uses ``--activation-bits``.

Example:
    python scripts/benchmark_rptq_ppl.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --configs dense,rtn,gptq,rptq16,rptq4 \
        --output-dir rptq-results
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import pcre


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datashoal.hf_compat import load_dataset

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import (
    FORMAT,
    GPTQConfig,
    RPTQConfig,
    RTNConfig,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"


def token_chunks(tokenizer, split, seqlen, limit, local_only):
    dataset = load_dataset(
        WIKITEXT_DATASET,
        WIKITEXT_CONFIG,
        local_only=local_only,
        split=split,
    )
    text = "\n\n".join(row for row in dataset["text"] if row.strip())
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    chunks = []
    for start in range(0, len(ids) - seqlen + 1, seqlen):
        chunks.append(ids[start : start + seqlen])
        if len(chunks) >= limit:
            break
    if not chunks:
        raise RuntimeError(f"No {seqlen}-token window available for split {split!r}.")
    return chunks


def calibration_texts(tokenizer, seqlen, limit, local_only):
    chunks = token_chunks(tokenizer, "train", seqlen, limit, local_only)
    return [tokenizer.decode(chunk) for chunk in chunks]


def perplexity(model, chunks, device):
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for chunk in chunks:
            input_ids = chunk.unsqueeze(0).to(device)
            out = model(input_ids=input_ids, labels=input_ids)
            count = input_ids.shape[1] - 1
            total_nll += float(out.loss) * count
            total_tokens += count
    return math.exp(total_nll / total_tokens)


def _parse_rptq(name):
    """Return (activation_bits, hessian_mode, solver, dynamic) for an RPTQ name."""

    match = pcre.fullmatch(r"rptq(\d*)(?:_(block|rtn|static))?", name)
    if match is None:
        return None
    activation_bits = int(match.group(1)) if match.group(1) else None
    modifier = match.group(2)
    hessian_mode = "block" if modifier == "block" else "full"
    solver = "rtn" if modifier == "rtn" else "gptq"
    dynamic = modifier != "static"
    return activation_bits, hessian_mode, solver, dynamic


def _baseline(name):
    match = pcre.fullmatch(r"(rtn|gptq)(\d*)", name)
    if match is None:
        return None
    suffix = match.group(2)
    return match.group(1), (int(suffix) if suffix else None)


def build_config(name, args):
    if name == "dense":
        return None
    rptq = _parse_rptq(name)
    if rptq is not None:
        activation_bits, hessian_mode, solver, dynamic = rptq
        if activation_bits is None:
            activation_bits = args.activation_bits
        return RPTQConfig(
            bits=args.bits,
            activation_bits=activation_bits,
            activation_dynamic=dynamic,
            clusters=args.clusters,
            solver=solver,
            hessian_mode=hessian_mode,
            placement=PlacementConfig(device=args.device),
            offload=OffloadConfig(enabled=False),
        )
    baseline = _baseline(name)
    if baseline is not None:
        kind, bits = baseline
        common = {
            "bits": args.bits if bits is None else bits,
            "group_size": args.group_size,
            "desc_act": False,
            "format": FORMAT.GPTQ,
            "device": args.device,
            "offload": OffloadConfig(enabled=False),
        }
        if kind == "rtn":
            return RTNConfig(**common, sym=False)
        return GPTQConfig(**common, sym=True)
    raise ValueError(f"Unsupported config: {name}")


def config_bits(name, args):
    if name == "dense":
        return 16
    rptq = _parse_rptq(name)
    if rptq is not None:
        return args.bits
    baseline = _baseline(name)
    if baseline is not None:
        return args.bits if baseline[1] is None else baseline[1]
    raise ValueError(f"Unsupported config: {name}")


def config_activation_bits(name, args):
    if name == "dense":
        return 16
    rptq = _parse_rptq(name)
    if rptq is not None:
        return rptq[0] if rptq[0] is not None else args.activation_bits
    return 16


def _backend(name):
    if _parse_rptq(name) is not None:
        return BACKEND.RPTQ_TORCH
    return BACKEND.AUTO


def quantize(name, args, calibration, output_dir):
    qcfg = build_config(name, args)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(
        args.model, quantization=qcfg, dtypes=DtypeConfig.from_compute(torch.float16), hub=HubConfig(offline=args.local_files_only)
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=args.batch_size),
        backend=_backend(name),
    )
    elapsed = time.perf_counter() - started
    peak_gib = torch.cuda.max_memory_allocated(args.device) / 2**30
    saved = output_dir / name
    model.save(str(saved))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return saved, elapsed, peak_gib


def evaluate(name, checkpoint, args, eval_chunks):
    model = GPTQModel.load(
        str(checkpoint),
        backend=_backend(name),
        dtypes=DtypeConfig.from_compute(torch.float16),
        placement=PlacementConfig(device=args.device),
    )
    score = perplexity(model.model, eval_chunks, args.device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return score


def checkpoint_bytes(path):
    return sum(item.stat().st_size for item in path.glob("*.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local path or Hub id")
    parser.add_argument(
        "--configs",
        default="dense,rtn,gptq,rptq16,rptq4",
        help="Comma-separated config names",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--activation-bits", type=int, default=4)
    parser.add_argument("--clusters", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-seqlen", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-chunks", type=int, default=16)
    parser.add_argument("--eval-seqlen", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if args.device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    torch.cuda.set_device(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = load_tokenizer(args.model, local_files_only=args.local_files_only)
    calibration = calibration_texts(
        tokenizer, args.calib_seqlen, args.calib_samples, args.local_files_only
    )
    eval_chunks = token_chunks(
        tokenizer, "test", args.eval_seqlen, args.eval_chunks, args.local_files_only
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        if name == "dense":
            model = GPTQModel.load(
                args.model,
                placement=PlacementConfig(device=args.device),
                dtypes=DtypeConfig.from_compute(torch.float16),
                hub=HubConfig(offline=args.local_files_only),
            )
            score = perplexity(model.model, eval_chunks, args.device)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            row = {"config": name, "ppl": score}
        else:
            checkpoint, seconds, peak_gib = quantize(name, args, calibration, args.output_dir)
            row = {
                "config": name,
                "ppl": evaluate(name, checkpoint, args, eval_chunks),
                "quant_seconds": round(seconds, 1),
                "peak_gib": round(peak_gib, 2),
                "checkpoint_mib": round(checkpoint_bytes(checkpoint) / 2**20, 1),
                "bits": config_bits(name, args),
                "activation_bits": config_activation_bits(name, args),
                "activation_dynamic": (
                    _parse_rptq(name)[3] if _parse_rptq(name) is not None else None
                ),
                "clusters": args.clusters if _parse_rptq(name) is not None else None,
            }
        row.update(
            model=args.model,
            calib_samples=args.calib_samples,
            calib_seqlen=args.calib_seqlen,
            eval_chunks=len(eval_chunks),
            eval_seqlen=args.eval_seqlen,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next((row["ppl"] for row in rows if row["config"] == "dense"), None)
    if reference:
        for row in rows:
            row["delta_vs_dense_pct"] = round((row["ppl"] / reference - 1.0) * 100.0, 2)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
