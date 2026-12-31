#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for the SINQ weight quantizer.

Quantizes one pretrained model with RTN, GPTQ, SINQ and A-SINQ under the same
calibration windows, reloads every saved checkpoint, and scores all of them
(plus the unquantized model) on the same WikiText-2 test tokens.

RTN runs with the asymmetric affine grid SINQ also uses, so the RTN/SINQ pair
differs only in the Sinkhorn normalization. GPTQ is the calibrated reference
and uses its usual symmetric grid. A-SINQ uses the AWQ activation-aware scale
search and reports its calibration samples, tokens, grid size, time and peak
memory.

Example:

    python scripts/benchmark_sinq_ppl.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --configs dense,rtn,gptq,sinq,sinq_2d,asinq
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
from datashoal.hf_compat import load_dataset

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import FORMAT, GPTQConfig, RTNConfig, SINQConfig
from gptqmodel_torch.tokenization._framework import load_tokenizer


def token_chunks(tokenizer, split, seqlen, limit):
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", local_only=False, split=split)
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


def calibration_texts(tokenizer, seqlen, limit):
    chunks = token_chunks(tokenizer, "train", seqlen, limit)
    return [tokenizer.decode(chunk) for chunk in chunks]


def perplexity(model, chunks, device):
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for chunk in chunks:
            input_ids = chunk.unsqueeze(0).to(device)
            # The causal-LM loss shifts labels internally; a pre-shifted pair
            # would score every token against the wrong target.
            out = model(input_ids=input_ids, labels=input_ids)
            count = input_ids.shape[1] - 1
            total_nll += float(out.loss) * count
            total_tokens += count
    return math.exp(total_nll / total_tokens)


def build_config(name, args):
    common = {
        "bits": args.bits,
        "group_size": args.group_size,
        "desc_act": False,
        "format": FORMAT.GPTQ,
        "device": args.device,
        # This benchmark measures perplexity, not the disk-offload scratch
        # path; keep quantization in memory so the run does not depend on it.
        "offload": OffloadConfig(enabled=False),
    }
    if name == "rtn":
        # Asymmetric affine grid: the same grid family SINQ fits on top of.
        return RTNConfig(**common, sym=False)
    if name == "rtn_sym":
        return RTNConfig(**common, sym=True)
    if name == "gptq":
        return GPTQConfig(**common, sym=True)
    if name in ("sinq", "sinq_2d", "sinq_nf4", "sinq_nf3", "asinq"):
        codebook = {
            "sinq": "uniform",
            "sinq_2d": "uniform",
            "sinq_nf4": "nf4",
            "sinq_nf3": "nf3",
            "asinq": "uniform",
        }[name]
        bits = config_bits(name, args)
        return SINQConfig(
            bits=bits,
            group_size=args.group_size,
            sinkhorn_iters=args.sinkhorn_iters,
            kurtosis_threshold=args.kurtosis_threshold,
            gate_scope=args.gate_scope,
            codebook=codebook,
            tiling_mode="2d" if name == "sinq_2d" else args.tiling_mode,
            placement=PlacementConfig(device=args.device),
            offload=OffloadConfig(enabled=False),
            awq=name == "asinq",
            awq_samples=args.awq_samples,
            awq_grid=args.awq_grid,
        )
    raise ValueError(f"Unsupported config: {name}")


def config_bits(name, args):
    """Return the bit width the named config actually uses."""

    return {"sinq_nf4": 4, "sinq_nf3": 3}.get(name, args.bits)


def _parse_optional_float(value):
    if isinstance(value, str) and value.strip().lower() in ("none", "null", "off"):
        return None
    return float(value)


def quantize(name, args, calibration, output_dir):
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(args.model, quantization=build_config(name, args), dtypes=DtypeConfig.from_compute(torch.float16))
    if name in ("gptq", "asinq"):
        model.quantize(CalibrationConfig(dataset=calibration, batch_size=args.batch_size))
    else:
        # Weight-only methods need no calibration windows.
        model.quantize()
    elapsed = time.perf_counter() - started
    peak_gib = torch.cuda.max_memory_allocated(args.device) / 2**30
    awq_stats = getattr(model, "sinq_awq_stats", None)
    calibration_cost = (
        {
            "calib_samples": awq_stats.samples,
            "calib_tokens": awq_stats.tokens,
            "calib_grid": awq_stats.grid,
            "calib_capture_seconds": round(awq_stats.capture_seconds, 2),
            "calib_search_seconds": round(awq_stats.search_seconds, 2),
            "calib_peak_mib": round(awq_stats.peak_mib, 1),
            "calib_skipped": len(awq_stats.skipped),
            "calib_plain": len(awq_stats.plain),
        }
        if awq_stats is not None
        else {}
    )
    saved = output_dir / name
    model.save(str(saved))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return saved, elapsed, peak_gib, calibration_cost


def evaluate(checkpoint, args, eval_chunks):
    model = GPTQModel.load(str(checkpoint), dtypes=DtypeConfig.from_compute(torch.float16), placement=PlacementConfig(device=args.device))
    score = perplexity(model.model, eval_chunks, args.device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return score


def load_dense(model_id, device):
    return GPTQModel.load(model_id, placement=PlacementConfig(device=device), dtypes=DtypeConfig.from_compute(torch.float16)).model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local path or Hub id of the pretrained model")
    parser.add_argument("--configs", default="dense,rtn,gptq,sinq")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--sinkhorn-iters", type=int, default=16)
    parser.add_argument(
        "--kurtosis-threshold",
        type=_parse_optional_float,
        default=10.0,
        help="Kurtosis gate; pass 'none' to always run Sinkhorn.",
    )
    parser.add_argument("--gate-scope", choices=("module", "group"), default="group")
    parser.add_argument("--tiling-mode", choices=("1d", "2d"), default="1d")
    parser.add_argument("--awq-samples", type=int, default=16)
    parser.add_argument("--awq-grid", type=int, default=20)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-seqlen", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-chunks", type=int, default=16)
    parser.add_argument("--eval-seqlen", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/sinq_ppl"))
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if args.device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    torch.cuda.set_device(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = load_tokenizer(args.model)
    calibration = calibration_texts(tokenizer, args.calib_seqlen, args.calib_samples)
    eval_chunks = token_chunks(tokenizer, "test", args.eval_seqlen, args.eval_chunks)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        if name == "dense":
            model = load_dense(args.model, args.device)
            score = perplexity(model, eval_chunks, args.device)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            row = {"config": name, "ppl": score}
        else:
            checkpoint, seconds, peak_gib, calibration_cost = quantize(
                name, args, calibration, args.output_dir
            )
            row = {
                "config": name,
                "ppl": evaluate(checkpoint, args, eval_chunks),
                "quant_seconds": round(seconds, 1),
                "peak_gib": round(peak_gib, 2),
            }
            row.update(calibration_cost)
        row.update(
            model=args.model,
            bits=config_bits(name, args),
            group_size=args.group_size,
            calib_samples=args.calib_samples,
            calib_seqlen=args.calib_seqlen,
            eval_chunks=len(eval_chunks),
            eval_seqlen=args.eval_seqlen,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next((row["ppl"] for row in rows if row["config"] == "rtn"), None)
    if reference:
        for row in rows:
            row["delta_vs_rtn_pct"] = round((row["ppl"] / reference - 1.0) * 100.0, 2)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
