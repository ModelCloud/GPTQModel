#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for NVFP4 weight-only quantization.

Quantizes one pretrained model with GPTQ INT4, NVFP4 with max-scaled block
scales and NVFP4 with Schur Replay under the same calibration windows,
reloads each saved checkpoint, and scores all of them (plus the unquantized
model) on the same WikiText-2 test tokens.

Example:
    python scripts/benchmark_nvfp4_ppl.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --configs dense,gptq,nvfp4-max,nvfp4-schur

Calibration and evaluation use disjoint splits and a fixed tokenizer, so the
row for each config differs only in the weight solver.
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


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datashoal.hf_compat import load_dataset

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import (
    FORMAT,
    GPTQConfig,
    NVFP4Config,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
BACKENDS = {
    "auto": BACKEND.AUTO,
    "gptq_torch": BACKEND.GPTQ_TORCH,
    "nvfp4_torch": BACKEND.NVFP4_TORCH,
}
NVFP4_BLOCK = 16


def _device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    return device


def _load_windows(tokenizer, split: str, rows: int, seq_len: int) -> torch.Tensor:
    dataset = load_dataset(WIKITEXT_DATASET, WIKITEXT_CONFIG, local_only=False, split=split)
    text = "\n\n".join(row["text"] for row in dataset)
    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=rows * seq_len,
    ).input_ids
    usable = (tokens.shape[1] // seq_len) * seq_len
    if usable < seq_len:
        raise RuntimeError(f"Only {tokens.shape[1]} tokens available for split {split!r}.")
    return tokens[:, :usable]


def _build_config(name: str, args: argparse.Namespace):
    common = {
        "bits": args.bits,
        "sym": True,
        "desc_act": False,
        "offload": OffloadConfig(enabled=False),
    }
    if name == "gptq":
        return GPTQConfig(group_size=args.group_size, format=FORMAT.GPTQ, **common)
    if name == "nvfp4-max":
        return NVFP4Config(group_size=NVFP4_BLOCK, scale_selector="max", **common)
    if name == "nvfp4-schur":
        return NVFP4Config(
            group_size=NVFP4_BLOCK,
            scale_selector="schur_replay",
            half_window=args.half_window,
            iterations=args.iterations,
            **common,
        )
    raise ValueError(f"Unsupported config: {name}")


def _quantize(name: str, args: argparse.Namespace, calibration: list[str], output_dir: Path):
    quant_config = _build_config(name, args)
    # NVFP4 has a single kernel; the GPTQ baseline follows `--backend` so the
    # comparison can stay on the portable Torch kernel when a vendor kernel is
    # unavailable.
    load_backend = BACKEND.NVFP4_TORCH if name.startswith("nvfp4") else BACKENDS[args.backend]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(
        args.model,
        quantization=quant_config,
        dtypes=DtypeConfig.from_compute(args.torch_dtype),
        placement=PlacementConfig(device=str(args.device)),
        backend=load_backend,
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=args.batch_size),
        backend=load_backend,
    )
    elapsed = time.perf_counter() - started
    peak_gib = torch.cuda.max_memory_allocated(args.device) / 2**30
    saved = output_dir / name
    model.save(str(saved))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return saved, elapsed, peak_gib


@torch.inference_mode()
def _perplexity(model, tokens: torch.Tensor, device: torch.device, seq_len: int) -> float:
    tokens = tokens.to(device)
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, tokens.shape[1] - 1, seq_len):
        batch = tokens[:, start : start + seq_len]
        if batch.shape[1] < 2:
            continue
        logits = model(batch, use_cache=False).logits[:, :-1].float()
        labels = batch[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
        )
        total_nll += float(loss)
        total_tokens += labels.numel()
    return math.exp(total_nll / total_tokens)


def _evaluate(name: str, checkpoint: Path, args: argparse.Namespace, eval_tokens):
    load_backend = BACKEND.NVFP4_TORCH if name.startswith("nvfp4") else BACKENDS[args.backend]
    model = GPTQModel.load(
        str(checkpoint),
        backend=load_backend,
        placement=PlacementConfig(device=str(args.device)),
        dtypes=DtypeConfig.from_compute(args.torch_dtype),
    )
    # The loader may place the checkpoint on any visible device; score on the
    # device it actually landed on.
    model_device = next(model.model.parameters()).device
    ppl = _perplexity(model.model, eval_tokens, model_device, args.eval_seq_len)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ppl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local path or Hub id of the pretrained model")
    parser.add_argument("--configs", default="dense,gptq,nvfp4-max,nvfp4-schur")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--backend",
        choices=tuple(BACKENDS),
        default="auto",
        help="Backend for the GPTQ baseline; NVFP4 always uses its Torch kernel",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="Model dtype for quantization and evaluation; use the checkpoint's training dtype",
    )
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="GPTQ group size; NVFP4 always uses its 16-value block",
    )
    parser.add_argument("--half-window", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--calibration-rows", type=int, default=24)
    parser.add_argument("--calibration-seq-len", type=int, default=2048)
    parser.add_argument("--eval-rows", type=int, default=16)
    parser.add_argument("--eval-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/nvfp4_ppl"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    args.torch_dtype = getattr(torch, args.dtype)
    args.device = _device(args.device)
    torch.cuda.set_device(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = load_tokenizer(args.model, local_files_only=args.local_files_only)
    calibration_ids = _load_windows(tokenizer, "train", args.calibration_rows, args.calibration_seq_len)
    calibration = [tokenizer.decode(row.tolist()) for row in calibration_ids.reshape(-1, args.calibration_seq_len)]
    eval_tokens = _load_windows(tokenizer, "test", args.eval_rows, args.eval_seq_len)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        if name == "dense":
            dense = GPTQModel.load(
                args.model,
                placement=PlacementConfig(device=args.device),
                dtypes=DtypeConfig.from_compute(args.torch_dtype),
                hub=HubConfig(offline=args.local_files_only),
            )
            ppl = _perplexity(dense.model, eval_tokens, args.device, args.eval_seq_len)
            del dense
            gc.collect()
            torch.cuda.empty_cache()
            row = {"config": name, "ppl": ppl}
        else:
            checkpoint, seconds, peak_gib = _quantize(name, args, calibration, args.output_dir)
            ppl = _evaluate(name, checkpoint, args, eval_tokens)
            row = {
                "config": name,
                "ppl": ppl,
                "quant_seconds": round(seconds, 1),
                "peak_gib": round(peak_gib, 2),
            }
        row.update(
            model=args.model,
            calibration_rows=args.calibration_rows,
            calibration_seq_len=args.calibration_seq_len,
            eval_tokens=int(eval_tokens.shape[1]),
            eval_seq_len=args.eval_seq_len,
            dtype=args.dtype,
            bits=args.bits,
            group_size=NVFP4_BLOCK if name.startswith("nvfp4") else args.group_size,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next((row["ppl"] for row in rows if row["config"] == "gptq"), None)
    if reference:
        for row in rows:
            row["delta_vs_gptq_pct"] = round((row["ppl"] / reference - 1.0) * 100.0, 2)
    dense = next((row["ppl"] for row in rows if row["config"] == "dense"), None)
    if dense:
        for row in rows:
            row["delta_vs_dense_pct"] = round((row["ppl"] / dense - 1.0) * 100.0, 2)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
