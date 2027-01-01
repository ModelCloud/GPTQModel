#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for the FlatQuant quantizer.

Compares the dense model, RTN W4A16, an untrained identity-transform W4A4
baseline, and trained FlatQuant W4A4/W4A16 under identical calibration and
evaluation data.

Example:
    python scripts/benchmark_flatquant_ppl.py \
        --model HuggingFaceTB/SmolLM2-135M \
        --configs dense,rtn,flatquant_rtn_w4a4,flatquant_w4a4,flatquant_w4a16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from itertools import batched
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datashoal.hf_compat import load_dataset
from huggingface_hub import hf_hub_download

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import (
    FORMAT,
    FlatQuantConfig,
    RTNConfig,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
BACKENDS = {
    "auto": BACKEND.AUTO,
    "flatquant_torch": BACKEND.FLATQUANT_TORCH,
}
CONFIGS = (
    "dense",
    "rtn",
    "flatquant_rtn_w4a4",
    "flatquant_w4a4",
    "flatquant_w4a16",
)


def _device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    return device


def _load_windows(
    tokenizer,
    split: str,
    rows: int,
    seq_len: int,
    local_only: bool = False,
) -> torch.Tensor:
    token_budget = rows * seq_len
    data_path = hf_hub_download(
        WIKITEXT_DATASET,
        f"{WIKITEXT_CONFIG}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=WIKITEXT_REVISION,
        local_files_only=local_only,
    )
    dataset = load_dataset("parquet", data_files={split: data_path}, split=split, streaming=True)
    text_rows = []
    tokens = torch.empty((1, 0), dtype=torch.long)
    for batch in batched(dataset, 64):
        text_rows.extend(row["text"] for row in batch)
        tokens = tokenizer(
            "\n\n".join(text_rows),
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=token_budget,
        ).input_ids
        if tokens.shape[1] == token_budget:
            return tokens
    usable = (tokens.shape[1] // seq_len) * seq_len
    if usable < seq_len:
        raise RuntimeError(f"Only {tokens.shape[1]} tokens available for split {split!r}.")
    return tokens[:, :usable]


def _build_config(name: str, args: argparse.Namespace):
    common = {
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "desc_act": False,
        "device": args.device,
        "offload": OffloadConfig(enabled=False),
    }
    if name == "rtn":
        return RTNConfig(format=FORMAT.GPTQ, **common)
    if name == "flatquant_rtn_w4a4":
        return FlatQuantConfig(
            **common,
            a_bits=4,
            epochs=0,
            transform_init="identity",
            diag_init="ones",
            lwc=False,
            lac=False,
        )
    if name == "flatquant_w4a4":
        return FlatQuantConfig(
            **common,
            a_bits=4,
            epochs=args.epochs,
            lr=args.lr,
            clip_lr=args.clip_lr,
            micro_batch=args.micro_batch,
            transform_init="random",
            diag_init="smoothquant",
            lwc=True,
            lac=True,
        )
    if name == "flatquant_w4a16":
        return FlatQuantConfig(
            **common,
            a_bits=16,
            epochs=args.epochs,
            lr=args.lr,
            clip_lr=args.clip_lr,
            micro_batch=args.micro_batch,
            transform_init="random",
            diag_init="smoothquant",
            lwc=True,
            lac=False,
        )
    raise ValueError(f"Unsupported config: {name}")


def _quantize(
    name: str,
    args: argparse.Namespace,
    calibration: list[dict[str, torch.Tensor]],
    output_dir: Path,
):
    quant_config = _build_config(name, args)
    backend = BACKEND.GPTQ_TORCH if name == "rtn" else BACKENDS[args.backend]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(
        args.model,
        quantization=quant_config,
        dtypes=DtypeConfig.from_compute(torch.float16),
        hub=HubConfig(offline=args.local_files_only),
    )
    model.quantize(
        CalibrationConfig(device=args.device, dataset=calibration, batch_size=args.batch_size),
        backend=backend,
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
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss)
        total_tokens += labels.numel()
    return math.exp(total_nll / total_tokens)


def _evaluate(
    name: str,
    checkpoint: Path,
    args: argparse.Namespace,
    eval_tokens: torch.Tensor,
):
    model = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.GPTQ_TORCH if name == "rtn" else BACKENDS[args.backend],
        placement=PlacementConfig(device=args.device),
        dtypes=DtypeConfig.from_compute(torch.float16),
    )
    ppl = _perplexity(model.model, eval_tokens, args.device, args.eval_seq_len)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ppl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Local path or Hub id of the pretrained model",
    )
    parser.add_argument(
        "--configs",
        default=",".join(CONFIGS),
        help=f"Comma-separated configs (default: {','.join(CONFIGS)})",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="auto")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--clip-lr", type=float, default=5e-2)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--calibration-rows", type=int, default=32)
    parser.add_argument("--calibration-seq-len", type=int, default=512)
    parser.add_argument("--eval-rows", type=int, default=8)
    parser.add_argument("--eval-seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("flatquant_ppl"),
        help="Persistent output directory for saved checkpoints and results",
    )
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    args.device = _device(args.device)
    torch.cuda.set_device(args.device)

    tokenizer = load_tokenizer(args.model, local_files_only=args.local_files_only)
    calibration_ids = _load_windows(
        tokenizer,
        "train",
        args.calibration_rows,
        args.calibration_seq_len,
        local_only=args.local_files_only,
    )
    calibration = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in calibration_ids.split(args.calibration_seq_len, dim=1)
    ]
    eval_tokens = _load_windows(
        tokenizer,
        "test",
        args.eval_rows,
        args.eval_seq_len,
        local_only=args.local_files_only,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        if name not in CONFIGS:
            raise ValueError(f"Unsupported config: {name}")
        if name == "dense":
            dense = GPTQModel.load(
                args.model,
                placement=PlacementConfig(device=args.device),
                dtypes=DtypeConfig.from_compute(torch.float16),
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
            bits=args.bits,
            group_size=args.group_size,
            epochs=args.epochs,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next(
        (row["ppl"] for row in rows if row["config"] == "rtn"),
        None,
    )
    if reference:
        for row in rows:
            row["delta_vs_rtn_pct"] = round((row["ppl"] / reference - 1.0) * 100.0, 2)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
