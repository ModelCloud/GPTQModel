#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for the SliM-LLM mixed-precision quantizer.

Quantizes one pretrained model with RTN, GPTQ, SliM-LLM and SliM-LLM
ablations under identical calibration windows, reloads each saved checkpoint,
and scores every row (plus the dense model) on the same WikiText-2 test
tokens.  The script reports stored payload bits per weight from the loaded
checkpoint headers.

Example:
    python scripts/benchmark_slim_llm_ppl.py \
        --model /monster/data/model/Qwen2.5-0.5B-Instruct \
        --bits 3 --configs dense,rtn,gptq,slim,slim-sba-only,slim-sqc-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datashoal.hf_compat import load_dataset

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.config import (
    FORMAT,
    GPTQConfig,
    RTNConfig,
    SlimLLMConfig,
)
from gptqmodel.weight_loader import CheckpointSession
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
FORBIDDEN_CHECKPOINT_ROOTS = (
    Path("/tmp").resolve(),
    Path("/dev/shm").resolve(),
    Path("/fast/tmp").resolve(),
)


def _device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    return device


def _validate_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    for forbidden in FORBIDDEN_CHECKPOINT_ROOTS:
        if resolved == forbidden or forbidden in resolved.parents:
            raise ValueError(
                f"--output-dir must not be under {forbidden}; refusing to write "
                f"checkpoints to {resolved}."
            )
    return resolved


def _load_windows(
    tokenizer, split: str, rows: int, seq_len: int, *, local_only: bool
) -> torch.Tensor:
    dataset = load_dataset(WIKITEXT_DATASET, WIKITEXT_CONFIG, split=split, local_only=local_only)
    text = "\n\n".join(row["text"] for row in dataset)
    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=rows * seq_len,
    ).input_ids
    requested = rows * seq_len
    if tokens.shape[1] != requested:
        raise RuntimeError(
            f"Expected {requested} tokens for split {split!r}, got {tokens.shape[1]}."
        )
    return tokens


def _build_config(name: str, args: argparse.Namespace):
    common = {
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": False,
        "desc_act": False,
        "device": args.device,
        "offload": OffloadConfig(enabled=False),
    }
    if name == "rtn":
        return RTNConfig(**common)
    if name == "gptq":
        return GPTQConfig(format=FORMAT.GPTQ, **common)
    if name == "gptq-nomse":
        return GPTQConfig(format=FORMAT.GPTQ, mse=0, **common)
    if name == "slim":
        return SlimLLMConfig(
            **common,
            sba_tokens=args.slim_sba_tokens,
            tau_steps=args.slim_tau_steps,
        )
    if name == "slim-sba-only":
        return SlimLLMConfig(
            **common,
            use_sqc=False,
            sba_tokens=args.slim_sba_tokens,
            tau_steps=args.slim_tau_steps,
        )
    if name == "slim-sqc-only":
        return SlimLLMConfig(
            **common,
            use_sba=False,
            sba_tokens=args.slim_sba_tokens,
            tau_steps=args.slim_tau_steps,
        )
    if name == "slim-plain":
        return SlimLLMConfig(
            **common,
            use_sba=False,
            use_sqc=False,
            sba_tokens=args.slim_sba_tokens,
            tau_steps=args.slim_tau_steps,
        )
    raise ValueError(f"Unsupported config: {name}")


def _quantize(
    name: str,
    args: argparse.Namespace,
    calibration: list[dict[str, torch.Tensor]],
    output_dir: Path,
):
    quant_config = _build_config(name, args)
    backend = (
        BACKEND.SLIM_LLM_TORCH if name.startswith("slim") else BACKEND.GPTQ_TORCH
    )
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(
        args.model,
        quantization=quant_config,
        dtypes=DtypeConfig.from_compute(torch.float16),
        hub=HubConfig(offline=args.local_files_only),
    )
    model.quantize(
        CalibrationConfig(
            device=args.device,
            dataset=calibration,
            batch_size=args.batch_size,
            min_length=args.min_length,
        ),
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


def _quantized_payload_stats(model, checkpoint: Path) -> tuple[int, int]:
    """Return persisted quantized weight bytes and covered source elements."""

    session = CheckpointSession(checkpoint)
    slim_suffixes = ("slim_codes", "slim_bits", "slim_scales", "slim_zeros")
    gptq_suffixes = ("qweight", "scales", "qzeros", "g_idx")
    suffixes = (*slim_suffixes, *gptq_suffixes)
    payload_bytes = sum(
        session.ref(name).wire.nbytes
        for name in session.weight_map
        if name.rpartition(".")[2] in suffixes
    )
    elements = sum(
        int(module.in_features) * int(module.out_features)
        for module in model.modules()
        if isinstance(module, SlimLLMLinear)
        or isinstance(getattr(module, "qweight", None), torch.Tensor)
    )
    return payload_bytes, elements


def _evaluate(
    name: str,
    checkpoint: Path,
    args: argparse.Namespace,
    eval_tokens: torch.Tensor,
):
    backend = (
        BACKEND.SLIM_LLM_TORCH if name.startswith("slim") else BACKEND.GPTQ_TORCH
    )
    model = GPTQModel.load(
        str(checkpoint),
        backend=backend,
        dtypes=DtypeConfig.from_compute(torch.float16),
        placement=PlacementConfig(device=args.device),
    )
    payload_bytes, elements = _quantized_payload_stats(model.model, checkpoint)
    ppl = _perplexity(model.model, eval_tokens, args.device, args.eval_seq_len)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "ppl": ppl,
        "payload_bytes": payload_bytes,
        "quantized_elements": elements,
        "stored_bpw": (
            8.0 * payload_bytes / elements if elements else None
        ),
        "checkpoint_bytes": sum(
            path.stat().st_size
            for path in checkpoint.iterdir()
            if path.is_file()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Local path or Hub id of the pretrained model"
    )
    parser.add_argument(
        "--configs",
        default="dense,rtn,gptq,gptq-nomse,slim,slim-sba-only,slim-sqc-only,slim-plain",
        help="Comma-separated rows: dense, rtn, gptq, gptq-nomse, slim, slim-sba-only, slim-sqc-only, slim-plain",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calibration-rows", type=int, default=32)
    parser.add_argument("--calibration-seq-len", type=int, default=512)
    parser.add_argument("--eval-rows", type=int, default=16)
    parser.add_argument("--eval-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument(
        "--slim-sba-tokens", dest="slim_sba_tokens", type=int, default=512
    )
    parser.add_argument(
        "--slim-tau-steps", dest="slim_tau_steps", type=int, default=50
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / ".bench-artifacts"
        / "slim_llm_ppl",
    )
    parser.add_argument(
        "--reuse-existing",
        dest="reuse_existing",
        action="store_true",
        help="Reuse a checkpoint already present in --output-dir instead of re-quantizing",
    )
    parser.add_argument(
        "--local-files-only",
        dest="local_files_only",
        action="store_true",
        help="Load the model and dataset strictly from local cache",
    )
    args = parser.parse_args()
    args.device = _device(args.device)
    args.output_dir = _validate_output_dir(
        args.output_dir / f"{args.bits}bit-g{args.group_size}"
    )
    if min(args.calibration_rows, args.calibration_seq_len, args.eval_rows) < 1 or args.eval_seq_len < 2:
        parser.error("Window counts and calibration length must be positive and evaluation length must be at least 2.")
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
        for row in calibration_ids.reshape(-1, 1, args.calibration_seq_len)
    ]
    eval_tokens = _load_windows(
        tokenizer, "test", args.eval_rows, args.eval_seq_len, local_only=args.local_files_only
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        if name == "dense":
            dense = GPTQModel.load(
                args.model,
                placement=PlacementConfig(device=args.device),
                dtypes=DtypeConfig.from_compute(torch.float16),
                hub=HubConfig(offline=args.local_files_only),
            )
            ppl = _perplexity(
                dense.model, eval_tokens, args.device, args.eval_seq_len
            )
            del dense
            gc.collect()
            torch.cuda.empty_cache()
            row = {"config": name, "ppl": ppl}
        elif args.reuse_existing and (args.output_dir / name).exists():
            stats = _evaluate(name, args.output_dir / name, args, eval_tokens)
            row = {
                "config": name,
                **stats,
                "reused_checkpoint": str(args.output_dir / name),
            }
        else:
            checkpoint, seconds, peak_gib = _quantize(
                name, args, calibration, args.output_dir
            )
            stats = _evaluate(name, checkpoint, args, eval_tokens)
            row = {
                "config": name,
                **stats,
                "quant_seconds": round(seconds, 1),
                "peak_gib": round(peak_gib, 2),
            }
        row.update(
            model=args.model,
            calibration_rows=args.calibration_rows,
            calibration_seq_len=args.calibration_seq_len,
            eval_rows=args.eval_rows,
            eval_seq_len=args.eval_seq_len,
            eval_tokens=int(eval_tokens.shape[1]),
            scored_tokens=args.eval_rows * (args.eval_seq_len - 1),
            bits=args.bits,
            group_size=args.group_size,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next((row["ppl"] for row in rows if row["config"] == "gptq"), None)
    if reference is not None:
        for row in rows:
            row["delta_vs_gptq_pct"] = round(
                (row["ppl"] / reference - 1.0) * 100.0, 2
            )
    (args.output_dir / "results.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
