#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""WikiText-2 perplexity for the TWLA ternary quantizer.

Quantizes one pretrained model with RTN, GPTQ and TWLA under the same
calibration windows, reloads each saved checkpoint, and scores every row
(plus the unquantized model) on the same WikiText-2 test tokens.

Example:
    python scripts/benchmark_twla_ppl.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --configs dense,rtn,gptq,twla-a16,twla-a4,twla-a4mp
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
from gptqmodel.looper.twla_processor import apply_ila_amp
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization.config import (
    FORMAT,
    GPTQConfig,
    RTNConfig,
    TWLAConfig,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
BACKENDS = {
    "auto": BACKEND.AUTO,
    "gptq_torch": BACKEND.GPTQ_TORCH,
}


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
    if name == "twla-a16":
        return TWLAConfig(
            **common,
            e2m_iters=args.twla_e2m_iters,
            kotms=args.twla_kotms == "on",
            kotms_iters=args.twla_kotms_iters,
            act_bits=16,
        )
    if name == "twla-a4":
        return TWLAConfig(
            **common,
            e2m_iters=args.twla_e2m_iters,
            kotms=args.twla_kotms == "on",
            kotms_iters=args.twla_kotms_iters,
            act_bits=4,
        )
    if name == "twla-a4mp":
        return TWLAConfig(
            **common,
            e2m_iters=args.twla_e2m_iters,
            kotms=args.twla_kotms == "on",
            kotms_iters=args.twla_kotms_iters,
            act_bits=16,
            ila_amp=True,
            ila_amp_avg_bits=args.ila_amp_avg_bits,
            ila_amp_rows=args.ila_amp_rows,
            ila_amp_seq_len=args.ila_amp_seq_len,
        )
    if name == "twla-nokotms":
        return TWLAConfig(
            **common,
            e2m_iters=args.twla_e2m_iters,
            kotms=False,
            act_bits=16,
        )
    raise ValueError(f"Unsupported config: {name}")


def _quantize(name: str, args: argparse.Namespace, calibration: list[str], output_dir: Path):
    quant_config = _build_config(name, args)
    backend = BACKEND.AUTO if name.startswith("twla") else BACKENDS[args.backend]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(args.device)
    model = GPTQModel.load(args.model, quantization=quant_config, dtypes=DtypeConfig.from_compute(torch.float16))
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


def _validation_batch(tokenizer, calibration: list[str], args: argparse.Namespace):
    """Tokenize the first calibration rows into the ILA-AMP validation batch."""

    rows = []
    for text in calibration[: int(args.ila_amp_rows)]:
        ids = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=int(args.ila_amp_seq_len),
        ).input_ids[0]
        rows.append(ids)
    if not rows:
        return None
    max_len = max(int(row.numel()) for row in rows)
    input_ids = torch.zeros((len(rows), max_len), dtype=torch.long)
    attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : row.numel()] = row
        attention_mask[index, : row.numel()] = 1
    return input_ids, attention_mask


def _checkpoint_activation_bits(source: Path) -> dict[str, int]:
    from gptqmodel.weight_loader import safe_open

    with safe_open(str(source / "model.safetensors"), framework="pt") as handle:
        return {
            key[: -len(".act_bits")]: int(handle.get_tensor(key).item())
            for key in handle.keys()
            if key.endswith(".act_bits")
        }


def _write_activation_checkpoint(
    source: Path,
    dest: Path,
    bits: dict[str, int],
    updates: dict,
) -> Path:
    """Copy ``source`` and rewrite the per-module activation widths.

    Re-saving a *loaded* checkpoint rebuilds the export shell from the source
    file, so in-memory buffer edits do not survive ``save()``.  The ternary
    weight solve does not depend on the activation width, so the A16
    checkpoint is the common weight solution and only the activation metadata
    needs rewriting.
    """

    import shutil

    from gptqmodel.utils.safe import safetensors_load_file as load_file
    from gptqmodel.utils.safe import safetensors_save_file as save_file
    from gptqmodel.weight_loader import safe_open

    dest.mkdir(parents=True, exist_ok=True)
    rewritten = {"model.safetensors", "quantize_config.json", "config.json"}
    for item in source.iterdir():
        if item.is_file() and item.name not in rewritten:
            shutil.copy2(item, dest / item.name)

    with safe_open(str(source / "model.safetensors"), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    payload = load_file(str(source / "model.safetensors"))
    for module, module_bits in bits.items():
        key = f"{module}.act_bits"
        if key not in payload:
            raise KeyError(f"{key} is missing from {source / 'model.safetensors'}")
        payload[key] = torch.full_like(payload[key], int(module_bits))
    save_file(payload, str(dest / "model.safetensors"), metadata=metadata)

    quant_config = json.loads((source / "quantize_config.json").read_text())
    quant_config.update(updates)
    (dest / "quantize_config.json").write_text(json.dumps(quant_config, indent=2) + "\n")

    model_config = json.loads((source / "config.json").read_text())
    embedded = model_config.get("quantization_config")
    if isinstance(embedded, dict):
        embedded.update(updates)
        model_config["quantization_config"] = embedded
        (dest / "config.json").write_text(json.dumps(model_config, indent=2) + "\n")
    return dest


def _derive_activation_row(
    name: str,
    args: argparse.Namespace,
    calibration: list[str],
    tokenizer,
    output_dir: Path,
):
    """Write an A4 / A4-MP checkpoint from the already-solved A16 weights.

    The ternary weight solve does not depend on the activation width, so the
    A16 checkpoint is the common weight solution.  Re-quantizing for each
    activation row would repeat the same solve.
    """

    base = output_dir / "twla-a16"
    if not base.exists():
        raise FileNotFoundError(f"{name} needs the `twla-a16` checkpoint at {base}")
    updates = {}
    if name == "twla-a4":
        bits = dict.fromkeys(_checkpoint_activation_bits(base), 4)
        updates["act_bits"] = 4
    elif name == "twla-a4mp":
        cfg = _build_config(name, args)
        model = GPTQModel.load(
            str(base),
            backend=BACKEND.AUTO,
            dtypes=DtypeConfig.from_compute(torch.float16),
            placement=PlacementConfig(device=args.device),
        )
        batch = _validation_batch(tokenizer, calibration, args)
        if batch is None:
            raise RuntimeError("no calibration rows available for the ILA-AMP search")
        summary = apply_ila_amp(model, cfg, batch)
        if summary is None:
            raise RuntimeError("ILA-AMP search could not score the model")
        bits = {
            module_name: int(module.act_bits.item())
            for module_name, module in model.model.named_modules()
            if isinstance(module, TwlaTorchLinear)
        }
        print(json.dumps({"ila_amp": summary}, sort_keys=True), flush=True)
        updates.update(
            {
                "ila_amp": True,
                "ila_amp_candidates": list(cfg.ila_amp_candidates),
                "ila_amp_baseline_bits": cfg.ila_amp_baseline_bits,
                "ila_amp_avg_bits": cfg.ila_amp_avg_bits,
                "ila_amp_pair_beta": cfg.ila_amp_pair_beta,
                "ila_amp_rows": cfg.ila_amp_rows,
                "ila_amp_seq_len": cfg.ila_amp_seq_len,
            }
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise ValueError(f"{name} cannot be derived from the A16 checkpoint")
    return _write_activation_checkpoint(base, output_dir / name, bits, updates), bits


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


def _evaluate(
    name: str,
    checkpoint: Path,
    args: argparse.Namespace,
    eval_tokens,
    expect_act_bits: dict[str, int] | None = None,
):
    # Pin the portable GPTQ kernel for consistent 2-bit asymmetric checkpoint reads.
    backend = BACKEND.AUTO if name.startswith("twla") else BACKEND.GPTQ_TORCH
    model = GPTQModel.load(
        str(checkpoint),
        backend=backend,
        dtypes=DtypeConfig.from_compute(torch.float16),
        placement=PlacementConfig(device=args.device),
    )
    if expect_act_bits is not None:
        actual = {
            module_name: int(module.act_bits.item())
            for module_name, module in model.model.named_modules()
            if isinstance(module, TwlaTorchLinear)
        }
        mismatched = {
            module_name: (expected, actual.get(module_name))
            for module_name, expected in expect_act_bits.items()
            if actual.get(module_name) != expected
        }
        if mismatched:
            raise RuntimeError(
                f"{name}: activation widths did not round-trip through the "
                f"checkpoint: {mismatched}"
            )
    ppl = _perplexity(model.model, eval_tokens, args.device, args.eval_seq_len)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ppl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local path or Hub id of the pretrained model")
    parser.add_argument(
        "--configs",
        default="dense,rtn,gptq,twla-a16,twla-a4,twla-a4mp",
        help="Comma-separated rows: dense, rtn, gptq, twla-a16, twla-a4, twla-a4mp, twla-nokotms",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="auto")
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calibration-rows", type=int, default=128)
    parser.add_argument("--calibration-seq-len", type=int, default=512)
    parser.add_argument("--eval-rows", type=int, default=16)
    parser.add_argument("--eval-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--twla-e2m-iters", dest="twla_e2m_iters", type=int, default=15)
    parser.add_argument("--twla-kotms", dest="twla_kotms", choices=("on", "off"), default="on")
    parser.add_argument("--twla-kotms-iters", dest="twla_kotms_iters", type=int, default=100)
    parser.add_argument("--ila-amp-avg-bits", dest="ila_amp_avg_bits", type=float, default=4.0)
    parser.add_argument("--ila-amp-rows", dest="ila_amp_rows", type=int, default=4)
    parser.add_argument("--ila-amp-seq-len", dest="ila_amp_seq_len", type=int, default=1024)
    parser.add_argument("--output-dir", dest="output_dir", type=Path, default=Path("/tmp/twla_ppl"))
    parser.add_argument(
        "--reuse-existing",
        dest="reuse_existing",
        action="store_true",
        help="Reuse a checkpoint already present in --output-dir instead of re-quantizing",
    )
    parser.add_argument("--local-files-only", dest="local_files_only", action="store_true")
    args = parser.parse_args()
    args.device = _device(args.device)
    torch.cuda.set_device(args.device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = load_tokenizer(args.model, local_files_only=args.local_files_only)
    calibration_ids = _load_windows(
        tokenizer, "train", args.calibration_rows, args.calibration_seq_len
    )
    calibration = [
        tokenizer.decode(row.tolist())
        for row in calibration_ids.reshape(-1, args.calibration_seq_len)
    ]
    eval_tokens = _load_windows(tokenizer, "test", args.eval_rows, args.eval_seq_len)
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
            ppl = _perplexity(dense.model, eval_tokens, args.device, args.eval_seq_len)
            del dense
            gc.collect()
            torch.cuda.empty_cache()
            row = {"config": name, "ppl": ppl}
        elif name in ("twla-a4", "twla-a4mp") and (args.output_dir / "twla-a16").exists():
            checkpoint, bits = _derive_activation_row(
                name, args, calibration, tokenizer, args.output_dir
            )
            ppl = _evaluate(name, checkpoint, args, eval_tokens, expect_act_bits=bits)
            row = {"config": name, "ppl": ppl, "derived_from": "twla-a16"}
        elif args.reuse_existing and (args.output_dir / name).exists():
            checkpoint = args.output_dir / name
            ppl = _evaluate(name, checkpoint, args, eval_tokens)
            row = {"config": name, "ppl": ppl, "reused_checkpoint": str(checkpoint)}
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
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        rows.append(row)

    reference = next((row["ppl"] for row in rows if row["config"] == "gptq"), None)
    if reference:
        for row in rows:
            row["delta_vs_gptq_pct"] = round((row["ppl"] / reference - 1.0) * 100.0, 2)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
