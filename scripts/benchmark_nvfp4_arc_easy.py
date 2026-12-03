#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ARC-Easy accuracy for saved NVFP4 checkpoints.

Scores the unquantized model and any number of saved checkpoints on the same
ARC-Easy questions with a fixed prompt format, so the only difference between
rows is the weight solver.

Example:
    python scripts/benchmark_nvfp4_arc_easy.py \
        --dense /path/to/base-model \
        --checkpoints gptq=/tmp/nvfp4_ppl/gptq,nvfp4-schur=/tmp/nvfp4_ppl/nvfp4-schur
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from gptqmodel.utils.dataset_loader import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from gptqmodel import GPTQModel


def _has_quantization_config(path: Path) -> bool:
    try:
        payload = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload.get("quantization_config"), dict)


def _load_model(path: str, device: torch.device):
    local = Path(path)
    if local.is_dir() and _has_quantization_config(local):
        return GPTQModel.load(path, device=device, dtype=torch.float16).model
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).eval().to(device)


@torch.inference_mode()
def _score_choice(model, tokenizer, prompt: str, choice: str, device: torch.device) -> tuple[float, int]:
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    choice_ids = tokenizer(" " + choice, return_tensors="pt", add_special_tokens=False).input_ids
    if choice_ids.shape[1] == 0:
        return -math.inf, 0
    ids = torch.cat((prompt_ids, choice_ids), dim=1).to(device)
    logits = model(ids, use_cache=False).logits[0].float()
    start = prompt_ids.shape[1] - 1
    window = logits[start : start + choice_ids.shape[1]]
    log_probs = torch.log_softmax(window, dim=-1)
    targets = ids[0, start + 1 : start + 1 + choice_ids.shape[1]]
    total = float(log_probs.gather(-1, targets[:, None]).sum())
    return total, int(choice_ids.shape[1])


def _arc_easy(model, tokenizer, rows, device: torch.device) -> dict:
    correct = 0
    correct_normalized = 0
    for row in rows:
        prompt = f"Question: {row['question']}\nAnswer:"
        scores = []
        for text in row["choices"]["text"]:
            total, tokens = _score_choice(model, tokenizer, prompt, text, device)
            scores.append((total, total / max(tokens, 1)))
        predicted = max(range(len(scores)), key=lambda index: scores[index][0])
        predicted_normalized = max(range(len(scores)), key=lambda index: scores[index][1])
        answer = row["answerKey"]
        if answer in row["choices"]["label"]:
            target = row["choices"]["label"].index(answer)
        else:
            target = int(answer) - 1
        correct += int(predicted == target)
        correct_normalized += int(predicted_normalized == target)
    total = max(len(rows), 1)
    return {
        "samples": len(rows),
        "acc": correct / total,
        "acc_norm": correct_normalized / total,
    }


def _parse_checkpoints(value: str) -> list[tuple[str, str]]:
    entries = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, path = item.partition("=")
        if not path:
            raise ValueError(f"Checkpoint entries must be `name=path`, got {item!r}.")
        entries.append((name.strip(), path.strip()))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", required=True, help="Local path of the unquantized model")
    parser.add_argument("--checkpoints", default="", help="Comma-separated `name=path` entries")
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("/tmp/nvfp4_arc_easy.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = AutoTokenizer.from_pretrained(args.dense)
    dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", local_only=False, split="test")
    rows = dataset.select(range(min(args.samples, len(dataset))))

    results = []
    for name, path in [("dense", args.dense), *_parse_checkpoints(args.checkpoints)]:
        model = _load_model(path, device)
        metrics = _arc_easy(model, tokenizer, rows, device)
        del model
        torch.cuda.empty_cache()
        row = {"config": name, "path": path, **metrics}
        print(json.dumps(row, sort_keys=True), flush=True)
        results.append(row)

    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
