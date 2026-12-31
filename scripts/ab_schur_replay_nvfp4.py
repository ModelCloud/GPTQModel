#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Minimal W4A16 A/B for NVFP4 block-scale selection.

The script quantizes every ``nn.Linear`` except the language-model head with
GPTQ + NVFP4 and compares two scale selectors on the same calibration
Hessians:

* ``max``: max-scaled block scales, the GPTQ NVFP4 baseline.
* ``schur_replay``: the paper's proposal/replay/commit selector.

Weights are replaced by their dequantized NVFP4 values before evaluation, so
this measures weight-only quality (W4A16) without a packing kernel.  The
calibration Hessians come from the original model once and are shared by both
selectors; this is the standard layer-independent GPTQ approximation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import pcre


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from gptqmodel import GPTQModel, PlacementConfig
from gptqmodel.quantization.nvfp4 import gptq_nvfp4_quantize
from gptqmodel.utils.dataset_loader import load_dataset
from gptqmodel_torch.tokenization._framework import load_tokenizer


_LAYER_PATTERN = pcre.compile(r"(?:^|\.)layers\.(\d+)\.")


def _layer_index(name: str) -> int | None:
    match = _LAYER_PATTERN.search(name)
    return int(match.group(1)) if match else None


def _load_text(dataset: str, config: str | None, split: str) -> str:
    data = load_dataset(
        dataset,
        config,
        split=split,
        local_only=False,
    )
    return "\n".join(text for text in data["text"] if text.strip())


def _windows(tokenizer, text: str, count: int, sequence_length: int) -> torch.Tensor:
    needed = count * sequence_length
    # Tokenize a growing character prefix instead of the whole corpus; the
    # tokenizer otherwise warns about the multi-million-token source and does
    # unnecessary work.
    prefix = min(len(text), max(needed * 4, 4096))
    ids = tokenizer(
        text[:prefix], return_tensors="pt", add_special_tokens=False
    ).input_ids[0]
    while ids.numel() < needed and prefix < len(text):
        prefix = min(len(text), prefix * 2)
        ids = tokenizer(
            text[:prefix], return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
    if ids.numel() < needed:
        raise ValueError(
            f"Corpus has {ids.numel()} tokens, need {needed} for "
            f"{count} windows of {sequence_length}."
        )
    return ids[:needed].reshape(count, sequence_length)


def _target_modules(model: nn.Module, max_layers: int) -> list[tuple[str, nn.Linear]]:
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name == "lm_head" or name.endswith(".lm_head"):
            continue
        if max_layers:
            layer = _layer_index(name)
            if layer is not None and layer >= max_layers:
                continue
        targets.append((name, module))
    return sorted(targets, key=lambda item: item[0])


def _capture_hessians(
    model: nn.Module,
    targets: Iterable[tuple[str, nn.Linear]],
    windows: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    hessians = {
        name: torch.zeros(
            module.in_features,
            module.in_features,
            dtype=torch.float32,
            device=device,
        )
        for name, module in targets
    }

    def make_hook(name: str):
        def hook(module, args):
            activation = args[0]
            if isinstance(activation, (tuple, list)):
                activation = activation[0]
            flat = activation.detach().reshape(-1, activation.shape[-1]).float()
            hessians[name].add_(flat.transpose(0, 1) @ flat)

        return hook

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    try:
        with torch.no_grad():
            for start in range(0, windows.shape[0], batch_size):
                batch = windows[start : start + batch_size].to(device)
                model(input_ids=batch)
    finally:
        for handle in handles:
            handle.remove()
    return {name: value.cpu() for name, value in hessians.items()}


def _quantize(
    targets: Iterable[tuple[str, nn.Linear]],
    hessians: dict[str, torch.Tensor],
    selector: str,
    args: argparse.Namespace,
) -> dict:
    total_squared_error = 0.0
    total_weight_energy = 0.0
    changed_groups = 0
    groups = 0
    old_score = 0.0
    new_score = 0.0
    per_layer = []
    started = time.time()

    for index, (name, module) in enumerate(targets):
        weight = module.weight.detach().float()
        hessian = hessians[name].to(module.weight.device)
        result = gptq_nvfp4_quantize(
            weight,
            hessian,
            selector=selector,
            half_window=args.half_window,
            iterations=args.iterations,
            damp_percent=args.damp,
        )
        squared_error = (result.weight - weight).pow(2).sum().item()
        weight_energy = weight.pow(2).sum().item()
        total_squared_error += squared_error
        total_weight_energy += weight_energy
        if result.stats is not None:
            changed_groups += result.stats.changed_groups
            groups += result.stats.groups
            old_score += result.stats.old_score
            new_score += result.stats.new_score
        module.weight.data.copy_(result.weight.to(module.weight.dtype))
        per_layer.append(
            {
                "name": name,
                "relative_mse": squared_error / max(weight_energy, 1e-30),
            }
        )
        del hessian, weight, result
        if (index + 1) % 20 == 0 or index + 1 == len(targets):
            print(f"  [{selector}] quantized {index + 1}/{len(targets)}", flush=True)

    return {
        "selector": selector,
        "layers": len(per_layer),
        "weight_relative_mse": total_squared_error / max(total_weight_energy, 1e-30),
        "mean_layer_relative_mse": sum(item["relative_mse"] for item in per_layer)
        / max(len(per_layer), 1),
        "changed_row_groups": changed_groups,
        "row_groups": groups,
        "changed_fraction": changed_groups / max(groups, 1),
        "old_score": old_score,
        "new_score": new_score,
        "score_improvement": old_score - new_score,
        "runtime_seconds": time.time() - started,
        "per_layer": per_layer,
    }


def _evaluate(model: nn.Module, windows: torch.Tensor, device: torch.device) -> dict:
    losses = []
    with torch.no_grad():
        for start in range(windows.shape[0]):
            ids = windows[start : start + 1].to(device)
            output = model(input_ids=ids, labels=ids)
            losses.append(float(output.loss))
    mean_loss = sum(losses) / len(losses)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "windows": len(losses),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--calibration-seq-len", type=int, default=1024)
    parser.add_argument("--heldout-samples", type=int, default=32)
    parser.add_argument("--heldout-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--selectors", default="max,schur_replay")
    parser.add_argument("--half-window", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-layers", type=int, default=0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--output", default="/tmp/schur_replay_ab.json")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    selectors = [item.strip() for item in args.selectors.split(",") if item.strip()]
    for selector in selectors:
        if selector not in {"max", "schur_replay"}:
            raise ValueError(f"Unknown selector {selector!r}.")

    print(f"Loading tokenizer/model from {args.model}", flush=True)
    tokenizer = load_tokenizer(args.model)
    model = GPTQModel.load(args.model, placement=PlacementConfig(device=device)).model
    model.eval()
    model.config.use_cache = False

    train_text = _load_text(args.dataset, args.dataset_config, "train")
    validation_text = _load_text(args.dataset, args.dataset_config, "validation")
    calibration = _windows(
        tokenizer,
        train_text,
        args.calibration_samples,
        args.calibration_seq_len,
    )
    heldout = _windows(
        tokenizer,
        validation_text,
        args.heldout_samples,
        args.heldout_seq_len,
    )

    targets = _target_modules(model, args.max_layers)
    if not targets:
        raise ValueError("No quantizable nn.Linear modules were selected.")
    print(
        f"Capturing Hessians for {len(targets)} linear modules "
        f"({args.calibration_samples} x {args.calibration_seq_len} tokens)",
        flush=True,
    )
    hessians = _capture_hessians(
        model,
        targets,
        calibration,
        device,
        args.batch_size,
    )
    torch.cuda.empty_cache()

    original = {
        name: module.weight.detach().cpu().clone() for name, module in targets
    }

    def restore() -> None:
        for name, module in targets:
            module.weight.data.copy_(original[name].to(module.weight.device))

    results = {}
    for selector in selectors:
        restore()
        torch.cuda.empty_cache()
        print(f"Quantizing with selector={selector}", flush=True)
        stats = _quantize(targets, hessians, selector, args)
        evaluation = None if args.skip_eval else _evaluate(model, heldout, device)
        results[selector] = {"quantization": stats, "evaluation": evaluation}
        if evaluation is not None:
            print(
                f"  loss={evaluation['loss']:.6f} "
                f"ppl={evaluation['perplexity']:.4f} "
                f"weight_rel_mse={stats['weight_relative_mse']:.6e} "
                f"changed={stats['changed_fraction']:.2%}",
                flush=True,
            )
        else:
            print(
                f"  weight_rel_mse={stats['weight_relative_mse']:.6e} "
                f"changed={stats['changed_fraction']:.2%}",
                flush=True,
            )
    restore()

    payload = {
        "model": args.model,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "calibration": {
            "samples": args.calibration_samples,
            "sequence_length": args.calibration_seq_len,
        },
        "heldout": {
            "samples": args.heldout_samples,
            "sequence_length": args.heldout_seq_len,
        },
        "settings": {
            "half_window": args.half_window,
            "iterations": args.iterations,
            "damp": args.damp,
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {args.output}", flush=True)

    if "max" in results and "schur_replay" in results:
        baseline = results["max"]
        replay = results["schur_replay"]
        print("\nA/B summary")
        print(
            f"  weight rel MSE: {baseline['quantization']['weight_relative_mse']:.6e} "
            f"-> {replay['quantization']['weight_relative_mse']:.6e}"
        )
        if baseline["evaluation"] is not None and replay["evaluation"] is not None:
            print(
                f"  held-out loss:  {baseline['evaluation']['loss']:.6f} "
                f"-> {replay['evaluation']['loss']:.6f}"
            )
            print(
                f"  held-out ppl:   {baseline['evaluation']['perplexity']:.4f} "
                f"-> {replay['evaluation']['perplexity']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
