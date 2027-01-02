# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Stage the MLX affine Qwen4 MoE text decoder as memory-mapped BF16 safetensors."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from gptqmodel.weight_loader.session import CheckpointSession


def unpack(checkpoint, key, device):
    weight = checkpoint.ref(key).load()
    if weight.dtype == torch.bfloat16:
        return weight
    if weight.dtype != torch.uint32 or not key.endswith(".weight"):
        raise ValueError(f"Unexpected storage for {key}")
    prefix = key.removesuffix("weight")
    scales = checkpoint.ref(prefix + "scales").load()
    biases = checkpoint.ref(prefix + "biases").load()
    if (weight.size(-1) % 8 or scales.shape != (*weight.shape[:-1], weight.size(-1) // 8)
            or scales.shape != biases.shape or not scales.is_floating_point() or biases.dtype != scales.dtype):
        raise ValueError(f"Expected affine groups of 64 for {key}")
    result = torch.empty((*weight.shape[:-1], weight.size(-1) * 8), dtype=torch.bfloat16)
    shifts = torch.arange(0, 32, 4, device=device)
    # Offline conversion only. Bound CUDA scratch independently of vocabulary size.
    chunk = 1 << 19
    for start in range(0, scales.numel(), chunk):
        rows = slice(start, start + chunk)
        words = weight.view(torch.int32).view(-1, 8)[rows].to(device)
        codes = ((words.unsqueeze(-1) >> shifts) & 15).view(-1, 64)
        scale = scales.view(-1, 1)[rows].to(device, dtype=torch.float32)
        bias = biases.view(-1, 1)[rows].to(device, dtype=torch.float32)
        result.view(-1, 64)[rows].copy_(codes * scale + bias)
    return result


def prepare(source, destination, device):
    metadata = json.loads((source / "config.json").read_text())
    config = metadata["text_config"]
    policy = {"bits": 4, "group_size": 64, "mode": "affine"}
    if (config.get("model_type") != "qwen4_moe_text" or metadata.get("quantization") != policy
            or metadata.get("quantization_config", policy) != policy):
        raise ValueError("Expected an MLX affine INT4 group-64 Qwen4 MoE checkpoint")
    checkpoint = CheckpointSession(source)
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for key in sorted(checkpoint.weight_map):
        if key.startswith("model.vision_tower.") or key.endswith((".scales", ".biases")):
            continue
        data = unpack(checkpoint, key, device)
        if key.endswith("conv1d.weight"):
            data = data.transpose(1, 2).contiguous()
        filename = f"model-{len(files):05d}.safetensors"
        save_file({key: data}, destination / filename)
        files[key] = filename
        del data
    (destination / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
    config["checkpoint_layout"] = "mlx_affine_bf16_text"
    (destination / "config.json").write_text(json.dumps(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.device)
