# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Write complete indexed ERNIE 5.5 checkpoints with canonical tensor names."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ....quantization.config import FORMAT
from ....utils.model import TensorSource, streaming_state_dict_to_shards
from ...writer import _parse_max_shard_size


def _checkpoint_sources(model):
    # A matching shard name, shape and dtype cannot establish that values are unchanged.
    payload = {}
    for name, tensor in sorted(model.state_dict().items()):
        if isinstance(tensor, torch.Tensor):
            payload[name] = TensorSource(name, tensor.dtype, tuple(tensor.shape), tensor.contiguous())
    return payload


def save_checkpoint(wrapper, save_dir, *, safetensors_metadata, max_shard_size, meta_quantizer):
    model = wrapper.model
    destination = Path(save_dir).resolve()
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise ValueError("ERNIE 5.5 checkpoint destination must be empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = model.config.to_dict()
    config.pop("auto_map", None)
    metadata = {str(key): str(value) for key, value in (safetensors_metadata or {}).items()}
    metadata.update(format="pt", quant_method="fp8")
    if model.config.gptqmodel_ernie_projections:
        config["gptqmodel_ernie_source_quantization"] = (
            config.get("gptqmodel_ernie_source_quantization") or config.get("quantization_config")
        )
        quantization = wrapper.quantize_config.to_dict()
        quantization["format"] = FORMAT.GPTQ_V2.value
        quantization["checkpoint_format"] = FORMAT.GPTQ_V2.value
        config["quantization_config"] = quantization
        metadata.update(quant_method="gptq", checkpoint_format=FORMAT.GPTQ_V2.value)
    if meta_quantizer is not None:
        metadata["quantizer"] = str(meta_quantizer)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as staging:
        _, weight_map, total_size = streaming_state_dict_to_shards(
            _checkpoint_sources(model),
            staging,
            "model",
            "model.safetensors",
            metadata,
            _parse_max_shard_size(max_shard_size),
        )
        root = Path(staging)
        for filename, data in (
            ("config.json", config),
            ("model.safetensors.index.json", {"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        ):
            (root / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tokenizer = getattr(wrapper, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.save_pretrained(staging)
            tokenizer_config = root / "tokenizer_config.json"
            if tokenizer_config.is_file():
                tokenizer_data = json.loads(tokenizer_config.read_text(encoding="utf-8"))
                tokenizer_data.pop("auto_map", None)
                tokenizer_config.write_text(
                    json.dumps(tokenizer_data, indent=2) + "\n", encoding="utf-8"
                )
        generation = getattr(model, "generation_config", None)
        if generation is not None:
            generation.save_pretrained(staging)
        if destination.exists():
            destination.rmdir()
        os.replace(root, destination)
