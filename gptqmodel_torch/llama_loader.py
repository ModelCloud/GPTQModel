# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Materialize a standalone Llama decoder directly from safetensors."""

import json
from pathlib import Path

import torch
from torch import nn

from .checkpoint import checkpoint_tensors
from .llama import StandaloneLlama


_FLOAT_TYPES = (torch.float16, torch.bfloat16, torch.float32)
_EMBEDDING = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"


@torch.no_grad()
def load_checkpoint(directory, *, device, dtype):
    directory = Path(directory)
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Standalone Llama requires a CPU or CUDA device")
    if dtype is not None and dtype not in _FLOAT_TYPES:
        raise ValueError("dtype must be float16, bfloat16, or float32")

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = StandaloneLlama(config)
    expected = model.state_dict(keep_vars=True)
    seen = set()
    tied = config.get("tie_word_embeddings", False)
    shared = None
    for key, tensor in checkpoint_tensors(directory):
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or repeated checkpoint tensor: {key}")
        slot = expected[key]
        if tensor.shape != slot.shape:
            raise ValueError(f"{key}: expected shape {tuple(slot.shape)}, found {tuple(tensor.shape)}")
        if slot.is_floating_point():
            if tensor.dtype not in _FLOAT_TYPES:
                raise ValueError(f"{key}: expected a floating-point tensor, found {tensor.dtype}")
        elif tensor.dtype != slot.dtype:
            raise ValueError(f"{key}: expected {slot.dtype}, found {tensor.dtype}")
        seen.add(key)
        if tied and key in {_EMBEDDING, _HEAD}:
            if shared is not None:
                if shared.dtype != tensor.dtype or not torch.equal(shared, tensor):
                    raise ValueError("Tied embedding and language head contain different weights")
                continue
            shared = tensor
        owner, _, name = key.rpartition(".")
        module = model.get_submodule(owner)
        value = tensor.to(device=device, dtype=dtype if slot.is_floating_point() else None)
        if isinstance(slot, nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(module, name, value)
        if tied and key in {_EMBEDDING, _HEAD}:
            model.model.embed_tokens.weight = model.lm_head.weight = value

    if tied and seen.intersection({_EMBEDDING, _HEAD}):
        seen.update({_EMBEDDING, _HEAD})
    missing = expected.keys() - seen
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {', '.join(sorted(missing))}")
    if dtype is None:
        model.to(dtype=model.model.embed_tokens.weight.dtype)
    return model.eval()
