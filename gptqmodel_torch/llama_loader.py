# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Materialize a standalone decoder directly from safetensors."""

from pathlib import Path

import torch
from torch import nn

from .checkpoint import checkpoint_config, checkpoint_tensors
from .llama import _AWQLinear, decoder_class


_FLOAT_TYPES = (torch.float16, torch.bfloat16, torch.float32)
_EMBEDDING = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"


def _accept_dense_projection(model, owner, expected, seen):
    # Some AWQ writers deliberately keep selected projections dense.
    # Decide by their actual payload and reject mixed dense/packed keys.
    modules = owner.rsplit(".", 1)
    if len(modules) != 2:
        return
    try:
        packed = model.get_submodule(owner)
    except AttributeError:
        return
    if not isinstance(packed, _AWQLinear):
        return
    packed_keys = {owner + "." + name for name in ("qweight", "qzeros", "scales")}
    if seen & packed_keys:
        raise ValueError(f"Mixed dense and packed checkpoint tensors for {owner}")
    dense = nn.Linear(packed.qweight.size(0), packed.scales.size(1), bias=False, device="meta")
    dense.bias = packed.bias
    setattr(model.get_submodule(modules[0]), modules[1], dense)
    for key in packed_keys:
        del expected[key]
    expected[owner + ".weight"] = dense.weight


@torch.no_grad()
def load_checkpoint(directory, *, device, dtype, required_family=None):
    directory = Path(directory)
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Standalone decoding requires a CPU or CUDA device")
    if dtype is not None and dtype not in _FLOAT_TYPES:
        raise ValueError("dtype must be float16, bfloat16, or float32")

    config = checkpoint_config(directory)
    if "quantization_config" not in config:
        for filename in ("quantize_config.json", "quant_config.json"):
            sidecar = checkpoint_config(directory, filename, optional=True)
            if sidecar is not None:
                config["quantization_config"] = sidecar
                break
    with torch.device("meta"):
        cls = decoder_class(config, required_family=required_family)
        model = cls(config)
    expected = model.state_dict(keep_vars=True)
    seen = set()
    tied = config.get("tie_word_embeddings", False)
    shared = None
    for key, tensor in checkpoint_tensors(directory):
        owner, _, name = key.rpartition(".")
        if key not in expected and name == "weight":
            _accept_dense_projection(model, owner, expected, seen)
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
    if not any(key.endswith(".qweight") for key in seen):
        raise ValueError("AWQ checkpoint contains no packed projections")
    if dtype is None:
        model.to(dtype=model.model.embed_tokens.weight.dtype)
    return model.eval()
