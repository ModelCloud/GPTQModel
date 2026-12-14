# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Materialize a standalone decoder directly from safetensors."""

import os
import sys
from pathlib import Path

import torch
from torch import nn

from .checkpoint import (
    CheckpointIndexView,
    _checkpoint_index,
    _model_index,
    auxiliary_checkpoint_keys,
    checkpoint_float_dtype,
    checkpoint_tied_keys,
)
from .checkpoint_inspection import read_config
from .dimensions import model_dimensions
from .gptq import GPTQLinear
from .llama import _AWQLinear, decoder_class
from .mx import E8M0Linear


_FLOAT_TYPES = (torch.float16, torch.bfloat16, torch.float32)


def _accept_dense_projection(model, owner, expected, seen):
    # Some checkpoint writers deliberately keep selected projections dense.
    # Decide by their actual payload and reject mixed dense/packed keys.
    modules = owner.rsplit(".", 1)
    if len(modules) != 2:
        return
    try:
        packed = model.get_submodule(owner)
    except AttributeError:
        return
    if not isinstance(packed, (_AWQLinear, GPTQLinear)):
        return
    packed_keys = {owner + "." + name for name in ("qweight", "qzeros", "scales")}
    if isinstance(packed, GPTQLinear):
        packed_keys.add(owner + ".g_idx")
    if seen & packed_keys:
        raise ValueError(f"Mixed dense and packed checkpoint tensors for {owner}")
    dense = nn.Linear(packed.in_features, packed.out_features, bias=False, device="meta")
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

    config = model_dimensions(read_config(directory).config)
    cls = decoder_class(config, required_family=required_family)
    index = _checkpoint_index(directory, model_type=config["model_type"])
    if config["model_type"] == "deepseek_v41":
        from .deepseek_v41.checkpoint import load

        return load(config, directory, index, device, dtype)
    construct = getattr(cls, "from_packed_index", None)
    with torch.device("meta"):
        model = cls(config) if construct is None else construct(config, index)
    expected = model.state_dict(keep_vars=True)
    seen = set()
    tied = checkpoint_tied_keys(model)
    shared = None
    keep_in_fp32 = frozenset(getattr(model, "keep_in_fp32", ()))
    index = _model_index(index, model)
    auxiliary = auxiliary_checkpoint_keys(index, model)
    if auxiliary:
        index = CheckpointIndexView({k: ref for k, ref in index.refs.items() if k not in auxiliary})
    if dtype is None:
        embedding = getattr(model, "tied_embedding_key", None) or "model.token_embedding.weight"
        activation_weight = getattr(model, "activation_dtype_key", None) or embedding
        for key in tied or (activation_weight,):
            if key in index.refs:
                dtype = index.refs[key].dtype
                if dtype not in _FLOAT_TYPES:
                    raise ValueError(f"{key}: expected a floating-point tensor for selecting the activation dtype")
                break
    # Older Unix Python keeps one descriptor per live mmap. Materialize CPU
    # weights there so resident models do not consume descriptors per tensor.
    copy_cpu_weights = device.type == "cpu" and os.name == "posix" and sys.version_info < (3, 13)
    granularity = (lambda ref: ref.path) if copy_cpu_weights else "tensor"
    assembly = {"assembly_device": device, "assembly_dtype": dtype} if isinstance(index, CheckpointIndexView) else {}
    for ref, tensor in index.load(granularity=granularity, zero_copy=not copy_cpu_weights, **assembly):
        key = ref.name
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
        module = model.get_submodule(owner)
        if name == "g_idx" and isinstance(module, GPTQLinear):
            groups = module.scales.size(0)
            if tensor.amin() < 0 or tensor.amax() >= groups:
                raise ValueError(f"{key}: group index outside [0, {groups})")
        seen.add(key)
        if tied and key in tied:
            if shared is not None:
                if shared.dtype != tensor.dtype or not torch.equal(shared, tensor):
                    raise ValueError("Tied embedding and language head contain different weights")
                continue
            shared = tensor
        if name == "scales" and isinstance(module, (_AWQLinear, GPTQLinear, E8M0Linear)):
            module.set_scales(tensor, device=device)
            continue
        tensor_dtype = checkpoint_float_dtype(key, dtype, keep_in_fp32) if slot.is_floating_point() else None
        if name == "bias":
            # A bias can be read before the weight that marks a dense override.
            packed_gptq = isinstance(module, GPTQLinear) and owner + ".weight" not in index.refs
            preserve_model_bias = (
                getattr(model, "preserve_packed_bias_dtype", False) and isinstance(module, (_AWQLinear, E8M0Linear))
            )
            if packed_gptq or preserve_model_bias:
                tensor_dtype = tensor.dtype
        value = tensor.to(device=device, dtype=tensor_dtype)
        if isinstance(slot, nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(module, name, value)
        if tied and key in tied:
            for tied_name in tied:
                parent, _, leaf = tied_name.rpartition(".")
                setattr(model.get_submodule(parent), leaf, value)

    if tied and seen.intersection(tied):
        seen.update(tied)
    missing = expected.keys() - seen
    if (config.get("quantization_config") or {}).get("desc_act") is False:
        # Without activation ordering, exporters may omit the contiguous group map.
        for key in tuple(missing):
            owner, _, name = key.rpartition(".")
            if name != "g_idx":
                continue
            module = model.get_submodule(owner)
            if isinstance(module, GPTQLinear):
                group = module.in_features if module.group_size == -1 else module.group_size
                module.g_idx = torch.arange(module.in_features, device=device, dtype=torch.int32) // group
                missing.remove(key)
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {', '.join(sorted(missing))}")
    if not getattr(model, "has_native_packed_weights", False) and not any(key.endswith(".qweight") for key in seen):
        raise ValueError("Quantized checkpoint contains no packed projections")
    initialize = getattr(model, "initialize_runtime_buffers", None)
    if initialize is not None:
        initialize(device)
    load_generation_settings = getattr(model, "load_generation_settings", None)
    if load_generation_settings is not None:
        load_generation_settings(directory)
    return model.eval()
