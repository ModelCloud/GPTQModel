# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Materialize only the local stage and tensor partition of a decoder."""

from pathlib import Path

import torch
from torch import nn

from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_leaf,
    dense_export_expert_bank_fusions,
    native_checkpoint_key_mapping,
)
from gptqmodel_torch.stage_traits import CheckpointTraits


def _expert_plans(model, keys):
    """Resolve published split experts to the native stacked gate/up and down banks."""
    split = {}
    for key in keys:
        if ".experts." in key:
            canonical = canonicalize_checkpoint_leaf(key)
            if canonical in split:
                raise ValueError(f"Ambiguous checkpoint weights for {canonical}")
            split[canonical] = key
    banks = {}
    for fusion in dense_export_expert_bank_fusions(split, num_experts=model.config.experts):
        target = fusion.target.replace(".fused_gate_up", ".gate_up_proj")
        banks[target] = tuple(tuple(split[name] for name in group) for group in fusion.source_groups)
    expected = {name for name, _ in model.named_parameters() if ".experts." in name}
    if expected != banks.keys():
        raise ValueError(f"Expected split expert projections for native banks: {sorted(expected ^ banks.keys())}")
    return banks


def _load_bank(param, groups, checkpoint, context):
    """Fill the final local bank in place, never staging a full bank or concatenating on GPU."""
    topo = context.topology
    output = torch.empty_like(param, device=context.device)
    for index, group in enumerate(groups):
        # Gate and up are independently partitioned by output channel. Down
        # consumes the corresponding intermediate channels on this rank.
        axis = 0 if len(group) == 2 else 1
        for key, dest in zip(group, output[index].chunk(len(group), dim=0), strict=True):
            ref = checkpoint.ref(key)
            value = _projection(ref, dest.shape, axis, topo.tp_rank, topo.tp_size)
            dest.copy_(value)
    return nn.Parameter(output, requires_grad=False)


def _source_keys(model, checkpoint):
    names = set(model.state_dict())
    keys = [key for key in checkpoint.weight_map if ".experts." not in key]
    mapping = native_checkpoint_key_mapping(names, keys, model.base_model_prefix)
    sources = {}
    for source in keys:
        name = mapping.get(source, source)
        if name in names:
            if name in sources:
                raise ValueError(f"Ambiguous checkpoint weights for {name}")
            sources[name] = source

    # Resolve before pruning. A tied output on the last stage may be stored
    # only under the first stage's embedding key (or vice versa).
    for target, owner in model.all_tied_weights_keys.items():
        if owner in sources or target in sources:
            sources[owner] = sources[target] = sources.get(owner) or sources[target]
    return sources


def _slices(model, topology):
    from .tensor import _layout

    if topology.tp_size == 1:
        return {}
    names = {module: name for name, module in model.named_modules()}
    shards, _, _ = _layout(model, topology.tp_rank, topology.tp_size)
    slices = {}
    for shard in shards:
        name = f"{names[shard.owner]}.{shard.field}"
        slices[f"{name}.weight"] = shard
        if shard.axis == 0:
            slices[f"{name}.bias"] = shard
    return slices


def _projection(ref, local_shape, axis=None, rank=0, size=1):
    shape = list(local_shape)
    if axis is not None:
        shape[axis] *= size
    if tuple(shape) != tuple(ref.shape) or not ref.dtype.is_floating_point:
        raise ValueError(f"Expected floating-point {ref.name} of shape {shape}, got {ref.dtype} {ref.shape}")

    if size == 1:
        return ref.load()
    width = local_shape[axis]
    start = rank * width
    if axis == 0:
        return ref.load(rows=(start, start + width))
    # Large CPU reads are file-backed views. Pack the strided local columns
    # before device transfer so no full projection reaches GPU.
    return ref.load().narrow(1, start, width).contiguous()


def _read(ref, param, shard, device):
    value = _projection(ref, param.shape, **(shard.options() if shard is not None else {}))
    return nn.Parameter(value.to(device=device, dtype=param.dtype), requires_grad=False)


def _restore_buffers(model, device):
    for module in model.modules():
        pending = {name: buf for name, buf in module.named_buffers(recurse=False) if buf.is_meta}
        if not pending:
            continue
        values = module.rebuild_non_persistent_buffers()
        for name, buf in pending.items():
            setattr(module, name, values[name].to(device=device, dtype=buf.dtype))


def load_distributed_checkpoint(path, context, *, dtype=None):
    """Build distributed inference from a local Llama, Qwen3 or split-expert Qwen3 MoE safetensors checkpoint.

    Accept a checkpoint directory, index or single file with adjacent config.json.
    The model is partitioned on meta before the first weight is read.
    """
    from ..models.ports.native.auto import NativeConfig, NativeForCausalLM
    from ..weight_loader.session import CheckpointSession
    from .engine import DistributedInference

    path = Path(path)
    config = NativeConfig.load(path if path.is_dir() else path.parent, local_files_only=True)
    storage = CheckpointTraits.resolve(config)
    if not storage.dense_slices or getattr(config, "quantization_config", None):
        raise ValueError("Distributed loading requires a declared floating-point slice layout")
    checkpoint = CheckpointSession(path)
    with torch.device("meta"):
        model = NativeForCausalLM.build(config, dtype=dtype or config.dtype).eval()
    sources = _source_keys(model, checkpoint)
    banks = _expert_plans(model, checkpoint.weight_map) if storage.split_experts else {}
    slices = _slices(model, context.topology)
    engine = DistributedInference(model, context)
    loaded = {}
    for name, param in list(model.named_parameters(remove_duplicate=False)):
        owner, _, field = name.rpartition(".")
        if name in banks:
            setattr(model.get_submodule(owner), field, _load_bank(param, banks[name], checkpoint, context))
            continue
        source_name = name.removesuffix(".reduction_bias") + ".bias" if name.endswith(".reduction_bias") else name
        if source_name not in sources:
            raise ValueError(f"Missing local checkpoint weight {source_name}")
        source = sources[source_name]
        if source not in loaded:
            loaded[source] = _read(checkpoint.ref(source), param, slices.get(source_name), context.device)
        setattr(model.get_submodule(owner), field, loaded[source])
    _restore_buffers(model, context.device)
    return engine
