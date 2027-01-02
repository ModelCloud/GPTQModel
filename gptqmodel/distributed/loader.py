# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Materialize only the local stage and tensor partition of a dense decoder."""

from pathlib import Path

import torch
from torch import nn

from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping


def _source_keys(model, checkpoint):
    names = set(model.state_dict())
    mapping = native_checkpoint_key_mapping(names, checkpoint.weight_map, model.base_model_prefix)
    sources = {}
    for source in checkpoint.weight_map:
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
    shards, routed, _ = _layout(model, topology.tp_rank, topology.tp_size)
    if routed:
        raise ValueError("Distributed checkpoint loading requires a dense decoder")
    slices = {}
    for shard in shards:
        name = f"{names[shard.owner]}.{shard.field}"
        slices[f"{name}.weight"] = shard
        if shard.axis == 0:
            slices[f"{name}.bias"] = shard
    return slices


def _read(ref, param, shard, device):
    shape = list(param.shape)
    if shard is not None:
        shape[shard.axis] *= shard.size
    if tuple(shape) != tuple(ref.shape) or not ref.dtype.is_floating_point:
        raise ValueError(f"Expected floating-point {ref.name} of shape {shape}, got {ref.dtype} {ref.shape}")

    if shard is None:
        value = ref.load()
    else:
        width = param.shape[shard.axis]
        start = shard.rank * width
        if shard.axis == 0:
            value = ref.load(rows=(start, start + width))
        else:
            # Large CPU reads are file-backed views. Pack the strided local
            # columns before device transfer so no full projection reaches GPU.
            value = ref.load().narrow(1, start, width).contiguous()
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
    """Build distributed inference from a local dense Llama or Qwen3 safetensors checkpoint.

    Accept a checkpoint directory, index or single file with adjacent config.json.
    The model is partitioned on meta before the first weight is read.
    """
    from ..models.ports.native.auto import NativeConfig, NativeForCausalLM
    from ..weight_loader.session import CheckpointSession
    from .engine import DistributedInference

    path = Path(path)
    config = NativeConfig.load(path if path.is_dir() else path.parent, local_files_only=True)
    if config.model_type not in {"llama", "qwen3"} or getattr(config, "quantization_config", None):
        raise ValueError("Distributed checkpoint loading supports dense Llama and Qwen3 only")
    checkpoint = CheckpointSession(path)
    with torch.device("meta"):
        model = NativeForCausalLM.build(config, dtype=dtype or config.dtype).eval()
    sources = _source_keys(model, checkpoint)
    slices = _slices(model, context.topology)
    engine = DistributedInference(model, context)
    loaded = {}
    for name, param in list(model.named_parameters(remove_duplicate=False)):
        source_name = name.removesuffix(".reduction_bias") + ".bias" if name.endswith(".reduction_bias") else name
        if source_name not in sources:
            raise ValueError(f"Missing local checkpoint weight {source_name}")
        source = sources[source_name]
        if source not in loaded:
            loaded[source] = _read(checkpoint.ref(source), param, slices.get(source_name), context.device)
        owner, _, field = name.rpartition(".")
        setattr(model.get_submodule(owner), field, loaded[source])
    _restore_buffers(model, context.device)
    return engine
