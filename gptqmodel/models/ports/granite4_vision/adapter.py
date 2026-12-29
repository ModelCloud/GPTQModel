# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load the release's vision-only projection deltas as safetensors data."""

import json
import math

import torch

from ....utils.checkpoint_paths import assert_source_read_allowed, resolve_checkpoint_path
from ....weight_loader import safe_open
from ....weight_loader.hooks import AlignDevicesHook, iter_hooks, module_hook


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
_TARGETS = {
    "self_attn.q_proj": ("self_attn", "q"),
    "self_attn.k_proj": ("self_attn", "k"),
    "self_attn.v_proj": ("self_attn", "v"),
    "self_attn.o_proj": ("self_attn", "out"),
    "shared_mlp.input_linear": ("mlp", "fused_gate_up"),
    "shared_mlp.output_linear": ("mlp", "down"),
}


def load_adapter_from_directory(model, directory):
    paths = []
    for name in ADAPTER_FILES:
        path = resolve_checkpoint_path(directory, name, kind="Granite 4.0 Vision adapter", follow_symlinks=False)
        assert_source_read_allowed(directory, path, kind="Granite 4.0 Vision adapter")
        paths.append(path)
    load_adapter(model, *paths)


def load_adapter(model, metadata, weights):
    if not model.config.has_vision_adapter or getattr(model, "_vision_adapter_loaded", False):
        return
    with open(metadata, encoding="utf-8") as handle:
        settings = json.load(handle)
    rank = settings["r"]
    alpha = settings["lora_alpha"]
    if (
        settings.get("peft_type") != "LORA"
        or settings.get("bias") != "none"
        or settings.get("rank_pattern")
        or settings.get("alpha_pattern")
        or settings.get("use_dora")
        or settings.get("use_rslora")
        or settings.get("fan_in_fan_out")
        or settings.get("modules_to_save")
        or type(rank) is not int
        or not 0 < rank <= model.config.text_config.hidden_size
        or type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Unsupported Granite 4.0 Vision adapter configuration")

    owners = {}
    for index, layer in enumerate(model.model.language_model.layers):
        # The deltas consume activations in the decoder block, alongside its
        # residual path. Packed projection buffers can include CPU metadata.
        device = layer.input_layernorm.weight.device
        for hook in iter_hooks(module_hook(layer)):
            if isinstance(hook, AlignDevicesHook) and hook.execution_device is not None:
                device = torch.device(hook.execution_device)
        if device.type == "meta":
            device = torch.device("cpu")
        for source, (block_name, name) in _TARGETS.items():
            block = getattr(layer, block_name)
            projection = getattr(block, name)
            adapter = block.vision_adapter[name]
            for part, shape in (("A", (rank, projection.in_features)), ("B", (projection.out_features, rank))):
                key = f"base_model.model.model.language_model.layers.{index}.{source}.lora_{part}.weight"
                owners[key] = (adapter, part.lower(), shape, device)
    with safe_open(weights) as archive:
        if set(archive.keys()) != owners.keys():
            raise ValueError("Granite 4.0 Vision adapter must contain all six decoder projections per layer")
        for key, (adapter, part, shape, device) in owners.items():
            tensor = archive.get_tensor(key)
            if tensor.shape != shape or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"Invalid Granite 4.0 Vision adapter tensor {key}")
            setattr(adapter, part, tensor.to(device=device))
            adapter.scale = alpha / rank
    model._vision_adapter_loaded = True
