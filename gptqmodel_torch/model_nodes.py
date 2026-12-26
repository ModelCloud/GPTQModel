# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Logical identities for modules in GPT-QModel's decoder graph."""


# Only the block-level self-attention container has a distinct logical role
# name. Cross-attention and encoder-decoder attention are separate roles, so
# they keep their registered names in ``node_path``.
_LOGICAL_ATTENTION_NAMES = {"self_attn": "attention"}


def describe_text_model(
    model,
    *,
    backbone="model",
    vision_backbone=None,
    layer_containers=("layers",),
):
    """Assign root-relative node metadata for a text model and its optional vision tower."""
    for registered_path, module in model.named_modules():
        if not registered_path:
            module.node_name = "model"
            module.node_path = "."
            continue
        parts = registered_path.split(".")
        module.node_name = parts[-1]
        tower = "text"
        if parts[0] == vision_backbone:
            tower = "vision"
            parts = parts[1:]
        elif parts[0] == backbone:
            parts = parts[1:]
        if parts and parts[0] in layer_containers:
            parts[0] = "layer"
            if len(parts) > 2:
                parts[2] = _LOGICAL_ATTENTION_NAMES.get(parts[2], parts[2])
        module.node_path = "." + ".".join((tower, *parts))


def describe_multimodal_model(model, *, tower_paths, layer_containers=("layers",)):
    """Assign logical paths to a composite model and its registered towers."""
    for path, module in model.named_modules():
        module.node_name = path.rsplit(".", 1)[-1] if path else "model"
        parts = path.split(".") if path else []
        for prefix, tower in tower_paths.items():
            if not prefix or path == prefix or path.startswith(prefix + "."):
                suffix = (
                    path[len(prefix):].removeprefix(".")
                    if prefix
                    else path
                )
                parts = suffix.split(".") if suffix else []
                if parts and parts[0] in layer_containers:
                    parts[0] = "layer"
                    if len(parts) > 2:
                        parts[2] = _LOGICAL_ATTENTION_NAMES.get(parts[2], parts[2])
                parts.insert(0, tower)
                break
        module.node_path = "." + ".".join(parts)


def inherit_module_node(source, replacement):
    """Retain the logical identity of a slot when its module is replaced."""
    if replacement is not None and "node_path" in vars(source):
        replacement.node_name = source.node_name
        replacement.node_path = source.node_path
    return replacement
