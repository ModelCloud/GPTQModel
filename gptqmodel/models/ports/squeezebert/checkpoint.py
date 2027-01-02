# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import torch

from gptqmodel.utils.safe import safetensors_load_file, safetensors_save_file


_GROUPED = {
    "attention.query": "attention.self.q",
    "attention.key": "attention.self.k",
    "attention.value": "attention.self.v",
    "intermediate.conv1d": "intermediate.up",
    "output.conv1d": "output.down",
}


def split_projections(state):
    for name, tensor in state.items():
        name = name.replace(".word_embeddings.", ".token_embedding.").replace("encoder.layers.", "encoder.layer.")
        name = name.replace(".post_attention.layernorm.", ".attention.output.LayerNorm.")
        name = name.replace(".output.layernorm.", ".output.LayerNorm.")
        module, _, leaf = name.rpartition(".")
        for source, target in _GROUPED.items() | {("post_attention.conv1d", "attention.output.out")}:
            if not module.endswith("." + source):
                continue
            groups = 1 if source == "post_attention.conv1d" else 4
            if leaf == "weight" and tensor.ndim == 3 and tensor.size(-1) == 1:
                tensor = tensor.squeeze(-1)
            elif leaf != "bias" or tensor.ndim != 1:
                raise ValueError(f"Invalid pointwise kernel or bias: {name}")
            if tensor.size(0) % groups:
                raise ValueError(f"Invalid grouped output width: {name}")
            prefix = module.removesuffix(source) + target
            for i, part in enumerate(tensor.chunk(groups, dim=0)):
                path = prefix if groups == 1 else f"{prefix}.{i}"
                yield f"{path}.{leaf}", part
            break
        else:
            yield name, tensor


def prepare_squeezebert(source, destination):
    """Import one unsharded SqueezeBERT safetensors checkpoint into a new directory."""
    from .modeling import SqueezeBertConfig, SqueezeBertModel

    source, destination = Path(source), Path(destination)
    config = SqueezeBertConfig.load(str(source), local_files_only=True)
    if config.architectures != ["SqueezeBertModel"]:
        raise ValueError("Expected a standalone SqueezeBertModel")
    with torch.device("meta"):
        model = SqueezeBertModel(config)
    converted = {}
    for key, tensor in split_projections(safetensors_load_file(source / "model.safetensors")):
        if key in converted:
            raise ValueError(f"Duplicate target tensor: {key}")
        converted[key] = tensor
    model.load_state_dict(converted, strict=True, assign=True)
    destination.mkdir(parents=True)
    safetensors_save_file(converted, destination / "model.safetensors")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
    return destination
