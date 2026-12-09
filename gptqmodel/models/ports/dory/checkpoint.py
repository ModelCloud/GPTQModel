# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Names of the separate attention and MLP halves in NVIDIA's checkpoint."""
from transformers.core_model_loading import WeightRenaming

from gptqmodel_torch.dory import dory_release_names


def release_names(config):
    return dory_release_names(config.num_hidden_layers)


def weight_mapping(config):
    mapping = [WeightRenaming("^" + source.replace(".", r"\."), runtime)
            for runtime, source in release_names(config).items()]
    # Transformers-saved checkpoints can retain the publisher's outer prefix
    # while already combining each attention/MLP pair into a decoder layer.
    mapping.extend([
        WeightRenaming(r"^backbone\.layers\.", "model.layers."),
        WeightRenaming(r"\.self_attn\.g_proj\.", ".self_attn.gate_proj."),
    ])
    return mapping
