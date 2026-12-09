# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Amazon's original names and matrix orientation under the released layer layout."""
from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming

from gptqmodel_torch.ergo_checkpoint import ergo_release_weights


def release_weights(config):
    yield from ergo_release_weights(config.mlp_layer_types, native=config.expert_format == "mxfp4")


def weight_mapping(config):
    result = []
    for runtime, source, transpose in release_weights(config):
        pattern = "^" + source.replace(".", r"\.")
        result.append(WeightConverter(pattern, runtime, operations=[Transpose()])
                      if transpose else WeightRenaming(pattern, runtime))
    return result
