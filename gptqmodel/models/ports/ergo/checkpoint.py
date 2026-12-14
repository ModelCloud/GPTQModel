# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Amazon's original names and matrix orientation under the released layer layout."""
from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
from gptqmodel_torch.ergo_checkpoint import ergo_release_weights


def _canonical_runtime(name):
    """Map the released-checkpoint reader's runtime spellings onto this port.

    ``ergo_release_weights`` names tensors after the published reference
    layout (``embed_tokens``, ``qkv_proj``, ``up_proj``...). The GPT-QModel port
    registers the canonical vocabulary instead (``token_embedding``,
    ``fused_qkv``, ``up``...), so a released checkpoint must be renamed before
    it is matched against the shell. Without this the loader reports those
    tensors as ``UNEXPECTED`` and leaves the live modules at random init.
    """

    name = name.replace(".up_proj_scale", ".up_scale").replace(".down_proj_scale", ".down_scale")
    return canonicalize_checkpoint_key(name)


def release_weights(config):
    for runtime, source, transpose in ergo_release_weights(
        config.mlp_layer_types, native=config.expert_format == "mxfp4"
    ):
        yield _canonical_runtime(runtime), source, transpose


def weight_mapping(config):
    result = []
    for runtime, source, transpose in release_weights(config):
        pattern = "^" + source.replace(".", r"\.")
        result.append(WeightConverter(pattern, runtime, operations=[Transpose()])
                      if transpose else WeightRenaming(pattern, runtime))
    return result
