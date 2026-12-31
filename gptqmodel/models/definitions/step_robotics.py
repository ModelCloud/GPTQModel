# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definitions for the Step3-VL-10B / Step Robotics family."""

from __future__ import annotations

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.step_robotics.checkpoint import (
    step_robotics_checkpoint_key_for_load,
)


_MODULE_TREE = [
    "model",
    "language_model",
    "layers",
    "#",
    {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": (
            "q_norm:!",
            "k_norm:!",
            "q:0",
            "k:0",
            "v:0",
            "out:1",
        ),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
    },
]


class StepRoboticsLocalModelLoader(LocalModelLoader):
    """Load Step3-VL checkpoints through the package-owned anchored renames.

    The generic native key mapping emits literal released-key transforms, and
    their unescaped dots would also match runtime substrings such as
    ``...language_model.layers...``. The model's own checkpoint adapter owns
    the full rename table, so the generic table is not layered on top.
    """

    def _native_key_mapping(self, src, config, *, subfolder=None):
        del src, config, subfolder
        return None


class StepRoboticsQModel(BaseQModel):
    """Step3-VL-10B multimodal model with a dense Qwen3 text decoder."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER


    loader = StepRoboticsLocalModelLoader(
        config_class=(
            "gptqmodel.models.ports.step_robotics."
            "configuration_step_robotics.StepRoboticsConfig"
        ),
        model_class=(
            "gptqmodel.models.ports.step_robotics."
            "modeling_step_robotics.Step3VL10BForCausalLM"
        ),
        processor_class=(
            "gptqmodel.models.ports.step_robotics."
            "processing_step_robotics.Step3VLProcessor"
        ),
        tokenizer_class=(
            "gptqmodel.models.ports.step_robotics."
            "tokenization_step_robotics.Step3VLTokenizer"
        ),
        config_architectures=(
            "StepVLForConditionalGeneration",
            "Step3VL10BForCausalLM",
            "StepRoboticsConfig",
        ),
        checkpoint_key_for_load=step_robotics_checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    require_load_processor = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    layer_modules_strict = False
    fusable = None
    awq_groups_from_tree_order = False
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = _MODULE_TREE

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return step_robotics_checkpoint_key_for_load(name)

    def awq_fold_declarations(self, layer):
        del layer
        return []


__all__ = ["StepRoboticsQModel"]
