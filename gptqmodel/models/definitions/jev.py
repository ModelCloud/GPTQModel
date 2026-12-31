# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import torch

from gptqmodel import capabilities as caps

from ...weight_loader.reader import safe_open
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.runtime import DecisionConfig
from .gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel
from .llama import LlamaQModel
from .qwen2 import Qwen2QModel
from .qwen3_5 import Qwen3_5QModel
from .qwen3_5_moe import Qwen3_5_MoeQModel
from .qwen3_5_text import Qwen3_5TextQModel


class JevQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.jev.JevConfig",
        model_class="gptqmodel.models.ports.jev.JevForDecision",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        processor_class="gptqmodel.models.ports.jev.JevProcessor",
    )
    # Processor-prepared rows include the decision marks, option counts and question types.
    calibration_inputs = "tensor_kwargs"
    lm_head = "proj"
    layer_modules_strict = False
    module_tree = Qwen3_5TextQModel.module_tree
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"

    @classmethod
    def get_num_experts(cls, model_config):
        # JEV can wrap a text decoder directly or a multimodal backbone.
        text = model_config.text_config.get_text_config()
        count = getattr(text, cls.dynamic_expert_index, None)
        return 0 if count is None else cls._coerce_expert_count(count)

    @classmethod
    def after_defuser_conversion(cls, model):
        if model.config.text_config.model_type == "gemma4":
            Gemma4ForConditionalGenerationGPTQ.after_defuser_conversion(model)

    def after_model_load(self, model, load_quantized_model):
        from ..ports.jev import JevConfig, _legacy_settings

        if self.model_local_path is None:
            return model
        folder = Path(self.model_local_path)
        settings = _legacy_settings(folder, {})
        if not settings:
            model.decision_config = DecisionConfig.load(folder)
            return model
        model.decision_config = JevConfig.decision_config(settings, model.config.text_config.to_dict())
        if model.proj.weight.is_meta:
            # Legacy releases store the small readout beside the decoder shards.
            is_judge = "judge_config" in settings
            filename = "head.safetensors" if is_judge else "readout.safetensors"
            with safe_open(str(folder / filename), framework="pt", device="cpu") as weights:
                weight = weights.get_tensor("proj.weight" if is_judge else "weight")
                bias = weights.get_tensor("proj.bias") if is_judge else torch.zeros(weight.shape[0], dtype=weight.dtype)
            model.proj.load_state_dict(
                {"weight": weight.to(model.proj.weight.dtype), "bias": bias.to(model.proj.bias.dtype)},
                assign=True,
            )
        return model

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        if not hasattr(model, "config"):
            # Registry tooling inspects the canonical plan before loading a checkpoint.
            return cls.module_tree
        kind = model.config.text_config.model_type
        definition = {
            "llama": LlamaQModel,
            "qwen2": Qwen2QModel,
            "qwen3_5_moe": Qwen3_5_MoeQModel,
            "qwen3_5_text": Qwen3_5TextQModel,
            "qwen3_5": Qwen3_5QModel,
            "gemma4_text": Gemma4TextQModel,
            "gemma4": Gemma4ForConditionalGenerationGPTQ,
        }.get(kind)
        if definition is None:
            raise ValueError(f"No JEV quantization plan for backbone {kind!r}")
        return definition.module_tree


    def awq_fold_declarations(self, layer):
        # No scale fold is qualified across the supported decision backbones.
        return []
