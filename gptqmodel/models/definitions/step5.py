# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definitions for the Step-5 Preview text and multimodal models."""

from __future__ import annotations

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ..ports.step5.checkpoint import (
    step5_checkpoint_key_for_load,
    step5_checkpoint_key_for_save,
)
from ..ports.step5.configuration_step5 import Step5Config


_MODULE_TREE = [
    "model",
    "layers",
    "#",
    {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": (
            "q:0",
            "k:0",
            "v:0",
            "out:1",
            "gate:!",
            "q_norm:!",
            "k_norm:!",
            "indexer.q:!",
            "indexer.k:!",
            "indexer.z:!",
            "indexer.w:!",
            "indexer.q_norm:!",
            "indexer.k_norm:!",
            "ssmax_s:!",
        ),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
        "mlp:moe": {
            "router": ("router:!",),
            "experts": {
                "#": ("gate:0", "up:0", "down:1"),
            },
            "shared_experts": ("gate:0", "up:0", "down:1"),
        },
    },
]


class _Step5MTPMixin:
    def _declared_layer_types(self):
        text_config = self._layer_type_replay_config()
        if text_config is None:
            return None
        layer_types = tuple(
            text_config.layer_types[: text_config.layers_hidden]
        )
        if len(set(layer_types)) < 2:
            return None
        return layer_types

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        text_config = (
            config.text_config
            if isinstance(config, Step5Config)
            else config
        )
        start = text_config.layers_hidden
        count = text_config.nextn_predict_layers
        if not count:
            return None
        return {
            "prefixes": [
                f"model.layers.{index}"
                for index in range(start, start + count)
            ]
        }


class Step5VLQModel(_Step5MTPMixin, BaseQModel):
    """Step-5 Preview multimodal model with a sparse-indexed text backbone."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.step5.Step5Config",
        model_class="gptqmodel.models.ports.step5.Step5ForConditionalGeneration",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=step5_checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    require_load_processor = False
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    fusable = None
    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"
    module_tree = _MODULE_TREE

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return step5_checkpoint_key_for_load(name)

    checkpoint_key_for_save = staticmethod(step5_checkpoint_key_for_save)

    def awq_fold_declarations(self, layer):
        del layer
        return []


class Step5TextQModel(_Step5MTPMixin, BaseQModel):
    """Step-5 Preview text-only causal decoder."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.step5.Step5TextConfig",
        model_class="gptqmodel.models.ports.step5.Step5ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=step5_checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    require_load_processor = False

    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    fusable = None
    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"
    module_tree = _MODULE_TREE

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return step5_checkpoint_key_for_load(name)

    checkpoint_key_for_save = staticmethod(step5_checkpoint_key_for_save)

    def awq_fold_declarations(self, layer):
        del layer
        return []


__all__ = ["Step5TextQModel", "Step5VLQModel"]
