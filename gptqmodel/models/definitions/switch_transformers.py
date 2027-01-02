# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the attention and routed feed-forward weights of a Switch decoder."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.switch_transformers.checkpoint import checkpoint_key, checkpoint_key_for_lazy_load
from .t5 import T5QModel, T5SharedHeadCheckpointLoader


class SwitchTransformersQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = T5SharedHeadCheckpointLoader(
        config_class="gptqmodel.models.ports.switch_transformers.configuration.SwitchTransformersConfig",
        model_class="gptqmodel.models.ports.switch_transformers.modeling.SwitchTransformersForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    dynamic_expert_index = "num_experts"
    layer_modules_strict = False  # Dense and routed blocks own different feed-forward projections.
    module_tree = [*T5QModel.module_tree[:-1], {
        **{name: spec for name, spec in T5QModel.module_tree[-1].items() if name != "mlp"},
        "mlp:moe": {
            "router:!": (),
            "up": ("up:5",),
            "down": ("down:6",),
            "experts": {"#": ("up:5", "down:6")},
        },
    }]

    @classmethod
    def _model_module_tree(cls, model, quantization, detector=None):
        return cls.module_tree

    @classmethod
    def awq_input_feature_aggregation(cls, module_name):
        policy = super().awq_input_feature_aggregation(module_name)
        if policy is not None:
            # Plain AWQ consumes the captured projection inputs. Dense blocks
            # have no routed root to supply a shared pre-router activation.
            policy.pop("capture_root", None)
        return policy


class SwitchTransformersFeaturesQModel(SwitchTransformersQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=SwitchTransformersQModel.loader.config_class,
        model_class="gptqmodel.models.ports.switch_transformers.modeling.SwitchTransformersModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    lm_head = "decoder.norm"
