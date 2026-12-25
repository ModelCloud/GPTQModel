# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the Step-3.7-Flash multimodal model."""

from __future__ import annotations

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def step3p7_key_for_load(name: str) -> str:
    from gptqmodel_torch.runtime.conversion_mapping import (
        get_checkpoint_conversion_mapping,
    )

    from ...weight_loader.translate import CheckpointTranslator

    return CheckpointTranslator.convert_hf_checkpoint_key(
        name,
        get_checkpoint_conversion_mapping("step3p7"),
    )


class Step3p7LocalModelLoader(LocalModelLoader):
    """Validate key collisions while leaving conversion to the registered table."""

    def _native_key_mapping(self, model_id_or_path, config, *, subfolder=None):
        import torch

        from ..local import _checkpoint_keys, _local_class

        try:
            keys = _checkpoint_keys(model_id_or_path, subfolder=subfolder)
        except Exception:
            return None
        if not keys:
            return None
        try:
            with torch.device("meta"):
                model = _local_class(self.model_class)._from_config(config)
            runtime = set(model.state_dict())
        except Exception:
            return None

        destinations = {}
        for key in keys:
            candidate = key
            seen = set()
            while candidate not in runtime and self.checkpoint_key_for_load is not None:
                if candidate in seen:
                    break
                seen.add(candidate)
                renamed = self.checkpoint_key_for_load(candidate)
                if renamed == candidate:
                    break
                candidate = renamed
            if candidate not in runtime:
                continue
            previous = destinations.get(candidate)
            if previous is not None and previous != key:
                raise ValueError(
                    f"Conflicting checkpoint keys {previous!r} and {key!r} "
                    f"both map to {candidate!r}"
                )
            destinations[candidate] = key
        return None


_MODULE_TREE = [
    "model",
    "language_model",
    "layers",
    "#",
    {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": (
            "q_norm:!:norm",
            "k_norm:!:norm",
            "q:0",
            "k:0",
            "v:0",
            "gate:!",
            "out:1",
        ),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "mlp:moe:?": {
            "router": ("router:!",),
            "router_bias": ("router_bias:!",),
            "experts": {
                "#": ("gate:0", "up:0", "down:1"),
            },
            "shared_experts": ("gate:0", "up:0", "down:1"),
            "": ("gate:0", "up:0", "down:1"),
        },
    },
]


class Step3p7QModel(BaseQModel):
    """Quantize language projections and expert linears; keep vision dense."""

    loader = Step3p7LocalModelLoader(
        config_class="gptqmodel.models.ports.step3p7.configuration_step3p7.Step3p7Config",
        model_class=(
            "gptqmodel.models.ports.step3p7.modeling_step3p7."
            "Step3p7ForConditionalGeneration"
        ),
        processor_class=(
            "gptqmodel.models.ports.step3p7.processing_step3p7.Step3p7Processor"
        ),
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=step3p7_key_for_load,
    )

    require_trust_remote_code = False
    require_load_processor = False
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    layer_modules_strict = False
    dynamic_expert_index = "experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    fusable = None
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = _MODULE_TREE

    checkpoint_key_for_load = staticmethod(step3p7_key_for_load)

    def _declared_layer_types(self):
        config = self._layer_type_replay_config()
        if config is None:
            return None
        layer_types = getattr(config, "layer_types", None)
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            return None
        backbone_layers = getattr(config, "num_hidden_layers", None)
        if isinstance(backbone_layers, int):
            layer_types = layer_types[:backbone_layers]
        if len(set(layer_types)) < 2:
            return None
        return tuple(layer_types)

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        text_config = getattr(config, "text_config", config)
        count = getattr(text_config, "nextn_predict_layers", 0)
        if not count:
            return None
        start = text_config.layers_hidden
        return {
            "prefixes": [
                f"model.layers.{index}" for index in range(start, start + count)
            ]
        }

    def awq_fold_declarations(self, layer):
        """Keep plain AWQ until shared-input replay and folding are qualified."""

        del layer
        return []


__all__ = ["Step3p7QModel"]
