# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the Step-3.7-Flash multimodal model."""

from __future__ import annotations

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def step3p7_key_for_load(name: str) -> str:
    from gptqmodel_torch.runtime.conversion_mapping import (
        get_checkpoint_conversion_mapping,
    )

    from ...weight_loader.translate import CheckpointTranslator

    return CheckpointTranslator.convert_checkpoint_key(
        name,
        get_checkpoint_conversion_mapping("step3p7"),
    )


class Step3p7LocalModelLoader(LocalModelLoader):
    """Validate key collisions while leaving conversion to the registered table."""

    def _native_key_mapping(self, src, config, *, subfolder=None):
        import torch

        from gptqmodel_torch.runtime.checkpoint_engine import (
            is_weight_converter,
            is_weight_renaming,
            rename_source_key,
        )
        from gptqmodel_torch.runtime.conversion_mapping import get_checkpoint_conversion_mapping

        from ..local import _checkpoint_keys, _local_class

        try:
            keys = _checkpoint_keys(src, subfolder=subfolder)
        except Exception:
            return None
        if not keys:
            return None
        try:
            with torch.device("meta"):
                model = _local_class(self.model_class).build(config)
            runtime = model.state_dict()
        except Exception:
            return None

        transforms = get_checkpoint_conversion_mapping("step3p7")
        renamings = [transform for transform in transforms if is_weight_renaming(transform)]
        converters = [transform for transform in transforms if is_weight_converter(transform)]
        converters_by_source = {
            source: converter for converter in converters for source in converter.source_patterns
        }
        destinations = {}
        for key in keys:
            renamed, source = rename_source_key(
                key, renamings, converters, model.base_model_prefix, runtime
            )
            if renamed not in runtime and key in runtime:
                renamed, source = key, None
            targets = (renamed,)
            if source is not None:
                converter_targets = converters_by_source[source].target_patterns
                prefix, _, suffix = renamed.partition(converter_targets[0])
                targets = (prefix + target + suffix for target in converter_targets)
            for target in targets:
                if target not in runtime:
                    continue
                previous = destinations.get(target)
                if previous is not None and previous != key:
                    raise ValueError(
                        f"Conflicting checkpoint keys {previous!r} and {key!r} "
                        f"both map to {target!r}"
                    )
                destinations[target] = key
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
        "post_attn_layernorm": ("post_attn_layernorm:!",),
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
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER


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
    require_load_processor = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    layer_modules_strict = False
    dynamic_expert_index = "experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    fusable = None
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = _MODULE_TREE

    checkpoint_key_for_load = staticmethod(step3p7_key_for_load)

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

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
