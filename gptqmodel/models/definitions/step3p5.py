# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def step3p5_key_for_load(name: str) -> str:
    from gptqmodel_torch.runtime.conversion_mapping import get_checkpoint_conversion_mapping

    from ...weight_loader.translate import CheckpointTranslator

    return CheckpointTranslator.convert_checkpoint_key(
        name,
        get_checkpoint_conversion_mapping("step3p5"),
    )


class Step3p5LocalModelLoader(LocalModelLoader):
    def _native_key_mapping(self, src, config, *, subfolder=None):
        import torch

        from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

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
            runtime = set(model.state_dict())
        except Exception:
            return None

        mapping = native_checkpoint_key_mapping(
            runtime,
            keys,
            base_model_prefix=getattr(model, "base_model_prefix", None),
        )
        if self.checkpoint_key_for_load is not None:
            for key in keys:
                if key in runtime:
                    continue
                candidate = self.checkpoint_key_for_load(key)
                if candidate in runtime:
                    mapping[key] = candidate

        destinations = {}
        for key in keys:
            target = key if key in runtime else mapping.get(key)
            if target not in runtime:
                continue
            previous = destinations.get(target)
            if previous is not None and previous != key:
                raise ValueError(
                    f"Conflicting checkpoint keys {previous!r} and {key!r} both map to {target!r}"
                )
            destinations[target] = key
        return mapping or None


class Step3p5QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX

    loader = Step3p5LocalModelLoader(
        config_class="gptqmodel.models.ports.step3p5.configuration_step3p5.Step3p5Config",
        model_class="gptqmodel.models.ports.step3p5.modeling_step3p5.Step3p5ForCausalLM",
        checkpoint_key_for_load=step3p5_key_for_load,
    )

    checkpoint_key_for_load = staticmethod(step3p5_key_for_load)
    layer_modules_strict = False
    dynamic_expert_index = "experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        count = config.num_nextn_predict_layers
        if not count:
            return None
        start = config.layers_hidden
        return {"prefixes": [f"model.layers.{index}" for index in range(start, start + count)]}

    def awq_fold_declarations(self, layer):
        """Quantize every supported linear plainly until shared-input folding is verified."""

        return []

    def _declared_layer_types(self):
        config = self._layer_type_replay_config()
        layer_types = getattr(config, "layer_types", None)
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            return None
        backbone_layers = getattr(config, "num_hidden_layers", None)
        if isinstance(backbone_layers, int):
            layer_types = layer_types[:backbone_layers]
        if len(set(layer_types)) < 2:
            return None
        return tuple(layer_types)

    module_tree = [
        "model",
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


__all__ = ["Step3p5QModel"]
