# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ definition for the IQuest two-pass looped Coder decoder."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import iquestloopcoder_checkpoint_key_for_load

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin


class IQuestLoopCoderQModel(LoopedLayerCaptureMixin, BaseQModel):
    """GPTQ definition for the two-pass, weight-shared IQuest Coder model."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderConfig",
        model_class="gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderForCausalLM",
        checkpoint_key_for_load=iquestloopcoder_checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    fusable = None
    looped_capture_device = "cpu"
    lazy_checkpoint_aliases = (
        (r"\.layers\.(\d+)\.self_attn\.query_gate\.", r".gate_projections.\1."),
    )

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
                "query_gate:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": (
                "gate:0:in=x",
                "up:0:in=x",
                "down:1",
            ),
        },
    ]

    def awq_fold_declarations(self, layer):
        del layer
        return []

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return iquestloopcoder_checkpoint_key_for_load(name)

    def capture_looped_layer_invocation_inputs(self, module, args, kwargs):
        del args
        pass_index = kwargs.get("pass_index", 0)
        cache = kwargs.get("cache")
        if pass_index == 0 or cache is None:
            return {}
        layer_idx = module.self_attn.layer_idx
        replay = {
            "replay_global_key_value": cache.global_key_value(layer_idx),
        }
        local = cache.local_key_value(layer_idx, pass_index)
        if local is not None:
            replay["replay_local_key_value"] = local
        return replay


__all__ = ["IQuestLoopCoderQModel"]
