# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the MiniCPM-SALA hybrid decoder."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


def checkpoint_key_for_load(name):
    from ..ports.minicpm_sala.checkpoint import checkpoint_key_for_load as translate_key

    return translate_key(name)


class MiniCPMSALAQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpm_sala.MiniCPMSALAConfig",
        model_class="gptqmodel.models.ports.minicpm_sala.MiniCPMSALAForCausalLM",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    fusable = None
    layer_modules_strict = False

    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_norm:!",
                "k_norm:!",
                "o_norm:!",
                "q:0",
                "k:0",
                "v:0",
                "gate:0:nosrc",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        from ..ports.minicpm_sala.checkpoint import CHECKPOINT_MAP, conversion_map

        config = getattr(target_model, "config", None) if target_model is not None else None
        layer_types = getattr(config, "layer_types", None) if config is not None else None
        if layer_types is not None:
            return conversion_map(layer_types)
        return CHECKPOINT_MAP

    def awq_fold_declarations(self, layer):
        # Plain AWQ: the gated hybrid residuals and sparse block path are not
        # qualified for scale folding.
        return []

    def capture_layer_type_replay_kwargs(
        self, args, kwargs, batch_device, layer_input_kwargs
    ):
        # MiniCPM-SALA resolves full and Lightning layers inside the decoder
        # block. Both receive the same visibility mask and rotary tuple, so
        # generic Transformers per-layer-type mask rebuilding does not apply.
        return layer_input_kwargs


__all__ = ["MiniCPMSALAQModel"]
