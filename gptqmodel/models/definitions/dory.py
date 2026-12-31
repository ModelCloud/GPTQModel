# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin
from ..ports.dory.checkpoint import release_names


class DoryQModel(LoopedLayerCaptureMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dory.DoryConfig",
        model_class="gptqmodel.models.ports.dory.DoryForCausalLM",
        tokenizer_class="gptqmodel.models.ports.dory.DoryTokenizer",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model", "layers", "#", {
            "lambda_1:!": (), "lambda_2:!": (),
            "self_attn": ("q:0", "k:0", "v:0", "gate:0",
                          "sqk:!", "s_gate:!", "out:1"),
            "mlp": ("gate:0", "up:0", "suv_gate:!", "suv_up:!", "down:1"),
        },
    ]

    def awq_fold_declarations(self, layer):
        # Unit-vector normalization and spherical interpolation couple channels.
        return []

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        if target_model is None:
            return super().resolve_checkpoint_map()
        return {"^" + key.replace(".", r"\.") + "$": source for key, source in release_names(target_model.config).items()}
