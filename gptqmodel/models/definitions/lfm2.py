# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.lfm2 import export_lfm_mlp_key, import_lfm_mlp_key

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class LFM2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        checkpoint_key_for_load=import_lfm_mlp_key,
    )
    checkpoint_key_for_load = staticmethod(import_lfm_mlp_key)
    checkpoint_key_for_save = staticmethod(export_lfm_mlp_key)
    shared_input_verified_model_types = frozenset({"lfm2"})

    fusable = FusableConfig("lfm2").merge(LlamaFusableConfig())

    pre_lm_head_norm_module = "model.embedding_norm"

    layer_modules_strict = False

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "operator_norm": ("operator_norm:!",),
            # `out_proj` consumes the convolution output produced from
            # `in_proj`, so it must not share the producer's subset.
            "conv": ("in_proj:0", "out_proj:1"),
            "self_attn": (
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "ffn_norm": ("ffn_norm:!",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        },
    ]
