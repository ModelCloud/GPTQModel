# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from .seq_decoders import BartQModel, StandaloneDecoderLoader


class ProphetNetQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.prophetnet.ProphetNetConfig",
                                     model_class="gptqmodel.models.ports.prophetnet.ProphetNetForCausalLM")
    module_tree = ["prophetnet", "decoder", "layers", "#", {
        "self_attn": ("query_proj:0", "key_proj:0", "value_proj:0", "relative_pos_embeddings:0", "out:1"),
        "self_attn_layer_norm:!": (), "cross_attn:?": (), "cross_attn_layer_norm:?": (),
        "mlp": ("intermediate:0", "output:1"), "mlp_layer_norm:!": (),
    }]
