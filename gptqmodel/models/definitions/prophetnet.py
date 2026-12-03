# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from .seq_decoders import SeqDecoderQModel, StandaloneDecoderLoader


class ProphetNetQModel(SeqDecoderQModel):
    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.prophetnet.ProphetNetConfig",
                                     model_class="gptqmodel.models.ports.prophetnet.ProphetNetForCausalLM")
    module_tree = ["prophetnet", "decoder", "layers", "#", {
        "self_attn": ("query_proj:0", "key_proj:0", "value_proj:0", "relative_pos_embeddings:0", "out_proj:1"),
        "self_attn_layer_norm:!": (), "cross_attn:?": (), "cross_attn_layer_norm:?": (),
        "feed_forward": ("intermediate:0", "output:1"), "feed_forward_layer_norm:!": (),
    }]
