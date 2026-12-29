# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from ..depth_anything.modeling import DinoV2Attention, DinoV2Embeddings, DinoV2Encoder, DinoV2ModelBase
from ..runtime import BaseModelOutputWithPooling, can_return_tuple, capture_outputs
from .checkpoint import normalize_checkpoint_state
from .configuration import Dinov2Config


class Dinov2Model(DinoV2ModelBase):
    config_class = Dinov2Config
    main_input_name = "pixel_values"
    base_model_prefix = "dinov2"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["DinoV2Layer"]
    _can_record_outputs = {"attentions": DinoV2Attention}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embedder = DinoV2Embeddings(config)
        self.encoder = DinoV2Encoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, bool_masked_pos=None, output_hidden_states=None, **kwargs):
        if pixel_values.ndim != 4 or min(pixel_values.shape[-2:]) < self.config.patch_size:
            raise ValueError("DINOv2 expects batched images containing at least one patch")
        tokens = self.embedder(pixel_values, bool_masked_pos)
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.encoder(tokens, trace=trace)
        hidden = self.final_layernorm(features[-1])
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden[:, 0], hidden_states=states)
