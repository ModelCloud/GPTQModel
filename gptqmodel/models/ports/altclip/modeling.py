# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..native.clip.modeling_clip import CLIPModel, CLIPModelBase, CLIPVisionModel
from ..native.roberta.modeling_roberta import RobertaEncoder, RobertaModel, RobertaModelBase
from ..runtime import can_return_tuple
from .configuration import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig


class AltRobertaEncoder(RobertaEncoder):
    """Expose plural checkpoint paths while preserving the shared encoder loop."""

    def __init__(self, encoder):
        nn.Module.__init__(self)
        self.config = encoder.config
        self.gradient_checkpointing = False
        self.layers = encoder.layer

    @property
    def layer(self):
        return self.layers


class AltCLIPTextModel(RobertaModelBase):
    config_class = AltCLIPTextConfig

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("AltCLIP requires bidirectional text encoding")
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.roberta.encoder = AltRobertaEncoder(self.roberta.encoder)
        self.pre_LN = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.transformation = nn.Linear(config.hidden_size, config.project_dim)
        self.post_init()

    def get_input_embeddings(self):
        return self.roberta.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.roberta.set_input_embeddings(value)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        output = self.roberta(input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
        output.last_hidden_state = self.transformation(self.pre_LN(output.last_hidden_state))
        output.pooler_output = output.last_hidden_state[:, 0]
        return output


class AltCLIPModel(CLIPModel):
    config_class = AltCLIPConfig

    def __init__(self, config):
        CLIPModelBase.__init__(self, config)
        self.text_model = AltCLIPTextModel(config.text_config)
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(config.text_config.project_dim, config.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.roberta.get_input_embeddings()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, token_type_ids=None, **kwargs):
        output = self.text_model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 token_type_ids=token_type_ids, return_dict=True, **kwargs)
        output.pooler_output = self.text_projection(output.last_hidden_state[:, 0])
        return output


class AltCLIPVisionModel(CLIPModelBase):
    config_class = AltCLIPVisionConfig
    input_modalities = ("image",)
    base_model_prefix = "vision_model"
    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = CLIPVisionModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.vision_model.embeddings.patch_embedding

    def forward(self, pixel_values=None, **kwargs):
        return self.vision_model(pixel_values=pixel_values, **kwargs)
