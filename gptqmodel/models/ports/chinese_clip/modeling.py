# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..native.clip.modeling_clip import CLIPModel, CLIPModelBase, CLIPVisionModel
from ..native.roberta.modeling_roberta import RobertaModel
from ..runtime import can_return_tuple
from .configuration import ChineseCLIPConfig, ChineseCLIPTextConfig, ChineseCLIPVisionConfig


class ChineseCLIPModel(CLIPModel):
    config_class = ChineseCLIPConfig

    def __init__(self, config):
        CLIPModelBase.__init__(self, config)
        self.text_model = RobertaModel(config.text_config, add_pooling_layer=False)
        self.text_model.embeddings.position_embeddings.padding_idx = None
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, token_type_ids=None, **kwargs):
        # BERT counts absolute positions from zero, including padded slots.
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        output = self.text_model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 token_type_ids=token_type_ids, return_dict=True, **kwargs)
        output.pooler_output = self.text_projection(output.last_hidden_state[:, 0])
        return output


class ChineseCLIPVisionModel(CLIPVisionModel):
    config_class = ChineseCLIPVisionConfig

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding


class ChineseCLIPTextModel(RobertaModel):
    config_class = ChineseCLIPTextConfig
    base_model_prefix = ""

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=config.add_pooling_layer)
        self.embeddings.position_embeddings.padding_idx = None

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        source = input_ids if input_ids is not None else inputs_embeds
        if position_ids is None and source is not None:
            position_ids = torch.arange(source.shape[1], device=source.device)[None]
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs)
