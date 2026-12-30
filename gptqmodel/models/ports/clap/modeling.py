# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..native.roberta.modeling_roberta import RobertaModel
from ..runtime import ModelOutput, can_return_tuple
from ..swin.modeling import SwinEncoder
from .configuration import ClapConfig


@dataclass
class ClapOutput(ModelOutput):
    logits_per_audio: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    audio_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None


class Projection(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        self.linear1 = nn.Linear(width, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, hidden):
        return self.linear2(F.relu(self.linear1(hidden)))


class ClapModel(TypedModelBase):
    _supports_sdpa = True
    config_class = ClapConfig
    main_input_name = "input_features"
    input_modalities = ("audio", "text")

    def __init__(self, config):
        super().__init__(config)
        self.encoder = SwinEncoder(config.audio_config)
        self.final_layernorm = nn.LayerNorm(config.audio_config.hidden_size, eps=config.audio_config.layer_norm_eps)
        self.batch_norm = nn.BatchNorm2d(64)
        self.text_model = RobertaModel(config.text_config)
        self.audio_projection = Projection(config.audio_config.hidden_size, config.projection_dim)
        self.text_projection = Projection(config.text_config.hidden_size, config.projection_dim)
        self.logit_scale_a = nn.Parameter(torch.zeros(()))
        self.logit_scale_t = nn.Parameter(torch.zeros(()))
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def get_audio_features(self, input_features, is_longer=None):
        if input_features.ndim != 4 or input_features.shape[1:] != (1, 1001, 64):
            raise ValueError("Expected CLAP features [batch, 1, 1001, 64]")
        # Stack four consecutive time strips in frequency-major order.
        mel = self.batch_norm(input_features.transpose(1, 3)).squeeze(-1)
        grid = F.interpolate(mel[:, None], size=(64, 1024), mode="bicubic", align_corners=True)
        grid = grid.unflatten(-1, (4, 256)).transpose(2, 3).reshape(-1, 1, 256, 256)
        hidden = self.encoder(grid, return_dict=True).last_hidden_state
        return F.normalize(self.audio_projection(self.final_layernorm(hidden).mean(1)), dim=-1)

    def get_text_features(self, input_ids, attention_mask=None, **kwargs):
        output = self.text_model(input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
        return F.normalize(self.text_projection(output.pooler_output), dim=-1)

    @can_return_tuple
    def forward(self, input_ids, input_features, attention_mask=None, is_longer=None, **kwargs):
        audio = self.get_audio_features(input_features, is_longer)
        text = self.get_text_features(input_ids, attention_mask)
        return ClapOutput(audio @ text.T * self.logit_scale_a.exp(), text @ audio.T * self.logit_scale_t.exp(),
                          audio, text)
