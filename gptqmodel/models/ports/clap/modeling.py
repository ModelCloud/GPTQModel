# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN

from ..donut.modeling import DonutPatchEmbedding
from ..model_entry import TypedModelBase
from ..native.roberta.modeling_roberta import RobertaModel
from ..runtime import BaseModelOutputWithPooling, ModelOutput, can_return_tuple
from ..swin.modeling import SwinEncoder
from .configuration import ClapAudioConfig, ClapConfig, ClapTextConfig


@dataclass
class ClapOutput(ModelOutput):
    logits_per_audio: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    audio_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None


class Projection(nn.Module):
    def __init__(self, width, dim, activation="relu"):
        super().__init__()
        self.linear1 = nn.Linear(width, dim)
        self.activation = ACT2FN[activation]
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, hidden):
        return self.linear2(self.activation(self.linear1(hidden)))


class AudioFusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        narrow = width // 4

        def gate():
            return [nn.Conv2d(width, narrow, 1), nn.BatchNorm2d(narrow), nn.ReLU(),
                    nn.Conv2d(narrow, width, 1), nn.BatchNorm2d(width)]

        self.local_att = nn.Sequential(*gate())
        self.global_att = nn.Sequential(nn.AdaptiveAvgPool2d(1), *gate())

    def forward(self, overview, detail):
        combined = overview + detail
        weight = torch.sigmoid(self.local_att(combined) + self.global_att(combined))
        return 2 * overview * weight + 2 * detail * (1 - weight)


class FusedPatchEmbedding(DonutPatchEmbedding):
    def __init__(self, config):
        super().__init__(config)
        self.fusion_model = AudioFusion(config.embed_dim)
        kernel = (config.patch_size[0], 3 * config.patch_size[1])
        self.mel_conv2d = nn.Conv2d(1, config.embed_dim, kernel, stride=kernel)

    def forward(self, pixels, longer):
        grid = self.proj(pixels[:, :1])
        indices = longer.reshape(-1).nonzero().flatten()
        if indices.numel():
            crops = pixels[indices, 1:].flatten(0, 1).unsqueeze(1)
            detail = self.mel_conv2d(crops).unflatten(0, (-1, 3))
            detail = detail.movedim(1, -2).flatten(-2)
            detail = F.pad(detail, (0, grid.size(-1) - detail.size(-1)))
            grid = grid.index_copy(0, indices, self.fusion_model(grid[indices], detail))
        return self.norm(grid.flatten(2).transpose(1, 2)), *grid.shape[-2:]


class ClapAudioEncoder(SwinEncoder):
    attn_features = EAGER

    def _stage_kwargs(self, config, index):
        return {"divide_scaling": True, "model_dtype_softmax": True}


class ClapTextModel(RobertaModel):
    config_class = ClapTextConfig
    base_model_prefix = ""
    attn_features = EAGER


class ClapBase(TypedModelBase):
    attn_features = EAGER
    def _build_audio(self, config):
        self.encoder = ClapAudioEncoder(config)
        if config.enable_fusion:
            self.encoder.patch_embedding = FusedPatchEmbedding(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.batch_norm = nn.BatchNorm2d(64)

    def _audio_states(self, input_features, is_longer, fused):
        views = 4 if fused else 1
        if input_features.ndim != 4 or input_features.shape[1:] != (views, 1001, 64):
            raise ValueError(f"Expected CLAP features [batch, {views}, 1001, 64]")
        mel = self.batch_norm(input_features.transpose(1, 3)).permute(0, 3, 1, 2)
        grid = F.interpolate(mel, size=(64, 1024), mode="bicubic", align_corners=True)
        grid = grid.unflatten(-1, (4, 256)).transpose(2, 3).reshape(-1, views, 256, 256)
        if fused:
            if is_longer is None or is_longer.numel() != len(grid):
                raise ValueError("Fused CLAP requires one is_longer flag per waveform")
            hidden, height, width = self.encoder.patch_embedding(grid, is_longer.to(grid.device))
            for stage in self.encoder.stages:
                hidden, height, width, _ = stage(hidden, height, width)
        else:
            hidden = self.encoder(grid, return_dict=True).last_hidden_state
        return self.final_layernorm(hidden)


class ClapAudioModel(ClapBase):
    config_class = ClapAudioConfig
    main_input_name = "input_features"
    input_modalities = ("audio",)

    def __init__(self, config):
        super().__init__(config)
        self._build_audio(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.patch_embedding.proj

    @can_return_tuple
    def forward(self, input_features, is_longer=None, **kwargs):
        hidden = self._audio_states(input_features, is_longer, self.config.enable_fusion)
        # Rejoin the four consecutive time ranges stacked along the mel axis.
        side = self.config.image_size // self.config.patch_size[0] // 8
        bands = hidden.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[2], 4, side // 4, -1)
        features = bands.transpose(2, 3).flatten(3)
        return BaseModelOutputWithPooling(last_hidden_state=features, pooler_output=features.mean((2, 3)))


@dataclass
class ClapAudioOutput(ModelOutput):
    audio_embeds: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None


class ClapAudioModelWithProjection(ClapAudioModel):
    def __init__(self, config):
        super().__init__(config)
        self.audio_projection = Projection(config.hidden_size, config.projection_dim, config.projection_hidden_act)
        self.post_init()

    @can_return_tuple
    def forward(self, input_features, is_longer=None, **kwargs):
        output = super().forward(input_features, is_longer, return_dict=True)
        return ClapAudioOutput(self.audio_projection(output.pooler_output), output.last_hidden_state)


class ClapModel(ClapBase):
    config_class = ClapConfig
    main_input_name = "input_features"
    input_modalities = ("audio", "text")

    def __init__(self, config):
        super().__init__(config)
        self._build_audio(config.audio_config)
        self.text_model = ClapTextModel(config.text_config)
        self.audio_projection = Projection(config.audio_config.hidden_size, config.projection_dim)
        self.text_projection = Projection(config.text_config.hidden_size, config.projection_dim)
        self.logit_scale_a = nn.Parameter(torch.zeros(()))
        self.logit_scale_t = nn.Parameter(torch.zeros(()))
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def get_audio_features(self, input_features, is_longer=None):
        hidden = self._audio_states(input_features, is_longer, self.config.audio_config.enable_fusion)
        return F.normalize(self.audio_projection(hidden.mean(1)), dim=-1)

    def get_text_features(self, input_ids, attention_mask=None, **kwargs):
        output = self.text_model(input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
        return F.normalize(self.text_projection(output.pooler_output), dim=-1)

    @can_return_tuple
    def forward(self, input_ids, input_features, attention_mask=None, is_longer=None, **kwargs):
        audio = self.get_audio_features(input_features, is_longer)
        text = self.get_text_features(input_ids, attention_mask)
        return ClapOutput(audio @ text.T * self.logit_scale_a.exp(), text @ audio.T * self.logit_scale_t.exp(),
                          audio, text)


@dataclass
class ClapProjectedTextOutput(ModelOutput):
    text_embeds: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class ClapTextModelWithProjection(TypedModelBase):
    config_class = ClapTextConfig
    attn_features = EAGER
    input_modalities = ("text",)
    base_model_prefix = "text_model"

    def __init__(self, config):
        super().__init__(config)
        if config.projection_hidden_act != "relu":
            raise ValueError("CLAP text projection requires ReLU")
        self.text_model = ClapTextModel(config)
        self.text_projection = Projection(config.hidden_size, config.projection_dim)
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_model.set_input_embeddings(value)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        output = self.text_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
        return ClapProjectedTextOutput(
            self.text_projection(output.pooler_output), output.last_hidden_state, output.hidden_states, output.attentions
        )
