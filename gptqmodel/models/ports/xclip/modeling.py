# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ..native.clip.configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig
from ..native.clip.modeling_clip import (
    CLIPAttn,
    CLIPEncoder,
    CLIPEncoderLayer,
    CLIPModel,
    CLIPTextModel,
    CLIPVisionModel,
)
from ..runtime import ModelOutput


class XCLIPConfig(CLIPConfig):
    model_type = "xclip"


@dataclass
class XCLIPOutput(ModelOutput):
    logits_per_video: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    video_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None


class FrameLayer(CLIPEncoderLayer):
    def __init__(self, config):
        super().__init__(config)
        self.frames = config.num_frames
        self.message_fc = nn.Linear(config.hidden_size, config.hidden_size)
        self.message_ln = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.message_attn = CLIPAttn(config)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        # Exchange one class-token message per frame before spatial attention.
        msg = self.message_fc(hidden_states[:, 0]).reshape(-1, self.frames, hidden_states.size(-1))
        msg = msg + self.message_attn(self.message_ln(msg), is_causal=False)[0]
        tokens = torch.cat((hidden_states, msg.flatten(0, 1).unsqueeze(1)), dim=1)
        spatial = self.self_attn(self.input_layernorm(tokens), is_causal=False)[0]
        residual = hidden_states + spatial[:, :-1]
        return residual + self.mlp(self.post_attn_layernorm(residual))


class PromptAttn(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn_heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.proj = nn.Linear(width, width)

    def forward(self, text, patches):
        def split(x):
            return x.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        output = F.scaled_dot_product_attention(split(self.q(text)), split(self.k(patches)), split(self.v(patches)))
        return self.proj(output.transpose(1, 2).flatten(2))


class PromptLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.projection_dim
        self.norm1 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.cross_attn = PromptAttn(width, config.prompt_num_attention_heads)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), ACT2FN[config.prompt_hidden_act], nn.Identity(), nn.Linear(width * 4, width)
        )

    def forward(self, text, patches):
        text = text + self.cross_attn(self.norm1(text), patches)
        return text + self.mlp(self.norm3(text))


class XCLIPModel(CLIPModel):
    config_class = XCLIPConfig

    def __init__(self, config):
        super().__init__(config)
        v = config.vision_config
        width = config.projection_dim
        self.vision_model.encoder.layers = nn.ModuleList(FrameLayer(v) for _ in range(v.layers_hidden))
        temporal = CLIPVisionConfig(
            hidden_size=width,
            intermediate_size=v.mit_intermediate_size,
            num_hidden_layers=v.mit_num_hidden_layers,
            num_attention_heads=v.mit_num_attention_heads,
        )
        self.mit = nn.Module()
        self.mit.position_embedding = nn.Parameter(torch.zeros(1, v.num_frames, width))
        self.mit.encoder = CLIPEncoder(temporal)
        self.prompts_visual_layernorm = nn.LayerNorm(v.hidden_size)
        self.prompts_visual_projection = nn.Parameter(torch.randn(v.hidden_size, width) * v.hidden_size**-0.5)
        self.prompts_generator = nn.Module()
        self.prompts_generator.alpha = nn.Parameter(torch.full((width,), config.prompt_alpha))
        self.prompts_generator.layernorm = nn.LayerNorm(width)
        self.prompts_generator.decoder = nn.ModuleList(PromptLayer(config) for _ in range(config.prompt_layers))

    def encode_frames(self, pixel_values, interpolate_pos_encoding=False):
        if pixel_values.ndim != 5 or pixel_values.shape[1] != self.config.vision_config.num_frames:
            raise ValueError("Expected a video batch with the configured number of frames")
        return self.vision_model(pixel_values.flatten(0, 1), interpolate_pos_encoding=interpolate_pos_encoding)

    def forward(self, input_ids, pixel_values, attention_mask=None, interpolate_pos_encoding=False):
        visual = self.encode_frames(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        batch, frames = pixel_values.shape[:2]
        projected = self.visual_projection(visual.pooler_output).reshape(batch, frames, -1)
        mixed = self.mit.encoder(projected + self.mit.position_embedding, is_causal=False).last_hidden_state
        video = F.normalize((mixed + projected).mean(1), dim=-1)

        patches = self.prompts_visual_layernorm(visual.last_hidden_state[:, 1:]) @ self.prompts_visual_projection
        context = self.prompts_generator.layernorm(patches.unflatten(0, (batch, frames)).mean(1))
        text = self.get_text_features(input_ids, attention_mask).pooler_output.expand(batch, -1, -1)
        prompt = text
        for layer in self.prompts_generator.decoder:
            prompt = layer(prompt, context)
        queries = F.normalize(text + prompt * self.prompts_generator.alpha, dim=-1)
        scores = torch.einsum("bd,bqd->bq", video, queries) * self.logit_scale.exp()
        return XCLIPOutput(logits_per_video=scores, logits_per_text=scores.T, video_embeds=video, text_embeds=queries)


class XCLIPVisionConfig(CLIPVisionConfig):
    model_type = "xclip_vision_model"
    num_frames: int = 8


class XCLIPVisionModel(CLIPVisionModel):
    config_class = XCLIPVisionConfig

    def __init__(self, config):
        if config.num_frames < 1:
            raise ValueError("X-CLIP requires a positive number of frames")
        super().__init__(config)
        self.encoder.layers = nn.ModuleList(FrameLayer(config) for _ in range(config.layers_hidden))
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    def forward(self, pixel_values=None, **kwargs):
        frames = self.config.num_frames
        if pixel_values is None or pixel_values.ndim not in (4, 5):
            raise ValueError("Expected a video batch or a flat sequence of frames")
        if pixel_values.ndim == 5:
            if pixel_values.shape[1] != frames:
                raise ValueError("Expected the configured number of frames per clip")
            pixel_values = pixel_values.flatten(0, 1)
        if not pixel_values.shape[0] or pixel_values.shape[0] % frames:
            raise ValueError("Expected complete clips of the configured number of frames")
        return super().forward(pixel_values, **kwargs)


class XCLIPTextConfig(CLIPTextConfig):
    model_type = "xclip_text_model"
    bos_token_id: int = 0
    eos_token_id: int = 2


class XCLIPTextModel(CLIPTextModel):
    config_class = XCLIPTextConfig

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def _pool_indices(self, ids):
        # X-CLIP pools the first maximum token even with a custom EOS ID.
        return ids.int().argmax(-1)
