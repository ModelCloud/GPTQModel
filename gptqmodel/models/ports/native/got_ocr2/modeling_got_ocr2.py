# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Windowed image encoder and decoder for GOT-OCR2."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..auto import AutoModel
from ..deepseek_vl.modeling_deepseek_vl import DeepseekVLPreTrainedModel, ImageTokenDecoder, ImageTokenGeneration
from .configuration_got_ocr2 import GotOcr2Config, GotOcr2VisionConfig


class GotOcr2VisionEncoderOutput(BaseModelOutputWithPooling):
    pass


class GotOcr2ModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class GotOcr2CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class GotOcr2PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projection = nn.Conv2d(
            config.num_channels, config.hidden_size, config.patch_size, stride=config.patch_size
        )

    def forward(self, pixel_values):
        return self.projection(pixel_values).permute(0, 2, 3, 1)


class GotOcr2MLPBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lin1 = nn.Linear(config.hidden_size, config.mlp_dim)
        self.lin2 = nn.Linear(config.mlp_dim, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.lin2(self.act(self.lin1(x)))


class GotOcr2VisionAttention(nn.Module):
    def __init__(self, config, window_size):
        super().__init__()
        self.config = config
        self.heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.qkv_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        size = window_size or config.image_size // config.patch_size
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * size - 1, self.head_dim)) if config.use_rel_pos else None
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * size - 1, self.head_dim)) if config.use_rel_pos else None

    def get_rel_pos(self, q_size, k_size, rel_pos):
        size = 2 * max(q_size, k_size) - 1
        table = (
            rel_pos
            if size == rel_pos.size(0)
            else F.interpolate(rel_pos.T.unsqueeze(0), size=size, mode="linear", align_corners=False)[0].T
        )
        q = torch.arange(q_size, device=table.device) * max(k_size / q_size, 1.0)
        k = torch.arange(k_size, device=table.device) * max(q_size / k_size, 1.0)
        return table[(q[:, None] - k + (k_size - 1) * max(q_size / k_size, 1.0)).long()]

    def get_decomposed_rel_pos(self, query, rel_pos_h, rel_pos_w, q_size, k_size):
        h, w = q_size
        patches = query.reshape(-1, h, w, self.head_dim)
        rh = self.get_rel_pos(h, k_size[0], rel_pos_h)
        rw = self.get_rel_pos(w, k_size[1], rel_pos_w)
        y = torch.einsum("bhwd,hkd->bhwk", patches, rh)
        x = torch.einsum("bhwd,wkd->bhwk", patches, rw)
        return (y[..., None] + x[..., None, :]).reshape(-1, h * w, k_size[0] * k_size[1])

    def forward(self, hidden_states, output_attentions=None):
        b, h, w, d = hidden_states.shape
        qkv = self.qkv(hidden_states).reshape(b, h * w, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, b * self.heads, h * w, self.head_dim).unbind()
        bias = None
        if self.rel_pos_h is not None:
            bias = self.get_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (h, w), (h, w))
        if getattr(self, "dispatch_sdpa", False):
            values = F.scaled_dot_product_attention(
                q.view(b, self.heads, h * w, -1),
                k.view(b, self.heads, h * w, -1),
                v.view(b, self.heads, h * w, -1),
                attn_mask=None if bias is None else bias.view(b, self.heads, h * w, h * w),
            )
            weights = None
        else:
            scores = (q * (self.head_dim**-0.5)) @ k.transpose(-1, -2)
            if bias is not None:
                scores = scores + bias
            weights = scores.softmax(-1)
            values = F.dropout(weights, p=self.config.attention_dropout, training=self.training) @ v
        out = values.reshape(b, self.heads, h, w, self.head_dim).permute(0, 2, 3, 1, 4).reshape(b, h, w, d)
        return self.proj(out), weights


class GotOcr2VisionLayer(GradientCheckpointingLayer):
    def __init__(self, config, window_size):
        super().__init__()
        self.window_size = window_size
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = GotOcr2VisionAttention(config, window_size)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = GotOcr2MLPBlock(config)

    def window_partition(self, hidden_states, window_size):
        b, h, w, d = hidden_states.shape
        ph, pw = (-h) % window_size, (-w) % window_size
        padded = F.pad(hidden_states, (0, 0, 0, pw, 0, ph))
        tiles = padded.reshape(b, (h + ph) // window_size, window_size, (w + pw) // window_size, window_size, d)
        return tiles.transpose(2, 3).reshape(-1, window_size, window_size, d), (h + ph, w + pw)

    def window_unpartition(self, windows, window_size, pad_height_width, height_width):
        hp, wp = pad_height_width
        h, w = height_width
        x = windows.reshape(-1, hp // window_size, wp // window_size, window_size, window_size, windows.size(-1))
        return x.transpose(2, 3).reshape(-1, hp, wp, windows.size(-1))[:, :h, :w]

    def forward(self, hidden_states):
        x = self.layer_norm1(hidden_states)
        if self.window_size:
            x, padded = self.window_partition(x, self.window_size)
        x, _ = self.attn(x)
        if self.window_size:
            x = self.window_unpartition(x, self.window_size, padded, hidden_states.shape[1:3])
        x = hidden_states + x
        return x + self.mlp(self.layer_norm2(x))


class GotOcr2LayerNorm(nn.LayerNorm):
    def __init__(self, normalized_shape, *, eps=1e-6, data_format="channels_last", **kwargs):
        super().__init__(normalized_shape, eps=eps, **kwargs)
        self.data_format = data_format

    def forward(self, x):
        if self.data_format == "channels_last":
            return super().forward(x)
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GotOcr2VisionNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.output_channels
        self.conv1 = nn.Conv2d(config.hidden_size, d, 1, bias=False)
        self.layer_norm1 = GotOcr2LayerNorm(d, data_format="channels_first")
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, bias=False)
        self.layer_norm2 = GotOcr2LayerNorm(d, data_format="channels_first")

    def forward(self, x):
        x = self.layer_norm1(self.conv1(x.permute(0, 3, 1, 2)))
        return self.layer_norm2(self.conv2(x))


class GotOcr2PreTrainedModel(DeepseekVLPreTrainedModel):
    @classmethod
    def _can_set_attn_implementation(cls):
        return False

    config_class = GotOcr2Config


class GotOcr2VisionEncoder(GotOcr2PreTrainedModel):
    position_antialias = False
    config_class = GotOcr2VisionConfig
    input_modalities = ("image",)
    _can_record_outputs = {"hidden_states": GotOcr2VisionLayer, "attentions": GotOcr2VisionAttention}
    _no_split_modules = ["GotOcr2VisionLayer"]

    def __init__(self, config):
        super().__init__(config)
        side = config.image_size // config.patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, side, side, config.hidden_size)) if config.use_abs_pos else None
        self.patch_embed = GotOcr2PatchEmbeddings(config)
        self.layers = nn.ModuleList(
            GotOcr2VisionLayer(config, 0 if i in config.global_attn_indexes else config.window_size)
            for i in range(config.num_hidden_layers)
        )
        self.neck = GotOcr2VisionNeck(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.patch_embed

    def encode(self, pixel_values):
        x = self.patch_embed(pixel_values)
        if self.pos_embed is not None:
            pos = self.pos_embed
            if pos.shape[1:3] != x.shape[1:3]:
                pos = (
                    F.interpolate(
                        pos.permute(0, 3, 1, 2).float(), size=x.shape[1:3], mode="bicubic", align_corners=False,
                        antialias=self.position_antialias,
                    )
                    .permute(0, 2, 3, 1)
                    .to(x)
                )
            x = x + pos
        for layer in self.layers:
            x = layer(x)
        return self.neck(x)

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        return GotOcr2VisionEncoderOutput(last_hidden_state=self.encode(pixel_values))


class GotOcr2MultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.vision_config.output_channels
        t = config.text_config.hidden_size
        self.conv_upsampler1 = nn.Conv2d(d, 2 * d, 3, stride=2, padding=1, bias=False)
        self.conv_upsampler2 = nn.Conv2d(2 * d, t, 3, stride=2, padding=1, bias=False)
        self.multimodal_projector = nn.Linear(t, t)

    def forward(self, vision_embeddings):
        x = self.conv_upsampler2(self.conv_upsampler1(vision_embeddings))
        return self.multimodal_projector(x.flatten(2).transpose(1, 2))


class GotOcr2Model(ImageTokenDecoder, GotOcr2PreTrainedModel):
    output_type = GotOcr2ModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = GotOcr2VisionEncoder(config.vision_config)
        self.multi_modal_projector = GotOcr2MultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        image = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        image.pooler_output = self.multi_modal_projector(image.last_hidden_state)
        return image

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class GotOcr2ForConditionalGeneration(ImageTokenGeneration, GotOcr2PreTrainedModel, GenerationMixin):
    decoder_type = GotOcr2Model
    output_type = GotOcr2CausalLMOutputWithPast

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)


__all__ = ["GotOcr2Model", "GotOcr2ForConditionalGeneration", "GotOcr2PreTrainedModel"]
