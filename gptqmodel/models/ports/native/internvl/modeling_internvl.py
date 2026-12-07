# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from math import isqrt

import torch
from torch import nn
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import AutoModel
from ..clip.modeling_clip import CLIPMLP
from ..deepseek_vl.modeling_deepseek_vl import DeepseekVLPreTrainedModel, ImageTokenDecoder, ImageTokenGeneration
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from .configuration_internvl import InternVLConfig, InternVLVisionConfig


class InternVLVisionModelOutputWithPooling(BaseModelOutputWithPooling):
    pass


class InternVLModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class InternVLCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class InternVLVisionPatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projection = nn.Conv2d(
            config.num_channels, config.hidden_size, config.patch_size, stride=config.patch_size
        )

    def forward(self, pixel_values):
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class InternVLVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.grid = tuple(s // p for s, p in zip(config.image_size, config.patch_size))
        width = config.hidden_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width)) if config.use_mask_token else None
        self.position_embeddings = (
            nn.Parameter(torch.zeros(1, self.grid[0] * self.grid[1] + 1, width))
            if config.use_absolute_position_embeddings
            else None
        )
        self.patch_embeddings = InternVLVisionPatchEmbeddings(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def interpolate_pos_encoding(self, embeddings, height, width):
        target = (height // self.patch_size[0], width // self.patch_size[1])
        if target == self.grid:
            return self.position_embeddings
        patches = self.position_embeddings[:, 1:].reshape(1, *self.grid, -1).permute(0, 3, 1, 2)
        new = nn.functional.interpolate(patches.float(), size=target, mode="bicubic", align_corners=False)
        return torch.cat((self.position_embeddings[:, :1], new.to(embeddings.dtype).flatten(2).transpose(1, 2)), 1)

    def forward(self, pixel_values, bool_masked_pos=None):
        x = self.patch_embeddings(pixel_values)
        if bool_masked_pos is not None:
            x = torch.where(bool_masked_pos.unsqueeze(-1), self.mask_token, x)
        x = torch.cat((self.cls_token.expand(x.size(0), -1, -1), x), 1)
        if self.position_embeddings is not None:
            x = x + self.interpolate_pos_encoding(x, *pixel_values.shape[-2:])
        return self.dropout(x)


class InternVLVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.head_dim = d // config.num_attention_heads
        self.is_causal = False
        self.num_key_value_groups = 1
        self.q_proj = nn.Linear(d, d, bias=config.attention_bias)
        self.k_proj = nn.Linear(d, d, bias=config.attention_bias)
        self.v_proj = nn.Linear(d, d, bias=config.attention_bias)
        self.projection_layer = nn.Linear(d, d)
        self.projection_dropout = nn.Dropout(config.projection_dropout) if config.projection_dropout else nn.Identity()
        self.q_norm = LlamaRMSNorm(d, config.layer_norm_eps) if config.use_qk_norm else nn.Identity()
        self.k_norm = LlamaRMSNorm(d, config.layer_norm_eps) if config.use_qk_norm else nn.Identity()

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q_norm(self.q_proj(hidden_states)))
        k = heads(self.k_norm(self.k_proj(hidden_states)))
        v = heads(self.v_proj(hidden_states))
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, weights = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.projection_dropout(self.projection_layer(y.flatten(2))), weights


class InternVLVisionLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.lambda_1 = nn.Parameter(torch.full((d,), config.layer_scale_init_value))
        self.lambda_2 = nn.Parameter(torch.full((d,), config.layer_scale_init_value))
        self.attention = InternVLVisionAttention(config)
        self.mlp = CLIPMLP(config)
        norm = nn.LayerNorm if config.norm_type == "layer_norm" else LlamaRMSNorm
        self.layernorm_before = norm(d, eps=config.layer_norm_eps)
        self.layernorm_after = norm(d, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states):
        attn, _ = self.attention(self.layernorm_before(hidden_states))
        x = hidden_states + self.dropout(attn * self.lambda_1)
        return x + self.dropout(self.mlp(self.layernorm_after(x)) * self.lambda_2)


class InternVLVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(InternVLVisionLayer(config) for _ in range(config.num_hidden_layers))

    def forward(self, hidden_states):
        for layer in self.layer:
            hidden_states = layer(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)


class InternVLVisionPreTrainedModel(DeepseekVLPreTrainedModel):
    _supports_flex_attn = True
    _supports_attention_backend = True
    config_class = InternVLVisionConfig
    input_modalities = ("image",)
    main_input_name = "pixel_values"
    _can_record_outputs = {"attentions": InternVLVisionAttention, "hidden_states": InternVLVisionLayer}
    _no_split_modules = ["InternVLVisionLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, InternVLVisionLayer):
            init.constant_(module.lambda_1, self.config.layer_scale_init_value)
            init.constant_(module.lambda_2, self.config.layer_scale_init_value)
        if isinstance(module, InternVLVisionEmbeddings):
            for p in (module.cls_token, module.mask_token, module.position_embeddings):
                if p is not None:
                    init.zeros_(p)


class InternVLVisionModel(InternVLVisionPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = InternVLVisionEmbeddings(config)
        self.encoder = InternVLVisionEncoder(config)
        self.layernorm = (
            nn.Identity() if config.use_mean_pooling else nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, bool_masked_pos=None, **kwargs):
        hidden = self.encoder(self.embeddings(pixel_values, bool_masked_pos)).last_hidden_state
        return InternVLVisionModelOutputWithPooling(last_hidden_state=self.layernorm(hidden))


class InternVLPreTrainedModel(DeepseekVLPreTrainedModel):
    _supports_flex_attn = True
    _supports_attention_backend = True
    config_class = InternVLConfig


class InternVLMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.vision_config.hidden_size * int(1 / config.downsample_ratio) ** 2
        out = config.text_config.hidden_size
        self.layer_norm = nn.LayerNorm(width)
        self.linear_1 = nn.Linear(width, out)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(out, out)

    def forward(self, image_features):
        return self.linear_2(self.act(self.linear_1(self.layer_norm(image_features))))


class InternVLModel(ImageTokenDecoder, InternVLPreTrainedModel):
    output_type = InternVLModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = InternVLVisionModel(config.vision_config)
        self.multi_modal_projector = InternVLMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    def pixel_shuffle(self, vision_features, scale_factor=0.5):
        f = int(1 / scale_factor)
        b, h, w, d = vision_features.shape
        return (
            vision_features.reshape(b, h // f, f, w // f, f, d).transpose(2, 3).reshape(b, h // f, w // f, d * f * f)
        )

    @can_return_tuple
    def get_image_features(
        self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None, **kwargs
    ):
        layer = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        kwargs["output_hidden_states"] = kwargs.get("output_hidden_states") or layer
        image = self.vision_tower(pixel_values=pixel_values, return_dict=True, **kwargs)
        features = (
            torch.cat([image.hidden_states[i] for i in layer], -1)
            if isinstance(layer, list)
            else image.hidden_states[layer]
        )
        if strategy == "default":
            features = features[:, 1:]
        side = isqrt(features.shape[1])
        packed = self.pixel_shuffle(features.reshape(features.size(0), side, side, -1), self.config.downsample_ratio)
        image.pooler_output = self.multi_modal_projector(packed.flatten(1, 2))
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
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, vision_feature_layer, vision_feature_select_strategy)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )


class InternVLForConditionalGeneration(ImageTokenGeneration, InternVLPreTrainedModel, GenerationMixin):
    decoder_type = InternVLModel
    output_type = InternVLCausalLMOutputWithPast

    def get_image_features(
        self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None, **kwargs
    ):
        return self.model.get_image_features(
            pixel_values, vision_feature_layer, vision_feature_select_strategy, **kwargs
        )

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        labels=None,
        logits_to_keep=0,
        image_sizes=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            labels=labels,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )


__all__ = [
    "InternVLPreTrainedModel",
    "InternVLModel",
    "InternVLForConditionalGeneration",
    "InternVLVisionModel",
    "InternVLVisionPreTrainedModel",
]
