# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.modules.utils import _pair

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPAttn, CLIPModel, CLIPTextModel, CLIPVisionModel
from ..runtime import (
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
    capture_outputs,
)
from .configuration import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig


@dataclass
class CLIPSegDecoderOutput(ModelOutput):
    logits: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class CLIPSegOutput(ModelOutput):
    logits: torch.Tensor | None = None
    conditional_embeddings: torch.Tensor | None = None
    pooled_output: torch.Tensor | None = None
    vision_model_output: BaseModelOutputWithPooling | None = None
    decoder_output: CLIPSegDecoderOutput | None = None


class CLIPSegDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = CLIPAttn(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states):
        attended, _ = self.self_attn(hidden_states)
        x = self.post_attn_layernorm(hidden_states + attended)
        return self.final_layernorm(x + self.mlp(x))


class CLIPSegDecoder(TypedModelBase):
    config_class = CLIPSegConfig
    attn_features = SDPA
    _can_record_outputs = {"hidden_states": CLIPSegDecoderLayer, "attentions": CLIPAttn}

    def __init__(self, config):
        super().__init__(config)
        vision = config.vision_config
        width = config.reduce_dim
        self.film_mul = nn.Linear(config.projection_dim, width)
        self.film_add = nn.Linear(config.projection_dim, width)
        self.reduces = nn.ModuleList(nn.Linear(vision.hidden_size, width) for _ in config.extract_layers)
        # CLIPSeg uses ReLU in its post-norm decoder even when the encoder uses QuickGELU.
        block = CLIPSegVisionConfig(
            hidden_size=width, intermediate_size=config.decoder_intermediate_size,
            num_attention_heads=config.decoder_attn_heads, num_hidden_layers=len(config.extract_layers),
            hidden_act="relu", attention_dropout=config.decoder_attention_dropout,
            layer_norm_eps=vision.layer_norm_eps, attn_implementation=config.resolved_attn,
        )
        self.layers = nn.ModuleList(CLIPSegDecoderLayer(block) for _ in config.extract_layers)
        if config.use_complex_transposed_convolution:
            self.transposed_convolution = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                nn.ConvTranspose2d(width, width // 2, 4, stride=4), nn.ReLU(),
                nn.ConvTranspose2d(width // 2, 1, 4, stride=4),
            )
        else:
            self.transposed_convolution = nn.ConvTranspose2d(width, 1, vision.patch_size, stride=vision.patch_size)
        self.post_init()

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, states, condition, patch_grid, **kwargs):
        x = None
        for i, (index, reduce, layer) in enumerate(zip(reversed(self.config.extract_layers), self.reduces, self.layers)):
            skip = reduce(states[index + 1])
            x = skip if x is None else x + skip
            if i == self.config.conditional_layer:
                x = self.film_mul(condition)[:, None] * x + self.film_add(condition)[:, None]
            x = layer(x)
        patches = x[:, 1:].transpose(1, 2).unflatten(-1, patch_grid)
        return CLIPSegDecoderOutput(logits=self.transposed_convolution(patches).squeeze(1))


class CLIPSegForImageSegmentation(TypedModelBase):
    config_class = CLIPSegConfig
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    attn_features = SDPA
    no_split_modules = ["CLIPEncoderLayer", "CLIPSegDecoderLayer"]
    _keys_to_ignore_on_load_unexpected = [r"^clip\.(text|vision)_model\.embeddings\.position_ids$"]

    def __init__(self, config):
        super().__init__(config)
        self.clip = CLIPModel(config)
        self.decoder = CLIPSegDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.clip.text_model.embeddings.token_embedding

    @can_return_tuple
    def forward(
        self, input_ids=None, pixel_values=None, conditional_pixel_values=None, conditional_embeddings=None,
        attention_mask=None, position_ids=None, interpolate_pos_encoding=True, output_hidden_states=False,
        output_attentions=False, labels=None, **kwargs,
    ):
        if labels is not None:
            raise NotImplementedError("CLIPSeg supports segmentation inference only")
        if pixel_values is None or pixel_values.ndim != 4:
            raise ValueError("CLIPSeg requires batched channel-first pixel_values")
        patch = self.config.vision_config.patch_size
        patch_grid = tuple(s // p for s, p in zip(pixel_values.shape[-2:], _pair(patch), strict=True))
        # Pixel-only calibration stops at the first vision block, before any prompt is needed.
        vision = self.clip.get_image_features(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding,
            output_hidden_states=True, output_attentions=output_attentions, return_dict=True,
        )
        prompts = (input_ids, conditional_pixel_values, conditional_embeddings)
        if sum(x is not None for x in prompts) != 1:
            raise ValueError("Supply one of input_ids, conditional_pixel_values or conditional_embeddings")
        if input_ids is not None:
            conditional_embeddings = self.clip.get_text_features(
                input_ids, attention_mask, position_ids, return_dict=True,
            ).pooler_output
        elif conditional_pixel_values is not None:
            conditional_embeddings = self.clip.get_image_features(
                conditional_pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, return_dict=True,
            ).pooler_output
        if conditional_embeddings.shape != (pixel_values.shape[0], self.config.projection_dim):
            raise ValueError("CLIPSeg needs one projected condition per image")
        decoded = self.decoder(
            vision.hidden_states, conditional_embeddings.to(vision.pooler_output), patch_grid,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions, return_dict=True,
        )
        if not output_hidden_states:
            vision = BaseModelOutputWithPooling(
                last_hidden_state=vision.last_hidden_state, pooler_output=vision.pooler_output, attentions=vision.attentions,
            )
        return CLIPSegOutput(decoded.logits, conditional_embeddings, vision.pooler_output, vision, decoded)


class CLIPSegVisionModel(CLIPVisionModel):
    config_class = CLIPSegVisionConfig

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    def forward(self, pixel_values=None, interpolate_pos_encoding=True, **kwargs):
        return super().forward(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)


class CLIPSegTextModel(CLIPTextModel):
    config_class = CLIPSegTextConfig

    def get_input_embeddings(self):
        return self.embeddings.token_embedding


class CLIPSegModel(CLIPModel):
    image_inputs = EncoderInputTraits("pixel_values", ("interpolate_pos_encoding",))

    config_class = CLIPSegConfig

    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    def get_image_features(self, pixel_values, interpolate_pos_encoding=True, **kwargs):
        return super().get_image_features(pixel_values, interpolate_pos_encoding, **kwargs)

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
                return_loss=None, interpolate_pos_encoding=True, **kwargs):
        return super().forward(input_ids, pixel_values, attention_mask, position_ids,
                               return_loss, interpolate_pos_encoding, **kwargs)
