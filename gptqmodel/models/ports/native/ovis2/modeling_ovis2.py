# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    GenerationMixin,
    GradientCheckpointingLayer,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ...runtime import initialization as init
from ..auto import NativeModel
from ..deepseek_vl.modeling_deepseek_vl import DeepseekVLModelBase, ImageTokenDecoder, ImageTokenGeneration
from ..llama.modeling_llama import LlamaMLP, LlamaRMSNorm, eager_attn_forward
from .configuration_ovis2 import Ovis2Config, Ovis2VisionConfig


@dataclass
class BaseModelOutputWithVisualIndicatorFeatures(BaseModelOutputWithPooling):
    visual_indicator_features: torch.Tensor | None = None


class Ovis2ModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class Ovis2CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class Ovis2VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        # The lazy loader rebuilds the non-persistent `position_ids` buffer from
        # this constructor; keeping the vision config lets it do so.
        self.config = config
        d = config.hidden_size
        p = config.patch_size
        n = (config.image_size // p) ** 2
        self.patch_embedding = nn.Conv2d(config.channels, d, p, stride=p)
        self.position_embedding = nn.Embedding(n, d)
        self.rms_norm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.register_buffer("position_ids", torch.arange(n)[None], persistent=False)

    def forward(self, pixel_values):
        # Calibration inputs can arrive in float32 while the tower weights are
        # loaded in a lower precision; match the convolution's dtype.
        x = self.patch_embedding(pixel_values.to(self.patch_embedding.weight)).flatten(2).transpose(1, 2)
        return self.rms_norm(x) + self.position_embedding(self.position_ids)


class Ovis2VisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.head_dim = d // config.attn_heads
        self.kv_groups = 1
        self.is_causal = False
        self.k = nn.Linear(d, d, bias=config.qkv_bias)
        self.v = nn.Linear(d, d, bias=config.qkv_bias)
        self.q = nn.Linear(d, d, bias=config.qkv_bias)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        def split(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        fn = self.config.attention_plan.kernel or eager_attn_forward
        x, w = fn(
            self,
            split(self.q),
            split(self.k),
            split(self.v),
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(x.flatten(2)), w


class Ovis2VisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Ovis2VisionAttn(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, **kwargs)
        x = hidden_states + attn
        return x + self.mlp(self.post_attn_layernorm(x))


class Ovis2VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(Ovis2VisionEncoderLayer(config) for _ in range(config.layers_hidden))

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=inputs_embeds)


class Ovis2VisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Ovis2VisionEmbeddings(config)
        self.encoder = Ovis2VisionEncoder(config)
        self.rms_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, pixel_values, attention_mask=None, **kwargs):
        x = self.encoder(self.embeddings(pixel_values), attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=self.rms_norm(x.last_hidden_state))


class Ovis2ModelBase(DeepseekVLModelBase):
    config_class = Ovis2Config


class Ovis2VisionModel(Ovis2ModelBase):
    config_class = Ovis2VisionConfig
    _can_record_outputs = {"hidden_states": Ovis2VisionEncoderLayer, "attentions": Ovis2VisionAttn}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = Ovis2VisionTransformer(config)
        tokens = config.vocab - config.visual_indicator_tokens
        self.head_linear = nn.Linear(config.hidden_size * config.hidden_stride**2, tokens, bias=False)
        self.head_norm = nn.LayerNorm(tokens)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Ovis2VisionEmbeddings):
            init.copy_(
                module.position_ids, torch.arange(module.position_ids.size(1), device=module.position_ids.device)[None]
            )

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        x = self.transformer(pixel_values, **kwargs).last_hidden_state
        b, n, d = x.shape
        s = isqrt(n)
        stride = self.config.hidden_stride
        grid = x.reshape(b, s, s, d)
        pad = (-s) % stride
        if pad:
            grid = F.pad(grid, (0, 0, 0, pad, 0, pad))
        side = (s + pad) // stride
        blocks = grid.reshape(b, side, stride, side, stride, d).transpose(2, 3).reshape(b, side**2, -1)
        logits = self.head_norm(self.head_linear(blocks))
        if self.config.tokenize_function == "gumbel_argmax":
            probs = F.gumbel_softmax(logits, hard=True)
        else:
            probs = logits.softmax(-1)
            if self.config.tokenize_function == "st_argmax":
                onehot = F.one_hot(probs.argmax(-1), probs.shape[-1]).to(probs.dtype)
                probs = (onehot - probs).detach() + probs
        return BaseModelOutputWithVisualIndicatorFeatures(last_hidden_state=blocks, pooler_output=probs)


class Ovis2VisualEmbeddingTable(nn.Embedding):
    def forward(self, visual_tokens):
        if visual_tokens.is_floating_point():
            return visual_tokens @ self.weight
        return super().forward(visual_tokens)


class Ovis2Model(ImageTokenDecoder, Ovis2ModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    output_type = Ovis2ModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = Ovis2VisionModel(config.vision_config)
        self.language_model = NativeModel.build(config.text_config)
        self.visual_embeddings_table = Ovis2VisualEmbeddingTable(
            config.vision_config.vocab, config.text_config.hidden_size
        )
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        out = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        n = self.config.vision_config.visual_indicator_tokens
        out.pooler_output = self.visual_embeddings_table(F.pad(out.pooler_output, (0, n)))
        size = self.visual_embeddings_table.num_embeddings
        out.visual_indicator_features = self.visual_embeddings_table(
            torch.arange(size - n, size, device=pixel_values.device)
        )
        return out

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values)
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text input")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if image is not None:
            patches = image.pooler_output.to(inputs_embeds)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, patches)
            for token, feature in zip(self.config.visual_indicator_token_ids, image.visual_indicator_features):
                indicator = (
                    input_ids == token
                    if input_ids is not None
                    else (inputs_embeds == self.get_input_embeddings().weight[token]).all(-1)
                )
                inputs_embeds = torch.where(indicator.unsqueeze(-1), feature.to(inputs_embeds), inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(mask, patches)
        out = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return self.output_type(**out, image_outputs=image)


class Ovis2ForConditionalGeneration(ImageTokenGeneration, Ovis2ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values")

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = Ovis2Model
    output_type = Ovis2CausalLMOutputWithPast

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)


__all__ = ["Ovis2ModelBase", "Ovis2Model", "Ovis2ForConditionalGeneration"]
