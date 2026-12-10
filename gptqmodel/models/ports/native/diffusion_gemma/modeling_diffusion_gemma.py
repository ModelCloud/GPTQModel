# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DiffusionGemma prefix encoder and block diffusion decoder."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.diffusion_gemma_config import self_conditioning_width

from ..gemma3.modeling_gemma3 import Gemma3TextScaledWordEmbedding, eager_attention_forward, rotate_half
from ..gemma3n.modeling_gemma3n import Gemma3nRMSNorm
from ..gemma4.modeling_gemma4 import (
    Gemma4PreTrainedModel,
    Gemma4TextDecoderLayer,
    Gemma4TextExperts,
    Gemma4TextRouter,
    Gemma4VisionModel,
)
from ..gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedMultimodalEmbedder,
    Gemma4UnifiedTextMLP,
    Gemma4UnifiedTextRotaryEmbedding,
    _multimodal_masks,
)
from .configuration_diffusion_gemma import DiffusionGemmaConfig, DiffusionGemmaTextConfig
from .generation_diffusion_gemma import DiffusionGemmaGenerationConfig, DiffusionGemmaGenerationMixin


@dataclass
class DiffusionGemmaModelOutputWithPast(BaseModelOutputWithPast):
    encoder_last_hidden_state: torch.Tensor | None = None


@dataclass
class DiffusionGemmaBlockDiffusionOutputWithPast(CausalLMOutputWithPast):
    encoder_last_hidden_state: torch.Tensor | None = None


class DiffusionGemmaPreTrainedModel(Gemma4PreTrainedModel):
    config_class = DiffusionGemmaConfig

    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    _no_split_modules = ["DiffusionGemmaEncoderTextLayer", "DiffusionGemmaDecoderTextLayer"]


class DiffusionGemmaAttention(nn.Module):
    def __init__(self, config, layer_idx, decoder):
        super().__init__()
        layer = config.per_layer_config[layer_idx]
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = not decoder
        self.head_dim = layer.head_dim
        self.num_key_value_groups = layer.num_attention_heads // layer.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        size = config.hidden_size
        width = layer.num_attention_heads * self.head_dim
        kv = layer.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(size, kv, bias=config.attention_bias)
        if self.is_sliding:
            self.v_proj = nn.Linear(size, kv, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, size, bias=config.attention_bias)
        self.q_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        self.v_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps, False)

    def append_to_cache(self, cache, key_states, value_states):
        if self.is_causal:
            return cache.update(key_states, value_states, self.layer_idx)
        layer = cache.layers[self.layer_idx]
        return torch.cat((layer.keys, key_states), dim=2), torch.cat((layer.values, value_states), dim=2)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        cos, sin = (t.unsqueeze(2) for t in position_embeddings)

        def rotate(x):
            return (x * cos + rotate_half(x) * sin).transpose(1, 2)

        def heads(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim))

        query = rotate(self.q_norm(heads(self.q_proj)))
        k = heads(self.k_proj)
        v = heads(self.v_proj) if self.is_sliding else k
        key = rotate(self.k_norm(k))
        value = self.v_norm(v).transpose(1, 2)
        if cache is not None:
            key, value = self.append_to_cache(cache, key, value)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=1.0,
            dropout=self.attention_dropout if self.training else 0,
            **kwargs,
        )
        return self.o_proj(context.flatten(2)), weights


class DiffusionGemmaEncoderTextLayer(Gemma4TextDecoderLayer):
    def __init__(self, config, layer_idx, decoder=False):
        nn.Module.__init__(self)
        self.hidden_size_per_layer_input = 0
        self.self_attn = DiffusionGemmaAttention(config, layer_idx, decoder)
        self.mlp = Gemma4UnifiedTextMLP(config, config.per_layer_config[layer_idx].intermediate_size)
        size = config.hidden_size
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, Gemma3nRMSNorm(size, config.rms_norm_eps))
        self.enable_moe_block = config.num_experts is not None
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config)
            self.experts = Gemma4TextExperts(config)
            for name in (
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
                "pre_feedforward_layernorm_2",
            ):
                setattr(self, name, Gemma3nRMSNorm(size, config.rms_norm_eps))
        self.register_buffer("layer_scalar", torch.ones(1))


class DiffusionGemmaDecoderTextLayer(DiffusionGemmaEncoderTextLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, decoder=True)


def _make_text_stack(module, config, layer_class):
    module.embed_tokens = Gemma3TextScaledWordEmbedding(
        config.vocab_size, config.hidden_size, config.pad_token_id, math.sqrt(config.hidden_size)
    )
    module.layers = nn.ModuleList(layer_class(config, i) for i in range(config.num_hidden_layers))
    module.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)
    module.rotary_emb = Gemma4UnifiedTextRotaryEmbedding(config)
    module.padding_idx = config.pad_token_id
    module.vocab_size = config.vocab_size


def _run_stack(module, config, x, position_ids, masks, cache, kwargs):
    positions = {kind: module.rotary_emb(x, position_ids, kind) for kind in set(config.layer_types)}
    for kind, layer in zip(config.layer_types, module.layers):
        x = layer(
            x,
            position_embeddings=positions[kind],
            attention_mask=masks[kind],
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
    return module.norm(x)


class DiffusionGemmaEncoderTextModel(DiffusionGemmaPreTrainedModel):
    config_class = DiffusionGemmaTextConfig
    _can_record_outputs = {"hidden_states": DiffusionGemmaEncoderTextLayer, "attentions": DiffusionGemmaAttention}

    def __init__(self, config):
        super().__init__(config)
        _make_text_stack(self, config, DiffusionGemmaEncoderTextLayer)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, **kwargs
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            position_ids = (torch.arange(x.shape[1], device=x.device) + cache.get_seq_length()).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                kind: builders[kind](self.config, x, attention_mask, cache, position_ids)
                for kind in set(self.config.layer_types)
            }
        return BaseModelOutputWithPast(
            last_hidden_state=_run_stack(self, self.config, x, position_ids, masks, cache, kwargs), cache=cache
        )


class DiffusionGemmaEncoderModel(DiffusionGemmaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.language_model = DiffusionGemmaEncoderTextModel(config.text_config)
        self.vision_tower = Gemma4VisionModel(config.vision_config)
        self.embed_vision = Gemma4UnifiedMultimodalEmbedder(
            config.vision_config.hidden_size, config.text_config.hidden_size, config.vision_config.rms_norm_eps
        )
        self.post_init()

    def get_per_layer_input_embeddings(self):
        return getattr(self.language_model, "embed_tokens_per_layer", None)

    def set_per_layer_input_embeddings(self, value):
        self.language_model.embed_tokens_per_layer = value

    @can_return_tuple
    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        out = self.vision_tower(pixel_values, image_position_ids, return_dict=True, **kwargs)
        out.pooler_output = self.embed_vision(out.last_hidden_state)
        return out

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            token = self.get_input_embeddings()(torch.tensor(self.config.image_token_id, device=inputs_embeds.device))
            mask = (inputs_embeds == token).all(-1)
        else:
            mask = input_ids == self.config.image_token_id
        if image_features is not None and mask.sum() * inputs_embeds.shape[-1] != image_features.numel():
            raise ValueError("The number of image placeholders must match the image features")
        return mask.unsqueeze(-1)

    create_masks_for_generate = staticmethod(_multimodal_masks)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        image_position_ids=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.language_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        image = (mm_encoder_outputs or {}).get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values, image_position_ids)
        if image is not None:
            features = image.pooler_output.to(x)
            x = x.masked_scatter(self.get_placeholder_mask(input_ids, x, features), features)
        if position_ids is None:
            offset = 0 if cache is None else cache.get_seq_length()
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            masks = self.create_masks_for_generate(
                self.config, x, attention_mask, cache, position_ids, mm_token_type_ids
            )
        return self.language_model(
            inputs_embeds=x, attention_mask=masks, position_ids=position_ids, cache=cache, return_dict=True, **kwargs
        )


class DiffusionGemmaSelfConditioning(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = config.text_config
        size = text.hidden_size
        inner = self_conditioning_width(
            getattr(config, "self_conditioning_intermediate_size", None), text.to_dict()["intermediate_size"],
        )
        self.pre_norm = Gemma3nRMSNorm(size, text.rms_norm_eps)
        self.post_norm = Gemma3nRMSNorm(size, text.rms_norm_eps, False)
        self.gate_proj = nn.Linear(size, inner, bias=False)
        self.up_proj = nn.Linear(size, inner, bias=False)
        self.down_proj = nn.Linear(inner, size, bias=False)
        self.act_fn = ACT2FN[text.hidden_activation]

    def forward(self, inputs_embeds, self_conditioning_signal):
        x = self.pre_norm(self_conditioning_signal)
        y = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return self.post_norm(inputs_embeds + y)


class DiffusionGemmaDecoderModel(DiffusionGemmaPreTrainedModel):
    _can_record_outputs = {"hidden_states": DiffusionGemmaDecoderTextLayer, "attentions": DiffusionGemmaAttention}

    def __init__(self, config):
        super().__init__(config)
        _make_text_stack(self, config.text_config, DiffusionGemmaDecoderTextLayer)
        self.self_conditioning = DiffusionGemmaSelfConditioning(config)
        self.post_init()

    @staticmethod
    def create_diffusion_decoder_attention_mask(config, inputs_embeds, cache, decoder_attention_mask=None):
        if isinstance(decoder_attention_mask, dict):
            return decoder_attention_mask
        masks = {}
        for i, kind in enumerate(config.text_config.layer_types):
            if kind in masks:
                continue
            layer = cache.layers[i]
            prefix = layer.keys.shape[2] if layer.keys is not None else 0
            total = prefix + inputs_embeds.shape[1]
            mask = None
            if decoder_attention_mask is not None:
                start = cache.get_seq_length() - prefix
                mask = decoder_attention_mask[:, start : start + total]
                if mask.shape[1] < total and not decoder_attention_mask.bool().all():
                    mask = nn.functional.pad(mask, (0, total - mask.shape[1]), value=0)
                elif mask.shape[1] < total:
                    mask = None
            dummy = inputs_embeds.new_empty((inputs_embeds.shape[0], total, 1))
            masks[kind] = create_bidirectional_mask(
                config.text_config, inputs_embeds, mask, encoder_hidden_states=dummy
            )
        return masks

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        decoder_input_ids,
        cache=None,
        self_conditioning_logits=None,
        self_conditioning_mask=None,
        decoder_attention_mask=None,
        decoder_position_ids=None,
        **kwargs,
    ):
        if cache is None:
            raise ValueError("The decoder requires an encoder prefix cache")
        x = self.embed_tokens(decoder_input_ids)
        signal = torch.zeros_like(x)
        if self_conditioning_logits is not None:
            signal = (self_conditioning_logits.softmax(-1) @ self.embed_tokens.weight) * self.embed_tokens.embed_scale
            if self_conditioning_mask is not None:
                signal = signal * self_conditioning_mask[:, None, None].to(x)
        x = self.self_conditioning(x, signal)
        if decoder_position_ids is None:
            offset = cache.get_seq_length()
            decoder_position_ids = torch.arange(offset, offset + x.shape[1], device=x.device).unsqueeze(0)
        masks = self.create_diffusion_decoder_attention_mask(self.config, x, cache, decoder_attention_mask)
        h = _run_stack(self, self.config.text_config, x, decoder_position_ids, masks, cache, kwargs)
        return BaseModelOutput(last_hidden_state=h)


class DiffusionGemmaModel(DiffusionGemmaPreTrainedModel):
    _tied_weights_keys = {
        "encoder.language_model.norm.weight": "decoder.norm.weight",
        **{
            r"encoder.language_model.layers\.(?:[^.]+\.)*" + suffix: r"decoder.layers\.(?:[^.]+\.)*" + suffix
            for suffix in ("weight", "scale", "per_expert_scale", "gate_up_proj", "down_proj")
        },
        "encoder.language_model.embed_tokens.weight": "decoder.embed_tokens.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.encoder = DiffusionGemmaEncoderModel(config)
        self.decoder = DiffusionGemmaDecoderModel(config)
        self.post_init()

    def get_encoder(self, modality=None):
        if modality == "image":
            return self.encoder.vision_tower
        return self.encoder

    def get_decoder(self):
        return self.decoder

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, new_embeddings):
        self.decoder.embed_tokens = new_embeddings
        self.encoder.language_model.embed_tokens = new_embeddings

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        position_ids=None,
        decoder_input_ids=None,
        self_conditioning_logits=None,
        self_conditioning_mask=None,
        decoder_attention_mask=None,
        decoder_position_ids=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        encoder_states = None
        if input_ids is not None:
            encoded = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
                mm_encoder_outputs=mm_encoder_outputs,
                return_dict=True,
                **kwargs,
            )
            cache = encoded.cache
            encoder_states = encoded.last_hidden_state
        if cache is None:
            raise ValueError("Either input_ids or cache must be provided")
        if decoder_input_ids is None:
            batch = input_ids.shape[0] if input_ids is not None else cache.layers[0].keys.shape[0]
            decoder_input_ids = torch.randint(
                0,
                self.config.text_config.vocab_size,
                (batch, self.config.canvas_length),
                device=cache.layers[0].keys.device,
            )
        out = self.decoder(
            decoder_input_ids,
            cache=cache,
            self_conditioning_logits=self_conditioning_logits,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            return_dict=True,
            **kwargs,
        )
        return DiffusionGemmaModelOutputWithPast(
            last_hidden_state=out.last_hidden_state,
            cache=cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            encoder_last_hidden_state=encoder_states,
        )


class DiffusionGemmaForBlockDiffusion(DiffusionGemmaPreTrainedModel, DiffusionGemmaGenerationMixin):
    generation_config_class = DiffusionGemmaGenerationConfig
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = DiffusionGemmaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.final_logit_softcapping = config.text_config.final_logit_softcapping
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        position_ids=None,
        decoder_input_ids=None,
        self_conditioning_logits=None,
        self_conditioning_mask=None,
        decoder_attention_mask=None,
        decoder_position_ids=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            decoder_input_ids=decoder_input_ids,
            self_conditioning_logits=self_conditioning_logits,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(out.last_hidden_state)
        if self.final_logit_softcapping:
            logits = (logits / self.final_logit_softcapping).tanh() * self.final_logit_softcapping
        return DiffusionGemmaBlockDiffusionOutputWithPast(
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            encoder_last_hidden_state=out.encoder_last_hidden_state,
        )


__all__ = [
    "DiffusionGemmaPreTrainedModel",
    "DiffusionGemmaModel",
    "DiffusionGemmaDecoderModel",
    "DiffusionGemmaEncoderModel",
    "DiffusionGemmaEncoderTextModel",
    "DiffusionGemmaForBlockDiffusion",
]
