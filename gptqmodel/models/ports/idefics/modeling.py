# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""IDEFICS decoder with periodic, gated visual cross-attention."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.attention import eager_attention, image_attention_bias, split_heads
from gptqmodel_torch.baichuan_layers import RMSNorm

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPVisionModel
from ..native.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaMLP,
    LlamaRotaryEmbedding,
)
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import (
    initialization as init,
)
from .checkpoint import normalize_checkpoint_state
from .configuration import IdeficsConfig
from .perceiver import IdeficsPerceiverResampler


class IdeficsTokenEmbedding(nn.Embedding):
    def __init__(self, config):
        super().__init__(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.additional_embedding = (
            nn.Embedding(config.additional_vocab, config.hidden_size) if config.additional_vocab else None
        )

    def forward(self, input_ids):
        if self.additional_embedding is None:
            return super().forward(input_ids)
        additional = input_ids >= self.num_embeddings
        base_states = super().forward(input_ids.masked_fill(additional, 0))
        additional_ids = (input_ids - self.num_embeddings).masked_fill(~additional, 0)
        return torch.where(additional.unsqueeze(-1), self.additional_embedding(additional_ids), base_states)


class IdeficsLMHead(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.vocab, bias=False)
        self.additional_output = (
            nn.Linear(config.hidden_size, config.additional_vocab, bias=False) if config.additional_vocab else None
        )

    def forward(self, hidden_states):
        logits = super().forward(hidden_states)
        if self.additional_output is not None:
            logits = torch.cat((logits, self.additional_output(hidden_states)), dim=-1)
        return logits


class IdeficsCrossAttention(nn.Module):
    is_causal = False
    num_key_value_groups = 1

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.q = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k = nn.Linear(config.vision_config.hidden_size, config.hidden_size, bias=False)
        self.v = nn.Linear(config.vision_config.hidden_size, config.hidden_size, bias=False)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_layer_norms else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_layer_norms else nn.Identity()

    def forward(self, hidden_states, image_states, image_attention_mask):
        q = self.q_norm(split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2))
        k = self.k_norm(split_heads(self.k(image_states), self.head_dim).transpose(1, 2))
        v = split_heads(self.v(image_states), self.head_dim).transpose(1, 2)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention)
        context, _ = attention(
            self, q, k, v, image_attention_mask,
            scaling=self.head_dim ** -0.5, dropout=self.config.dropout if self.training else 0,
        )
        return self.out(context.flatten(-2))


class IdeficsGatedCrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cross_attn = IdeficsCrossAttention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LlamaMLP(config)
        self.dropout = nn.Dropout(config.dropout)
        gate_shape = (1, 1, config.hidden_size) if config.alpha_type == "vector" else (1,)
        self.attention_gate = nn.Parameter(torch.empty(gate_shape))
        self.mlp_gate = nn.Parameter(torch.empty(gate_shape))

    def forward(self, hidden_states, image_states, image_attention_mask, image_query_mask):
        if image_states is not None:
            attention = self.cross_attn(self.input_layernorm(hidden_states), image_states, image_attention_mask)
            attention = self.dropout(attention).masked_fill(~image_query_mask, 0)
            hidden_states = hidden_states + self.attention_gate.tanh() * attention
        update = self.dropout(self.mlp(self.post_attention_layernorm(hidden_states)))
        return hidden_states + self.mlp_gate.tanh() * update


class IdeficsDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gated_cross_attn = IdeficsGatedCrossAttention(config) if layer_idx % config.cross_layer_interval == 0 else None
        self.dropout = nn.Dropout(config.dropout)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=None,
                position_embeddings=None, image_states=None, image_attention_mask=None, image_query_mask=None, **kwargs):
        if self.gated_cross_attn is not None:
            hidden_states = self.gated_cross_attn(hidden_states, image_states, image_attention_mask, image_query_mask)
        if not self.training or self.dropout.p == 0:
            return super().forward(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                use_cache=use_cache, position_embeddings=position_embeddings, **kwargs,
            )
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask, position_embeddings=position_embeddings,
            cache=cache, position_ids=position_ids, **kwargs,
        )
        hidden_states = hidden_states + self.dropout(update)
        return hidden_states + self.dropout(self.mlp(self.post_attention_layernorm(hidden_states)))


@dataclass
class IdeficsModelOutput(BaseModelOutputWithPast):
    image_outputs: BaseModelOutputWithPooling | None = None
    perceiver_embeddings: torch.Tensor | None = None


@dataclass
class IdeficsCausalLMOutput(CausalLMOutputWithPast):
    image_outputs: BaseModelOutputWithPooling | None = None
    perceiver_embeddings: torch.Tensor | None = None


class IdeficsModelBase(TypedModelBase):
    config_class = IdeficsConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["IdeficsDecoderLayer", "IdeficsPerceiverLayer", "CLIPEncoderLayer"]

    def _normalize_checkpoint_state_dict(self, state_dict):
        return normalize_checkpoint_state(state_dict, self.config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, IdeficsPerceiverResampler):
            init.normal_(module.latents)
        if isinstance(module, IdeficsGatedCrossAttention):
            for gate in (module.attention_gate, module.mlp_gate):
                scheme = self.config.alpha_initializer
                if scheme == "zeros":
                    init.zeros_(gate)
                elif scheme == "ones":
                    init.ones_(gate)
                else:
                    init.normal_(gate, std=self.config.alphas_initializer_range)


class IdeficsModel(IdeficsModelBase):
    _can_record_outputs = {"hidden_states": IdeficsDecoderLayer, "attentions": LlamaAttention}

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = IdeficsTokenEmbedding(config)
        self.layers = nn.ModuleList(IdeficsDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.perceiver_resampler = (
            IdeficsPerceiverResampler(config.perceiver_config, config.vision_config.hidden_size)
            if config.use_resampler else None
        )
        self.gradient_checkpointing = False
        self.post_init()

    def _image_context(self, hidden_states, pixel_values, image_encoder_embeddings, perceiver_embeddings,
                       image_attention_mask, interpolate_pos_encoding):
        vision_inputs = (pixel_values, image_encoder_embeddings, perceiver_embeddings)
        supplied = sum(value is not None for value in vision_inputs)
        if supplied == 0 and image_attention_mask is None:
            return None, None, None, None, None
        if supplied != 1 or image_attention_mask is None:
            raise ValueError("Provide one image source and its image_attention_mask")
        if perceiver_embeddings is not None and self.perceiver_resampler is None:
            raise ValueError("perceiver_embeddings requires the IDEFICS resampler")
        batch, length = hidden_states.shape[:2]
        if image_attention_mask.ndim != 3 or image_attention_mask.shape[:2] != (batch, length):
            raise ValueError("image_attention_mask must have shape [batch, text_length, images]")
        images = image_attention_mask.size(2)
        if images == 0:
            raise ValueError("Each image batch requires at least one image slot")
        device, dtype = hidden_states.device, hidden_states.dtype
        if pixel_values is not None:
            if pixel_values.ndim != 5 or pixel_values.shape[:2] != (batch, images):
                raise ValueError("pixel_values must have shape [batch, images, channels, height, width]")
            image_outputs = self.vision_model(
                pixel_values.flatten(0, 1).to(device=device, dtype=dtype),
                interpolate_pos_encoding=interpolate_pos_encoding,
            )
            features = image_outputs.last_hidden_state
        else:
            features = image_encoder_embeddings if perceiver_embeddings is None else perceiver_embeddings
            if features.ndim == 4 and features.shape[:2] == (batch, images):
                features = features.flatten(0, 1)
            if (features.ndim != 3 or features.size(0) != batch * images or features.size(1) == 0
                    or features.size(2) != self.config.vision_config.hidden_size):
                raise ValueError("Image embeddings must have shape [batch, images, tokens, vision_width] or [batch * images, tokens, vision_width]")
            features = features.to(device=device, dtype=dtype)
            image_outputs = BaseModelOutputWithPooling(last_hidden_state=features)

        if self.perceiver_resampler is not None and perceiver_embeddings is None:
            features = self.perceiver_resampler(features)
        tokens = features.size(1)
        image_states = features.reshape(batch, images * tokens, features.size(-1))
        additive, visible_rows = image_attention_bias(image_attention_mask.to(device=device), tokens, dtype)
        image_query_mask = visible_rows.squeeze(1)
        resampled = features.unflatten(0, (batch, images)) if self.perceiver_resampler is not None else None
        return image_states, additive, image_query_mask, image_outputs, resampled

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                pixel_values=None, image_attention_mask=None, image_encoder_embeddings=None, perceiver_embeddings=None,
                interpolate_pos_encoding=False, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden_states = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden_states.size(1) == 0:
            raise ValueError("IDEFICS requires at least one input token")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            length = hidden_states.size(1)
            if attention_mask is not None and attention_mask.ndim == 2:
                positions = attention_mask.long().cumsum(-1) - 1
                position_ids = positions.masked_fill(attention_mask == 0, 1)[:, -length:]
            else:
                offset = cache.get_seq_length() if cache is not None else 0
                position_ids = torch.arange(offset, offset + length, device=hidden_states.device)[None]

        image_states, image_mask, image_query_mask, image_outputs, resampled = self._image_context(
            hidden_states, pixel_values, image_encoder_embeddings, perceiver_embeddings, image_attention_mask,
            interpolate_pos_encoding,
        )
        causal_mask = create_causal_mask(self.config, hidden_states, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=causal_mask, cache=cache, position_ids=position_ids,
                position_embeddings=rotary, use_cache=use_cache, image_states=image_states,
                image_attention_mask=image_mask, image_query_mask=image_query_mask, **kwargs,
            )
        return IdeficsModelOutput(
            last_hidden_state=self.norm(hidden_states), cache=cache, image_outputs=image_outputs,
            perceiver_embeddings=resampled,
        )


class IdeficsForVisionText2Text(IdeficsModelBase, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = IdeficsModel(config)
        self.lm_head = IdeficsLMHead(config)
        self.vocab_size = config.vocab + config.additional_vocab
        if config.additional_vocab:
            self._tied_weights_keys = {
                **self._tied_weights_keys,
                "lm_head.additional_output.weight": "model.token_embedding.additional_embedding.weight",
            }
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                pixel_values=None, image_attention_mask=None, image_encoder_embeddings=None, perceiver_embeddings=None,
                interpolate_pos_encoding=False, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            inputs_embeds=inputs_embeds, pixel_values=pixel_values, image_attention_mask=image_attention_mask,
            image_encoder_embeddings=image_encoder_embeddings, perceiver_embeddings=perceiver_embeddings,
            interpolate_pos_encoding=interpolate_pos_encoding, use_cache=use_cache, return_dict=True, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits, labels, self.vocab_size, **kwargs)
        return IdeficsCausalLMOutput(
            loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
            attentions=result.attentions, image_outputs=result.image_outputs, perceiver_embeddings=result.perceiver_embeddings,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if (mask := model_inputs.get("image_attention_mask")) is not None:
            tokens = model_inputs["input_ids"]
            length = tokens.size(1) if tokens is not None else model_inputs["inputs_embeds"].size(1)
            model_inputs["image_attention_mask"] = mask[:, -length:]
        return model_inputs

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs):
        mask = model_kwargs.get("image_attention_mask")
        if expand_size > 1 and mask is not None:
            for key in ("image_encoder_embeddings", "perceiver_embeddings"):
                embeddings = model_kwargs.get(key)
                if embeddings is not None and embeddings.ndim == 3:
                    model_kwargs[key] = embeddings.unflatten(0, (mask.size(0), mask.size(2)))
        return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **model_kwargs)

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)
        if (mask := model_kwargs.get("image_attention_mask")) is not None:
            last = mask[:, -1:].expand(-1, num_new_tokens, -1)
            model_kwargs["image_attention_mask"] = last if model_kwargs.get("use_cache", True) else torch.cat((mask, last), dim=1)
        if outputs.image_outputs is not None:
            model_kwargs.pop("pixel_values", None)
            if outputs.perceiver_embeddings is not None:
                model_kwargs.pop("image_encoder_embeddings", None)
                model_kwargs["perceiver_embeddings"] = outputs.perceiver_embeddings
            else:
                mask = model_kwargs["image_attention_mask"]
                model_kwargs["image_encoder_embeddings"] = outputs.image_outputs.last_hidden_state.unflatten(
                    0, (mask.size(0), mask.size(2)),
                )
        return model_kwargs
