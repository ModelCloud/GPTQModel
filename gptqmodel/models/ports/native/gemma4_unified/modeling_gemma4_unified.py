# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 Unified decoder, image and audio projections, and language modeling heads."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_masks_for_generate, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..gemma3.modeling_gemma3 import (
    Gemma3RotaryEmbedding,
    Gemma3TextScaledWordEmbedding,
    eager_attention_forward,
    rotate_half,
)
from ..gemma3n.modeling_gemma3n import Gemma3nRMSNorm
from .configuration_gemma4_unified import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig


class Gemma4UnifiedTextRotaryEmbedding(Gemma3RotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        return Gemma3RotaryEmbedding.compute_default_rope_parameters(
            config.per_layer_config[layer_type], layer_type, **kwargs
        )


class Gemma4UnifiedTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        layer = config.per_layer_config[layer_idx]
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = config.use_bidirectional_attention != "all"
        self.scaling = 1.0
        self.head_dim = layer.head_dim
        self.attention_dropout = config.attention_dropout
        self.num_key_value_groups = layer.num_attention_heads // layer.num_key_value_heads
        self.use_alternative_attention = getattr(config, "attention_k_eq_v", False) and not self.is_sliding
        first_shared = config.num_hidden_layers - getattr(config, "num_kv_shared_layers", 0)
        self.is_kv_shared_layer = layer_idx >= first_shared
        self.store_full_length_kv = (
            not self.is_kv_shared_layer and self.layer_type not in config.layer_types[layer_idx + 1 : first_shared]
        )
        width = layer.num_attention_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.q_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        if not self.is_kv_shared_layer:
            self.k_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
            self.v_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps, False)
            kv_width = layer.num_key_value_heads * self.head_dim
            self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
            if not self.use_alternative_attention:
                self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(
        self, hidden_states, position_embeddings, attention_mask=None, cache=None, shared_kv_states=None, **kwargs
    ):
        cos, sin = (x.unsqueeze(2) for x in position_embeddings)

        def rotate(x):
            return (x * cos + rotate_half(x) * sin).transpose(1, 2)

        def heads(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim))

        query = rotate(self.q_norm(heads(self.q_proj)))
        if self.is_kv_shared_layer:
            key, value = shared_kv_states[self.layer_type]
            key, value = key.to(query.device), value.to(query.device)
        else:
            k = heads(self.k_proj)
            v = k if self.use_alternative_attention else heads(self.v_proj)
            key = rotate(self.k_norm(k))
            value = self.v_norm(v).transpose(1, 2)
            if cache is not None:
                key, value = cache.update(key, value, self.layer_idx)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = key, value
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0,
            **kwargs,
        )
        return self.o_proj(out.flatten(2)), weights


class Gemma4UnifiedTextMLP(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        wide = getattr(config, "use_double_wide_mlp", False) and layer_idx >= config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        width = config.per_layer_config[layer_idx].intermediate_size * (2 if wide else 1)
        self.gate_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gemma4UnifiedTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Gemma4UnifiedTextAttention(config, layer_idx)
        self.mlp = Gemma4UnifiedTextMLP(config, layer_idx)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps))
        self.register_buffer("layer_scalar", torch.ones(1))

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        attention, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache, **kwargs
        )
        hidden_states = hidden_states + self.post_attention_layernorm(attention)
        hidden_states = hidden_states + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(hidden_states))
        )
        return hidden_states * self.layer_scalar


class Gemma4UnifiedPreTrainedModel(NativePreTrainedModel):
    config_class = Gemma4UnifiedConfig
    base_model_prefix = "model"
    _supports_sdpa = _supports_flash_attn = _supports_flex_attn = True
    _supports_attention_backend = _can_compile_fullgraph = True
    supports_gradient_checkpointing = True
    input_modalities = ("image", "text", "video", "audio")
    _no_split_modules = ["Gemma4UnifiedTextDecoderLayer"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Gemma3TextScaledWordEmbedding):
            module.embed_scale.fill_(module.scalar_embed_scale)
        elif isinstance(module, Gemma4UnifiedTextRotaryEmbedding):
            for kind in module.layer_types:
                target = getattr(module, kind + "_inv_freq")
                init = ROPE_INIT_FUNCTIONS.get(module.rope_type[kind], module.compute_default_rope_parameters)
                freq, _ = init(module.config, device=target.device, layer_type=kind)
                target.copy_(freq)
                getattr(module, kind + "_original_inv_freq").copy_(freq)
        elif isinstance(module, Gemma4UnifiedTextDecoderLayer):
            module.layer_scalar.fill_(1)
        elif isinstance(module, Gemma4UnifiedVisionEmbedder):
            module.pos_embedding.normal_(std=self.config.initializer_range)


@dataclass
class Gemma4UnifiedTextModelOutputWithPast(BaseModelOutputWithPast):
    shared_kv_states: dict | None = None


class Gemma4UnifiedTextModel(Gemma4UnifiedPreTrainedModel):
    config_class = Gemma4UnifiedTextConfig
    input_modalities = ("text",)
    output_class = Gemma4UnifiedTextModelOutputWithPast
    layer_class = Gemma4UnifiedTextDecoderLayer
    _can_record_outputs = {"hidden_states": Gemma4UnifiedTextDecoderLayer, "attentions": Gemma4UnifiedTextAttention}

    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed_tokens = Gemma3TextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, math.sqrt(config.hidden_size)
        )
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.num_hidden_layers))
        self.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Gemma4UnifiedTextRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        per_layer_inputs = None
        if getattr(self, "hidden_size_per_layer_input", 0):
            per_layer_inputs = kwargs.pop("per_layer_inputs", None)
            if per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds=states)
            per_layer_inputs = self.project_per_layer_inputs(states, per_layer_inputs)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(states.shape[1], device=states.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                kind: builders[kind](self.config, states, attention_mask, cache, position_ids)
                for kind in set(self.config.layer_types)
            }
        positions = {kind: self.rotary_emb(states, position_ids, kind) for kind in masks}
        shared = kwargs.pop("shared_kv_states", None)
        if shared is None:
            shared = KVSharingDict()
        return_shared = kwargs.pop("return_shared_kv_states", False)
        keep_last = (
            isinstance(logits_to_keep, int)
            and logits_to_keep == 1
            and not any(
                kwargs.get(flag, getattr(self.config, flag, False))
                for flag in ("output_attentions", "output_hidden_states", "output_router_logits")
            )
        )
        first_shared = len(self.layers) - self.config.num_kv_shared_layers
        for i, (layer, kind) in enumerate(zip(self.layers, self.config.layer_types)):
            if keep_last and i == first_shared:
                states = states[:, -1:]
                if per_layer_inputs is not None:
                    per_layer_inputs = per_layer_inputs[:, -1:]
                positions = {k: tuple(t[:, -1:] for t in pair) for k, pair in positions.items()}
                masks = {
                    k: (mask[..., -1:, :] if isinstance(mask, torch.Tensor) else mask) for k, mask in masks.items()
                }
            extra = (per_layer_inputs[:, :, i],) if per_layer_inputs is not None else ()
            states = layer(
                states,
                *extra,
                position_embeddings=positions[kind],
                attention_mask=masks[kind],
                cache=cache,
                shared_kv_states=shared,
                position_ids=position_ids,
                **kwargs,
            )
        return self.output_class(
            last_hidden_state=self.norm(states), cache=cache, shared_kv_states=shared if return_shared else None
        )


@dataclass
class Gemma4UnifiedModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    shared_kv_states: dict | None = None

    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output

    @property
    def audio_hidden_states(self):
        return None if self.audio_outputs is None else self.audio_outputs.pooler_output


@dataclass
class Gemma4UnifiedCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    shared_kv_states: dict | None = None

    image_hidden_states = Gemma4UnifiedModelOutputWithPast.image_hidden_states
    audio_hidden_states = Gemma4UnifiedModelOutputWithPast.audio_hidden_states


class Gemma4UnifiedForCausalLM(Gemma4UnifiedPreTrainedModel, GenerationMixin):
    config_class = Gemma4UnifiedTextConfig
    text_class = Gemma4UnifiedTextModel
    output_class = Gemma4UnifiedCausalLMOutputWithPast
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = self.text_class(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        cap = self.config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        )
        return self.output_class(
            logits=logits,
            loss=loss,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            shared_kv_states=out.shared_kv_states,
            **({"router_logits": out.router_logits} if hasattr(out, "router_logits") else {}),
        )


class Gemma4UnifiedMultimodalEmbedder(nn.Module):
    def __init__(self, size, text_size, eps):
        super().__init__()
        self.embedding_projection = nn.Linear(size, text_size, bias=False)
        self.embedding_pre_projection_norm = Gemma3nRMSNorm(size, eps, False)

    def forward(self, inputs_embeds):
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


class Gemma4UnifiedVisionEmbedder(nn.Module):
    def __init__(self, vision, text):
        super().__init__()
        width = vision.mm_embed_dim
        self.pos_embedding = nn.Parameter(torch.empty(vision.mm_posemb_size, 2, width))
        patch_size = 3 * (vision.patch_size * vision.pooling_kernel_size) ** 2
        self.patch_ln1 = nn.LayerNorm(patch_size)
        self.patch_dense = nn.Linear(patch_size, width)
        self.patch_ln2 = nn.LayerNorm(width)
        self.pos_norm = nn.LayerNorm(width)
        self.multimodal_embedder = Gemma4UnifiedMultimodalEmbedder(width, text.hidden_size, vision.rms_norm_eps)

    def forward(self, pixel_values, position_ids):
        patch = self.patch_ln2(self.patch_dense(self.patch_ln1(pixel_values)))
        axes = torch.arange(2, device=position_ids.device)
        pos = self.pos_embedding[position_ids.clamp_min(0), axes]
        pos = (pos * (position_ids != -1).unsqueeze(-1)).sum(-2)
        return self.pos_norm(patch + pos)


@dataclass
class Gemma4UnifiedAudioModelOutput(BaseModelOutputWithPooling):
    attention_mask: torch.Tensor | None = None


class Gemma4UnifiedModel(Gemma4UnifiedPreTrainedModel):
    text_class = Gemma4UnifiedTextModel
    output_class = Gemma4UnifiedModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.language_model = self.text_class(config.text_config)
        if config.vision_config is not None:
            self.embed_vision = Gemma4UnifiedVisionEmbedder(config.vision_config, config.text_config)
        if config.audio_config is not None:
            audio = config.audio_config
            self.embed_audio = Gemma4UnifiedMultimodalEmbedder(
                audio.audio_embed_dim, config.text_config.hidden_size, audio.rms_norm_eps
            )
        self.post_init()

    def get_placeholder_mask(self, input_ids=None, inputs_embeds=None):
        def mask(token):
            if input_ids is not None:
                return input_ids == token
            value = self.get_input_embeddings()(torch.tensor(token, device=inputs_embeds.device))
            return (inputs_embeds == value).all(-1)

        return mask(self.config.image_token_id), mask(self.config.video_token_id), mask(self.config.audio_token_id)

    @can_return_tuple
    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        features = self.embed_vision(pixel_values, image_position_ids)
        valid = (image_position_ids != -1).all(-1)
        projected = self.embed_vision.multimodal_embedder(features)
        groups = projected[valid].split(valid.sum(-1).tolist())
        return BaseModelOutputWithPooling(last_hidden_state=features, pooler_output=groups)

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, video_position_ids=None, num_frames_per_video=None, **kwargs):
        frames = pixel_values_videos.flatten(0, 1) if pixel_values_videos.ndim == 4 else pixel_values_videos
        positions = video_position_ids.reshape(*frames.shape[:2], 2)
        output = self.get_image_features(frames, positions)
        if num_frames_per_video is not None:
            frame_groups = torch.split(torch.arange(frames.shape[0]), num_frames_per_video.tolist())
            output.pooler_output = tuple(torch.cat([output.pooler_output[i] for i in ids]) for ids in frame_groups)
        return output

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask=None, **kwargs):
        return Gemma4UnifiedAudioModelOutput(
            pooler_output=self.embed_audio(inputs_embeds=input_features), attention_mask=input_features_mask
        )

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        use_cache=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        image_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        if inputs_embeds is None:
            ids = input_ids.masked_fill(image_mask | video_mask | audio_mask, 0)
            inputs_embeds = self.get_input_embeddings()(ids)
            if (
                getattr(self.language_model, "hidden_size_per_layer_input", 0)
                and kwargs.get("per_layer_inputs") is None
            ):
                kwargs["per_layer_inputs"] = self.language_model.get_per_layer_inputs(ids, inputs_embeds=inputs_embeds)
        encoded = mm_encoder_outputs or {}
        image = encoded.get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values, image_position_ids)
        video = encoded.get("video")
        if video is None and pixel_values_videos is not None:
            video = self.get_video_features(pixel_values_videos, video_position_ids, num_frames_per_video)
        audio = encoded.get("audio")
        if audio is None and input_features is not None:
            audio = self.get_audio_features(input_features, input_features_mask)
        for mask, output in ((image_mask, image), (video_mask, video), (audio_mask, audio)):
            if output is None:
                continue
            features = output.pooler_output
            if isinstance(features, (tuple, list)):
                features = torch.cat(features)
            elif getattr(output, "attention_mask", None) is not None:
                features = features[output.attention_mask.bool()]
            if features.numel() != mask.sum() * inputs_embeds.shape[-1]:
                raise ValueError("Placeholder count must match the supplied modality features")
            inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1), features.to(inputs_embeds))
        if position_ids is None:
            offset = 0 if cache is None else cache.get_seq_length()
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            masks = _multimodal_masks(
                self.config, inputs_embeds, attention_mask, cache, position_ids, mm_token_type_ids
            )
        text = self.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            attention_mask=masks,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return self.output_class(
            last_hidden_state=text.last_hidden_state,
            cache=text.cache,
            attentions=text.attentions,
            hidden_states=text.hidden_states,
            image_outputs=image,
            video_outputs=video,
            audio_outputs=audio,
            shared_kv_states=text.shared_kv_states,
            **({"router_logits": text.router_logits} if hasattr(text, "router_logits") else {}),
        )


def _multimodal_masks(config, inputs_embeds, attention_mask, cache, position_ids, mm_token_type_ids=None, **kwargs):
    groups = None
    if config.text_config.use_bidirectional_attention == "vision" and mm_token_type_ids is not None:
        vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
        starts = vision & ~nn.functional.pad(vision[:, :-1], (1, 0))
        groups = (starts.long().cumsum(-1) - 1).masked_fill(~vision, -1)
        if config.model_type == "gemma4":
            # Regular Gemma 4 permits future vision tokens only in local layers;
            # past tokens, including other tokens in that image, obey the window.
            size = groups.size(-1)
            def local_group(batch, head, query, key):
                q = groups[batch, query.clamp_max(size - 1)]
                k = groups[batch, key.clamp_max(size - 1)]
                return (query < size) & (key < size) & (q >= 0) & (q == k) & (query - key < config.text_config.sliding_window)

            args = (config.text_config, inputs_embeds, attention_mask, cache, position_ids)
            return {"full_attention": create_causal_mask(*args),
                    "sliding_attention": create_sliding_window_causal_mask(*args, or_mask_function=local_group)}
    return create_masks_for_generate(
        config.text_config, inputs_embeds, attention_mask, cache, position_ids, block_sequence_ids=groups
    )


class Gemma4UnifiedForConditionalGeneration(Gemma4UnifiedPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    output_class = Gemma4UnifiedCausalLMOutputWithPast
    model_class = Gemma4UnifiedModel
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_position_ids, **kwargs)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        cap = self.config.text_config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        )
        return self.output_class(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
            audio_outputs=out.audio_outputs,
            shared_kv_states=out.shared_kv_states,
            **({"router_logits": out.router_logits} if hasattr(out, "router_logits") else {}),
        )

    create_masks_for_generate = staticmethod(_multimodal_masks)


__all__ = [
    "Gemma4UnifiedPreTrainedModel",
    "Gemma4UnifiedTextModel",
    "Gemma4UnifiedForCausalLM",
    "Gemma4UnifiedModel",
    "Gemma4UnifiedForConditionalGeneration",
]
