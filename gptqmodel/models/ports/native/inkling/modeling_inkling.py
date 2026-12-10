# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inkling multimodal decoder with relative position logits and convolutional state."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.inkling_ops import (
    InklingRelativeLogits,
    InklingRouter,
    InklingSharedProjection,
    InklingShortResidual,
    inkling_image_features,
    inkling_image_layers,
)

from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3Experts
from ..llama.modeling_llama import LlamaPreTrainedModel, LlamaRMSNorm, repeat_kv
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP
from .configuration_inkling import InklingAudioConfig, InklingConfig, InklingTextConfig, InklingVisionConfig


@dataclass
class InklingModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    router_logits: tuple[torch.Tensor, ...] | None = None


@dataclass
class InklingCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    router_logits: tuple[torch.Tensor, ...] | None = None


class InklingRMSNorm(LlamaRMSNorm):
    pass


def eager_attention_forward(
    module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, **kwargs
):
    scores = (query @ repeat_kv(key, module.num_key_value_groups).transpose(-1, -2)) * scaling
    if position_bias is not None:
        scores = scores + position_bias
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = F.dropout(scores.softmax(-1, dtype=torch.float32).to(query.dtype), dropout, module.training)
    return (probs @ repeat_kv(value, module.num_key_value_groups)).transpose(1, 2).contiguous(), probs


class InklingShortConvolution(InklingShortResidual):
    def forward(self, hidden_states, cache=None, conv_mask=None, **kwargs):
        padding = None
        if conv_mask is not None and conv_mask.ndim == 2 and hidden_states.size(1) > 1:
            padding = conv_mask[:, -hidden_states.size(1):, None].to(hidden_states)
        return super().forward(hidden_states, padding, cache)


class InklingAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "hybrid_sliding"
        self.head_dim = config.sliding_attention.head_dim if self.is_sliding else config.head_dim
        self.num_heads = config.sliding_attention.attention_heads if self.is_sliding else config.attention_heads
        self.num_key_value_heads = config.sliding_attention.key_value_heads if self.is_sliding else config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.sliding_window = config.sliding_window_size if self.is_sliding else None
        self.rel_extent = min(config.rel_extent, self.sliding_window) if self.is_sliding else config.rel_extent
        self.scaling = 1 / self.head_dim
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        q = self.num_heads * self.head_dim
        kv = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv, bias=False)
        self.r_proj = nn.Linear(config.hidden_size, self.num_heads * config.d_rel, bias=False)
        self.o_proj = nn.Linear(q, config.hidden_size, bias=False)
        self.k_sconv = InklingShortConvolution(kv, config.conv_kernel_size, layer_idx, 0)
        self.v_sconv = InklingShortConvolution(kv, config.conv_kernel_size, layer_idx, 1)
        self.q_norm = InklingRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = InklingRMSNorm(self.head_dim, config.rms_norm_eps)
        self.rel_logits_proj = InklingRelativeLogits(config.d_rel, self.rel_extent)

    def forward(self, hidden_states, attention_mask, conv_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        past = cache.get_seq_length(self.layer_idx) if cache is not None else 0
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_sconv(self.k_proj(hidden_states), cache, conv_mask).reshape(shape)).transpose(1, 2)
        v = self.v_sconv(self.v_proj(hidden_states), cache, conv_mask).reshape(shape).transpose(1, 2)
        r = self.r_proj(hidden_states).reshape(batch, length, self.num_heads, -1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        positions = torch.arange(length, device=r.device) + past
        key_positions = torch.arange(k.size(2), device=r.device) + (past + length - k.size(2))
        bias = self.rel_logits_proj(r, positions[:, None] - key_positions)
        floor = self.config.log_scaling_n_floor
        if not self.is_sliding and floor:
            scale = (1 + self.config.log_scaling_alpha * ((positions + 1) / floor).clamp(min=1.0).log()).to(q.dtype)[
                None, None, :, None
            ]
            q = q * scale
            bias = bias * scale
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            position_bias=bias,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(out.reshape(batch, length, -1)), weights


class InklingMLP(Qwen3MoeMLP):
    def __init__(self, config):
        super().__init__(config)
        self.global_scale = nn.Parameter(torch.ones(1))

    def forward(self, hidden_states):
        return super().forward(hidden_states) * self.global_scale


class InklingExperts(DeepseekV3Experts):
    pass


class InklingTopkRouter(InklingRouter):
    def __init__(self, config):
        super().__init__(
            config.hidden_size, config.n_routed_experts, config.n_shared_experts if config.shared_expert_sink else 0,
            config.experts_per_token, config.route_scale,
        )


class InklingSharedExperts(InklingSharedProjection):
    def __init__(self, config):
        super().__init__(config.n_shared_experts, config.hidden_size, config.moe_intermediate_size, config.hidden_act)


class InklingMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = InklingTopkRouter(config)
        self.experts = InklingExperts(config)
        self.shared_experts = InklingSharedExperts(config) if config.n_shared_experts else None

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, 1)
        _, weights, ids, shared = self.gate(tokens)
        x = self.experts(tokens, ids, weights)
        if self.shared_experts is not None:
            x = x + self.shared_experts(tokens, shared)
        return x.reshape_as(hidden_states)


class InklingDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = InklingAttention(config, layer_idx)
        self.mlp = InklingMLP(config) if config.mlp_layer_types[layer_idx] == "dense" else InklingMoE(config)
        self.input_layernorm = InklingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = InklingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_sconv = InklingShortConvolution(config.hidden_size, config.conv_kernel_size, layer_idx, 2)
        self.mlp_sconv = InklingShortConvolution(config.hidden_size, config.conv_kernel_size, layer_idx, 3)

    def forward(self, hidden_states, attention_mask=None, conv_mask=None, cache=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, conv_mask, cache, **kwargs)
        x = hidden_states + self.attn_sconv(update, cache, conv_mask)
        return x + self.mlp_sconv(self.mlp(self.post_attention_layernorm(x)), cache, conv_mask)


class InklingNormedEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, norm_eps):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.embed_norm = InklingRMSNorm(embedding_dim, norm_eps)

    def forward(self, input_ids):
        return self.embed_norm(super().forward(input_ids))


class InklingPreTrainedModel(LlamaPreTrainedModel):
    _keep_in_fp32_modules_strict = [
        "attn_sconv",
        "mlp_sconv",
        "k_sconv",
        "v_sconv",
        "e_score_correction_bias",
        "gate.global_scale",
    ]

    config_class = InklingConfig
    _can_set_experts_implementation_cached_value = True
    _can_record_outputs = {
        "hidden_states": InklingDecoderLayer,
        "attentions": InklingAttention,
        "router_logits": OutputRecorder(InklingTopkRouter, index=0),
    }
    _no_split_modules = ["InklingDecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (InklingExperts, InklingSharedExperts, InklingRelativeLogits, InklingTopkRouter)):
            for k, p in module.named_parameters(recurse=False):
                if k != "global_scale":
                    nn.init.normal_(p, std=self.config.get_text_config().initializer_range)
        if isinstance(module, InklingAudioModelEmbeddings):
            module.audio_tokens_offsets.copy_(
                torch.arange(module.config.n_mel_bins, device=module.audio_tokens_offsets.device)
                * module.config.mel_vocab_size
            )


class InklingTextModel(InklingPreTrainedModel):
    config_class = InklingTextConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = InklingNormedEmbedding(
            config.vocabulary.embedding_rows, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        self.layers = nn.ModuleList(InklingDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = InklingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one text representation")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        length = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(x.size(1), device=x.device) + length)[None, :]
        masks = (
            attention_mask
            if isinstance(attention_mask, dict)
            else {
                kind: (create_sliding_window_causal_mask if kind == "hybrid_sliding" else create_causal_mask)(
                    self.config, x, attention_mask, cache, position_ids
                )
                for kind in set(self.config.layer_types)
            }
        )
        conv_mask = attention_mask if torch.is_tensor(attention_mask) and attention_mask.ndim == 2 else None
        for layer in self.layers:
            x = layer(x, attention_mask=masks[layer.layer_type], conv_mask=conv_mask, cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class InklingAudioModelEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_audio_tokens = nn.Embedding(config.n_mel_bins * config.mel_vocab_size, config.text_hidden_size)
        offsets = torch.arange(config.n_mel_bins) * config.mel_vocab_size
        self.register_buffer("audio_tokens_offsets", offsets, persistent=False)

    def forward(self, input_ids):
        return self.embed_audio_tokens(input_ids + self.audio_tokens_offsets).sum(-2)


class InklingAudioModel(InklingPreTrainedModel):
    config_class = InklingAudioConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_audio_tokens = InklingAudioModelEmbeddings(config)
        self.norm = InklingRMSNorm(config.text_hidden_size, config.rms_norm_eps)
        self.post_init()

    @can_return_tuple
    def forward(self, audio_input_ids, **kwargs):
        x = self.norm(self.embed_audio_tokens(audio_input_ids))
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=x)


class InklingVisionModel(InklingPreTrainedModel):
    config_class = InklingVisionConfig

    def __init__(self, config):
        super().__init__(config)
        self.encoder_layers = inkling_image_layers(
            config.text_hidden_size, config.channels, config.temporal_patch_size, config.patch_size, config.layers_hidden,
        )
        self.final_norm = InklingRMSNorm(config.text_hidden_size, config.rms_norm_eps)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        hidden = inkling_image_features(self.encoder_layers, self.final_norm, pixel_values).flatten(2)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden)


class InklingModel(InklingPreTrainedModel):
    config_class = InklingConfig
    input_modalities = ("image", "text", "audio")

    def __init__(self, config):
        super().__init__(config)
        self.language_model = InklingTextModel(config.text_config)
        self.audio_tower = InklingAudioModel(config.audio_config) if config.audio_config is not None else None
        self.vision_tower = InklingVisionModel(config.vision_config) if config.vision_config is not None else None
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        return self.vision_tower(pixel_values, return_dict=True, **kwargs)

    @can_return_tuple
    def get_audio_features(self, audio_input_ids, audio_input_ids_mask=None):
        ids = (
            audio_input_ids.flatten(0, 1)
            if audio_input_ids_mask is None
            else audio_input_ids[audio_input_ids_mask.bool()]
        )
        out = self.audio_tower(ids, return_dict=True)
        x = out.pooler_output
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=x)

    def get_placeholder_mask(self, input_ids, inputs_embeds, features, token_id):
        if input_ids is None:
            emb = self.get_input_embeddings()(torch.tensor(token_id, device=inputs_embeds.device))
            mask = (inputs_embeds == emb).all(-1)
        else:
            mask = input_ids == token_id
        if mask.sum() * inputs_embeds.size(-1) != features.numel():
            raise ValueError("The feature and placeholder counts differ")
        return mask.unsqueeze(-1)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        audio_input_ids=None,
        audio_input_ids_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        token_type_ids=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        media = {k: v for k, v in (mm_encoder_outputs or {}).items() if k in ("image", "audio")}
        if pixel_values is not None and "image" not in media:
            media["image"] = self.get_image_features(pixel_values)
        if audio_input_ids is not None and "audio" not in media:
            media["audio"] = self.get_audio_features(audio_input_ids, audio_input_ids_mask)
        token_ids = {"image": self.config.image_token_id, "audio": self.config.audio_token_id}
        for kind, out in media.items():
            features = out.pooler_output.to(x)
            mask = self.get_placeholder_mask(input_ids, x, features, token_ids[kind])
            x = x.masked_scatter(mask, features)
        out = self.language_model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return InklingModelOutputWithPast(**out, image_outputs=media.get("image"))


class InklingForCausalLM(InklingPreTrainedModel, GenerationMixin):
    config_class = InklingTextConfig
    model_class = InklingTextModel
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        text_cfg = config.get_text_config()
        self.vocab_size = text_cfg.vocabulary.visible_tokens
        self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocabulary.output_rows, bias=False)
        self.post_init()
        # The tied causal head exposes the full shared embedding table.
        tied = text_cfg.tie_word_embeddings and self._tied_weights_keys
        self._logit_rows = text_cfg.vocabulary.embedding_rows if tied else self.vocab_size

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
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
            return_dict=True,
            **kwargs,
        )
        h = slice_logits_to_keep(out.last_hidden_state, logits_to_keep)
        logits = self.lm_head(h / self.config.get_text_config().logits_mup_width_multiplier)[..., : self._logit_rows]
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
            if labels is not None
            else None
        )
        return InklingCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            image_outputs=getattr(out, "image_outputs", None),
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            router_logits=out.router_logits,
        )


class InklingForConditionalGeneration(InklingForCausalLM):
    config_class = InklingConfig
    input_modalities = ("image", "text", "audio")
    model_class = InklingModel
    _tied_weights_keys = {}

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        pixel_values=None,
        attention_mask=None,
        audio_input_ids=None,
        audio_input_ids_mask=None,
        use_cache=True,
        logits_to_keep=0,
        labels=None,
        is_first_iteration=False,
        **kwargs,
    ):
        data = super().prepare_inputs_for_generation(
            input_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        if is_first_iteration or not use_cache or cache is None:
            data.update(
                pixel_values=pixel_values, audio_input_ids=audio_input_ids, audio_input_ids_mask=audio_input_ids_mask
            )
        return data

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        audio_input_ids=None,
        audio_input_ids_mask=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            audio_input_ids=audio_input_ids,
            audio_input_ids_mask=audio_input_ids_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )


__all__ = [
    "InklingPreTrainedModel",
    "InklingTextModel",
    "InklingForCausalLM",
    "InklingAudioModel",
    "InklingVisionModel",
    "InklingModel",
    "InklingForConditionalGeneration",
]
