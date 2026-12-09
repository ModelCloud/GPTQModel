# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inkling multimodal decoder with relative position logits and convolutional state."""

import math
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
from transformers.utils.generic import can_return_tuple, maybe_autocast
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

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


class InklingRelativeLogits(nn.Module):
    def __init__(self, d_rel, rel_extent):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(d_rel, rel_extent))
        self.rel_extent = rel_extent

    def forward(self, relative_states, query_positions, key_positions):
        logits = (relative_states @ self.proj).transpose(1, 2)
        distance = query_positions[:, None] - key_positions[None, :]
        indices = distance.clamp(0, self.rel_extent - 1).expand(*logits.shape[:2], -1, -1)
        return logits.gather(-1, indices).masked_fill((distance < 0) | (distance >= self.rel_extent), 0.0)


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


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None and attention_mask.ndim == 2 and hidden_states.size(1) > 1:
        hidden_states = hidden_states * attention_mask[:, -hidden_states.size(1) :, None].to(hidden_states)
    return hidden_states


def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    width = weight.shape[-1]
    out = F.conv1d(hidden_states, weight.reshape(-1, 1, width), bias, padding=width - 1, groups=weight.shape[0])[
        ..., : hidden_states.shape[-1]
    ]
    return F.silu(out) if activation in ("silu", "swish") else out


def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None, **kwargs):
    history = torch.cat((conv_state, hidden_states), -1)
    conv_state.copy_(history[..., -conv_state.size(-1) :])
    return causal_conv1d_fn(history, weight, bias, activation)[..., -hidden_states.size(-1) :]


def causal_conv1d_forward(conv1d, hidden_states, cache, layer_idx, activation=None, state_idx=0, **kwargs):
    length = hidden_states.size(-1)
    if cache is not None:
        hidden_states = cache.update_conv_state(
            hidden_states, layer_idx, state_idx, conv_kernel_size=conv1d.kernel_size[0]
        )
    return causal_conv1d_fn(hidden_states, conv1d.weight.squeeze(1), conv1d.bias, activation)[..., -length:]


class InklingShortConvolution(nn.Module):
    def __init__(self, hidden_size, conv_kernel_size, layer_idx, conv_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_idx = conv_idx
        self.conv_kernel_size = conv_kernel_size
        self.conv1d = nn.Conv1d(
            hidden_size, hidden_size, conv_kernel_size, groups=hidden_size, padding=conv_kernel_size - 1, bias=False
        )

    def forward(self, hidden_states, cache=None, conv_mask=None, **kwargs):
        x = apply_mask_to_padding_states(hidden_states, conv_mask)
        conv = causal_conv1d_forward(self.conv1d, x.transpose(1, 2), cache, self.layer_idx, state_idx=self.conv_idx)
        return (conv + hidden_states.transpose(1, 2)).transpose(1, 2)


class InklingAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "hybrid_sliding"
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.num_heads = config.swa_num_attention_heads if self.is_sliding else config.num_attention_heads
        self.num_key_value_heads = config.swa_num_key_value_heads if self.is_sliding else config.num_key_value_heads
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
        bias = self.rel_logits_proj(r, positions, key_positions)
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


class InklingTopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.n_shared_experts = config.n_shared_experts if config.shared_expert_sink else 0
        self.n_total_experts = self.num_experts + self.n_shared_experts
        self.hidden_dim = config.hidden_size
        self.route_scale = config.route_scale
        self.top_k = config.num_experts_per_tok
        self.weight = nn.Parameter(torch.empty(self.n_total_experts, self.hidden_dim))
        self.global_scale = nn.Parameter(torch.ones(1))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))

    def forward(self, hidden_states):
        x = hidden_states.reshape(-1, self.hidden_dim)
        # Preserve distinct routing scores when the surrounding model uses autocast.
        with maybe_autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.weight.float())
        routed = logits[:, : self.num_experts]
        ids = (routed.sigmoid() + self.e_score_correction_bias).topk(self.top_k, sorted=False).indices
        chosen = torch.cat((routed.gather(-1, ids), logits[:, self.num_experts :]), -1)
        log_weights = F.logsigmoid(chosen)
        weights = (log_weights - log_weights.logsumexp(-1, keepdim=True)).exp() * self.route_scale * self.global_scale
        weights = weights.to(hidden_states.dtype)
        return routed, weights[:, : self.top_k].contiguous(), ids, weights[:, self.top_k :].contiguous()


class InklingSharedExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_shared_experts = n = config.n_shared_experts
        d, h = config.moe_intermediate_size, config.hidden_size
        self.gate_proj = nn.Parameter(torch.empty(n, d, h))
        self.up_proj = nn.Parameter(torch.empty(n, d, h))
        self.down_proj = nn.Parameter(torch.empty(n, h, d))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states, gammas):
        x = hidden_states.reshape(1, -1, hidden_states.size(-1)).expand(self.n_shared_experts, -1, -1)
        gated = self.act_fn(x.bmm(self.gate_proj.transpose(1, 2))) * x.bmm(self.up_proj.transpose(1, 2))
        if gammas is not None and gammas.numel():
            gated = gated * gammas.reshape(-1, self.n_shared_experts, 1).transpose(0, 1)
        return gated.bmm(self.down_proj.transpose(1, 2)).sum(0).reshape_as(hidden_states)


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
            config.vocab_size, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        self.layers = nn.ModuleList(InklingDecoderLayer(config, i) for i in range(config.num_hidden_layers))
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


def prime_factors(number):
    factors = []
    divisor = 2
    while divisor * divisor <= number:
        while number % divisor == 0:
            factors.append(divisor)
            number //= divisor
        divisor += 1
    if number > 1:
        factors.append(number)
    return factors


def plan_out_scales(temporal_patch_size, patch_size, n_layers, n_channels, device="cpu"):
    rows = [(1, 1, 1, n_channels)]
    side = 1
    for factor in reversed(prime_factors(patch_size)):
        side *= factor
        rows.append((1, side, side, 64 * math.ceil(side**2 * n_channels / 64)))
    time = 1
    for factor in reversed(prime_factors(temporal_patch_size)):
        time *= factor
        rows.append((time, side, side, 64 * time * side**2 * n_channels))
    schedule = torch.tensor(rows, device=device)
    volumes = schedule[:, :3].prod(-1).float()
    target = torch.linspace(
        0,
        torch.tensor(n_channels * temporal_patch_size * patch_size**2, device=device).log(),
        n_layers + 1,
        device=device,
    )
    nearest = (target[:, None] - volumes.log()).abs().argmin(-1)
    nearest[0], nearest[-1] = 0, len(rows) - 1
    return schedule[nearest]


class InklingVisionEncoderLayer(nn.Module):
    def __init__(self, input_dim, output_dim, t_fold, hw_fold, add_norm):
        super().__init__()
        self.t_fold = t_fold
        self.hw_fold = hw_fold
        self.add_norm = add_norm
        self.projection = nn.Linear(input_dim * t_fold * hw_fold**2, output_dim, bias=False)
        if add_norm:
            self.layer_norm = InklingRMSNorm(output_dim)

    def fold_timespace_to_depth(self, hidden_states):
        b, t, h, w, c = hidden_states.shape
        s, r = self.hw_fold, self.t_fold
        return (
            hidden_states.reshape(b, t // r, r, h // s, s, w // s, s, c)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(b, t // r, h // s, w // s, -1)
        )

    def forward(self, hidden_states):
        x = self.projection(self.fold_timespace_to_depth(hidden_states))
        return F.gelu(self.layer_norm(x)) if self.add_norm else x


class InklingVisionModel(InklingPreTrainedModel):
    config_class = InklingVisionConfig

    def __init__(self, config):
        super().__init__(config)
        sizes = plan_out_scales(
            config.temporal_patch_size, config.patch_size, config.n_layers, config.num_channels
        ).tolist()
        self.encoder_layers = nn.ModuleList()
        for idx, (source, target) in enumerate(zip(sizes, sizes[1:])):
            intermediate = idx + 1 < config.n_layers
            self.encoder_layers.append(
                InklingVisionEncoderLayer(
                    source[-1],
                    target[-1] if intermediate else config.text_hidden_size,
                    target[0] // source[0],
                    target[1] // source[1],
                    intermediate,
                )
            )
        self.final_norm = InklingRMSNorm(config.text_hidden_size, config.rms_norm_eps)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        x = pixel_values.to(self.encoder_layers[0].projection.weight)
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.final_norm(x).flatten(2)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=x)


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
        self.vocab_size = text_cfg.unpadded_vocab_size or text_cfg.vocab_size
        self.lm_head = nn.Linear(text_cfg.hidden_size, self.vocab_size, bias=False)
        self.post_init()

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
        logits = self.lm_head(h / self.config.get_text_config().logits_mup_width_multiplier)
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
