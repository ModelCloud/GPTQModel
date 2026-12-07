# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 chunked-attention language decoder and image encoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_chunked_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutput, BaseModelOutputWithPooling, MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast, MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs, OutputRecorder

from ..llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, eager_attention_forward, repeat_kv
from ..auto import NativePreTrainedModel
from .configuration_llama4 import Llama4Config, Llama4TextConfig, Llama4VisionConfig


class Llama4TextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = self.expert_dim = config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, 2 * self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        grouped = hidden_states.reshape(self.num_experts, -1, self.hidden_size)
        gate, up = torch.bmm(grouped, self.gate_up_proj).chunk(2, dim=-1)
        return torch.bmm(self.act_fn(gate) * up, self.down_proj).reshape_as(hidden_states)


class Llama4TextMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        width = intermediate_size or config.intermediate_size_mlp
        self.gate_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.activation_fn(self.gate_proj(x)) * self.up_proj(x))


class Llama4TextWeightlessRMSNorm(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        fp = x.float()
        return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype)


class Llama4TextL2Norm(Llama4TextWeightlessRMSNorm):
    def forward(self, x):
        return F.normalize(x.float(), dim=-1, eps=self.variance_epsilon).to(x.dtype)


class Llama4TextRMSNorm(LlamaRMSNorm):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__(hidden_size, eps)


class Llama4Router(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.num_local_experts, bias=False)
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok

    def forward(self, hidden_states):
        logits = super().forward(hidden_states)
        scores, experts = logits.topk(self.top_k, dim=-1)
        selected = torch.full_like(logits, -torch.inf).scatter_(-1, experts, scores)
        return selected.sigmoid(), logits


class Llama4TextMoe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.top_k = config.num_experts_per_tok
        self.experts = Llama4TextExperts(config)
        self.router = Llama4Router(config)
        self.shared_expert = Llama4TextMLP(config, config.intermediate_size)

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        weights, logits = self.router(tokens)
        routed = weights.T.unsqueeze(-1) * tokens
        updates = self.experts(routed.reshape(-1, self.hidden_dim)).view_as(routed)
        return self.shared_expert(tokens) + updates.sum(0), logits


class Llama4TextRotaryEmbedding(LlamaRotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
        return torch.polar(torch.ones_like(angles), angles) * self.attention_scaling


def _rotate(x, freqs):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


def apply_rotary_emb(xq, xk, freqs_cis):
    rotation = freqs_cis.unsqueeze(-2)
    return _rotate(xq, rotation), _rotate(xk, rotation)


class Llama4TextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attn_temperature_tuning = config.attn_temperature_tuning
        self.floor_scale = config.floor_scale
        self.attn_scale = config.attn_scale
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.use_rope = config.no_rope_layers[layer_idx]
        q_width = self.num_attention_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_width, config.hidden_size, bias=config.attention_bias)
        self.qk_norm = Llama4TextWeightlessRMSNorm(config.rms_norm_eps) if config.use_qk_norm and self.use_rope else None

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q, k, v = [p(hidden_states).reshape(batch, length, -1, self.head_dim)
                   for p in (self.q_proj, self.k_proj, self.v_proj)]
        if self.use_rope:
            q, k = apply_rotary_emb(q, k, position_embeddings)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q), self.qk_norm(k)
        if not self.use_rope and self.attn_temperature_tuning:
            offset = cache.get_seq_length(self.layer_idx) if cache is not None else 0
            positions = torch.arange(1, length + 1, device=q.device) + offset
            scale = 1 + self.attn_scale * torch.log1p(positions // self.floor_scale)
            q = q * scale.view(1, -1, 1, 1).to(q.dtype)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = backend(self, q, k, v, attention_mask, scaling=self.scaling,
                                  dropout=self.attention_dropout if self.training else 0, **kwargs)
        return self.o_proj(result.reshape(batch, length, -1)), weights


class Llama4TextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.is_moe_layer = layer_idx in config.moe_layers
        self.self_attn = Llama4TextAttention(config, layer_idx)
        self.feed_forward = Llama4TextMoe(config) if self.is_moe_layer else Llama4TextMLP(config)
        self.input_layernorm = Llama4TextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Llama4TextRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, attention_mask,
                                 cache=cache, use_cache=use_cache, **kwargs)
        hidden = hidden_states + attn
        update = self.feed_forward(self.post_attention_layernorm(hidden))
        if self.is_moe_layer:
            update = update[0].reshape_as(hidden)
        return hidden + update


class Llama4PreTrainedModel(NativePreTrainedModel):
    config_class = Llama4Config
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_compile_fullgraph = True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Llama4TextExperts):
            nn.init.normal_(module.gate_up_proj, std=self.config.get_text_config().initializer_range)
            nn.init.normal_(module.down_proj, std=self.config.get_text_config().initializer_range)
        elif isinstance(module, Llama4VisionRotaryEmbedding):
            module.freqs_ci.copy_(module._compute_freqs_ci(module.config))
        elif isinstance(module, Llama4VisionModel):
            nn.init.normal_(module.class_embedding, std=module.scale)
            nn.init.normal_(module.positional_embedding_vlm, std=module.scale)


class Llama4TextModel(Llama4PreTrainedModel):
    config_class = Llama4TextConfig
    base_model_prefix = "model"
    _no_split_modules = ["Llama4TextDecoderLayer"]
    _can_record_outputs = {"attentions": Llama4TextAttention, "hidden_states": Llama4TextDecoderLayer,
                           "router_logits": OutputRecorder(Llama4Router, index=1)}

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Llama4TextDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Llama4TextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Llama4TextRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.shape[1], device=hidden.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            args = self.config, hidden, attention_mask, cache, position_ids
            builders = {"full_attention": create_causal_mask, "chunked_attention": create_chunked_causal_mask}
            masks = {kind: builders[kind](*args) for kind in set(self.config.layer_types)}
        rotation = self.rotary_emb(hidden, position_ids)
        for layer, kind in zip(self.layers, self.config.layer_types):
            hidden = layer(hidden, attention_mask=masks[kind], cache=cache, position_ids=position_ids,
                           use_cache=use_cache, position_embeddings=rotation, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Llama4ForCausalLM(Llama4PreTrainedModel, GenerationMixin):
    config_class = Llama4TextConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    base_model_prefix = "language_model"
    _no_split_modules = ["Llama4TextDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Llama4TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        out = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                         position_ids=position_ids, cache=cache, use_cache=use_cache, return_dict=True, **kwargs)
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, keep])
        loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab_size, **kwargs)
        return MoeCausalLMOutputWithPast(loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states,
                                        router_logits=out.router_logits, attentions=out.attentions)


@dataclass
class Llama4CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    router_logits: tuple[torch.Tensor, ...] | None = None

    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class Llama4VisionMLP2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = config.projector_dropout
        expanded = int(config.hidden_size / config.pixel_shuffle_ratio**2)
        self.fc1 = nn.Linear(expanded, config.projector_input_dim, bias=False)
        self.fc2 = nn.Linear(config.projector_input_dim, config.projector_output_dim, bias=False)
        self.activation_fn = nn.GELU()

    def forward(self, hidden_states):
        for layer in (self.fc1, self.fc2):
            hidden_states = self.activation_fn(layer(hidden_states))
            hidden_states = F.dropout(hidden_states, self.dropout, self.training)
        return hidden_states


class Llama4MultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_1 = nn.Linear(config.vision_config.vision_output_dim, config.text_config.hidden_size,
                                  bias=config.vision_config.multi_modal_projector_bias)

    def forward(self, image_features):
        return self.linear_1(image_features)


def pixel_shuffle(input_tensor, shuffle_ratio):
    batch, patches, dim = input_tensor.shape
    side = int(patches ** 0.5)
    small = int(side * shuffle_ratio)
    group = side // small
    grid = input_tensor.reshape(batch, small, group, small, group, dim)
    return grid.permute(0, 1, 3, 2, 4, 5).reshape(batch, small * small, -1)


class Llama4VisionPixelShuffleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pixel_shuffle_ratio = config.pixel_shuffle_ratio
        self.mlp = Llama4VisionMLP2(config)

    def forward(self, encoded_patches):
        return self.mlp(pixel_shuffle(encoded_patches, self.pixel_shuffle_ratio))


def reshape_for_broadcast(freqs_ci, query):
    return freqs_ci.unsqueeze(0)


def vision_apply_rotary_emb(query, key, freqs_ci):
    freqs = reshape_for_broadcast(freqs_ci, query)
    return _rotate(query, freqs), _rotate(key, freqs)


vision_eager_attention_forward = eager_attention_forward


class Llama4VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim ** -0.5
        self.is_causal = False
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.o_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, hidden_states, freqs_ci, attention_mask=None, cache=None, **kwargs):
        b, s, _ = hidden_states.shape
        q, k, v = (p(hidden_states).view(b, s, self.num_heads, self.head_dim)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        q, k = vision_apply_rotary_emb(q, k, freqs_ci)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, vision_eager_attention_forward)
        result, weights = backend(self, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                  attention_mask, scaling=self.scaling,
                                  dropout=self.attention_dropout if self.training else 0, **kwargs)
        return self.o_proj(result.reshape_as(hidden_states)), weights


class Llama4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class Llama4VisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Llama4VisionAttention(config)
        self.mlp = Llama4VisionMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, hidden_state, freqs_ci, attention_mask=None, output_attentions=None):
        update, attn = self.self_attn(self.input_layernorm(hidden_state), freqs_ci, attention_mask)
        hidden = hidden_state + update
        result = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return (result, attn) if output_attentions else (result,)


class Llama4VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(Llama4VisionEncoderLayer(config) for _ in range(config.num_hidden_layers))

    def forward(self, hidden_states, freqs_ci, attention_mask=None, output_attentions=None,
                output_hidden_states=None, return_dict=None):
        saved, attentions = [], []
        for layer in self.layers:
            if output_hidden_states:
                saved.append(hidden_states)
            result = layer(hidden_states, freqs_ci, attention_mask, output_attentions)
            hidden_states = result[0]
            if output_attentions:
                attentions.append(result[1])
        output = BaseModelOutput(last_hidden_state=hidden_states,
                                 hidden_states=tuple(saved + [hidden_states]) if output_hidden_states else None,
                                 attentions=tuple(attentions) if output_attentions else None)
        return output if return_dict is not False else output.to_tuple()


class Llama4UnfoldConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.unfold = nn.Unfold(config.patch_size, stride=config.patch_size)
        self.linear = nn.Linear(config.num_channels * config.patch_size ** 2, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.linear(self.unfold(hidden_states).transpose(1, 2))


class Llama4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("freqs_ci", self._compute_freqs_ci(config), persistent=False)

    @staticmethod
    def _compute_freqs_ci(config):
        width = config.hidden_size // config.num_attention_heads
        side = config.image_size // config.patch_size
        exponent = torch.arange(0, width, 4, dtype=torch.float32) / width
        inv = (config.rope_parameters["rope_theta"] ** exponent).reciprocal()
        ids = torch.arange(side**2)
        x = (ids % side + 1)[:, None] * inv
        y = (ids // side + 1)[:, None] * inv
        angles = F.pad(torch.cat((x, y), dim=-1), (0, 0, 0, 1))
        return torch.complex(angles.cos(), angles.sin()).unsqueeze(1)

    def forward(self, hidden_states):
        return self.freqs_ci.to(hidden_states.device)


class Llama4VisionModel(Llama4PreTrainedModel):
    config_class = Llama4VisionConfig
    base_model_prefix = "vision_model"
    _no_split_modules = ["Llama4VisionEncoderLayer"]
    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__(config)
        self.hidden_size = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.num_patches = (self.image_size // self.patch_size)**2 + 1
        self.scale = self.hidden_size ** -0.5
        self.patch_embedding = Llama4UnfoldConvolution(config)
        self.class_embedding = nn.Parameter(torch.empty(self.hidden_size))
        self.positional_embedding_vlm = nn.Parameter(torch.empty(self.num_patches, self.hidden_size))
        self.rotary_emb = Llama4VisionRotaryEmbedding(config)
        self.layernorm_pre = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)
        self.layernorm_post = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)
        self.model = Llama4VisionEncoder(config)
        self.vision_adapter = Llama4VisionPixelShuffleMLP(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, attention_mask=None, output_attentions=None, output_hidden_states=None, **kwargs):
        patches = self.patch_embedding(pixel_values.reshape(-1, *pixel_values.shape[-3:]))
        cls = self.class_embedding.expand(patches.size(0), 1, -1)
        hidden = self.layernorm_pre(torch.cat((patches, cls), dim=1) + self.positional_embedding_vlm)
        output = self.model(hidden, self.rotary_emb(hidden), attention_mask=attention_mask,
                            output_attentions=self.config.output_attentions if output_attentions is None else output_attentions,
                            output_hidden_states=self.config.output_hidden_states if output_hidden_states is None else output_hidden_states,
                            return_dict=True)
        patches = self.layernorm_post(output.last_hidden_state)[:, :-1]
        return BaseModelOutputWithPooling(last_hidden_state=self.vision_adapter(patches),
                                          hidden_states=output.hidden_states, attentions=output.attentions)


class Llama4ForConditionalGeneration(Llama4PreTrainedModel, GenerationMixin):
    base_model_prefix = "model"
    _no_split_modules = ["Llama4TextDecoderLayer", "Llama4VisionEncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = Llama4VisionModel(config.vision_config)
        self.multi_modal_projector = Llama4MultiModalProjector(config)
        self.language_model = Llama4ForCausalLM(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.language_model.lm_head

    def set_output_embeddings(self, value):
        self.language_model.lm_head = value

    def set_decoder(self, decoder):
        self.language_model = decoder

    def get_decoder(self):
        return self.language_model

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_model(pixel_values, return_dict=True, **kwargs)
        output.pooler_output = self.multi_modal_projector(output.last_hidden_state)
        return output

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            token = self.get_input_embeddings().weight[self.config.image_token_index]
            mask = inputs_embeds.eq(token).all(-1)
        else:
            mask = input_ids.eq(self.config.image_token_index)
        mask = mask.unsqueeze(-1)
        torch._assert(mask.sum() * inputs_embeds.shape[-1] == image_features.numel(),
                      "Image features and placeholder tokens have incompatible shapes")
        return mask

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, vision_feature_select_strategy=None, labels=None, use_cache=None,
                output_attentions=None, output_hidden_states=None, logits_to_keep=0, mm_encoder_outputs=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image = (mm_encoder_outputs or {}).get("image_outputs")
        if pixel_values is not None and image is None:
            image = self.get_image_features(pixel_values, return_dict=True)
        if image is not None:
            features = image.pooler_output.to(inputs_embeds)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        output = self.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            labels=labels, use_cache=use_cache, output_attentions=output_attentions,
            output_hidden_states=output_hidden_states, logits_to_keep=logits_to_keep, return_dict=True, **kwargs,
        )
        return Llama4CausalLMOutputWithPast(loss=output.loss, logits=output.logits, cache=output.cache,
                                            hidden_states=output.hidden_states, attentions=output.attentions,
                                            router_logits=output.router_logits, image_outputs=image)


__all__ = ["Llama4PreTrainedModel", "Llama4TextModel", "Llama4ForCausalLM", "Llama4VisionModel",
           "Llama4ForConditionalGeneration"]
