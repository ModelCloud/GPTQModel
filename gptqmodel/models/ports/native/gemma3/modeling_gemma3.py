# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Gemma3."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask, create_masks_for_generate
from transformers.modeling_layers import GenericForSequenceClassification, GenericForTokenClassification, GradientCheckpointingLayer
from transformers.modeling_outputs import (BaseModelOutputWithPast, BaseModelOutputWithPooling, CausalLMOutputWithPast,
                                           MultimodalBaseModelOutputWithPast, MultimodalCausalLMOutputWithPast)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import AutoModel, NativePreTrainedModel
from .configuration_gemma3 import Gemma3Config, Gemma3TextConfig


class Gemma3TextScaledWordEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale=1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.scalar_embed_scale = embed_scale
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


class Gemma3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states):
        values = hidden_states.float()
        scale = (values.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return ((values * scale) * (1.0 + self.weight.float())).to(hidden_states.dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Gemma3RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer_types = sorted(set(config.layer_types))
        self.rope_type = {}
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        for kind in self.layer_types:
            params = config.rope_parameters.get(kind)
            if params is None:
                # Some configs (Ergo/Dory) declare no rotary for full-attention layers.
                continue
            algorithm = params["rope_type"]
            self.rope_type[kind] = algorithm
            initialize = ROPE_INIT_FUNCTIONS.get(algorithm, self.compute_default_rope_parameters)
            frequencies, scale = initialize(config, layer_type=kind)
            setattr(self, kind + "_attention_scaling", scale)
            self.register_buffer(kind + "_inv_freq", frequencies, persistent=False)
            self.register_buffer(kind + "_original_inv_freq", frequencies.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        powers = torch.arange(0, head_dim, 2, device=kwargs.get("device")).float() / head_dim
        return (config.rope_parameters[layer_type]["rope_theta"] ** powers).reciprocal(), 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        frequencies = getattr(self, layer_type + "_inv_freq")
        angles = position_ids.float().unsqueeze(-1) * frequencies.float()
        phase = torch.cat([angles, angles], dim=-1)
        scale = getattr(self, layer_type + "_attention_scaling")
        return (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype)


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cosine = cos.unsqueeze(unsqueeze_dim)
    sine = sin.unsqueeze(unsqueeze_dim)
    return q * cosine + rotate_half(q) * sine, k * cosine + rotate_half(k) * sine


def repeat_kv(hidden_states, n_rep):
    return hidden_states if n_rep == 1 else hidden_states.repeat_interleave(n_rep, dim=1)


def eager_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    keys = repeat_kv(key, module.num_key_value_groups)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    scores = (query @ keys.transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = (scores / softcap).tanh() * softcap
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=module.training)
    context = weights @ repeat_kv(value, module.num_key_value_groups)
    return context.transpose(1, 2).contiguous(), weights


class Gemma3Attention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scaling = config.query_pre_attn_scalar ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.attn_logit_softcapping = config.attn_logit_softcapping
        self.is_causal = not config.use_bidirectional_attention
        self.attention_dropout = config.attention_dropout
        query_width = self.head_dim * config.num_attention_heads
        kv_width = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Gemma3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Gemma3RMSNorm(self.head_dim, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        def project(linear):
            return linear(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = apply_rotary_pos_emb(self.q_norm(project(self.q_proj)), self.k_norm(project(self.k_proj)), *position_embeddings)
        value = project(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  sliding_window=self.sliding_window, softcap=self.attn_logit_softcapping,
                                  dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Gemma3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gemma3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Gemma3Attention(config, layer_idx)
        self.mlp = Gemma3MLP(config)
        self.input_layernorm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
                                     attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        residual = hidden_states + self.post_attention_layernorm(attended)
        return residual + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(residual)))


class Gemma3PreTrainedModel(NativePreTrainedModel):
    config_class = Gemma3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Gemma3DecoderLayer"]
    _supports_flash_attn = _supports_flex_attn = True
    _supports_sdpa = True
    input_modalities = ("image", "text")
    _supports_attention_backend = _can_compile_fullgraph = True
    _can_record_outputs = {"hidden_states": Gemma3DecoderLayer, "attentions": Gemma3Attention}


    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Gemma3RMSNorm):
            module.weight.zero_()
        elif isinstance(module, Gemma3RotaryEmbedding):
            for kind in module.layer_types:
                target = getattr(module, kind + "_inv_freq")
                initialize = ROPE_INIT_FUNCTIONS.get(module.rope_type[kind], module.compute_default_rope_parameters)
                frequencies, _ = initialize(module.config, device=target.device, layer_type=kind)
                target.copy_(frequencies)
                getattr(module, kind + "_original_inv_freq").copy_(frequencies)
        elif isinstance(module, Gemma3MultiModalProjector):
            module.mm_input_projection_weight.zero_()
        elif isinstance(module, Gemma3TextScaledWordEmbedding):
            module.embed_scale.fill_(module.scalar_embed_scale)


class Gemma3TextModel(Gemma3PreTrainedModel):
    config_class = Gemma3TextConfig
    input_modalities = ("text",)

    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = Gemma3TextScaledWordEmbedding(
            self.vocab_size, config.hidden_size, self.padding_idx, config.hidden_size ** 0.5
        )
        self.layers = nn.ModuleList(Gemma3DecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.norm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Gemma3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(states.size(1), device=states.device).unsqueeze(0) + offset
        masks = attention_mask
        if not isinstance(masks, dict):
            mask_args = (self.config, states, attention_mask, cache, position_ids)
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {kind: builders[kind](*mask_args) for kind in set(self.config.layer_types)}
        positions = {kind: self.rotary_emb(states, position_ids, kind) for kind in masks}
        for kind, layer in zip(self.config.layer_types, self.layers):
            states = layer(states, attention_mask=masks[kind], position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=positions[kind], **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(states), cache=cache)


class Gemma3ForCausalLM(Gemma3PreTrainedModel, GenerationMixin):
    config_class = Gemma3TextConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3TextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        softcap = self.config.final_logit_softcapping
        if softcap is not None:
            logits = (logits / softcap).tanh() * softcap
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                      attentions=output.attentions)


class Gemma3TextForSequenceClassification(GenericForSequenceClassification, Gemma3PreTrainedModel):
    config_class = Gemma3TextConfig
    input_modalities = ("text",)

    def __init__(self, config):
        Gemma3PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Gemma3TextModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class Gemma3MultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config.vision_config
        self.patches_per_image = vision.image_size // vision.patch_size
        self.tokens_per_side = int(config.mm_tokens_per_image ** 0.5)
        self.kernel_size = self.patches_per_image // self.tokens_per_side
        self.mm_input_projection_weight = nn.Parameter(torch.zeros(vision.hidden_size, config.text_config.hidden_size))
        self.mm_soft_emb_norm = Gemma3RMSNorm(vision.hidden_size, config.vision_config.layer_norm_eps)
        self.avg_pool = nn.AvgPool2d(self.kernel_size)

    def forward(self, vision_outputs):
        batch, _, width = vision_outputs.shape
        patches = vision_outputs.transpose(1, 2).reshape(batch, width, self.patches_per_image, self.patches_per_image)
        pooled = self.avg_pool(patches).flatten(2).transpose(1, 2)
        return (self.mm_soft_emb_norm(pooled) @ self.mm_input_projection_weight).to(vision_outputs.dtype)


class Gemma3ModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    @property
    def image_hidden_states(self):
        return self.image_outputs.pooler_output if self.image_outputs is not None else None


class Gemma3CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    @property
    def image_hidden_states(self):
        return self.image_outputs.pooler_output if self.image_outputs is not None else None


def get_block_sequence_ids_for_mask(token_type_ids, device=None):
    vision = token_type_ids.to(device=device) == 1
    previous = nn.functional.pad(vision[:, :-1], (1, 0))
    groups = (vision & ~previous).long().cumsum(dim=-1) - 1
    return groups.masked_fill(~vision, -1)


def create_masks_for_vision_model(config, inputs_embeds, attention_mask, cache, position_ids, block_sequence_ids):
    return create_masks_for_generate(config, inputs_embeds, attention_mask, cache, position_ids,
                                     block_sequence_ids=block_sequence_ids)


class Gemma3Model(Gemma3PreTrainedModel):
    accepts_loss_kwargs = False
    _supports_flash_attn = False

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = Gemma3MultiModalProjector(config)
        self.language_model = Gemma3TextModel(config.text_config)
        self.vocab_size = config.text_config.vocab_size
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_tower(pixel_values=pixel_values, return_dict=True, **kwargs)
        output.pooler_output = self.multi_modal_projector(output.last_hidden_state)
        return output

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            image_embedding = self.get_input_embeddings().weight[self.config.image_token_id]
            mask = (inputs_embeds == image_embedding).all(dim=-1)
        else:
            mask = input_ids == self.config.image_token_id
        if mask.sum() * inputs_embeds.size(-1) != image_features.numel():
            raise ValueError("Image features and image token count differ")
        return mask.unsqueeze(-1)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                token_type_ids=None, inputs_embeds=None, labels=None, use_cache=None, mm_encoder_outputs=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            ids = input_ids
            if self.config.image_token_id >= self.vocab_size:
                ids = ids.masked_fill(ids == self.config.image_token_id, 0)
            inputs_embeds = self.language_model.embed_tokens(ids)
        encoded = mm_encoder_outputs or {}
        image_output = encoded.get("image", encoded.get("image_outputs"))
        if image_output is None and pixel_values is not None:
            image_output = self.get_image_features(pixel_values, return_dict=True)
        if image_output is not None:
            features = image_output.pooler_output.to(inputs_embeds)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        if token_type_ids is not None and not isinstance(attention_mask, dict):
            groups = get_block_sequence_ids_for_mask(token_type_ids, inputs_embeds.device)
            attention_mask = create_masks_for_vision_model(self.config.text_config, inputs_embeds, attention_mask,
                                                           cache, position_ids, groups)
        out = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                                  cache=cache, use_cache=use_cache, return_dict=True, **kwargs)
        return Gemma3ModelOutputWithPast(**out, image_outputs=image_output)


class Gemma3ForConditionalGeneration(Gemma3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _supports_flash_attn = False

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                token_type_ids=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                mm_encoder_outputs=None, **kwargs):
        output = self.model(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
                            position_ids=position_ids, cache=cache, token_type_ids=token_type_ids,
                            inputs_embeds=inputs_embeds, use_cache=use_cache, mm_encoder_outputs=mm_encoder_outputs,
                            return_dict=True, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                              vocab_size=logits.shape[-1], **kwargs)
        return Gemma3CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                           attentions=output.attentions, image_outputs=output.image_outputs)

    def prepare_inputs_for_generation(self, input_ids, use_cache=True, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, use_cache=use_cache,
                                                       is_first_iteration=is_first_iteration, **kwargs)
        if use_cache and not is_first_iteration:
            inputs.pop("pixel_values", None)
            inputs.pop("mm_encoder_outputs", None)
        return inputs

    @staticmethod
    def create_masks_for_generate(config, inputs_embeds, attention_mask, cache, position_ids, token_type_ids=None,
                                  is_first_iteration=False, **kwargs):
        groups = get_block_sequence_ids_for_mask(token_type_ids) if token_type_ids is not None else None
        return create_masks_for_vision_model(config.text_config, inputs_embeds, attention_mask, cache, position_ids, groups)


class Gemma3ForSequenceClassification(GenericForSequenceClassification, Gemma3PreTrainedModel):
    def __init__(self, config):
        Gemma3PreTrainedModel.__init__(self, config)
        self.model = Gemma3Model(config)
        self.num_labels = config.num_labels
        self.score = nn.Linear(config.text_config.hidden_size, self.num_labels, bias=False)
        self.post_init()

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               cache=cache, inputs_embeds=inputs_embeds, labels=labels, pixel_values=pixel_values,
                               token_type_ids=token_type_ids, **kwargs)


__all__ = ["Gemma3PreTrainedModel", "Gemma3TextModel", "Gemma3ForCausalLM", "Gemma3ForConditionalGeneration",
           "Gemma3Model", "Gemma3ForSequenceClassification", "Gemma3TextForSequenceClassification"]
