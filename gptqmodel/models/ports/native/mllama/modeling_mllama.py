# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..clip.modeling_clip import CLIPMLP
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attention_forward,
)
from .configuration_mllama import MllamaConfig, MllamaTextConfig, MllamaVisionConfig


class MllamaPreTrainedModel(NativePreTrainedModel):
    config_class = MllamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    input_modalities = ("image", "text")
    _no_split_modules = [
        "MllamaVisionEncoderLayer",
        "MllamaSelfAttentionDecoderLayer",
        "MllamaCrossAttentionDecoderLayer",
    ]


class MllamaVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.head_dim = d // config.num_attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        def heads(linear):
            return linear(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, w = fn(
            self,
            heads(self.q_proj),
            heads(self.k_proj),
            heads(self.v_proj),
            attention_mask,
            scaling=self.head_dim**-0.5,
            **kwargs,
        )
        return self.o_proj(y.flatten(2)), w


class MllamaVisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, is_gated=False):
        super().__init__()
        self.self_attn = MllamaVisionAttention(config)
        self.mlp = CLIPMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.gate_attn = nn.Parameter(torch.zeros(1)) if is_gated else None
        self.gate_ffn = nn.Parameter(torch.zeros(1)) if is_gated else None

    def forward(self, hidden_states, attention_mask=None):
        y, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        if self.gate_attn is not None:
            y = self.gate_attn.tanh() * y
        x = hidden_states + y
        y = self.mlp(self.post_attention_layernorm(x))
        if self.gate_ffn is not None:
            y = self.gate_ffn.tanh() * y
        return x + y


class MllamaVisionEncoder(nn.Module):
    def __init__(self, config, num_layers=32, is_gated=False):
        super().__init__()
        self.layers = nn.ModuleList(MllamaVisionEncoderLayer(config, is_gated) for _ in range(num_layers))

    def forward(self, hidden_states, attention_mask=None):
        # The vision projector selects the outputs of individual local encoder blocks.
        features = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
            features.append(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=tuple(features))


class MllamaPrecomputedAspectRatioEmbedding(nn.Module):
    def __init__(self, config, is_gated=True):
        super().__init__()
        self.tiles = config.max_num_tiles
        self.embedding = nn.Embedding(config.max_aspect_ratio_id + 1, self.tiles * config.hidden_size)
        self.gate = nn.Parameter(torch.zeros(1)) if is_gated else None

    def forward(self, hidden_states, aspect_ratio_ids):
        y = self.embedding(aspect_ratio_ids).reshape(-1, self.tiles, 1, hidden_states.shape[-1])
        if self.gate is not None:
            y = y * self.gate.tanh()
        return hidden_states + y


class MllamaPrecomputedPositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tiles = config.max_num_tiles
        self.tokens = (config.image_size // config.patch_size) ** 2 + 1
        self.gate = nn.Parameter(torch.zeros(1))
        self.embedding = nn.Parameter(torch.randn(self.tokens, config.hidden_size))
        self.tile_embedding = nn.Embedding(
            config.max_aspect_ratio_id + 1, self.tiles * self.tokens * config.hidden_size
        )

    def forward(self, hidden_states, aspect_ratio_ids):
        gate = self.gate.tanh()
        tile = self.tile_embedding(aspect_ratio_ids).reshape(-1, self.tiles, self.tokens, hidden_states.shape[-1])
        return hidden_states + self.embedding * (1 - gate) + tile * gate


class MllamaTextSelfAttention(LlamaAttention):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.dropout
        self.is_causal = True
        d = config.hidden_size
        kv = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv, bias=False)
        self.v_proj = nn.Linear(d, kv, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class MllamaTextCrossAttention(MllamaTextSelfAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.is_causal = False
        self.q_norm = LlamaRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, cross_attention_states=None, cache=None, attention_mask=None, **kwargs):
        b = hidden_states.size(0)

        def heads(y):
            return y.reshape(b, -1, y.size(-1) // self.head_dim, self.head_dim).transpose(1, 2)

        q = self.q_norm(heads(self.q_proj(hidden_states)))
        if cross_attention_states is not None:
            k = self.k_norm(heads(self.k_proj(cross_attention_states)))
            v = heads(self.v_proj(cross_attention_states))
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
        else:
            layer = cache.layers[self.layer_idx]
            k, v = layer.keys, layer.values
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, w = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0,
            **kwargs,
        )
        return self.o_proj(y.flatten(2)), w


class MllamaTextMLP(LlamaMLP):
    def __init__(self, config):
        nn.Module.__init__(self)
        d = config.hidden_size
        self.gate_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, d, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]


class MllamaSelfAttentionDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        GradientCheckpointingLayer.__init__(self)
        self.self_attn = MllamaTextSelfAttention(config, layer_idx)
        self.mlp = MllamaTextMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class MllamaCrossAttentionDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.cross_attn = MllamaTextCrossAttention(config, layer_idx)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.cross_attn_attn_gate = nn.Parameter(torch.zeros(1))
        self.cross_attn_mlp_gate = nn.Parameter(torch.zeros(1))
        self.mlp = MllamaTextMLP(config)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        cross_attention_states=None,
        cross_attention_mask=None,
        full_text_row_masked_out_mask=None,
        cache=None,
        **kwargs,
    ):
        y, _ = self.cross_attn(
            self.input_layernorm(hidden_states), cross_attention_states, cache, cross_attention_mask, **kwargs
        )
        x = hidden_states + self.cross_attn_attn_gate.tanh() * y
        y = self.mlp(self.post_attention_layernorm(x))
        if full_text_row_masked_out_mask is not None:
            y = y * full_text_row_masked_out_mask.squeeze(1)
        return x + self.cross_attn_mlp_gate.tanh() * y


class MllamaTextModel(MllamaPreTrainedModel):
    config_class = MllamaTextConfig
    input_modalities = ("text",)
    base_model_prefix = "language_model.model"
    _can_record_outputs = {
        "hidden_states": [MllamaSelfAttentionDecoderLayer, MllamaCrossAttentionDecoderLayer],
        "attentions": MllamaTextSelfAttention,
    }

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size + 8, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            (
                MllamaCrossAttentionDecoderLayer
                if i in config.cross_attention_layers
                else MllamaSelfAttentionDecoderLayer
            )(config, i)
            for i in range(config.num_hidden_layers)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cross_attention_states=None,
        cross_attention_mask=None,
        full_text_row_masked_out_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text input")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(x, position_ids)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, MllamaCrossAttentionDecoderLayer):
                if cross_attention_states is not None or (cache is not None and cache.get_seq_length(i) > 0):
                    x = layer(
                        x,
                        cross_attention_states=cross_attention_states,
                        cross_attention_mask=cross_attention_mask,
                        full_text_row_masked_out_mask=full_text_row_masked_out_mask,
                        cache=cache,
                        **kwargs,
                    )
            else:
                x = layer(
                    x,
                    attention_mask=mask,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    position_embeddings=rotary,
                    **kwargs,
                )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class MllamaForCausalLM(LlamaForCausalLM):
    config_class = MllamaTextConfig
    base_model_prefix = "language_model"
    input_modalities = ("image", "text")
    _tied_weights_keys = None
    _supports_flash_attn = False

    def __init__(self, config):
        NativePreTrainedModel.__init__(self, config)
        self.model = MllamaTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cross_attention_states=None,
        cross_attention_mask=None,
        full_text_row_masked_out_mask=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cross_attention_states=cross_attention_states,
            cross_attention_mask=cross_attention_mask,
            full_text_row_masked_out_mask=full_text_row_masked_out_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )


class MllamaVisionModel(MllamaPreTrainedModel):
    config_class = MllamaVisionConfig
    _can_record_outputs = MllamaTextModel._can_record_outputs
    base_model_prefix = "vision_model"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_size
        self.class_embedding = nn.Parameter(torch.randn(d))
        self.patch_embedding = nn.Conv2d(
            config.num_channels, d, config.patch_size, stride=config.patch_size, bias=False
        )
        self.gated_positional_embedding = MllamaPrecomputedPositionEmbedding(config)
        self.pre_tile_positional_embedding = MllamaPrecomputedAspectRatioEmbedding(config)
        self.post_tile_positional_embedding = MllamaPrecomputedAspectRatioEmbedding(config)
        self.layernorm_pre = nn.LayerNorm(d, eps=config.norm_eps)
        self.layernorm_post = nn.LayerNorm(d, eps=config.norm_eps)
        self.transformer = MllamaVisionEncoder(config, config.num_hidden_layers)
        self.global_transformer = MllamaVisionEncoder(config, config.num_global_layers, True)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, MllamaVisionModel):
            init.normal_(module.class_embedding, std=std)
        elif isinstance(module, MllamaPrecomputedPositionEmbedding):
            init.normal_(module.embedding, std=std)
            init.zeros_(module.gate)
        elif isinstance(module, MllamaPrecomputedAspectRatioEmbedding) and module.gate is not None:
            init.zeros_(module.gate)
        elif isinstance(module, MllamaVisionEncoderLayer) and module.gate_attn is not None:
            init.normal_(module.gate_attn, std=std)
            init.normal_(module.gate_ffn, std=std)

    def get_input_embeddings(self):
        return self.patch_embedding

    def apply_class_embedding(self, hidden_state):
        return torch.cat((self.class_embedding.expand(hidden_state.size(0), 1, -1), hidden_state), 1)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, aspect_ratio_ids, aspect_ratio_mask, **kwargs):
        b, n, t = pixel_values.shape[:3]
        patches = (
            self.patch_embedding(pixel_values.flatten(0, 2).to(self.patch_embedding.weight.dtype))
            .flatten(2)
            .transpose(1, 2)
        )
        ids = aspect_ratio_ids.reshape(-1, 1)
        patches = self.pre_tile_positional_embedding(patches.unflatten(0, (b * n, t)), ids)
        patches = self.apply_class_embedding(patches.flatten(0, 1)).unflatten(0, (b * n, t))
        patches = self.layernorm_pre(self.gated_positional_embedding(patches, ids))
        seq = patches.size(2)
        pad = (-seq) % 8
        padded = nn.functional.pad(patches, (0, 0, 0, pad))
        valid = aspect_ratio_mask.reshape(b * n, t, 1).bool().expand(-1, -1, seq)
        blocked = ~nn.functional.pad(valid, (0, pad)).flatten(1)
        mask = (blocked[:, None, :, None] & blocked[:, None, None, :]).to(patches.dtype) * torch.finfo(
            patches.dtype
        ).min
        local = self.transformer(padded.flatten(1, 2), mask)
        normalized = self.layernorm_post(local.last_hidden_state).reshape_as(padded)
        positioned = self.post_tile_positional_embedding(normalized, ids)
        global_out = self.global_transformer(positioned.flatten(1, 2), mask)

        def restored(x):
            return x.reshape(b, n, t, seq + pad, -1)[:, :, :, :seq]

        extra = [restored(local.hidden_states[i]) for i in self.config.intermediate_layers_indices]
        features = restored(global_out.last_hidden_state)
        if extra:
            features = torch.cat((features, torch.stack(extra, dim=-1).flatten(-2)), dim=-1)
        return BaseModelOutput(last_hidden_state=features)


class MllamaModel(MllamaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vision_model = MllamaVisionModel(config.vision_config)
        self.language_model = MllamaTextModel(config.text_config)
        self.multi_modal_projector = nn.Linear(config.vision_config.vision_output_dim, config.text_config.hidden_size)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        aspect_ratio_mask=None,
        aspect_ratio_ids=None,
        attention_mask=None,
        cross_attention_mask=None,
        cross_attention_states=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        image = None
        if pixel_values is not None:
            if cross_attention_states is not None:
                raise ValueError("Supply one image representation")
            image = self.vision_model(pixel_values, aspect_ratio_ids, aspect_ratio_mask)
            cross_attention_states = self.multi_modal_projector(image.last_hidden_state).flatten(0, 2)
        row_mask = None
        if cross_attention_mask is not None:
            patches = self.vision_model.gated_positional_embedding.tokens
            allowed = cross_attention_mask.bool().flatten(2).repeat_interleave(patches, dim=-1).unsqueeze(1)
            length = input_ids.size(1) if input_ids is not None else inputs_embeds.size(1)
            allowed = allowed[:, :, -length:]
            row_mask = allowed.any(dim=-1, keepdim=True)
            cross_attention_mask = (~allowed & row_mask).to(self.dtype) * torch.finfo(self.dtype).min
        out = self.language_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            cross_attention_states=cross_attention_states,
            cross_attention_mask=cross_attention_mask,
            full_text_row_masked_out_mask=row_mask,
            return_dict=True,
            **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(**out, image_outputs=image)


class MllamaForConditionalGeneration(MllamaPreTrainedModel, GenerationMixin):
    output_modalities = ("text",)

    def __init__(self, config):
        super().__init__(config)
        self.model = MllamaModel(config)
        t = config.text_config
        self.lm_head = nn.Linear(t.hidden_size, t.vocab_size, bias=False)
        self.post_init()

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        result = super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)
        visibility = result.get("cross_attention_mask")
        if visibility is not None:
            continuation = visibility[:, -1:].expand(-1, num_new_tokens, -1, -1)
            result["cross_attention_mask"] = torch.cat((visibility, continuation), dim=1)
        return result

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        aspect_ratio_mask=None,
        aspect_ratio_ids=None,
        attention_mask=None,
        cross_attention_mask=None,
        cross_attention_states=None,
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
            pixel_values=pixel_values,
            aspect_ratio_mask=aspect_ratio_mask,
            aspect_ratio_ids=aspect_ratio_ids,
            attention_mask=attention_mask,
            cross_attention_mask=cross_attention_mask,
            cross_attention_states=cross_attention_states,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
        )
        return MultimodalCausalLMOutputWithPast(
            logits=logits,
            loss=loss,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
        )


__all__ = [
    "MllamaForConditionalGeneration",
    "MllamaForCausalLM",
    "MllamaTextModel",
    "MllamaVisionModel",
    "MllamaPreTrainedModel",
    "MllamaModel",
]
