# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.media_config import ConditionalInputTraits
from gptqmodel_torch.mllama_layers import cross_qkv, gated_cross_residual, image_visibility
from gptqmodel_torch.mllama_vision import (
    MllamaPrecomputedAspectRatioEmbedding,
    MllamaPrecomputedPositionEmbedding,
    encode_tiles,
    init_vision,
    prepend_class_token,
)
from gptqmodel_torch.mllama_vision import (
    MllamaVisionAttn as SharedVisionAttn,
)
from gptqmodel_torch.mllama_vision import (
    MllamaVisionEncoder as SharedVisionEncoder,
)
from gptqmodel_torch.mllama_vision import (
    MllamaVisionEncoderLayer as SharedVisionEncoderLayer,
)
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
from ..clip.modeling_clip import CLIPMLP
from ..llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attn_forward,
)
from .configuration_mllama import MllamaConfig, MllamaTextConfig, MllamaVisionConfig


class MllamaModelBase(NativeModelBase):
    config_class = MllamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    attn_features = SDPA_FLEX
    input_modalities = ("image", "text")
    no_split_modules = [
        "MllamaVisionEncoderLayer",
        "MllamaSelfAttnDecoderLayer",
        "MllamaCrossAttnDecoderLayer",
    ]


class MllamaVisionAttn(SharedVisionAttn):
    def attend(self, q, k, v, mask, **kwargs):
        fn = self.config.attention_plan.kernel or eager_attn_forward
        return fn(self, q, k, v, mask, scaling=self.head_dim ** -0.5, **kwargs)


class MllamaVisionEncoderLayer(SharedVisionEncoderLayer, GradientCheckpointingLayer):
    attn_class = MllamaVisionAttn

    def make_mlp(self, config):
        return CLIPMLP(config)


class MllamaVisionEncoder(SharedVisionEncoder):
    layer_class = MllamaVisionEncoderLayer
    output_class = BaseModelOutput


class MllamaTextSelfAttn(LlamaAttn):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.attn_heads
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.dropout
        self.is_causal = True
        d = config.hidden_size
        kv = self.head_dim * config.kv_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv, bias=False)
        self.v = nn.Linear(d, kv, bias=False)
        self.out = nn.Linear(d, d, bias=False)


class MllamaTextCrossAttn(MllamaTextSelfAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.is_causal = False
        self.q_norm = LlamaRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, cross_attention_states=None, cache=None, attention_mask=None, **kwargs):
        q, k, v = cross_qkv(self, hidden_states, cross_attention_states, cache)
        fn = self.config.attention_plan.kernel or eager_attn_forward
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
        return self.out(y.flatten(2)), w


class MllamaTextMLP(LlamaMLP):
    def __init__(self, config):
        nn.Module.__init__(self)
        d = config.hidden_size
        self.gate = nn.Linear(d, config.intermediate_size, bias=False)
        self.up = nn.Linear(d, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, d, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]


class MllamaSelfAttnDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        GradientCheckpointingLayer.__init__(self)
        self.self_attn = MllamaTextSelfAttn(config, layer_idx)
        self.mlp = MllamaTextMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class MllamaCrossAttnDecoderLayer(GradientCheckpointingLayer):
    keep_dense_during_quantization = True

    def __init__(self, config, layer_idx):
        super().__init__()
        self.cross_attn = MllamaTextCrossAttn(config, layer_idx)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.cross_attn_attn_gate = nn.Parameter(torch.zeros(1))
        self.cross_attn_mlp_gate = nn.Parameter(torch.zeros(1))
        self.mlp = MllamaTextMLP(config)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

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
        return gated_cross_residual(self, hidden_states, y, full_text_row_masked_out_mask)


class MllamaTextModel(MllamaModelBase):
    config_class = MllamaTextConfig
    input_modalities = ("text",)
    base_model_prefix = "language_model.model"
    _can_record_outputs = {
        "hidden_states": [MllamaSelfAttnDecoderLayer, MllamaCrossAttnDecoderLayer],
        "attentions": MllamaTextSelfAttn,
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab + 8, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            (
                MllamaCrossAttnDecoderLayer
                if i in config.cross_attention_layers
                else MllamaSelfAttnDecoderLayer
            )(config, i)
            for i in range(config.layers_hidden)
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
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(x, position_ids)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, MllamaCrossAttnDecoderLayer):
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
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MllamaTextConfig
    base_model_prefix = "language_model"
    input_modalities = ("image", "text")
    _tied_weights_keys = None
    attn_features = LlamaForCausalLM.attn_features - FLASH

    def __init__(self, config):
        NativeModelBase.__init__(self, config)
        self.model = MllamaTextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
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


class MllamaVisionModel(MllamaModelBase):
    config_class = MllamaVisionConfig
    _can_record_outputs = MllamaTextModel._can_record_outputs
    base_model_prefix = "vision_model"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        init_vision(self, config, MllamaVisionEncoder)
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
        return prepend_class_token(self.class_embedding, hidden_state)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, aspect_ratio_ids, aspect_ratio_mask, **kwargs):
        features = encode_tiles(self, pixel_values, aspect_ratio_ids, aspect_ratio_mask)
        return BaseModelOutput(last_hidden_state=features)


class MllamaModel(MllamaModelBase):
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
            length = input_ids.size(1) if input_ids is not None else inputs_embeds.size(1)
            cross_attention_mask, row_mask = image_visibility(cross_attention_mask, patches, length, self.dtype)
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


class MllamaForConditionalGeneration(MllamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    @property
    def conditional_input_traits(self):
        return ConditionalInputTraits(cross_attention_layers=tuple(self.config.text_config.cross_attention_layers))

    output_modalities = ("text",)

    def __init__(self, config):
        super().__init__(config)
        self.model = MllamaModel(config)
        t = config.text_config
        self.lm_head = nn.Linear(t.hidden_size, t.vocab, bias=False)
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
    "MllamaModelBase",
    "MllamaModel",
]
