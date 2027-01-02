# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder variants built from package-owned attention, MLP and cache components."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.init_state import is_initialized
from gptqmodel_torch.llama_layers import TwoProjectionMLP
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..kolibri1_1.modeling import Kolibri1_1ForCausalLM, Kolibri1_1Model
from ..native.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attn,
    DeepseekV3DecoderLayer,
    DeepseekV3Experts,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3Model,
    DeepseekV3MoE,
    DeepseekV3RMSNorm,
    DeepseekV3TopkRouter,
)
from ..native.gemma2.modeling_gemma2 import (
    Gemma2Attn,
    Gemma2DecoderLayer,
    Gemma2ForCausalLM,
    Gemma2MLP,
    Gemma2Model,
    Gemma2ModelBase,
    Gemma2RMSNorm,
    Gemma2RotaryEmbedding,
    Gemma2TextScaledWordEmbedding,
)
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModel,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..native.qwen2.modeling_qwen2 import Qwen2Attn, Qwen2Model
from ..native.stablelm.modeling_stablelm import StableLmAttn, StableLmRotaryEmbedding
from ..runtime import (
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    can_return_tuple,
)
from ..runtime import initialization as init
from .configuration import (
    ArceeConfig,
    AXK1Config,
    HyperCLOVAXConfig,
    Kolibri1Config,
    MinistralConfig,
    NemotronConfig,
    VaultGemmaConfig,
    YoutuConfig,
)


class _TwoProjectionMLP(TwoProjectionMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, bias=config.mlp_bias, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]


class _LayerNorm1P(nn.LayerNorm):
    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, 1 + self.weight, self.bias, self.eps)


class _ArceeLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = LlamaAttn(config, idx)
        self.mlp = _TwoProjectionMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class _NemotronAttn(LlamaAttn):
    forward = StableLmAttn.forward

    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.attn_heads = config.attn_heads
        self.kv_heads = config.kv_heads
        self.hidden_size = self.attn_heads * self.head_dim
        self.rotary_ndims = int(self.head_dim * config.rope_parameters["partial_rotary_factor"])
        self.qk_layernorm = False


class _NemotronLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _NemotronAttn(config, idx)
        self.mlp = _TwoProjectionMLP(config)
        self.input_layernorm = _LayerNorm1P(config.hidden_size, eps=config.norm_eps)
        self.post_attn_layernorm = _LayerNorm1P(config.hidden_size, eps=config.norm_eps)


class _MinistralAttn(LlamaAttn):
    forward = Qwen2Attn.forward

    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.layer_type = config.layer_types[idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None


class _MinistralLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _MinistralAttn(config, idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class _HyperLayer(LlamaDecoderLayer):
    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.self_attn.scaling = config.attention_multiplier
        self.multiplier = config.residual_multiplier
        self.post_norm1 = (
            LlamaRMSNorm(config.hidden_size, config.rms_norm_eps) if config.use_post_norm else nn.Identity()
        )
        self.post_norm2 = (
            LlamaRMSNorm(config.hidden_size, config.rms_norm_eps) if config.use_post_norm else nn.Identity()
        )

    def forward(self, hidden_states, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        x = hidden_states + self.multiplier * self.post_norm1(attn)
        return x + self.multiplier * self.post_norm2(self.mlp(self.post_attn_layernorm(x)))


class _Decoder(LlamaModelBase):
    layer = LlamaDecoderLayer
    rotary = LlamaRotaryEmbedding
    forward = LlamaModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = self._embedding(config)
        self.layers = nn.ModuleList(self.layer(config, i) for i in range(config.layers_hidden))
        self.norm = self._norm(config)
        self.rotary_emb = self.rotary(config)
        self.gradient_checkpointing = False
        self.post_init()

    def _norm(self, config):
        return LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def _embedding(self, config):
        return nn.Embedding(config.vocab, config.hidden_size, self.padding_idx)


class ArceeModel(_Decoder):
    no_split_modules = ["_ArceeLayer"]
    _can_record_outputs = {"hidden_states": _ArceeLayer, "attentions": LlamaAttn}
    config_class = ArceeConfig
    layer = _ArceeLayer


class HyperCLOVAXModel(_Decoder):
    config_class = HyperCLOVAXConfig
    no_split_modules = ["_HyperLayer"]
    layer = _HyperLayer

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
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        embeddings = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        return super().forward(
            inputs_embeds=embeddings * self.config.embedding_multiplier,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class NemotronModel(_Decoder):
    no_split_modules = ["_NemotronLayer"]
    _can_record_outputs = {"hidden_states": _NemotronLayer, "attentions": _NemotronAttn}
    config_class = NemotronConfig
    layer = _NemotronLayer
    rotary = StableLmRotaryEmbedding

    def _norm(self, config):
        return _LayerNorm1P(config.hidden_size, eps=config.norm_eps)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _LayerNorm1P):
            init.zeros_(module.weight)


class MinistralModel(_Decoder):
    no_split_modules = ["_MinistralLayer"]
    _can_record_outputs = {"hidden_states": _MinistralLayer, "attentions": _MinistralAttn}
    layer = _MinistralLayer
    config_class = MinistralConfig
    forward = Qwen2Model.forward

    def __init__(self, config):
        super().__init__(config)
        self.has_sliding_layers = "sliding_attention" in config.layer_types


class _Head(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys

    def __init__(self, config):
        super().__init__(config)
        self.model = self.decoder(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class ArceeForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = ArceeConfig
    decoder = ArceeModel


class HyperCLOVAXForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = HyperCLOVAXConfig
    decoder = HyperCLOVAXModel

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
        kwargs.pop("return_dict", None)
        output = super().forward(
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
        logits = output.logits * self.config.logits_scaling
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
        )
        return CausalLMOutputWithPast(
            logits=logits,
            loss=loss,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


class NemotronForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = NemotronConfig
    decoder = NemotronModel


class MinistralForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MinistralConfig
    decoder = MinistralModel


class _VaultLayer(GradientCheckpointingLayer):
    forward = Gemma2DecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = Gemma2Attn(config, idx)
        self.mlp = Gemma2MLP(config)
        self.input_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_layernorm = nn.Identity()
        self.post_feedforward_layernorm = nn.Identity()


class VaultGemmaModel(Gemma2ModelBase):
    no_split_modules = ["_VaultLayer"]
    _can_record_outputs = {"hidden_states": _VaultLayer, "attentions": Gemma2Attn}
    config_class = VaultGemmaConfig
    forward = Gemma2Model.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = Gemma2TextScaledWordEmbedding(
            config.vocab, config.hidden_size, config.pad_token_id, config.hidden_size**0.5
        )
        self.layers = nn.ModuleList(_VaultLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Gemma2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Gemma2RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class VaultGemmaForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    attn_features = _Head.attn_features - {FEATURE.ATTN_SDPA}
    config_class = VaultGemmaConfig
    decoder = VaultGemmaModel
    forward = Gemma2ForCausalLM.forward


class _AXK1Router(DeepseekV3TopkRouter):
    def forward(self, hidden_states):
        # SKT omits this zero offset. The lazy loader materializes only buffers
        # present in the checkpoint; retain the default when writing a packed model.
        if "e_score_correction_bias" not in self._buffers:
            self.register_buffer("e_score_correction_bias", self.weight.new_zeros(self.num_experts))
        return super().forward(hidden_states)


class _AXK1MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = _AXK1Router(config)
        self.experts = DeepseekV3Experts(config)
        self.shared_experts = DeepseekV3MLP(config, config.moe_intermediate_size * config.n_shared_experts)
        self.post_mlp_layernorm = DeepseekV3RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states):
        return self.post_mlp_layernorm(DeepseekV3MoE.forward(self, hidden_states))


class _AXK1Layer(GradientCheckpointingLayer):
    forward = DeepseekV3DecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = DeepseekV3Attn(config, idx)
        self.mlp = DeepseekV3MLP(config) if config.mlp_layer_types[idx] == "dense" else _AXK1MoE(config)
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = DeepseekV3RMSNorm(config.hidden_size, config.rms_norm_eps)


class AXK1Model(DeepseekV3Model):
    no_split_modules = ["_AXK1Layer"]
    _can_record_outputs = {
        "hidden_states": _AXK1Layer,
        "attentions": DeepseekV3Attn,
        "router_logits": OutputRecorder(_AXK1Router, index=0),
    }
    config_class = AXK1Config
    layer_class = _AXK1Layer


class AXK1ForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    logits_in_fp32 = DeepseekV3ForCausalLM.logits_in_fp32
    config_class = AXK1Config
    decoder = AXK1Model
    forward = DeepseekV3ForCausalLM.forward
    # The routed experts are decorated in the native DeepSeek V3 module.
    supports_experts = True

class YoutuModel(DeepseekV3Model):
    config_class = YoutuConfig
    forward = LlamaModel.forward
    # Dense family: do not inherit DeepseekV3Model's experts capability.
    supports_experts = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=self.config.embedding_initializer_range)
            if module.padding_idx is not None and not is_initialized(module.weight):
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()


class YoutuForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = YoutuConfig
    decoder = YoutuModel


class Kolibri1Model(Kolibri1_1Model):
    config_class = Kolibri1Config


class Kolibri1ForCausalLM(_Head):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Kolibri1Config
    decoder = Kolibri1Model
    forward = Kolibri1_1ForCausalLM.forward
    supports_experts = True
