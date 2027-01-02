# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen 2 decoder and task heads."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import expand_single_head_kv as repeat_kv  # noqa: F401 - model module export
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.router_loss import load_balancing_loss_func as load_balancing_loss_func
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import RotaryEmbedding
from ...runtime import (
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    OutputRecorder,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
    use_experts_implementation,
)
from ...runtime import initialization as init
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import RoutedCausalLMForward
from ..decoder_forward import PreNormDecoderForward
from ..dense_mlp import ActivatedGatedMLP
from ..expert_forward import GatedExpertsForward
from ..qwen2.modeling_qwen2 import Qwen2Attn
from .configuration_qwen2_moe import Qwen2MoeConfig


class Qwen2MoeRotaryEmbedding(RotaryEmbedding):
    pass


class Qwen2MoeAttn(Qwen2Attn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, qkv_bias=config.qkv_bias)


class Qwen2MoeMLP(ActivatedGatedMLP):
    def __init__(self, config, intermediate_size=None):
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        super().__init__(config.hidden_size, width, config.hidden_act, bias=False)
        self.config = config


class Qwen2MoeRMSNorm(LlamaRMSNorm):
    pass


@use_experts_implementation
class Qwen2MoeExperts(GatedExpertsForward, nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down


class Qwen2MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.routed_experts = config.experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.routed_experts, self.hidden_dim))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = scores.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), indices


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = Qwen2MoeTopKRouter(config)
        self.experts = Qwen2MoeExperts(config)
        self.shared_expert = Qwen2MoeMLP(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, indices = self.router(flat)
        result = self.experts(flat, indices, weights)
        shared = self.shared_expert(flat)
        result = result + self.shared_expert_gate(flat).sigmoid() * shared
        return result.reshape_as(hidden_states)


class Qwen2MoeDecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2MoeAttn(config, layer_idx)
        sparse = (layer_idx not in config.mlp_only_layers and config.experts > 0
                  and (layer_idx + 1) % config.decoder_sparse_step == 0)
        self.mlp = Qwen2MoeSparseMoeBlock(config) if sparse else Qwen2MoeMLP(config)
        self.input_layernorm = Qwen2MoeRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = Qwen2MoeRMSNorm(self.hidden_size, config.rms_norm_eps)


class Qwen2MoeModelBase(NativeModelBase):
    supports_experts = True

    config_class = Qwen2MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Qwen2MoeDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen2MoeExperts):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down, std=self.config.initializer_range)
        elif isinstance(module, Qwen2MoeTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)

    _can_record_outputs = {"router_logits": OutputRecorder(Qwen2MoeTopKRouter, index=0), "hidden_states": Qwen2MoeDecoderLayer, "attentions": Qwen2MoeAttn}


class Qwen2MoeModel(Qwen2MoeModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Qwen2MoeDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Qwen2MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Qwen2MoeRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + start).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            mask_args = (self.config, hidden, attention_mask, cache, position_ids)
            masks = {"full_attention": create_causal_mask(*mask_args)}
            if self.has_sliding_layers:
                masks["sliding_attention"] = create_sliding_window_causal_mask(*mask_args)
        rotary = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=masks[layer.self_attn.layer_type], position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=rotary, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Qwen2MoeForCausalLM(RoutedCausalLMForward, Qwen2MoeModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.model = Qwen2MoeModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Qwen2MoeForSequenceClassification(GenericForSequenceClassification, Qwen2MoeModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Qwen2MoeModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen2MoeModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen2MoeForTokenClassification(GenericForTokenClassification, Qwen2MoeModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        Qwen2MoeModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen2MoeModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class Qwen2MoeForQuestionAnswering(GenericForQuestionAnswering, Qwen2MoeModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "model"

    def __init__(self, config):
        Qwen2MoeModelBase.__init__(self, config)
        self.model = Qwen2MoeModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ["Qwen2MoeModel", "Qwen2MoeModelBase", "Qwen2MoeForCausalLM",
           "Qwen2MoeForSequenceClassification", "Qwen2MoeForTokenClassification", "Qwen2MoeForQuestionAnswering"]
