# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen 3 decoder and task heads."""

from contextlib import nullcontext

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import expand_single_head_kv as repeat_kv  # noqa: F401 - model module export
from gptqmodel_torch.attention import qwen_eager_attn as eager_attn_forward
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.nn import softmax_expert_topk
from gptqmodel_torch.router_loss import load_balancing_loss_func as load_balancing_loss_func
from gptqmodel_torch.text_traits import TextTraits

from ....dispatch import is_dispatch_cache
from ...residual_paths import lpcd_gqa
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
from ...runtime.moe import decode_experts
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import RoutedCausalLMForward
from ..decoder_forward import PreNormDecoderForward
from ..decoder_rotary import DecoderRotaryEmbedding
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import ActivatedGatedMLP
from ..expert_forward import GatedExpertsForward
from .configuration_qwen3_moe import Qwen3MoeConfig


class Qwen3MoeRotaryEmbedding(DecoderRotaryEmbedding):
    pass


class Qwen3MoeAttn(DenseGqaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.sliding_window = config.sliding_window
        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, config.rms_norm_eps)

    @lpcd_gqa()
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if length == 1 and (decode := getattr(cache, "sealkv_decode", None)) is not None:
            context = decode(self, q, k, v, attention_mask, kwargs)
            if context is not None:
                return self.out(context.reshape(batch, length, -1)), None
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(self, q, k, v, attention_mask, scaling=self.scaling,
                                     sliding_window=self.sliding_window,
                                     dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class Qwen3MoeMLP(ActivatedGatedMLP):
    def __init__(self, config, intermediate_size=None):
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        super().__init__(config.hidden_size, width, config.hidden_act, bias=False)
        self.config = config


class Qwen3MoeRMSNorm(LlamaRMSNorm):
    pass


@use_experts_implementation
class Qwen3MoeExperts(GatedExpertsForward, nn.Module):
    supports_device_routing = True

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


class Qwen3MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.routed_experts = config.experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.routed_experts, self.hidden_dim))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        weights, indices = softmax_expert_topk(logits, self.top_k, self.norm_topk_prob)
        return logits, weights, indices


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = Qwen3MoeExperts(config)
        self.router = Qwen3MoeTopKRouter(config)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, indices = self.router(flat)
        result = self.experts(flat, indices, weights)
        return result.reshape_as(hidden_states)


class Qwen3MoeDecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3MoeAttn(config, layer_idx)
        sparse = (layer_idx not in config.mlp_only_layers and config.experts > 0
                  and (layer_idx + 1) % config.decoder_sparse_step == 0)
        self.mlp = Qwen3MoeSparseMoeBlock(config) if sparse else Qwen3MoeMLP(config)
        self.input_layernorm = Qwen3MoeRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = Qwen3MoeRMSNorm(self.hidden_size, config.rms_norm_eps)


class Qwen3MoeModelBase(NativeModelBase):
    supports_experts = True

    config_class = Qwen3MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Qwen3MoeDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3MoeExperts):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down, std=self.config.initializer_range)
        elif isinstance(module, Qwen3MoeTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)

    _can_record_outputs = {"router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0), "hidden_states": Qwen3MoeDecoderLayer, "attentions": Qwen3MoeAttn}


class Qwen3MoeModel(Qwen3MoeModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Qwen3MoeDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Qwen3MoeRotaryEmbedding(config)
        self.gradient_checkpointing = False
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
        make_mask = create_sliding_window_causal_mask if self.config.sliding_window else create_causal_mask
        mask = make_mask(self.config, hidden, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(hidden, position_ids)
        # Grouped prefill avoids gathering expert banks per prompt token.
        # Single-token dispatch uses the prebound fixed-shape decode kernel.
        decode = hidden.size(1) == 1 and is_dispatch_cache(cache) and not self.training and not torch.is_grad_enabled()
        with decode_experts(self.config) if decode else nullcontext():
            for layer in self.layers:
                hidden = layer(hidden, attention_mask=mask, position_ids=position_ids, cache=cache,
                               use_cache=use_cache, position_embeddings=rotary, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Qwen3MoeForCausalLM(RoutedCausalLMForward, Qwen3MoeModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    @property
    def text_traits(self):
        device_decode = (self.config.sliding_window is None and not self.config.output_router_logits
                and self.config.experts_plan.capture_safe_decode
                and all(getattr(layer.mlp.experts, "supports_device_routing", False)
                        for layer in self.model.layers if hasattr(layer.mlp, "experts")))
        return TextTraits(paged_prompt_chunks=True, device_paged_decode=device_decode)

    def __init__(self, config):
        super().__init__(config)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.model = Qwen3MoeModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Qwen3MoeForSequenceClassification(GenericForSequenceClassification, Qwen3MoeModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen3MoeModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen3MoeForTokenClassification(GenericForTokenClassification, Qwen3MoeModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen3MoeModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class Qwen3MoeForQuestionAnswering(GenericForQuestionAnswering, Qwen3MoeModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.transformer = Qwen3MoeModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ["Qwen3MoeModel", "Qwen3MoeModelBase", "Qwen3MoeForCausalLM",
           "Qwen3MoeForSequenceClassification", "Qwen3MoeForTokenClassification", "Qwen3MoeForQuestionAnswering"]
