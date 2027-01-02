# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Llama checkpoints."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_masked_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv as repeat_kv
from gptqmodel_torch.attention import split_heads
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm as TorchLlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import TextTraits

from ...residual_paths import lpcd_gqa
from ...rotary import RotaryEmbedding
from ...runtime import (
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward, PreNormDecoderForward
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import ActivatedGatedMLP
from .configuration_llama import LlamaConfig


class LlamaRMSNorm(TorchLlamaRMSNorm):
    pass


class LlamaMLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=config.mlp_bias)
        self.config = config


class LlamaRotaryEmbedding(RotaryEmbedding):
    pass


class LlamaAttn(DenseGqaAttn):

    @lpcd_gqa()
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        query = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        key = split_heads(self.k(hidden_states), self.head_dim).transpose(1, 2)
        value = split_heads(self.v(hidden_states), self.head_dim).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if length == 1 and (decode := getattr(cache, "sealkv_decode", None)) is not None:
            context = decode(self, query, key, value, attention_mask, kwargs)
            if context is not None:
                return self.out(context.reshape(batch, length, -1)), None
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx, kwargs=kwargs)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class LlamaDecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttn(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(self.hidden_size, config.rms_norm_eps)


class LlamaModelBase(NativeModelBase):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["LlamaDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": LlamaDecoderLayer, "attentions": LlamaAttn}


class LlamaModel(DenseDecoderForward, LlamaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(LlamaDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class LlamaForCausalLM(IndexedCausalLMForward, LlamaModelBase, GenerationMixin):
    input_embedding_path = "model.token_embedding"
    forward_traits = TOKEN_FORWARD
    decoder_final_norm = "norm"
    parallel_attn_mlp = False
    @property
    def text_traits(self):
        rope = getattr(self.config, "rope_parameters", None) or {}
        return TextTraits(
            paged_prompt_chunks=True, device_paged_decode=True,
            scheduler_mask=(rope.get("rope_type", "default") == "default"
                            and self.config.resolved_attn in {"eager", "sdpa"}),
        )

    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = LlamaModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.transformer = LlamaModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


class LlamaForTokenClassification(GenericForTokenClassification, LlamaModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = LlamaModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


__all__ = [
    "LlamaModel", "LlamaModelBase", "LlamaForCausalLM", "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering", "LlamaForTokenClassification",
]
