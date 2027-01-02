# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen 3 decoder and task heads."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import expand_single_head_kv as repeat_kv  # noqa: F401 - model module export
from gptqmodel_torch.attention import qwen_eager_attn as eager_attn_forward
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa
from ...runtime import (
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import PreNormDecoderForward
from ..decoder_rotary import DecoderRotaryEmbedding
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from ..qwen2.modeling_qwen2 import Qwen2Model
from .configuration_qwen3 import Qwen3Config


class Qwen3RotaryEmbedding(DecoderRotaryEmbedding):
    pass


class Qwen3Attn(DenseGqaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.q_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)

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


class Qwen3MLP(DenseDecoderMLP):
    pass


class Qwen3RMSNorm(LlamaRMSNorm):
    pass


class Qwen3DecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attn(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = Qwen3RMSNorm(self.hidden_size, config.rms_norm_eps)


class Qwen3ModelBase(NativeModelBase):
    config_class = Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Qwen3DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": Qwen3DecoderLayer, "attentions": Qwen3Attn}


class Qwen3Model(Qwen3ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    forward = Qwen2Model.forward


class Qwen3ForCausalLM(SlicedCausalLMForward, Qwen3ModelBase, GenerationMixin):
    input_embedding_path = "model.token_embedding"
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Qwen3ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen3Model(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3ModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        Qwen3ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Qwen3Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3ModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        Qwen3ModelBase.__init__(self, config)
        self.transformer = Qwen3Model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ["Qwen3Model", "Qwen3ModelBase", "Qwen3ForCausalLM",
           "Qwen3ForSequenceClassification", "Qwen3ForTokenClassification", "Qwen3ForQuestionAnswering"]
