# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for OLMo checkpoints."""

from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa
from ...rotary import RotaryEmbedding
from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward, PreNormDecoderForward
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from .configuration_olmo import OlmoConfig


class OlmoLayerNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, hidden_size):
        super().__init__()
        self.normalized_shape = (hidden_size,)

    def forward(self, hidden_states):
        return F.layer_norm(hidden_states.float(), self.normalized_shape).to(hidden_states.dtype)


class OlmoMLP(DenseDecoderMLP):
    pass


class OlmoRotaryEmbedding(RotaryEmbedding):
    pass


class OlmoAttn(DenseGqaAttn):

    @lpcd_gqa(clip_qkv=True)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            bound = self.config.clip_qkv
            if bound is not None:
                projected = projected.clamp(min=-bound, max=bound)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = apply_rotary_pos_emb(project(self.q), project(self.k), *position_embeddings)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class OlmoDecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = OlmoAttn(config, layer_idx)
        self.mlp = OlmoMLP(config)
        self.input_layernorm = OlmoLayerNorm(self.hidden_size)
        self.post_attn_layernorm = OlmoLayerNorm(self.hidden_size)


class OlmoModelBase(NativeModelBase):
    config_class = OlmoConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["OlmoDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": OlmoDecoderLayer, "attentions": OlmoAttn}


class OlmoModel(DenseDecoderForward, OlmoModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(OlmoDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = OlmoLayerNorm(config.hidden_size)
        self.rotary_emb = OlmoRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class OlmoForCausalLM(IndexedCausalLMForward, OlmoModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = OlmoModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class OlmoForSequenceClassification(GenericForSequenceClassification, OlmoModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        OlmoModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = OlmoModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = ["OlmoForCausalLM", "OlmoForSequenceClassification", "OlmoModel", "OlmoModelBase"]
