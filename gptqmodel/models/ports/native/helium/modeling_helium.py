# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Helium."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import Float32GainRMSNorm
from gptqmodel_torch.nn import rotate_adjacent_pairs as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import CausalMaskDecoderForward
from ..decoder_rotary import DecoderRotaryEmbedding
from ..dense_mlp import ActivatedGatedMLP
from ..gemma.modeling_gemma import GemmaAttn, GemmaDecoderLayer
from .configuration_helium import HeliumConfig


class HeliumRMSNorm(Float32GainRMSNorm):
    pass


class HeliumRotaryEmbedding(DecoderRotaryEmbedding):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    width = cos.shape[-1] // 2
    cosine = cos[..., :width].repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    sine = sin[..., :width].repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    return q * cosine + rotate_half(q) * sine, k * cosine + rotate_half(k) * sine


class HeliumAttn(nn.Module):
    rotate = staticmethod(apply_rotary_pos_emb)

    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.kv_groups = config.attn_heads // config.kv_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        query_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=False)

    forward = GemmaAttn.forward


class HeliumMLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=config.mlp_bias)
        self.config = config


class HeliumDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = HeliumAttn(config, layer_idx)
        self.mlp = HeliumMLP(config)
        self.input_layernorm = HeliumRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = HeliumRMSNorm(config.hidden_size, config.rms_norm_eps)

    forward = GemmaDecoderLayer.forward


class HeliumModelBase(NativeModelBase):
    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    config_class = HeliumConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["HeliumDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": HeliumDecoderLayer, "attentions": HeliumAttn}


class HeliumModel(CausalMaskDecoderForward, HeliumModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(HeliumDecoderLayer(config, index) for index in range(config.layers_hidden))
        self.norm = HeliumRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = HeliumRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class HeliumForCausalLM(SlicedCausalLMForward, HeliumModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = HeliumModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class HeliumForSequenceClassification(GenericForSequenceClassification, HeliumModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        HeliumModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = HeliumModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class HeliumForTokenClassification(GenericForTokenClassification, HeliumModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        HeliumModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = HeliumModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


__all__ = ["HeliumModelBase", "HeliumModel", "HeliumForCausalLM", "HeliumForSequenceClassification",
           "HeliumForTokenClassification"]
