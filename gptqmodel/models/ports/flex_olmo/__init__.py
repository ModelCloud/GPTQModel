# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FlexOlmo's independently trained experts with an OLMo 2 post-norm decoder."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.olmo2.modeling_olmo2 import Olmo2Attn, Olmo2DecoderLayer, Olmo2RMSNorm, Olmo2RotaryEmbedding
from ..native.olmoe.configuration_olmoe import OlmoeConfig
from ..native.olmoe.modeling_olmoe import (
    OlmoeForCausalLM,
    OlmoeModel,
    OlmoeModelBase,
    OlmoeSparseMoeBlock,
    OlmoeTopKRouter,
)
from ..runtime import GenerationMixin, GradientCheckpointingLayer, OutputRecorder, capture_outputs
from ..runtime.parallel_plan import ParallelPlan


class FlexOlmoConfig(OlmoeConfig):
    model_type = "flex_olmo"
    vocab_size: int = 100352
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    rms_norm_eps: float = 1e-6
    pad_token_id: int | None = 100277
    eos_token_id: int | list[int] | None = 100257
    num_experts: int = 7
    num_experts_per_tok: int = 5
    default_theta = 500000.0


class FlexOlmoDecoderLayer(GradientCheckpointingLayer):
    forward = Olmo2DecoderLayer.forward

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Olmo2Attn(config, layer_idx)
        self.mlp = OlmoeSparseMoeBlock(config)
        self.post_attn_layernorm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)


class FlexOlmoModel(OlmoeModelBase):
    config_class = FlexOlmoConfig
    no_split_modules = ["FlexOlmoDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(OlmoeTopKRouter, index=0),
        "hidden_states": FlexOlmoDecoderLayer,
        "attentions": Olmo2Attn,
    }
    forward = OlmoeModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(FlexOlmoDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Olmo2RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class FlexOlmoForCausalLM(OlmoeModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = OlmoeForCausalLM.forward
    _tied_weights_keys = OlmoeForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head()
    config_class = FlexOlmoConfig
    no_split_modules = FlexOlmoModel.no_split_modules
    _can_record_outputs = FlexOlmoModel._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.model = FlexOlmoModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.post_init()
