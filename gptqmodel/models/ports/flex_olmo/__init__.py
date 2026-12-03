# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FlexOlmo's independently trained experts with an OLMo 2 post-norm decoder."""

from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils.output_capturing import OutputRecorder

from ..native.olmo2.modeling_olmo2 import Olmo2Attention, Olmo2DecoderLayer, Olmo2RMSNorm, Olmo2RotaryEmbedding
from ..native.olmoe.configuration_olmoe import OlmoeConfig
from ..native.olmoe.modeling_olmoe import (
    OlmoeForCausalLM,
    OlmoeModel,
    OlmoePreTrainedModel,
    OlmoeSparseMoeBlock,
    OlmoeTopKRouter,
)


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
        self.self_attn = Olmo2Attention(config, layer_idx)
        self.mlp = OlmoeSparseMoeBlock(config)
        self.post_attention_layernorm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)


class FlexOlmoModel(OlmoePreTrainedModel):
    config_class = FlexOlmoConfig
    _no_split_modules = ["FlexOlmoDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(OlmoeTopKRouter, index=0),
        "hidden_states": FlexOlmoDecoderLayer,
        "attentions": Olmo2Attention,
    }
    forward = OlmoeModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(FlexOlmoDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Olmo2RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class FlexOlmoForCausalLM(OlmoePreTrainedModel, GenerationMixin):
    forward = OlmoeForCausalLM.forward
    _tied_weights_keys = OlmoeForCausalLM._tied_weights_keys
    _tp_plan = OlmoeForCausalLM._tp_plan
    _pp_plan = OlmoeForCausalLM._pp_plan
    _fsdp_plan = OlmoeForCausalLM._fsdp_plan
    config_class = FlexOlmoConfig
    _no_split_modules = FlexOlmoModel._no_split_modules
    _can_record_outputs = FlexOlmoModel._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.model = FlexOlmoModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.vocab_size = config.vocab_size
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()
