# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JAIS 2 decoder with affine layer normalization and a squared-ReLU MLP."""
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaModelBase,
    LlamaRotaryEmbedding,
)
from ..runtime import GenerationMixin, GradientCheckpointingLayer
from ..runtime.parallel_plan import ParallelPlan


class Jais2Config(LlamaConfig):
    model_type = "jais2"
    hidden_size: int = 3328
    num_attention_heads: int = 26
    num_hidden_layers: int = 32
    intermediate_size: int = 26624
    vocab_size: int = 150272
    hidden_act: str = "relu2"
    layer_norm_eps: float = 1e-5
    max_position_embeddings: int = 8192
    bos_token_id: int = 0
    eos_token_id: int = 150024
    mlp_bias: bool = True
    attention_bias: bool = True
    base_model_tp_plan = {k: v for k, v in LlamaConfig.base_model_tp_plan.items() if "gate" not in k}


class Jais2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down(self.act(self.up(hidden_states)))


class Jais2DecoderLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = LlamaAttn(config, layer_idx)
        self.mlp = Jais2MLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)


class Jais2Model(LlamaModelBase):
    config_class = Jais2Config
    no_split_modules = ["Jais2DecoderLayer"]
    _can_record_outputs = {"hidden_states": Jais2DecoderLayer, "attentions": LlamaAttn}
    forward = LlamaModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Jais2DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class Jais2ForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head()
    config_class = Jais2Config
    no_split_modules = Jais2Model.no_split_modules
    _can_record_outputs = Jais2Model._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.model = Jais2Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
