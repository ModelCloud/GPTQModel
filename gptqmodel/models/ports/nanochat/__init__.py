# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NanoChat with nonparametric RMS normalization and soft-capped logits."""
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.gemma2.modeling_gemma2 import Gemma2ForCausalLM
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaModelBase,
    LlamaRotaryEmbedding,
)
from ..native.qwen3.modeling_qwen3 import Qwen3Attn
from ..runtime import GradientCheckpointingLayer


class NanoChatConfig(LlamaConfig):
    model_type = "nanochat"
    vocab_size: int = 50304
    hidden_size: int = 768
    intermediate_size: int = 8192
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    hidden_act: str = "relu2"
    final_logit_softcapping: float = 15.0
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 1
    base_model_tp_plan = {}

    @property
    def layer_types(self):
        return ["full_attention"] * self.num_hidden_layers


class NanoChatMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down(self.activation(self.up(x)))


def _norm(size, config):
    return nn.RMSNorm(size, eps=config.rms_norm_eps, elementwise_affine=False)


class NanoChatDecoderLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, index):
        super().__init__()
        self.self_attn = Qwen3Attn(config, index)
        self.self_attn.q_norm = _norm(config.head_dim, config)
        self.self_attn.k_norm = _norm(config.head_dim, config)
        self.input_layernorm = _norm(config.hidden_size, config)
        self.post_attn_layernorm = _norm(config.hidden_size, config)
        self.mlp = NanoChatMLP(config)


class NanoChatRotaryEmbedding(LlamaRotaryEmbedding):
    def forward(self, x, position_ids):
        cos, sin = super().forward(x, position_ids)
        return cos, -sin


class NanoChatModel(LlamaModelBase):
    config_class = NanoChatConfig
    no_split_modules = ["NanoChatDecoderLayer"]
    _can_record_outputs = {"hidden_states": NanoChatDecoderLayer, "attentions": Qwen3Attn}

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(NanoChatDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = NanoChatRotaryEmbedding(config)
        self.norm = _norm(config.hidden_size, config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        return LlamaModel.forward(self, inputs_embeds=self.norm(x), **kwargs)


class NanoChatForCausalLM(LlamaForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = NanoChatConfig
    no_split_modules = NanoChatModel.no_split_modules
    _can_record_outputs = NanoChatModel._can_record_outputs
    forward = Gemma2ForCausalLM.forward

    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.model = NanoChatModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.post_init()
