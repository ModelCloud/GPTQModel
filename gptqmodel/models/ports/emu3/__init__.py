# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive decoder for the individually released Emu3 discrete-token checkpoints."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)


class Emu3TextConfig(LlamaConfig):
    model_type = "emu3_text_model"
    default_theta = 1_000_000.0
    vocab_size: int = 184622
    intermediate_size: int = 14336
    num_key_value_heads: int = 8
    max_position_embeddings: int = 9216
    rms_norm_eps: float = 1e-5
    attention_dropout: float = 0.1
    pad_token_id: int = 151643
    bos_token_id: int = 151849
    eos_token_id: int = 151850

    def __post_init__(self, **kwargs):
        if ("vq_config" in kwargs or "text_config" in kwargs or kwargs.get("model_type") == "emu3"
                or "Emu3ForConditionalGeneration" in (self.architectures or ())):
            raise ValueError("The Emu3 decoder requires a standalone discrete-token checkpoint.")
        super().__post_init__(**kwargs)


class Emu3DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, hidden_states, **kwargs):
        delta, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        hidden_states = hidden_states + self.dropout(delta)
        return hidden_states + self.dropout(self.mlp(self.post_attn_layernorm(hidden_states)))


class Emu3TextModel(LlamaModel):
    config_class = Emu3TextConfig
    no_split_modules = ["Emu3DecoderLayer"]

    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Emu3DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()


class Emu3ForCausalLM(LlamaForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Emu3TextConfig
    no_split_modules = Emu3TextModel.no_split_modules

    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.model = Emu3TextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
