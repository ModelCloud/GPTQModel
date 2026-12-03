# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Japanese GPT-NeoX decoder with bias-free projections and final attention bias."""
import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer

from ..native.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
from ..native.gpt_neox.modeling_gpt_neox import (
    GPTNeoXAttention,
    GPTNeoXLayer,
    GPTNeoXMLP,
    GPTNeoXModel,
    GPTNeoXPreTrainedModel,
    GPTNeoXRotaryEmbedding,
)
from ..native.llama.modeling_llama import LlamaForCausalLM


class GPTNeoXJapaneseConfig(GPTNeoXConfig):
    model_type = "gpt_neox_japanese"
    vocab_size: int = 32000
    hidden_size: int = 2560
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    intermediate_multiple_size: int = 4
    attention_dropout: float = 0.1
    bos_token_id: int = 31996
    eos_token_id: int = 31999
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    use_parallel_residual: bool = False

    def __post_init__(self, **kwargs):
        kwargs.setdefault("partial_rotary_factor", 1.0)
        self.intermediate_size = self.hidden_size * self.intermediate_multiple_size
        super().__post_init__(**kwargs)


class JapaneseAttention(GPTNeoXAttention):
    def __init__(self, config, index):
        super().__init__(config, index)
        if index == config.num_hidden_layers - 1:
            self.dense_bias = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, *args, **kwargs):
        output, weights = super().forward(*args, **kwargs)
        if hasattr(self, "dense_bias"):
            output = output + self.dense_bias
        return output, weights


class JapaneseMLP(nn.Module):
    forward = GPTNeoXMLP.forward

    def __init__(self, config):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dense_4h_to_h = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]


class GPTNeoXJapaneseLayer(GradientCheckpointingLayer):
    forward = GPTNeoXLayer.forward

    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = JapaneseAttention(config, index)
        self.mlp = JapaneseMLP(config)
        self.use_parallel_residual = False
        self.post_attention_dropout = nn.Dropout(config.hidden_dropout)
        self.post_mlp_dropout = nn.Dropout(config.hidden_dropout)


class GPTNeoXJapaneseModel(GPTNeoXPreTrainedModel):
    config_class = GPTNeoXJapaneseConfig
    base_model_prefix = "gpt_neox_japanese"
    _no_split_modules = ["GPTNeoXJapaneseLayer"]
    _can_record_outputs = {"hidden_states": GPTNeoXJapaneseLayer, "attentions": JapaneseAttention}
    forward = GPTNeoXModel.forward
    get_input_embeddings = GPTNeoXModel.get_input_embeddings
    set_input_embeddings = GPTNeoXModel.set_input_embeddings

    def __init__(self, config):
        super().__init__(config)
        self.embed_in = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_dropout = nn.Identity()
        self.layers = nn.ModuleList(GPTNeoXJapaneseLayer(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = GPTNeoXRotaryEmbedding(config)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class GPTNeoXJapaneseForCausalLM(GPTNeoXPreTrainedModel, GenerationMixin):
    config_class = GPTNeoXJapaneseConfig
    base_model_prefix = "gpt_neox_japanese"
    _no_split_modules = GPTNeoXJapaneseModel._no_split_modules
    _can_record_outputs = GPTNeoXJapaneseModel._can_record_outputs
    _tied_weights_keys = {"embed_out.weight": "gpt_neox_japanese.embed_in.weight"}
    forward = LlamaForCausalLM.forward

    def __init__(self, config):
        super().__init__(config)
        self.gpt_neox_japanese = GPTNeoXJapaneseModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @property
    def model(self):
        return self.gpt_neox_japanese

    @property
    def lm_head(self):
        return self.embed_out
