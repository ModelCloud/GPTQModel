# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Japanese GPT-NeoX decoder with bias-free projections and final attention bias."""
import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.model_nodes import inherit_module_node
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
from ..native.gpt_neox.modeling_gpt_neox import (
    GPTNeoXAttn,
    GPTNeoXLayer,
    GPTNeoXMLP,
    GPTNeoXModel,
    GPTNeoXModelBase,
    GPTNeoXRotaryEmbedding,
)
from ..native.llama.modeling_llama import LlamaForCausalLM
from ..runtime import GenerationMixin, GradientCheckpointingLayer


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
        kwargs.setdefault("rotary_pct", 1.0)
        self.intermediate_size = self.hidden_size * self.intermediate_multiple_size
        super().__post_init__(**kwargs)


class JapaneseAttn(GPTNeoXAttn):
    def __init__(self, config, index):
        super().__init__(config, index)
        self.out_bias = None
        if index == config.layers_hidden - 1:
            self.out_bias = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, *args, **kwargs):
        output, weights = super().forward(*args, **kwargs)
        if self.out_bias is not None:
            output = output + self.out_bias
        return output, weights


class JapaneseMLP(nn.Module):
    forward = GPTNeoXMLP.forward

    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]


class GPTNeoXJapaneseLayer(GradientCheckpointingLayer):
    forward = GPTNeoXLayer.forward

    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = JapaneseAttn(config, index)
        self.mlp = JapaneseMLP(config)
        self.use_parallel_residual = False
        self.post_attn_dropout = nn.Dropout(config.hidden_dropout)
        self.post_mlp_dropout = nn.Dropout(config.hidden_dropout)


class GPTNeoXJapaneseModel(GPTNeoXModelBase):
    config_class = GPTNeoXJapaneseConfig
    base_model_prefix = "gpt_neox_japanese"
    no_split_modules = ["GPTNeoXJapaneseLayer"]
    _can_record_outputs = {"hidden_states": GPTNeoXJapaneseLayer, "attentions": JapaneseAttn}
    forward = GPTNeoXModel.forward
    get_input_embeddings = GPTNeoXModel.get_input_embeddings
    set_input_embeddings = GPTNeoXModel.set_input_embeddings

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.emb_dropout = nn.Identity()
        self.layers = nn.ModuleList(GPTNeoXJapaneseLayer(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = GPTNeoXRotaryEmbedding(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class GPTNeoXJapaneseForCausalLM(GPTNeoXModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = GPTNeoXJapaneseConfig
    base_model_prefix = "gpt_neox_japanese"
    no_split_modules = GPTNeoXJapaneseModel.no_split_modules
    _can_record_outputs = GPTNeoXJapaneseModel._can_record_outputs
    _tied_weights_keys = {"embed_out.weight": "gpt_neox_japanese.token_embedding.weight"}
    forward = LlamaForCausalLM.forward

    def __init__(self, config):
        super().__init__(config)
        self.gpt_neox_japanese = GPTNeoXJapaneseModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @property
    def model(self):
        return self.gpt_neox_japanese

    @property
    def lm_head(self):
        return self.embed_out

    def set_output_embeddings(self, new_embeddings):
        self.embed_out = inherit_module_node(self.embed_out, new_embeddings)
