# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original OpenAI GPT decoder using post-residual layer normalization."""
from torch import nn

from gptqmodel_torch.activations import ACT2FN

from ..absolute_decoder import AbsoluteDecoder
from ..native.gpt2.configuration_gpt2 import GPT2Config
from ..native.gpt2.modeling_gpt2 import GPT2MLP, GPT2Attention, GPT2LMHeadModel, GPT2ModelBase
from ..runtime import GenerationMixin, GradientCheckpointingLayer


class OpenAIGPTConfig(GPT2Config):
    model_type = "openai-gpt"
    vocab_size: int = 40478
    n_positions: int = 512
    afn: str = "gelu"
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    attribute_map = {**GPT2Config._checkpoint_aliases, "activation_function": "afn"}


class OpenAIGPTBlock(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = GPT2Attention(config, layer_idx=index)
        self.mlp = GPT2MLP(config.hidden_size * 4, config)
        if config.afn == "gelu":
            self.mlp.act = ACT2FN["gelu_new"]
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        x = self.input_layernorm(hidden_states + delta)
        return self.post_attention_layernorm(x + self.mlp(x))


class OpenAIGPTModel(AbsoluteDecoder, GPT2ModelBase):
    config_class = OpenAIGPTConfig
    _no_split_modules = ["OpenAIGPTBlock"]
    _can_record_outputs = {"hidden_states": OpenAIGPTBlock, "attentions": GPT2Attention}
    # The reference OpenAI GPT decoder computes attention internally and
    # rejects SDPA and Flash Attention backends.
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_attention_backend = False
    embed_scale = 1.0

    def __init__(self, config):
        super().__init__(config)
        self.tokens_embed = nn.Embedding(config.vocab, config.hidden_size)
        self.positions_embed = nn.Embedding(config.n_positions, config.hidden_size)
        self.h = nn.ModuleList(OpenAIGPTBlock(config, i) for i in range(config.layers_hidden))
        self.dropout = nn.Dropout(config.embd_pdrop)
        self.layernorm = nn.Identity()
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.tokens_embed

    def position_embedding(self, ids):
        return self.positions_embed(ids)


class OpenAIGPTLMHeadModel(GPT2ModelBase, GenerationMixin):
    config_class = OpenAIGPTConfig
    _no_split_modules = OpenAIGPTModel._no_split_modules
    _can_record_outputs = OpenAIGPTModel._can_record_outputs
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_attention_backend = False
    _tied_weights_keys = {"lm_head.weight": "transformer.tokens_embed.weight"}
    forward = GPT2LMHeadModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.transformer = OpenAIGPTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
