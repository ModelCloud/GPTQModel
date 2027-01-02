# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original OpenAI GPT decoder using post-residual layer normalization."""
from torch import nn

from gptqmodel.capabilities import FEATURE, FLASH
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..absolute_decoder import AbsoluteDecoder
from ..native.gpt2.configuration_gpt2 import GPT2Config
from ..native.gpt2.modeling_gpt2 import GPT2MLP, GPT2Attn, GPT2LMHeadModel, GPT2ModelBase
from ..runtime import GenerationMixin, GenericForSequenceClassification, GradientCheckpointingLayer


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
        self.self_attn = GPT2Attn(config, layer_idx=index)
        self.mlp = GPT2MLP(config.hidden_size * 4, config)
        if config.afn == "gelu":
            self.mlp.act = ACT2FN["gelu_new"]
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        x = self.input_layernorm(hidden_states + delta)
        return self.post_attn_layernorm(x + self.mlp(x))


class OpenAIGPTModel(AbsoluteDecoder, GPT2ModelBase):
    config_class = OpenAIGPTConfig
    no_split_modules = ["OpenAIGPTBlock"]
    _can_record_outputs = {"hidden_states": OpenAIGPTBlock, "attentions": GPT2Attn}
    # The reference OpenAI GPT decoder computes attention internally and
    # rejects SDPA and Flash Attention backends.
    attn_features = GPT2ModelBase.attn_features - {FEATURE.ATTN_SDPA} - FLASH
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
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = OpenAIGPTConfig
    no_split_modules = OpenAIGPTModel.no_split_modules
    _can_record_outputs = OpenAIGPTModel._can_record_outputs
    attn_features = GPT2ModelBase.attn_features - {FEATURE.ATTN_SDPA} - FLASH
    _tied_weights_keys = {"lm_head.weight": "transformer.tokens_embed.weight"}
    forward = GPT2LMHeadModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.transformer = OpenAIGPTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class OpenAIGPTForSequenceClassification(GenericForSequenceClassification, GPT2ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = OpenAIGPTConfig
    base_model_class = OpenAIGPTModel
    base_model_prefix = "transformer"
    no_split_modules = OpenAIGPTModel.no_split_modules
    _can_record_outputs = OpenAIGPTModel._can_record_outputs
    attn_features = OpenAIGPTModel.attn_features
