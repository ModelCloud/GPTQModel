# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..configuration import ModelingConfig
from ..native.roberta.modeling_roberta import RobertaEncoder, RobertaModelBase
from ..runtime import BaseModelOutput, capture_outputs, create_bidirectional_mask, merge_with_config_defaults
from .checkpoint import checkpoint_key


class DistilBertConfig(ModelingConfig):
    model_type = "distilbert"
    attribute_map = {
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "hidden_size": "dim",
        "intermediate_size": "hidden_dim",
        "hidden_act": "activation",
        "hidden_dropout_prob": "dropout",
        "attention_probs_dropout_prob": "attention_dropout",
    }
    vocab_size: int = 30522
    dim: int = 768
    hidden_dim: int = 3072
    n_layers: int = 6
    n_heads: int = 12
    activation: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.1
    max_position_embeddings: int = 512
    sinusoidal_pos_embds: bool = False
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0
    is_decoder: bool = False
    add_cross_attention: bool = False


class DistilBertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, inputs_embeds):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("DistilBERT requires exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        positions = torch.arange(x.size(1), device=x.device)
        return self.dropout(self.LayerNorm(x + self.position_embeddings(positions)))


class DistilBertModel(RobertaModelBase):
    config_class = DistilBertConfig
    base_model_prefix = "distilbert"

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("DistilBERT requires a bidirectional encoder without cross-attention")
        if config.hidden_size % config.attn_heads:
            raise ValueError("DistilBERT width must be divisible by the number of heads")
        self.embeddings = DistilBertEmbeddings(config)
        self.transformer = RobertaEncoder(config)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, output_attentions=None,
                output_hidden_states=None, **kwargs):
        x = self.embeddings(input_ids, inputs_embeds)
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        encoded = self.transformer(x, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=encoded.last_hidden_state)
