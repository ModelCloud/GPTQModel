# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ProphetNet's causal decoder with content and future-token prediction streams."""
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.prophetnet_config import RelativePositionConfig
from gptqmodel_torch.prophetnet_layers import ProphetNetDecoder, ProphetNetLayer, decode_streams
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin
from ..native.auto import NativeModelBase
from ..runtime import (
    Cache,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
)


class ProphetNetConfig(GroupedConfigMixin, ModelingConfig):
    config_groups = {"relative_position": RelativePositionConfig}
    model_type = "prophetnet"
    attribute_map = {"num_attention_heads": "num_decoder_attention_heads", "num_hidden_layers": "num_decoder_layers"}
    vocab_size: int = 30522
    hidden_size: int = 1024
    num_decoder_layers: int = 12
    num_decoder_attention_heads: int = 16
    decoder_ffn_dim: int = 4096
    activation_function: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.1
    max_position_embeddings: int = 512
    ngram: int = 2
    num_buckets: int = 32
    relative_max_distance: int = 128
    init_std: float = 0.02
    eps: float = 0.0
    disable_ngram_loss: bool = False
    use_cache: bool = True
    is_decoder: bool = False
    is_encoder_decoder: bool = True
    add_cross_attention: bool = True
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    decoder_start_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int | list[int] = 2


@dataclass
class ProphetNetDecoderLMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    logits_ngram: torch.Tensor | None = None
    cache: Cache | None = None
    hidden_states: tuple | None = None
    hidden_states_ngram: tuple | None = None
    attentions: tuple | None = None
    ngram_attentions: tuple | None = None
    cross_attentions: tuple | None = None


class ProphetNetDecoderLayer(ProphetNetLayer, GradientCheckpointingLayer):
    pass


class ProphetNetForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = ProphetNetConfig
    base_model_prefix = "prophetnet"
    no_split_modules = ["ProphetNetDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "prophetnet.token_embedding.weight",
                          "prophetnet.decoder.token_embedding.weight": "prophetnet.token_embedding.weight"}

    def __init__(self, config):
        config.is_encoder_decoder = False
        config.is_decoder = True
        super().__init__(config)
        self.prophetnet = nn.Module()
        self.prophetnet.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        tokens = self.prophetnet.token_embedding if config.tie_word_embeddings else nn.Embedding(
            config.vocab, config.hidden_size, config.pad_token_id
        )
        self.prophetnet.decoder = ProphetNetDecoder(config, tokens, ProphetNetDecoderLayer)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.prophetnet.decoder.token_embedding

    def set_input_embeddings(self, value):
        if self.config.tie_word_embeddings:
            self.prophetnet.token_embedding = value
        self.prophetnet.decoder.token_embedding = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if encoder_hidden_states is not None:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        return ProphetNetDecoderLMOutput(**decode_streams(
            self.config, self.prophetnet.decoder, self.lm_head, inputs_embeds, cache=cache, labels=labels,
            attention_mask=attention_mask, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask, output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        ))
