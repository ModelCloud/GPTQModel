# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed ProphetNet generation with native future-token streams."""

from functools import partial
from types import SimpleNamespace

from torch import nn

from .bart import _SelfCache, _SourceDecoder
from .checkpoint import rename_checkpoint_keys
from .encoder_decoder import _CrossAttentionCache, _EncoderDecoderCache
from .llama import _positive_int, packed_group_size, packed_linear
from .prophetnet_layers import ProphetNetDecoder, ProphetNetLayer, decode_streams


class _Output(dict):
    def __init__(self, values):
        super().__init__((k, v) for k, v in values.items() if v is not None)
        self.__dict__.update(values)

    def to_tuple(self):
        return tuple(self.values())

    def __getitem__(self, key):
        return self.to_tuple()[key] if isinstance(key, (int, slice)) else super().__getitem__(key)

    @property
    def past_key_values(self):
        return self.cache


class StandaloneProphetNet(_SourceDecoder):
    family = "prophetnet"
    tied_embedding_key = "prophetnet.word_embeddings.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("architectures") != ["ProphetNetForCausalLM"]:
            raise ValueError("Expected ProphetNetForCausalLM")
        self.config = {
            "hidden_size": 1024,
            "num_decoder_layers": 12,
            "num_decoder_attention_heads": 16,
            "vocab_size": 30522,
            "decoder_ffn_dim": 4096,
            "max_position_embeddings": 512,
            "ngram": 2,
            "num_buckets": 32,
            "relative_max_distance": 128,
            "pad_token_id": 0,
            "use_cache": True,
            "dropout": 0.1,
            "activation_dropout": 0.1,
            "attention_dropout": 0.1,
            "activation_function": "gelu",
            "add_cross_attention": True,
            "tie_word_embeddings": True,
            "output_attentions": False,
            "output_hidden_states": False,
            "eps": 0.0,
            "disable_ngram_loss": False,
            **config,
        }
        cfg = self.settings = SimpleNamespace(**self.config)
        for name in (
            "hidden_size",
            "num_decoder_layers",
            "num_decoder_attention_heads",
            "decoder_ffn_dim",
            "max_position_embeddings",
            "vocab_size",
            "ngram",
            "num_buckets",
        ):
            _positive_int(self.config[name], name)
        if (
            cfg.hidden_size % cfg.num_decoder_attention_heads
            or cfg.num_buckets < 2
            or cfg.relative_max_distance <= cfg.num_buckets // 2
        ):
            raise ValueError("Invalid ProphetNet attention dimensions or relative-position buckets")
        self.supports_source = cfg.add_cross_attention
        self.tied_weights = cfg.tie_word_embeddings
        self.layer_windows = (None,) * cfg.num_decoder_layers
        self.prophetnet = nn.Module()
        self.prophetnet.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        linear = partial(packed_linear, self.config, group_size=packed_group_size(self.config), bias=True)
        # Canonical tied checkpoints serialize only the outer embedding table.
        tokens = None if self.tied_weights else nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.prophetnet.decoder = ProphetNetDecoder(cfg, tokens, partial(ProphetNetLayer, linear=linear))
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.tie_weights()
        self.eval()

    @property
    def decoder(self):
        return self.prophetnet.decoder

    def tie_weights(self):
        if self.tied_weights:
            self.lm_head.weight = self.prophetnet.word_embeddings.weight

    def normalize_checkpoint_index(self, index):
        if not self.tied_weights:
            return index
        return rename_checkpoint_keys(
            index,
            lambda key: "prophetnet.word_embeddings.weight"
            if key == "prophetnet.decoder.word_embeddings.weight"
            else key,
            "ProphetNet",
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        use_cache=None,
        *,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            tokens = self.prophetnet.word_embeddings if self.tied_weights else self.decoder.word_embeddings
            inputs_embeds = tokens(input_ids)
        if encoder_hidden_states is not None and not self.supports_source:
            raise ValueError("This ProphetNet checkpoint does not have cross attention")
        if cache is None and (self.settings.use_cache if use_cache is None else use_cache):
            cache = _SelfCache(self.layer_windows)
        if cache is not None and encoder_hidden_states is not None and not hasattr(cache, "cross_attention_cache"):
            cache = _EncoderDecoderCache(cache, _CrossAttentionCache())
        return _Output(
            decode_streams(
                self.settings,
                self.decoder,
                self.lm_head,
                inputs_embeds,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                cache=cache,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )
        )

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        # Future streams establish relative bias across the complete initial prefix.
        dispatch.full_prefill = True
        dispatch.model_masks = True
        return dispatch
