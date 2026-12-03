# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone autoregressive decoder checkpoints in the BART architecture family."""
import math

import torch
from torch import nn
from transformers import GenerationMixin
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..native.bart.modeling_bart import BartAttention, BartDecoderLayer, BartPreTrainedModel, BartScaledWordEmbedding
from ..xglm import XGLMDecoderLayer
from .configuration import (
    BigBirdPegasusConfig,
    BlenderbotConfig,
    BlenderbotSmallConfig,
    MarianConfig,
    MBartConfig,
    MvpConfig,
    PegasusConfig,
    PLBartConfig,
    TrOCRConfig,
)


_PRE_NORM = {"bigbird_pegasus", "blenderbot", "mbart", "pegasus"}
_FINAL_NORM = {"blenderbot", "mbart", "pegasus"}
_EMBED_NORM = {"mbart", "mvp", "plbart", "blenderbot-small", "bigbird_pegasus"}
_OFFSET_TWO = {"mbart", "mvp", "plbart", "trocr"}


class _SinusoidalTable(nn.Embedding):
    def reset_parameters(self):
        positions = torch.arange(self.num_embeddings, device=self.weight.device, dtype=torch.float32)
        dims = torch.arange(0, self.embedding_dim, 2, device=self.weight.device, dtype=torch.float32)
        phase = positions[:, None] * (10000 ** (-dims / self.embedding_dim))
        table = torch.cat([phase.sin(), phase[:, :self.embedding_dim // 2].cos()], -1)
        with torch.no_grad():
            self.weight.copy_(table)
        self.weight.requires_grad_(False)


class _TokenPositions(nn.Module):
    """Fairseq sinusoidal positions used by TrOCR checkpoints with fixed embeddings."""

    def __init__(self, width, padding_idx):
        super().__init__()
        self.width = width
        self.padding_idx = padding_idx

    def forward(self, ids, cache_length):
        mask = ids.ne(self.padding_idx)
        indices = (mask.cumsum(dim=1) + cache_length) * mask
        half = self.width // 2
        freqs = torch.arange(half, device=ids.device, dtype=torch.float32)
        phases = (indices + self.padding_idx).unsqueeze(-1) * (-math.log(10000) * freqs / (half - 1)).exp()
        result = torch.cat([phases.sin(), phases.cos()], -1) * mask.unsqueeze(-1)
        return nn.functional.pad(result, (0, self.width % 2))


class _Decoder(BartPreTrainedModel):
    _can_record_outputs = {
        "hidden_states": [BartDecoderLayer, XGLMDecoderLayer],
        "attentions": OutputRecorder(BartAttention, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(BartAttention, index=1, layer_name="encoder_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        kind = config.model_type
        width = config.d_model
        vocab = getattr(config, "decoder_vocab_size", None) or config.vocab_size
        self.embed_tokens = BartScaledWordEmbedding(vocab, width, config.pad_token_id,
                                                     math.sqrt(width) if config.scale_embedding else 1)
        self.position_offset = 2 if kind in _OFFSET_TWO else 0
        positions = config.max_position_embeddings + self.position_offset
        if kind in {"pegasus", "marian"}:
            self.embed_positions = _SinusoidalTable(positions, width)
        elif kind == "trocr" and not config.use_learned_position_embeddings:
            self.embed_positions = _TokenPositions(width, config.pad_token_id)
        else:
            self.embed_positions = nn.Embedding(positions, width)
        if kind in _EMBED_NORM or (kind == "trocr" and config.layernorm_embedding):
            self.layernorm_embedding = nn.LayerNorm(width)
        if kind in _FINAL_NORM:
            self.layer_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList()
        for idx in range(config.decoder_layers):
            if kind in _PRE_NORM:
                layer = XGLMDecoderLayer(config, idx, ffn_dim=config.decoder_ffn_dim, cross_attention=True,
                                         bias=getattr(config, "use_bias", True))
            else:
                layer = BartDecoderLayer(config, idx)
            cross_width = getattr(config, "cross_attention_hidden_size", None)
            if cross_width is not None and cross_width != width:
                layer.encoder_attn.k_proj = nn.Linear(cross_width, width)
                layer.encoder_attn.v_proj = nn.Linear(cross_width, width)
            self.layers.append(layer)
        self.gradient_checkpointing = False
        self.dropout = nn.Dropout(config.dropout)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, _SinusoidalTable):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))
        seen = cache.get_seq_length() if cache is not None else 0
        if isinstance(self.embed_positions, _TokenPositions):
            if input_ids is None:
                raise ValueError("TrOCR fixed positions require input_ids")
            positions = self.embed_positions(input_ids, seen).to(x.dtype)
        else:
            indices = torch.arange(x.size(1), device=x.device) + seen + self.position_offset
            positions = self.embed_positions(indices)
        kind = self.config.model_type
        if kind == "blenderbot-small":
            x = self.layernorm_embedding(x)
        x = x + positions
        if hasattr(self, "layernorm_embedding") and kind not in {"blenderbot-small", "bigbird_pegasus"}:
            x = self.layernorm_embedding(x)
        x = self.dropout(x)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache)
        cross_mask = create_bidirectional_mask(config=self.config, inputs_embeds=x, attention_mask=encoder_attention_mask,
                                               encoder_hidden_states=encoder_hidden_states)
        for layer in self.layers:
            if self.training and self.config.decoder_layerdrop and torch.rand((), device=x.device) < self.config.decoder_layerdrop:
                continue
            x = layer(x, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                      encoder_attention_mask=cross_mask, cache=cache, **kwargs)
        if kind == "bigbird_pegasus":
            x = self.layernorm_embedding(x)
        if hasattr(self, "layer_norm"):
            x = self.layer_norm(x)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=x, cache=cache)


class DecoderForCausalLM(BartPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}
    _no_split_modules = ["BartDecoderLayer", "XGLMDecoderLayer"]
    head_name = "lm_head"

    def __init__(self, config):
        config.is_decoder = True
        config.is_encoder_decoder = False
        super().__init__(config)
        self.model = nn.Module()
        self.model.decoder = _Decoder(config)
        vocab = self.model.decoder.embed_tokens.num_embeddings
        setattr(self, self.head_name, nn.Linear(config.d_model, vocab, bias=False))
        self.post_init()

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.model.decoder.embed_tokens = value

    def get_output_embeddings(self):
        return getattr(self, self.head_name)

    def set_output_embeddings(self, value):
        setattr(self, self.head_name, value)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, use_cache=None, labels=None, logits_to_keep=0, **kwargs):
        result = self.model.decoder(input_ids=input_ids, attention_mask=attention_mask,
                                    encoder_hidden_states=encoder_hidden_states, encoder_attention_mask=encoder_attention_mask,
                                    cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.get_output_embeddings()(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, cache=result.cache,
                                                 hidden_states=result.hidden_states, attentions=result.attentions,
                                                 cross_attentions=result.cross_attentions)


class BigBirdPegasusForCausalLM(DecoderForCausalLM):
    _tied_weights_keys = None
    config_class = BigBirdPegasusConfig


class BlenderbotForCausalLM(DecoderForCausalLM):
    config_class = BlenderbotConfig


class BlenderbotSmallForCausalLM(DecoderForCausalLM):
    config_class = BlenderbotSmallConfig


class MarianForCausalLM(DecoderForCausalLM):
    config_class = MarianConfig


class MBartForCausalLM(DecoderForCausalLM):
    config_class = MBartConfig


class MvpForCausalLM(DecoderForCausalLM):
    config_class = MvpConfig


class PegasusForCausalLM(DecoderForCausalLM):
    config_class = PegasusConfig


class PLBartForCausalLM(DecoderForCausalLM):
    config_class = PLBartConfig


class TrOCRForCausalLM(DecoderForCausalLM):
    config_class = TrOCRConfig
    head_name = "output_projection"
    _tied_weights_keys = {"output_projection.weight": "model.decoder.embed_tokens.weight"}
