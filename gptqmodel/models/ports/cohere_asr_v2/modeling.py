# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive decoder and speech conditioning for Cohere Transcribe 2."""

import torch
from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.nn import rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import shift_tokens_right
from ..rotary import RotaryEmbedding
from ..runtime import (
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    Seq2SeqLMOutput,
    create_causal_mask,
)
from ..runtime.attention import sdpa_attn_forward
from ..runtime.cache import cross_attn_is_cached
from ..runtime.loss import seq2seq_logits_and_loss
from ..runtime.outputs import SpeechEncoderOutput
from .alignment import AlignmentHead, alignment_key
from .encoder import CohereAsrV2Encoder, FeedForward, encoder_key


class CohereAsrV2DecoderConfig(ModelingConfig):
    model_type = "cohere_asr_v2_decoder"
    is_causal: bool = True
    vocab_size: int = 16384
    hidden_size: int = 1024
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 3072
    encoder_hidden_size: int = 768
    attention_bias: bool = False
    mlp_bias: bool = False
    rms_norm_eps: float = 2.44140625e-10
    rope_parameters: dict | None = None
    max_position_embeddings: int = 4096

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)


class CohereAsrV2Config(ModelingConfig):
    model_type = "cohere_asr_v2"
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    vocab_size: int = 16384
    pad_token_id: int = 2
    bos_token_id: int = 4
    eos_token_id: int = 3
    decoder_start_token_id: int = 13764

    def __init__(self, encoder_config=None, decoder_config=None, alignment_head_config=None, **kwargs):
        kwargs.setdefault("is_encoder_decoder", True)
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)
        encoder_defaults = {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 768, "num_hidden_layers": 24,
            "num_attention_heads": 8, "intermediate_size": 2304, "hidden_act": "silu", "attention_bias": False,
            "mlp_bias": True, "rms_norm_eps": 2.44140625e-10, "convolution_bias": True, "conv_kernel_size": 9,
            "subsampling_factor": 8, "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2, "num_mel_bins": 128, "attention_output_bias": True,
            "feed_forward_residual_scale": 0.5, "qk_norm": True, "subsampling_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        }
        self.encoder_config = encoder_defaults | (encoder_config or {})
        self.decoder_config = (decoder_config if isinstance(decoder_config, CohereAsrV2DecoderConfig)
                               else CohereAsrV2DecoderConfig(**(decoder_config or {})))
        alignment_defaults = {
            "word_timestamp_layer": 8, "word_boundary_layer": 18, "hidden_size": 256,
            "vocab_size": 14965, "kernel_size": 5, "word_boundary_dilations": [1, 2, 4, 8],
        }
        self.alignment_head_config = alignment_defaults | (alignment_head_config or {})
        self.vocab = self.decoder_config.vocab

    def get_text_config(self, decoder=False, encoder=False):
        return self.decoder_config


def checkpoint_key(key):
    if key.startswith("encoder."):
        return "encoder." + encoder_key(key.removeprefix("encoder."))
    prefix = "transf_decoder._decoder."
    if key.startswith(prefix):
        name = key.removeprefix(prefix)
        if name.startswith("encoder_bridge."):
            return name
        replacements = {
            "self_norm": "input_layernorm", "cross_norm": "cross_attn_layer_norm",
            "ffn_norm": "post_attn_layernorm", "self_attention": "self_attn",
            "cross_attention": "cross_attn", "ffn": "mlp", "final_norm": "final_layernorm",
            "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out", "up_proj": "up",
            "down_proj": "down", "gate_proj": "gate",
        }
        return "decoder." + ".".join(replacements.get(k, k) for k in name.removeprefix("embedding.").split("."))
    return alignment_key(key)


def rotate(x, tables):
    cos, sin = (t.unsqueeze(1) for t in tables)
    return x * cos + rotate_half(x) * sin


class DecoderAttn(nn.Module):
    def __init__(self, cfg, index, cross=False):
        super().__init__()
        self.index = index
        self.cross = cross
        self.attn_heads = cfg.attn_heads
        self.kv_heads = self.attn_heads if cross else cfg.kv_heads
        self.kv_groups = self.attn_heads // self.kv_heads
        self.head_dim = cfg.head_dim
        self.q = nn.Linear(cfg.hidden_size, self.attn_heads * self.head_dim, bias=cfg.attention_bias)
        self.k = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.out = nn.Linear(self.attn_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x, source, mask, tables, cache):
        q = self.q_norm(self.q(x).unflatten(-1, (self.attn_heads, self.head_dim))).transpose(1, 2)
        if not self.cross:
            q = rotate(q, tables)
        if self.cross and cache is not None and cache.is_updated.get(self.index, False):
            layer = cache.cross_attention_cache.layers[self.index]
            k, v = layer.keys, layer.values
        else:
            k = self.k_norm(self.k(source).unflatten(-1, (self.kv_heads, self.head_dim))).transpose(1, 2)
            v = self.v(source).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
            if not self.cross:
                k = rotate(k, tables)
            if cache is not None:
                selected = cache.cross_attention_cache if self.cross else cache.self_attention_cache
                k, v = selected.update(k, v, self.index)
                if self.cross:
                    cache.is_updated[self.index] = True
        context, _ = sdpa_attn_forward(self, q, k, v, mask, is_causal=not self.cross)
        return self.out(context.flatten(2))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.self_attn = DecoderAttn(cfg, index)
        self.cross_attn = DecoderAttn(cfg, index, cross=True)
        self.mlp = FeedForward(cfg)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.cross_attn_layer_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attn_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, hidden_states, *, memory, attention_mask, memory_mask, tables, cache=None, use_cache=False, **kwargs):
        x = hidden_states
        normalized = self.input_layernorm(x)
        x = x + self.self_attn(normalized, normalized, attention_mask, tables, cache)
        x = x + self.cross_attn(self.cross_attn_layer_norm(x), memory, memory_mask, tables, cache)
        return x + self.mlp(self.post_attn_layernorm(x))


class CohereAsrV2Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.config.resolved_attn = "sdpa"
        self.token_embedding = nn.Embedding(cfg.vocab, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, index) for index in range(cfg.layers_hidden))
        self.final_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg)

    def forward(self, ids, memory, memory_mask, mask, cache, inputs_embeds, position_ids):
        x = self.token_embedding(ids) if inputs_embeds is None else inputs_embeds
        offset = 0 if cache is None else cache.get_seq_length()
        if position_ids is None:
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        self_mask = create_causal_mask(
            config=self.config, inputs_embeds=x, attention_mask=mask,
            cache=cache.self_attention_cache if cache is not None else None,
            position_ids=position_ids,
        )
        tables = self.rotary_emb(x, position_ids)
        if memory_mask is not None:
            memory_mask = memory_mask[:, None, None, :].bool()
        for layer in self.layers:
            x = layer(x, memory=memory, attention_mask=self_mask, memory_mask=memory_mask, tables=tables, cache=cache)
        return self.final_layernorm(x)


class SpeechEncoder(CohereAsrV2Encoder):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask",))

    main_input_name = "input_features"

    def forward(self, input_features, attention_mask=None, output_hidden_states=False, **kwargs):
        outputs = super().forward(input_features, attention_mask, output_hidden_states=output_hidden_states)
        x, valid, *hidden = outputs
        return SpeechEncoderOutput(last_hidden_state=x, attention_mask=valid, hidden_states=hidden[0] if hidden else None)


class CohereAsrV2ForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = CohereAsrV2Config
    main_input_name = "input_features"
    _keys_to_ignore_on_load_unexpected = [r"^preprocessor\.featurizer\."]
    _tied_weights_keys = {"lm_head.weight": "decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        cfg = config.decoder_config
        self.encoder = SpeechEncoder(config.encoder_config)
        self.encoder_bridge = nn.Linear(cfg.encoder_hidden_size, cfg.hidden_size, bias=False)
        self.decoder = CohereAsrV2Decoder(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab, bias=False)
        self.alignment_head = AlignmentHead(config.alignment_head_config, config.encoder_config)
        self.post_init()

    def get_encoder(self):
        return self.encoder

    @torch.no_grad()
    def generate(self, inputs=None, *, return_alignment_logits=False, return_word_timestamp_logits=False, **kwargs):
        if isinstance(kwargs.get("encoder_outputs"), (tuple, list)):
            kwargs["encoder_outputs"] = SpeechEncoderOutput.from_tuple(kwargs["encoder_outputs"])
        if not (return_alignment_logits or return_word_timestamp_logits):
            return super().generate(inputs, **kwargs)
        features = kwargs.pop("input_features", inputs)
        mask = kwargs.get("attention_mask")
        encoder_outputs = kwargs.pop("encoder_outputs", None)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(features, mask, output_hidden_states=True)
        if return_alignment_logits and features is None:
            raise ValueError("input_features are required for word boundary logits")
        alignment = self.alignment_head(encoder_outputs, features if return_alignment_logits else None, mask)
        kwargs["return_dict_in_generate"] = True
        output = super().generate(features, encoder_outputs=encoder_outputs, **kwargs)
        output["alignment_logits"] = alignment
        return output

    def get_word_timestamp_logits(self, encoder_outputs):
        return self.alignment_head(encoder_outputs)

    def get_alignment_logits(self, encoder_outputs, input_features, attention_mask=None):
        return self.alignment_head(encoder_outputs, input_features, attention_mask)

    def get_decoder(self):
        return self.decoder

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None,
                use_cache=None, labels=None, *, input_ids=None, logits_to_keep=0, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = input_ids
            if labels is not None and input_ids is None:
                decoder_input_ids = shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_features, attention_mask, output_hidden_states=kwargs.get("output_hidden_states", False))
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = SpeechEncoderOutput.from_tuple(encoder_outputs)
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        memory = None
        if not cross_attn_is_cached(cache, len(self.decoder.layers)):
            memory = self.encoder_bridge(encoder_outputs.last_hidden_state)
        keep = encoder_outputs.get("attention_mask")
        if keep is None and attention_mask is not None:
            keep = attention_mask[:, ::self.encoder.factor]
        hidden = self.decoder(decoder_input_ids, memory, keep, decoder_attention_mask,
                              cache, decoder_inputs_embeds, decoder_position_ids)
        logits, loss = seq2seq_logits_and_loss(self.lm_head, hidden, labels, logits_to_keep)
        return Seq2SeqLMOutput(logits=logits, cache=cache, loss=loss,
                               encoder_last_hidden_state=encoder_outputs.last_hidden_state,
                               encoder_hidden_states=encoder_outputs.hidden_states)
