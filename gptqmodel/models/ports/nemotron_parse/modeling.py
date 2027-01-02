# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Document parsing with a RADIO image encoder and pre-normalized text decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.configuration_bart import BartConfig
from ..native.bart.modeling_bart import BartAttn, BartScaledWordEmbedding
from ..native.radio.configuration_radio import RadioConfig
from ..native.radio.modeling_radio import RadioMLP, RadioPatchEmbeddings
from ..runtime import (
    BaseModelOutput,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    Seq2SeqLMOutput,
    create_causal_mask,
)


class NemotronParseConfig(BartConfig):
    model_type = "nemotron_parse"

    def __init__(self, **kwargs):
        kwargs.setdefault("decoder_layers", 10)
        kwargs.setdefault("vocab_size", 72256)
        kwargs.setdefault("forced_eos_token_id", None)
        super().__init__(**kwargs)

    def __post_init__(self, **kwargs):
        decoder = kwargs.pop("decoder", {})
        if decoder:
            self.vocab_size = decoder["vocab_size"]
            self.d_model = decoder["d_model"]
            self.decoder_layers = decoder["decoder_layers"]
            self.decoder_attention_heads = decoder["decoder_attention_heads"]
            self.decoder_ffn_dim = decoder["decoder_ffn_dim"]
        self.encoder_layers = self.decoder_layers
        self.encoder_attention_heads = self.decoder_attention_heads
        self.max_position_embeddings = kwargs.get("max_sequence_length", 9000)
        vision = kwargs.pop("vision_config", None)
        super().__post_init__(**kwargs)
        self.vision_config = RadioConfig(**(vision or {
            "hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16,
            "patch_size": 16, "max_img_size": 2048, "num_cls_tokens": 4, "num_registers": 4,
            "summary_idxs": [0, 1, 2],
        }))


class VisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.attn_heads = config.attn_heads
        self.fused_qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        packed = self.fused_qkv(x).view(*x.shape[:2], 3, self.attn_heads, -1)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(q, k, v)
        return self.out(context.transpose(1, 2).reshape_as(x))


class VisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = VisionAttn(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = RadioMLP(config)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attn_layernorm(x))


class DocumentEncoder(nn.Module):
    encoder_inputs = EncoderInputTraits("pixel_values")

    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__()
        vision = config.vision_config
        self.config = vision
        self.embeddings = RadioPatchEmbeddings(vision)
        self.layers = nn.ModuleList(VisionLayer(vision) for _ in range(vision.layers_hidden))
        self.register_buffer("summary_idxs", torch.tensor(vision.summary_idxs))
        self.register_buffer("norm_mean", torch.tensor(vision.norm_mean).view(3, 1, 1))
        self.register_buffer("norm_std", torch.tensor(vision.norm_std).view(3, 1, 1))
        width = config.d_model
        self.conv1 = nn.Conv1d(vision.hidden_size, width, 1)
        self.conv2 = nn.Conv2d(width, width, (1, 4), stride=(1, 4), bias=False)
        self.sum_proj = nn.Linear(vision.hidden_size * len(vision.summary_idxs), width)
        self.layer_norm1 = nn.LayerNorm(width, eps=vision.layer_norm_eps)
        self.layer_norm2 = nn.LayerNorm(width, eps=vision.layer_norm_eps)
        self.layer_norm3 = nn.LayerNorm(width, eps=vision.layer_norm_eps)

    def forward(self, pixel_values, **kwargs):
        p = self.config.patch_size
        h, w = pixel_values.shape[-2:]
        if h % p or w % p or w < 4 * p:
            raise ValueError("Expected complete patches and at least four columns")
        hidden = self.embeddings(pixel_values.to(self.embeddings.patch_projection.weight))
        for layer in self.layers:
            hidden = layer(hidden)
        summary = hidden.index_select(1, self.summary_idxs).flatten(1)
        summary = self.layer_norm3(self.sum_proj(summary))
        patches = hidden[:, self.config.summary_tokens:]
        patches = self.layer_norm1(self.conv1(patches.transpose(1, 2)).transpose(1, 2))
        grid = patches.transpose(1, 2).unflatten(-1, (h // p, w // p))
        rows = self.layer_norm2(self.conv2(grid).flatten(2).transpose(1, 2))
        return BaseModelOutput(last_hidden_state=torch.cat((rows, summary[:, None]), dim=1))


class DecoderMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.d_model, config.decoder_ffn_dim)
        self.down = nn.Linear(config.decoder_ffn_dim, config.d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class DecoderLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        d = config.d_model
        self.input_layernorm = nn.LayerNorm(d)
        self.cross_attn_layer_norm = nn.LayerNorm(d)
        self.post_attn_layernorm = nn.LayerNorm(d)
        self.self_attn = BartAttn(d, config.decoder_attention_heads, is_decoder=True, is_causal=True,
                                       config=config, layer_idx=index)
        self.cross_attn = BartAttn(d, config.decoder_attention_heads, is_decoder=True,
                                        config=config, layer_idx=index)
        self.mlp = DecoderMLP(config)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, cache=None, **kwargs):
        x = hidden_states
        x = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask, cache=cache)[0]
        x = x + self.cross_attn(self.cross_attn_layer_norm(x), key_value_states=encoder_hidden_states, cache=cache)[0]
        return x + self.mlp(self.post_attn_layernorm(x))


class DocumentDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.d_model, config.pad_token_id,
                                                       math.sqrt(config.d_model))
        self.layernorm_embedding = nn.LayerNorm(config.d_model)
        self.layers = nn.ModuleList(DecoderLayer(config, i) for i in range(config.decoder_layers))
        self.final_layernorm = nn.LayerNorm(config.d_model)

    def forward(self, ids, memory, attention_mask, cache):
        x = self.layernorm_embedding(self.token_embedding(ids))
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache)
        for layer in self.layers:
            x = layer(x, attention_mask=mask, encoder_hidden_states=memory, cache=cache)
        return self.final_layernorm(x)


class NemotronParseForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = NemotronParseConfig
    main_input_name = "pixel_values"
    _tied_weights_keys = {"lm_head.weight": "decoder.token_embedding.weight"}
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.encoder = DocumentEncoder(config)
        self.decoder = DocumentDecoder(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.post_init()

    def get_encoder(self):
        return self.encoder

    def get_decoder(self):
        return self.decoder

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def forward(self, pixel_values=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, use_cache=None, **kwargs):
        if decoder_input_ids is None:
            decoder_input_ids = kwargs.get("input_ids")
            decoder_attention_mask = kwargs.get("attention_mask")
        if encoder_outputs is None:
            encoder_outputs = self.encoder(pixel_values)
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))
        memory = encoder_outputs.last_hidden_state
        state = self.decoder(decoder_input_ids, memory, decoder_attention_mask, cache)
        return Seq2SeqLMOutput(logits=self.lm_head(state), cache=cache, encoder_last_hidden_state=memory)
