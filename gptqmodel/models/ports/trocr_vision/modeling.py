# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read image lines with the native TrOCR decoder and a dense ViT encoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import shift_tokens_right
from ..native.clip.modeling_clip import CLIPAttention, CLIPEncoder, CLIPEncoderLayer
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..seq_decoders import TrOCRForCausalLM
from .configuration import TrOCRImageTextConfig, TrOCRVisionConfig


class TrOCRPatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.grid = tuple(size // patch for size, patch in zip(self.image_size, self.patch_size, strict=True))
        self.proj = nn.Conv2d(config.channels, config.hidden_size, self.patch_size, stride=self.patch_size)
        self.class_embedding = nn.Parameter(torch.empty(1, 1, config.hidden_size))
        self.position_embedding = nn.Parameter(torch.empty(1, math.prod(self.grid) + 1, config.hidden_size))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        size = pixel_values.shape[-2:]
        if size != self.image_size and not interpolate_pos_encoding:
            raise ValueError(f"TrOCR expects images at size {self.image_size}. Received {tuple(size)}.")
        patches = self.proj(pixel_values.to(self.proj.weight.dtype))
        tokens = torch.cat((self.class_embedding.expand(patches.shape[0], -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        positions = self.position_embedding
        if size != self.image_size:
            image_positions = positions[:, 1:].transpose(1, 2).unflatten(-1, self.grid)
            image_positions = F.interpolate(image_positions, size=patches.shape[-2:], mode="bicubic", align_corners=False)
            positions = torch.cat((positions[:, :1], image_positions.flatten(2).transpose(1, 2)), dim=1)
        return self.dropout(tokens + positions)


class TrOCRVisionAttention(CLIPAttention):
    is_causal = False

    def __init__(self, config):
        super().__init__(config, qkv_bias=config.qkv_bias)


class TrOCRVisionLayer(CLIPEncoderLayer):
    attention_class = TrOCRVisionAttention

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, attention_mask, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + self.dropout(attended)
        return hidden_states + self.dropout(self.mlp(self.post_attention_layernorm(hidden_states)))


class TrOCRVisionStack(CLIPEncoder):
    layer_class = TrOCRVisionLayer


class TrOCRVisionEncoder(TypedModelBase):
    config_class = TrOCRVisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": TrOCRVisionLayer, "attentions": TrOCRVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = TrOCRPatchEmbedding(config)
        self.encoder = TrOCRVisionStack(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, TrOCRPatchEmbedding):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)
        elif isinstance(module, (nn.Linear, nn.Conv2d)):
            init.trunc_normal_(module.weight, std=self.config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, interpolate_pos_encoding=False, attention_mask=None, **kwargs):
        hidden = self.patch_embedding(pixel_values, interpolate_pos_encoding)
        mask = create_bidirectional_mask(self.config, inputs_embeds=hidden, attention_mask=attention_mask)
        encoded = self.encoder(hidden, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=self.final_layernorm(encoded.last_hidden_state))


class TrOCRForConditionalGeneration(TypedModelBase, GenerationMixin):
    config_class = TrOCRImageTextConfig
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["TrOCRVisionLayer", "BartDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.encoder = TrOCRVisionEncoder(config.encoder)
        self.decoder = TrOCRForCausalLM(config.decoder)
        source_width = config.encoder.hidden_size
        decoder_width = config.decoder.hidden_size
        project = config.decoder.cross_attention_hidden_size is None and source_width != decoder_width
        self.encoder_projection = nn.Linear(source_width, decoder_width) if project else None
        self.post_init()

    def get_encoder(self, modality=None):
        return self.encoder

    def get_input_embeddings(self):
        return self.decoder.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.decoder.set_input_embeddings(embeddings)

    def get_output_embeddings(self):
        return self.decoder.get_output_embeddings()

    def set_output_embeddings(self, embeddings):
        self.decoder.set_output_embeddings(embeddings)

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values=None, decoder_input_ids=None, decoder_attention_mask=None, encoder_outputs=None,
                cache=None, decoder_inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                interpolate_pos_encoding=False, attention_mask=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None and labels is not None:
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, attention_mask=attention_mask, **kwargs,
            )
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        memory = encoder_outputs.last_hidden_state
        if self.encoder_projection is not None:
            memory = self.encoder_projection(memory)
        decoded = self.decoder(
            input_ids=decoder_input_ids, attention_mask=decoder_attention_mask, encoder_hidden_states=memory,
            cache=cache, inputs_embeds=decoder_inputs_embeds, use_cache=use_cache,
            logits_to_keep=logits_to_keep if labels is None else 0, **kwargs,
        )
        logits = decoded.logits
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
