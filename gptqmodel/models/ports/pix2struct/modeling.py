# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pix2Struct with image patch coordinates and the native T5 decoder."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.baichuan_layers import RMSNorm
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import shift_tokens_right
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..t5.modeling import T5MLP, T5Attn, T5Decoder, T5Layer, T5ModelBase
from .configuration import Pix2StructConfig, Pix2StructTextConfig, Pix2StructVisionConfig


class Pix2StructPatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(config.patch_input_size, config.hidden_size)
        self.row_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.column_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, flattened_patches):
        rows, cols = flattened_patches[..., :2].long().unbind(-1)
        pixels = self.proj(flattened_patches[..., 2:].to(self.proj.weight.dtype))
        return self.dropout(pixels + self.row_embedding(rows) + self.column_embedding(cols))


class Pix2StructVisionLayer(GradientCheckpointingLayer):
    @staticmethod
    def attn_scaling(config):
        return 1.0

    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.self_attn = T5Attn(
            config, layer_idx, attention_dropout=config.attention_dropout, scaling=self.attn_scaling(config),
        )
        self.pre_mlp_layernorm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.mlp = T5MLP(config)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask, **kwargs)
        hidden_states = hidden_states + attended
        return hidden_states + self.mlp(self.pre_mlp_layernorm(hidden_states))


class Pix2StructVisionEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("flattened_patches", ("attention_mask",))

    config_class = Pix2StructVisionConfig
    main_input_name = "flattened_patches"
    input_modalities = ("image",)
    attn_features = SDPA
    layer_class = Pix2StructVisionLayer
    _can_record_outputs = {
        "hidden_states": Pix2StructVisionLayer,
        "attentions": OutputRecorder(T5Attn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = Pix2StructPatchEmbedding(config)
        self.layers = nn.ModuleList(self.layer_class(config, index) for index in range(config.layers_hidden))
        self.norm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.post_init()

    def _init_weights(self, module):
        config = self.config
        if isinstance(module, RMSNorm):
            init.constant_(module.weight, config.initializer_factor)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=config.initializer_factor * config.hidden_size ** -0.5)
        elif isinstance(module, nn.Linear):
            init.trunc_normal_(module.weight, std=config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    @staticmethod
    def patch_mask(flattened_patches):
        # Processor coordinates are one-based. A zero row marks a padded patch.
        return flattened_patches[..., 0].ne(0)

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, flattened_patches, attention_mask=None, **kwargs):
        if flattened_patches is None:
            raise ValueError("Pix2Struct requires flattened image patches")
        if attention_mask is None:
            attention_mask = self.patch_mask(flattened_patches)
        hidden = self.patch_embedding(flattened_patches)
        mask = create_bidirectional_padding_mask(self.config, hidden, attention_mask)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=self.norm(hidden))


class Pix2StructDecoderLayer(T5Layer):
    def _add_residual(self, hidden, update):
        hidden = hidden + self.dropout(update)
        if hidden.dtype == torch.float16:
            limit = torch.finfo(hidden.dtype).max - 1000
            hidden = hidden.clamp(min=-limit, max=limit)
        return hidden


class Pix2StructDecoder(T5Decoder):
    config_class = Pix2StructTextConfig
    _layer_class = Pix2StructDecoderLayer

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)


class Pix2StructForConditionalGeneration(T5ModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = Pix2StructConfig
    main_input_name = "flattened_patches"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    no_split_modules = ["Pix2StructVisionLayer", "Pix2StructDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.encoder = Pix2StructVisionEncoder(config.vision_config)
        self.decoder = Pix2StructDecoder(config.text_config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def _init_weights(self, module):
        if module is self.lm_head or module is self.decoder.token_embedding:
            config = self.config.text_config
            init.normal_(module.weight, std=config.initializer_factor * config.hidden_size ** -0.5)
        else:
            super()._init_weights(module)

    def get_encoder(self, modality=None):
        return self.encoder

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.decoder.token_embedding = embeddings

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    def _prepare_text_encoder_decoder_kwargs_for_generation(
        self, inputs_tensor, model_kwargs, model_input_name, generation_config,
    ):
        if model_kwargs.get("attention_mask") is None:
            model_kwargs["attention_mask"] = self.encoder.patch_mask(inputs_tensor)
        return super()._prepare_text_encoder_decoder_kwargs_for_generation(
            inputs_tensor, model_kwargs, model_input_name, generation_config,
        )

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, flattened_patches=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, labels=None, use_cache=None,
                logits_to_keep=0, **kwargs):
        if decoder_inputs_embeds is not None and decoder_input_ids is not None:
            raise ValueError("Supply one Pix2Struct decoder input representation")
        if decoder_inputs_embeds is None:
            if decoder_input_ids is None and labels is not None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
                if decoder_attention_mask is None:
                    decoder_attention_mask = decoder_input_ids.ne(self.config.pad_token_id)
                decoder_attention_mask = decoder_attention_mask.clone()
                decoder_attention_mask[:, 0] = 1
            if decoder_input_ids is None:
                raise ValueError("Pix2Struct requires decoder tokens, embeddings or target labels")
            decoder_inputs_embeds = self.get_input_embeddings()(decoder_input_ids)

        if attention_mask is None and flattened_patches is not None:
            attention_mask = self.encoder.patch_mask(flattened_patches)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(flattened_patches, attention_mask, **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)

        decoded = self.decoder(
            decoder_inputs_embeds, decoder_attention_mask, memory=encoder_outputs.last_hidden_state,
            memory_attention_mask=attention_mask, cache=cache, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, decoded.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
