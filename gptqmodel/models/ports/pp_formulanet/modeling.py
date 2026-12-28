# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Recognize LaTeX sequences from windowed image features."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.vision_windows import (
    decomposed_relative_position_attention,
    partition_vision_windows,
    restore_vision_windows,
)

from ..mbart.modeling import MBartDecoder, shift_translation_tokens
from ..model_entry import TypedModelBase
from ..native.got_ocr2.modeling_got_ocr2 import GotOcr2VisionNeck
from ..runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from ..runtime.output_capturing import _active_collector
from ..speech_to_text.modeling import Speech2TextMLP
from .configuration import PPFormulaNetConfig, PPFormulaNetVisionConfig


class PPFormulaNetVisionAttention(nn.Module):
    def __init__(self, config, extent):
        super().__init__()
        width = config.hidden_size
        self.heads = config.attention_heads
        self.head_dim = width // self.heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = nn.Dropout(config.attention_dropout)
        self.fused_qkv = nn.Linear(width, width * 3, bias=config.qkv_bias)
        self.out = nn.Linear(width, width)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * extent - 1, self.head_dim)) if config.use_rel_pos else None
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * extent - 1, self.head_dim)) if config.use_rel_pos else None

    def forward(self, hidden, output_attentions=None):
        batch, height, width, channels = hidden.shape
        cells = height * width
        projected = self.fused_qkv(hidden).view(batch, cells, 3, self.heads, self.head_dim)
        q, k, v = projected.permute(2, 0, 3, 1, 4).flatten(1, 2).unbind()
        if output_attentions is None:
            collector = _active_collector.get()
            need_weights = bool(collector and "attentions" in collector)
        else:
            need_weights = bool(output_attentions)
        state, weights = decomposed_relative_position_attention(
            q,
            k,
            v,
            batch=batch,
            heads=self.heads,
            grid=(height, width),
            scaling=self.scaling,
            rel_pos_h=self.rel_pos_h,
            rel_pos_w=self.rel_pos_w,
            dropout_p=self.dropout.p,
            training=self.training,
            softmax_dtype=torch.float32,
            return_weights=need_weights,
        )
        state = state.reshape(batch, self.heads, cells, self.head_dim).transpose(1, 2)
        return self.out(state.reshape(batch, height, width, channels)), weights


class PPFormulaNetVisionLayer(GradientCheckpointingLayer):
    def __init__(self, config, window):
        super().__init__()
        self.window_size = window
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = PPFormulaNetVisionAttention(config, window or config.image_size // config.patch_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Speech2TextMLP(config)

    def forward(self, hidden):
        state = self.input_layernorm(hidden)
        if self.window_size:
            state, padded = partition_vision_windows(state, self.window_size)
        state, _ = self.self_attn(state)
        if self.window_size:
            state = restore_vision_windows(state, self.window_size, padded, hidden.shape[1:3])
        hidden = hidden + state
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class PPFormulaNetProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config.post_conv_out_channels
        self.conv1 = nn.Conv2d(config.post_conv_in_channels, config.post_conv_mid_channels, 3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(config.post_conv_mid_channels, channels, 3, stride=2, padding=1, bias=False)
        self.linear_1 = nn.Linear(channels, channels)
        self.linear_2 = nn.Linear(channels, config.decoder_hidden_size)

    def forward(self, hidden):
        sequence = self.conv2(self.conv1(hidden)).flatten(2).transpose(1, 2)
        return self.linear_2(self.linear_1(sequence))


class PPFormulaNetPatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, stride=config.patch_size)

    def forward(self, pixels):
        return self.proj(pixels.to(self.proj.weight.dtype)).permute(0, 2, 3, 1)


class PPFormulaNetVisionEncoder(TypedModelBase):
    config_class = PPFormulaNetVisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    supports_gradient_checkpointing = True
    _can_record_outputs = {
        "hidden_states": PPFormulaNetVisionLayer,
        "attentions": OutputRecorder(PPFormulaNetVisionAttention, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = PPFormulaNetPatchEmbedding(config)
        cells = config.image_size // config.patch_size
        self.position_embedding = nn.Parameter(torch.zeros(1, cells, cells, config.hidden_size)) if config.use_abs_pos else None
        self.layers = nn.ModuleList(
            PPFormulaNetVisionLayer(config, 0 if index in config.global_attn_indexes else config.window_size)
            for index in range(config.layers_hidden)
        )
        self.neck = GotOcr2VisionNeck(config)
        self.projector = PPFormulaNetProjector(config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self and self.position_embedding is not None:
            init.zeros_(self.position_embedding)
        if isinstance(module, PPFormulaNetVisionAttention) and module.rel_pos_h is not None:
            init.zeros_(module.rel_pos_h)
            init.zeros_(module.rel_pos_w)

    def get_input_embeddings(self):
        return self.patch_embedding

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        side = self.config.image_size
        if pixel_values is None or pixel_values.ndim != 4 or pixel_values.shape[0] == 0:
            raise ValueError("PP-FormulaNet requires nonempty [batch, channels, height, width] pixel values")
        if pixel_values.shape[1:] != (self.config.channels, side, side):
            raise ValueError(f"PP-FormulaNet requires images with {self.config.channels} channels and size {side} by {side}")
        hidden = self.patch_embedding(pixel_values)
        if self.position_embedding is not None:
            hidden = hidden + self.position_embedding
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.neck(hidden)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=self.projector(hidden))


class PPFormulaNetModel(TypedModelBase):
    config_class = PPFormulaNetConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.encoder = PPFormulaNetVisionEncoder(config.vision_config)
        self.decoder = MBartDecoder(config.text_config.to_decoder_config())
        self.post_init()


class PPFormulaNetForConditionalGeneration(TypedModelBase, GenerationMixin):
    config_class = PPFormulaNetConfig
    base_model_prefix = "model"
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["PPFormulaNetVisionLayer", "Speech2TextLayer"]
    _tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = PPFormulaNetModel(config)
        text = config.text_config
        self.lm_head = nn.Linear(text.hidden_size, text.vocab, bias=False)
        self.post_init()

    def get_encoder(self, modality=None):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def get_input_embeddings(self):
        return self.model.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.model.decoder.token_embedding = embeddings

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_translation_tokens(labels, self.config.pad_token_id)

    def _prepare_static_cache(self, cache_implementation, batch_size, max_cache_len, prefill_chunk_size, model_kwargs):
        # Size the decoder cross-attention cache from the projected patch count.
        memory = model_kwargs["encoder_outputs"].pooler_output
        return super()._prepare_static_cache(
            cache_implementation, batch_size, max_cache_len, prefill_chunk_size,
            {**model_kwargs, "encoder_outputs": (memory,)},
        )

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values=None, input_ids=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, labels=None, use_cache=None,
                logits_to_keep=0, **kwargs):
        if (pixel_values is None) == (encoder_outputs is None):
            raise ValueError("Supply exactly one of pixel_values and encoder_outputs")
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            symbols = labels if labels is not None else input_ids
            if symbols is None:
                raise ValueError("PP-FormulaNet requires decoder tokens, decoder embeddings or labels")
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(symbols)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(pixel_values, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = BaseModelOutputWithPooling(*encoder_outputs)
        decoded = self.model.decoder(
            decoder_input_ids, decoder_attention_mask, memory=encoder_outputs.pooler_output,
            cache=cache, inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(decoded.last_hidden_state, logits_to_keep if labels is None else 0))
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
