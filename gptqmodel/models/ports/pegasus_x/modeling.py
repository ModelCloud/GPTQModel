# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pegasus-X summarization with staggered sparse encoder attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, FLASH, SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartModel, BartScaledWordEmbedding, shift_tokens_right
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import seq2seq_logits_and_loss
from ..speech_to_text.modeling import Speech2TextDecoder, Speech2TextLayer, Speech2TextMLP
from .attention import PegasusXGlobalLocalAttn
from .checkpoint import normalize_checkpoint_state
from .configuration import PegasusXConfig


class PegasusXPositions(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.half_width = width // 2

    def forward(self, states, offset=0):
        indices = torch.arange(self.half_width, device=states.device).to(states.dtype)
        frequencies = (indices * (-math.log(10000) / (self.half_width - 1))).exp()
        positions = torch.arange(states.shape[1], device=states.device) + offset
        phase = positions[:, None] * frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class PegasusXEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, block_size, stagger):
        super().__init__()
        self.shift = block_size // 2 if stagger else 0
        self.self_attn = PegasusXGlobalLocalAttn(
            config.hidden_size, config.attn_heads, block_size, config.attention_dropout,
        )
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.global_input_layernorm = nn.LayerNorm(config.hidden_size)
        self.pre_mlp_layernorm = nn.LayerNorm(config.hidden_size)
        self.mlp = Speech2TextMLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, global_hidden, keep):
        local_input = self.input_layernorm(hidden)
        if self.shift:
            local_input = F.pad(local_input, (0, 0, self.shift, self.shift))
            keep = F.pad(keep, (self.shift, self.shift), value=False)
        local_delta, global_delta, _ = self.self_attn(local_input, self.global_input_layernorm(global_hidden), keep)
        if self.shift:
            local_delta = local_delta[:, self.shift:-self.shift]
        hidden = hidden + self.dropout(local_delta)
        global_hidden = global_hidden + self.dropout(global_delta)
        return (hidden + self.dropout(self.mlp(self.pre_mlp_layernorm(hidden))),
                global_hidden + self.dropout(self.mlp(self.pre_mlp_layernorm(global_hidden))))


def _token_table(config):
    scale = math.sqrt(config.hidden_size) if config.scale_embedding else 1.0
    return BartScaledWordEmbedding(config.vocab, config.hidden_size, config.pad_token_id, scale)


class PegasusXEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "inputs_embeds"))

    config_class = PegasusXConfig
    attn_features = SDPA
    _can_record_outputs = {
        "hidden_states": OutputRecorder(PegasusXEncoderLayer, index=0),
        "attentions": OutputRecorder(PegasusXGlobalLocalAttn, index=2),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = _token_table(config)
        self.global_embedding = nn.Embedding(config.global_tokens, config.hidden_size)
        self.position_embedding = PegasusXPositions(config.hidden_size)
        self.layers = nn.ModuleList(
            PegasusXEncoderLayer(config.encoder, config.block_size, config.stagger_local_blocks and index % 2 == 1)
            for index in range(config.layers_hidden)
        )
        self.final_layernorm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.gradient_checkpointing = False
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one Pegasus-X source input representation")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = hidden.shape
        if batch == 0 or not 0 < length <= self.config.max_position_embeddings:
            raise ValueError("Pegasus-X source input must be nonempty and within its maximum position setting")
        if attention_mask is None:
            keep = torch.ones((batch, length), dtype=torch.bool, device=hidden.device)
        else:
            if attention_mask.shape != (batch, length):
                raise ValueError("Pegasus-X source attention mask must match the source token rows")
            keep = attention_mask.to(device=hidden.device, dtype=torch.bool)
        encoded = self._encode(hidden, keep, **kwargs)
        # The final hidden-state trace contains both streams. Decoder memory
        # includes only the normalized text stream at the original length.
        return BaseModelOutput(
            last_hidden_state=encoded.last_hidden_state[0],
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )

    @capture_outputs
    def _encode(self, hidden, keep, **kwargs):
        length = hidden.shape[1]
        pad = -length % self.config.block_size
        hidden = self.dropout(hidden + self.position_embedding(hidden))
        hidden = F.pad(hidden, (0, 0, 0, pad))
        keep = F.pad(keep, (0, pad), value=False)
        global_ids = torch.arange(self.config.global_tokens, device=hidden.device)
        global_hidden = self.global_embedding(global_ids).unsqueeze(0).expand(hidden.shape[0], -1, -1)
        for layer in self.layers:
            if self.training and self.config.encoder_layerdrop and torch.rand((), device=hidden.device) < self.config.encoder_layerdrop:
                continue
            hidden, global_hidden = layer(hidden, global_hidden, keep)
        final = self.final_layernorm(hidden[:, :length])
        return BaseModelOutput(last_hidden_state=(final, global_hidden))


class PegasusXDecoderLayer(Speech2TextLayer):
    def __init__(self, config, index):
        super().__init__(config, index, attention_bias=False)


class PegasusXDecoder(Speech2TextDecoder):
    layer_type = PegasusXDecoderLayer

    @staticmethod
    def build_position_embedding(config):
        return PegasusXPositions(config.hidden_size)

    def input_states(self, input_ids, inputs_embeds, attention_mask, seen):
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        return hidden + self.position_embedding(hidden, offset=seen)

    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, memory=encoder_hidden_states,
            memory_attention_mask=encoder_attention_mask, cache=cache, inputs_embeds=inputs_embeds,
            use_cache=use_cache, **kwargs,
        )


class PegasusXModel(BartModel):
    config_class = PegasusXConfig
    attn_features = BartModel.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    no_split_modules = ["PegasusXEncoderLayer", "PegasusXDecoderLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        self.shared = _token_table(config)
        self.encoder = PegasusXEncoder(config)
        config.decoder.resolved_attn = config.resolved_attn
        self.decoder = PegasusXDecoder(config.decoder)
        self.post_init()


class PegasusXForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = PegasusXConfig
    base_model_prefix = "model"
    attn_features = SDPA
    supports_gradient_checkpointing = True
    no_split_modules = PegasusXModel.no_split_modules
    _tied_weights_keys = {"lm_head.weight": "model.shared.weight"}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.model = PegasusXModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None:
            use_cache = False
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask, encoder_outputs=encoder_outputs, cache=cache,
            inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, outputs.last_hidden_state, labels, logits_to_keep,
        )
        return Seq2SeqLMOutput(
            logits=logits, loss=loss, **{name: value for name, value in outputs.items() if name != "last_hidden_state"},
        )
