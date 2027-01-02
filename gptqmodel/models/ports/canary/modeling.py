# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The Canary decoder and its composition with the native Parakeet encoder."""

import math

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_masked_grouped_attn, split_heads
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.llama_layers import TwoProjectionMLP
from gptqmodel_torch.log_mel_encoder import audio_sinusoids
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import shift_tokens_right
from ..native.dense_attention import DenseGqaAttn
from ..native.parakeet.modeling_parakeet import ParakeetEncoder
from ..runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..runtime.outputs import SpeechEncoderOutput
from .checkpoint import normalize_checkpoint_state_dict
from .configuration import CanaryConfig, CanaryDecoderConfig


class CanaryPositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.length = config.max_position_embeddings
        self.width = config.hidden_size
        self.scale = math.sqrt(self.width)
        self.max_timescale = 10000 ** (1 - 2 / self.width)
        self.register_buffer("position_table", self.build_table(), persistent=False)

    def build_table(self, device=None):
        return audio_sinusoids(self.length, self.width, device, max_timescale=self.max_timescale)

    def forward(self, position_ids):
        return self.position_table[position_ids] / self.scale


class CanaryAttn(DenseGqaAttn):
    def __init__(self, config, index, *, cross=False):
        super().__init__(config, index)
        self.is_causal = not cross

    def forward(self, hidden_states, attention_mask=None, memory=None, cache=None, **kwargs):
        cross = not self.is_causal
        query = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        if cross and cache is not None and cache.is_updated.get(self.layer_idx, False):
            entry = cache.cross_attention_cache.layers[self.layer_idx]
            key, value = entry.keys, entry.values
        else:
            source = memory if cross else hidden_states
            key = split_heads(self.k(source), self.head_dim).transpose(1, 2)
            value = split_heads(self.v(source), self.head_dim).transpose(1, 2)
            if cache is not None:
                bank = cache.cross_attention_cache if cross else cache.self_attention_cache
                key, value = bank.update(key, value, self.layer_idx)
                if cross:
                    cache.is_updated[self.layer_idx] = True
        attend = self.config.attention_plan.kernel or eager_masked_grouped_attn
        context, weights = attend(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.flatten(2)), weights


class CanaryMLP(TwoProjectionMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, bias=True, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]


class CanaryDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        width = config.hidden_size
        self.input_layernorm = nn.LayerNorm(width)
        self.self_attn = CanaryAttn(config, index)
        self.cross_attn_layer_norm = nn.LayerNorm(width)
        self.cross_attn = CanaryAttn(config, index, cross=True)
        self.pre_mlp_layernorm = nn.LayerNorm(width)
        self.mlp = CanaryMLP(config)

    def forward(self, hidden_states, attention_mask=None, memory=None, memory_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, cache=cache, **kwargs)
        hidden = hidden_states + delta
        if memory is not None:
            delta, _ = self.cross_attn(self.cross_attn_layer_norm(hidden), memory_mask, memory=memory, cache=cache)
            hidden = hidden + delta
        return hidden + self.mlp(self.pre_mlp_layernorm(hidden))


class CanaryModelBase(TypedModelBase):
    config_class = CanaryConfig
    base_model_prefix = "model"
    main_input_name = "input_features"
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["ParakeetEncoderBlock", "CanaryDecoderLayer"]
    placement_skip_keys = ["cache"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state_dict)


class CanaryDecoder(CanaryModelBase):
    config_class = CanaryDecoderConfig
    main_input_name = "input_ids"
    _can_record_outputs = {
        "hidden_states": CanaryDecoderLayer,
        "attentions": OutputRecorder(CanaryAttn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(CanaryAttn, index=1, layer_name="cross_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.position_embedding = CanaryPositionEmbedding(config)
        self.embedding_layernorm = nn.LayerNorm(config.hidden_size)
        self.layers = nn.ModuleList(CanaryDecoderLayer(config, index) for index in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CanaryPositionEmbedding):
            init.copy_(module.position_table, module.build_table(module.position_table.device))

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, memory=None, memory_attention_mask=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one Canary decoder input representation")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.shape[1], device=hidden.device) + offset).unsqueeze(0)
        hidden = self.embedding_layernorm(hidden + self.position_embedding(position_ids).to(hidden))
        mask = create_causal_mask(
            self.config, hidden, attention_mask, None if cache is None else cache.self_attention_cache,
            position_ids=position_ids,
        )
        memory_mask = create_bidirectional_padding_mask(
            self.config, hidden, memory_attention_mask, encoder_hidden_states=memory,
        )
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, memory=memory, memory_mask=memory_mask, cache=cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=self.final_layernorm(hidden), cache=cache if use_cache else None,
        )


class CanaryModel(CanaryModelBase):
    def __init__(self, config):
        super().__init__(config)
        config.encoder_config.resolved_attn = config.resolved_attn
        config.decoder_config.resolved_attn = config.resolved_attn
        self.encoder = ParakeetEncoder(config.encoder_config)
        self.decoder = CanaryDecoder(config.decoder_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.decoder.token_embedding = embeddings

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None,
                use_cache=None, **kwargs):
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_features, attention_mask, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = SpeechEncoderOutput.from_tuple(encoder_outputs)
        memory = encoder_outputs.last_hidden_state
        keep = encoder_outputs.get("attention_mask")
        if keep is None and attention_mask is not None:
            keep = self.encoder._get_output_attn_mask(attention_mask, memory.shape[1])
        decoded = self.decoder(
            decoder_input_ids, decoder_attention_mask, decoder_position_ids, cache=cache,
            inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, memory=memory,
            memory_attention_mask=keep, **kwargs,
        )
        return Seq2SeqModelOutput(
            last_hidden_state=decoded.last_hidden_state, cache=decoded.cache,
            decoder_hidden_states=decoded.hidden_states, decoder_attentions=decoded.attentions,
            cross_attentions=decoded.cross_attentions, encoder_last_hidden_state=memory,
            encoder_hidden_states=encoder_outputs.hidden_states, encoder_attentions=encoder_outputs.attentions,
        )


class CanaryForConditionalGeneration(CanaryModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = CanaryModel(config)
        self.lm_head = nn.Linear(config.decoder_config.hidden_size, config.vocab)
        self.post_init()

    def get_encoder(self):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.model.set_input_embeddings(embeddings)

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None,
                use_cache=None, labels=None, logits_to_keep=0, *, input_ids=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = input_ids
            if decoder_input_ids is None and labels is not None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        output = self.model(
            input_features, attention_mask, decoder_input_ids, decoder_attention_mask,
            encoder_outputs=encoder_outputs, cache=cache, decoder_inputs_embeds=decoder_inputs_embeds,
            decoder_position_ids=decoder_position_ids, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, output.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=output.cache, decoder_hidden_states=output.decoder_hidden_states,
            decoder_attentions=output.decoder_attentions, cross_attentions=output.cross_attentions,
            encoder_last_hidden_state=output.encoder_last_hidden_state, encoder_hidden_states=output.encoder_hidden_states,
            encoder_attentions=output.encoder_attentions,
        )

    def prepare_inputs_for_generation(self, *args, audio_chunk_index=None, **kwargs):
        return super().prepare_inputs_for_generation(*args, **kwargs)
