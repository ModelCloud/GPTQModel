# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Moonshine speech encoder and autoregressive text decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_grouped_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.nn import rotate_adjacent_pairs
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..rotary import INTERLEAVED, RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import seq2seq_logits_and_loss
from ..runtime.outputs import SpeechEncoderOutput
from .configuration import MIN_WAVEFORM_SAMPLES, SAMPLES_PER_FRAME, MoonshineConfig, MoonshineTowerConfig


class MoonshineRotaryEmbedding(RotaryEmbedding):
    layout = INTERLEAVED


def rotate_prefix(x, tables):
    cos, sin = (table.unsqueeze(1) for table in tables)
    prefix, tail = x.split((cos.shape[-1], x.shape[-1] - cos.shape[-1]), dim=-1)
    return torch.cat((prefix * cos + rotate_adjacent_pairs(prefix) * sin, tail), dim=-1)


class MoonshineAttn(nn.Module):
    def __init__(self, config, index, cross=False):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.cross = cross
        self.head_dim = config.head_dim
        self.head_dim_padding = config.head_dim_padding
        self.is_causal = config.is_causal and not cross
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        q_width = config.attn_heads * self.head_dim
        kv_width = config.kv_heads * self.head_dim
        width = config.hidden_size
        bias = config.attention_bias
        self.q = nn.Linear(width, q_width, bias=bias)
        self.k = nn.Linear(width, kv_width, bias=bias)
        self.v = nn.Linear(width, kv_width, bias=bias)
        self.out = nn.Linear(q_width, width, bias=config.attention_output_bias)

    def forward(self, hidden, mask, tables=None, cache=None, memory=None):
        def heads(values):
            return values.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q(hidden))
        if cache is not None:
            bank = cache.cross_attention_cache if self.cross else cache.self_attention_cache
        if self.cross and cache is not None and cache.is_updated.get(self.layer_idx, False):
            layer = bank.layers[self.layer_idx]
            k, v = layer.keys, layer.values
        else:
            source = memory if self.cross else hidden
            k, v = heads(self.k(source)), heads(self.v(source))
            if tables is not None:
                q, k = rotate_prefix(q, tables), rotate_prefix(k, tables)
            if cache is not None:
                k, v = bank.update(k, v, self.layer_idx)
                if self.cross:
                    cache.is_updated[self.layer_idx] = True

        if self.head_dim_padding:
            pad = (0, self.head_dim_padding)
            q, k, v = F.pad(q, pad), F.pad(k, pad), F.pad(v, pad)
        attend = self.config.attention_plan.kernel or eager_grouped_attn
        output, weights = attend(self, q, k, v, mask, scaling=self.scaling,
                                 dropout=self.dropout if self.training else 0.0)
        return self.out(output[..., :self.head_dim].flatten(-2)), weights


class EncoderMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.down(self.activation(self.up(hidden)))


class DecoderMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fused_gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        up, gate = self.fused_gate_up(hidden).chunk(2, dim=-1)
        return self.down(up * self.activation(gate))


class MoonshineEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = MoonshineAttn(config, index)
        self.mlp = EncoderMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, bias=False)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, bias=False)

    def forward(self, hidden, attention_mask, tables):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), attention_mask, tables)[0]
        return hidden + self.mlp(self.post_attn_layernorm(hidden))


class MoonshineDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = MoonshineAttn(config, index)
        self.cross_attn = MoonshineAttn(config, index, cross=True)
        self.mlp = DecoderMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, bias=False)
        self.cross_attn_layer_norm = nn.LayerNorm(config.hidden_size, bias=False)
        self.pre_mlp_layernorm = nn.LayerNorm(config.hidden_size, bias=False)

    def forward(self, hidden_states, *, attention_mask, memory, memory_mask, tables, cache=None, **kwargs):
        hidden = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask, tables, cache)[0]
        hidden = hidden + self.cross_attn(self.cross_attn_layer_norm(hidden), memory_mask, cache=cache, memory=memory)[0]
        return hidden + self.mlp(self.pre_mlp_layernorm(hidden))


class MoonshineEncoderOutput(SpeechEncoderOutput):
    pass


def frame_attn_mask(mask, frames):
    return None if mask is None else mask[:, ::SAMPLES_PER_FRAME][:, :frames]


class MoonshineEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_values", ("attention_mask",))

    config_class = MoonshineTowerConfig
    main_input_name = "input_values"
    attn_features = SDPA
    _can_record_outputs = {"hidden_states": MoonshineEncoderLayer, "attentions": MoonshineAttn}

    def __init__(self, config):
        super().__init__(config)
        channels = config.hidden_size
        self.conv1 = nn.Conv1d(1, channels, kernel_size=127, stride=64, bias=False)
        self.groupnorm = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, 2 * channels, kernel_size=7, stride=3)
        self.conv3 = nn.Conv1d(2 * channels, channels, kernel_size=3, stride=2)
        self.layers = nn.ModuleList(MoonshineEncoderLayer(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(channels, bias=False)
        self.rotary_emb = MoonshineRotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_values, attention_mask=None, **kwargs):
        if input_values is None or input_values.ndim != 2 or input_values.shape[-1] < MIN_WAVEFORM_SAMPLES:
            raise ValueError(f"Moonshine requires [batch, samples] waveforms with at least {MIN_WAVEFORM_SAMPLES} samples")
        hidden = self.groupnorm(self.conv1(input_values.unsqueeze(1).to(self.conv1.weight)).tanh())
        hidden = F.gelu(self.conv2(hidden))
        hidden = F.gelu(self.conv3(hidden).transpose(1, 2))
        keep = frame_attn_mask(attention_mask, hidden.shape[1])
        mask = create_bidirectional_mask(self.config, hidden, keep)
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        tables = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, tables=tables)
        return MoonshineEncoderOutput(last_hidden_state=self.final_layernorm(hidden), attention_mask=keep)


class MoonshineDecoder(TypedModelBase):
    config_class = MoonshineTowerConfig
    attn_features = SDPA
    _can_record_outputs = {
        "hidden_states": MoonshineDecoderLayer,
        "attentions": OutputRecorder(MoonshineAttn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(MoonshineAttn, index=1, layer_name="cross_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(MoonshineDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, bias=False)
        self.rotary_emb = MoonshineRotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, memory=None, memory_attention_mask=None,
                cache=None, inputs_embeds=None, position_ids=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one Moonshine decoder input representation")
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        self_cache = None if cache is None else cache.self_attention_cache
        if position_ids is None:
            start = 0 if self_cache is None else self_cache.get_seq_length()
            position_ids = (torch.arange(hidden.shape[1], device=hidden.device) + start).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, self_cache, position_ids=position_ids)
        memory_mask = create_bidirectional_mask(self.config, hidden, memory_attention_mask, encoder_hidden_states=memory)
        tables = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, memory=memory, memory_mask=memory_mask, tables=tables, cache=cache)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class MoonshineModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.encoder.resolved_attn = config.resolved_attn
        config.decoder.resolved_attn = config.resolved_attn
        self.encoder = MoonshineEncoder(config.encoder)
        self.decoder = MoonshineDecoder(config.decoder)


class MoonshineForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MoonshineConfig
    base_model_prefix = "model"
    main_input_name = "input_values"
    attn_features = SDPA
    no_split_modules = ["MoonshineEncoderLayer", "MoonshineDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.decoder.token_embedding.weight"}
    backbone_class = MoonshineModel
    frame_attn_mask = staticmethod(frame_attn_mask)

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_encoder(self):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def get_input_embeddings(self):
        return self.model.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.model.decoder.token_embedding = embeddings

    def prepare_decoder_input_ids_from_labels(self, labels):
        start = self.config.decoder_start_token_id
        pad = self.config.pad_token_id if self.config.pad_token_id is not None else start
        return F.pad(labels[:, :-1].masked_fill(labels[:, :-1] == -100, pad), (1, 0), value=start)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None,
                labels=None, use_cache=None, logits_to_keep=0, *, input_ids=None, position_ids=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = input_ids
            if labels is not None and input_ids is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(input_values, attention_mask, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = MoonshineEncoderOutput.from_tuple(encoder_outputs)
        memory = encoder_outputs.last_hidden_state
        keep = encoder_outputs.get("attention_mask")
        if keep is None:
            keep = self.frame_attn_mask(attention_mask, memory.shape[1])
        if decoder_position_ids is None:
            decoder_position_ids = position_ids
        decoder = self.model.decoder(
            decoder_input_ids, decoder_attention_mask, memory=memory, memory_attention_mask=keep, cache=cache,
            inputs_embeds=decoder_inputs_embeds, position_ids=decoder_position_ids, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, decoder.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoder.cache, decoder_hidden_states=decoder.hidden_states,
            decoder_attentions=decoder.attentions, cross_attentions=decoder.cross_attentions,
            encoder_last_hidden_state=memory, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
