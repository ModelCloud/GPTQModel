# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native single-speaker VITS synthesis and quantizable text encoding."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits

from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutput,
    GradientCheckpointingLayer,
    ModelOutput,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from .acoustics import VitsDuration, VitsLatentFlow, VitsPosteriorEncoder, VitsVocoder
from .checkpoint import normalize_checkpoint_state
from .configuration import VitsConfig


@dataclass
class VitsModelOutput(ModelOutput):
    waveform: torch.Tensor | None = None
    sequence_lengths: torch.Tensor | None = None
    spectrogram: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class VitsRelativePositions(nn.Module):
    def __init__(self, window, head_width):
        super().__init__()
        self.window = window
        self.keys = nn.Parameter(torch.empty(1, 2 * window + 1, head_width))
        self.values = nn.Parameter(torch.empty_like(self.keys))

    def indices(self, length, device):
        pos = torch.arange(length, device=device)
        offset = pos[None, :] - pos[:, None]
        return torch.where(offset.abs() <= self.window, offset + self.window, 2 * self.window + 1)


class VitsAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = nn.Dropout(config.attention_dropout)
        self.relative = VitsRelativePositions(config.window_size, self.head_dim)
        self.q = nn.Linear(width, width, bias=config.use_bias)
        self.k = nn.Linear(width, width, bias=config.use_bias)
        self.v = nn.Linear(width, width, bias=config.use_bias)
        self.out = nn.Linear(width, width, bias=config.use_bias)

    def _heads(self, values):
        return values.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

    def forward(self, state, attention_mask=None):
        query = self._heads(self.q(state)) * self.scale
        key = self._heads(self.k(state))
        value = self._heads(self.v(state))
        length = state.shape[1]
        bucket = self.relative.indices(length, state.device).expand(*query.shape[:2], length, length)
        rel_keys = F.pad(self.relative.keys, (0, 0, 0, 1))
        rel_values = F.pad(self.relative.values, (0, 0, 0, 1))
        logits = query @ key.transpose(-1, -2)
        logits = logits + (query @ rel_keys.transpose(-1, -2)).gather(-1, bucket)
        if attention_mask is not None:
            logits = logits + attention_mask
        weights = logits.softmax(dim=-1)
        probabilities = self.dropout(weights)
        relative_probs = probabilities.new_zeros((*probabilities.shape[:-1], rel_values.shape[-2]))
        relative_probs = relative_probs.scatter_add(-1, bucket, probabilities)
        output = probabilities @ value + relative_probs @ rel_values
        return self.out(output.transpose(1, 2).flatten(-2)), weights


class VitsFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        kernel = config.ffn_kernel_size
        self.pad = ((kernel - 1) // 2, kernel // 2)
        self.up = nn.Conv1d(width, config.intermediate_size, kernel)
        self.down = nn.Conv1d(config.intermediate_size, width, kernel)
        self.dropout = nn.Dropout(config.activation_dropout)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, state, padding_mask):
        values = (state * padding_mask).transpose(1, 2)
        values = self.dropout(self.activation(self.up(F.pad(values, self.pad))))
        values = self.down(F.pad(values * padding_mask.transpose(1, 2), self.pad)).transpose(1, 2)
        return values * padding_mask


class VitsEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = VitsAttn(config)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = VitsFeedForward(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states, *, padding_mask, attention_mask=None, **kwargs):
        attended, _ = self.self_attn(hidden_states, attention_mask=attention_mask)
        hidden_states = self.self_attn_layer_norm(hidden_states + self.dropout(attended))
        return self.final_layernorm(hidden_states + self.dropout(self.mlp(hidden_states, padding_mask)))


class VitsEncoder(TypedModelBase):
    config_class = VitsConfig
    _can_record_outputs = {
        "hidden_states": VitsEncoderLayer,
        "attentions": OutputRecorder(VitsAttn, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(VitsEncoderLayer(config) for _ in range(config.layers_hidden))
        self.gradient_checkpointing = False

    def _init_weights(self, module):
        if isinstance(module, VitsRelativePositions):
            std = module.keys.size(-1) ** -0.5
            init.normal_(module.keys, std=std)
            init.normal_(module.values, std=std)
        else:
            super()._init_weights(module)

    @capture_outputs
    def forward(self, embeddings, *, attention_mask, padding_mask, **kwargs):
        mask = create_bidirectional_mask(self.config, embeddings, attention_mask=attention_mask)
        state = embeddings * padding_mask
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand(()) < self.config.layerdrop:
                continue
            state = layer(state, padding_mask=padding_mask, attention_mask=mask)
        return BaseModelOutput(last_hidden_state=state * padding_mask)


class VitsTextEncoder(nn.Module):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "padding_mask"))

    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.embedding_scale = math.sqrt(config.hidden_size)
        self.encoder = VitsEncoder(config)
        self.prior_projection = nn.Conv1d(config.hidden_size, 2 * config.flow_size, 1)

    def forward(self, input_ids, attention_mask, padding_mask, **kwargs):
        embeddings = self.token_embedding(input_ids) * self.embedding_scale
        encoded = self.encoder(embeddings, attention_mask=attention_mask, padding_mask=padding_mask, **kwargs)
        prior = self.prior_projection(encoded.last_hidden_state.transpose(1, 2)).transpose(1, 2)
        return encoded, (prior * padding_mask).chunk(2, dim=-1)


class VitsModel(TypedModelBase):
    config_class = VitsConfig
    base_model_prefix = ""
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    attn_features = EAGER
    no_split_modules = ["VitsEncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.text_encoder = VitsTextEncoder(config)
        self.flow = VitsLatentFlow(config)
        self.decoder = VitsVocoder(config)
        self.duration_predictor = VitsDuration(config)
        self.posterior_encoder = VitsPosteriorEncoder(config)
        self.speaking_rate = config.speaking_rate
        self.noise_scale = config.noise_scale
        self.noise_scale_duration = config.noise_scale_duration
        self.samples_per_frame = math.prod(config.upsample_rates)
        self.post_init()

    def get_input_embeddings(self):
        return self.text_encoder.token_embedding

    def set_input_embeddings(self, embedding):
        self.text_encoder.token_embedding = embedding

    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self, input_ids=None, attention_mask=None, *, speaker_id=None, labels=None, speaking_rate=None,
        output_hidden_states=None, output_attentions=None, use_cache=False,
    ):
        if use_cache:
            raise ValueError("VITS processes the complete text without a KV cache")
        if labels is not None:
            raise NotImplementedError("VITS supports speech synthesis inference")
        if speaker_id not in (None, 0):
            raise ValueError("The VITS MMS checkpoint has one speaker")
        if input_ids is None or input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Supply a nonempty VITS token batch")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("VITS attention mask must match the token batch")
        rate = self.speaking_rate if speaking_rate is None else speaking_rate
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("VITS speaking_rate must be finite and positive")

        visible = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        token_mask = visible.unsqueeze(-1).to(dtype=self.get_input_embeddings().weight.dtype)
        encoded, (means, log_scales) = self.text_encoder(
            input_ids, visible, token_mask, output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        token_mask = token_mask.transpose(1, 2)
        log_duration = self.duration_predictor(encoded.last_hidden_state.transpose(1, 2), token_mask,
                                               self.noise_scale_duration)
        durations = (log_duration.float().exp() * token_mask / rate).ceil().squeeze(1).long()
        ends = durations.cumsum(dim=-1)
        frame_lengths = ends[:, -1].clamp_min(1)
        frames = torch.arange(frame_lengths.max(), device=input_ids.device).expand(input_ids.size(0), -1).contiguous()
        frame_mask = (frames < frame_lengths[:, None]).unsqueeze(1).to(token_mask)
        token_index = torch.searchsorted(ends, frames, right=True).clamp_max(input_ids.size(1) - 1)
        within_text = (frames < ends[:, -1:]).unsqueeze(1).to(frame_mask)

        def expand(positions):
            indices = token_index.unsqueeze(-1).expand(-1, -1, positions.shape[-1])
            return positions.gather(1, indices).transpose(1, 2) * within_text

        mean, log_scale = expand(means), expand(log_scales)
        prior = mean + torch.randn_like(mean) * log_scale.exp() * self.noise_scale
        spectrogram = self.flow(prior, frame_mask) * frame_mask
        waveform = self.decoder(spectrogram).squeeze(1)
        return VitsModelOutput(waveform=waveform, sequence_lengths=frame_lengths * self.samples_per_frame,
                               spectrogram=spectrogram, hidden_states=encoded.hidden_states,
                               attentions=encoded.attentions)
