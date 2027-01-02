# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audio Flamingo 3 combines pooled Whisper states with a Qwen2 text prompt."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import FLASH
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
from ..native.voxtral.modeling_voxtral import VoxtralForConditionalGeneration, VoxtralModel
from ..runtime import BaseModelOutputWithPooling, CausalLMOutputWithPast, can_return_tuple, create_bidirectional_mask
from .configuration import AudioFlamingo3Config, AudioFlamingo3EncoderConfig


def audio_token_lengths(frame_counts):
    return ((frame_counts + 1) // 2) // 2


class AudioFlamingo3Encoder(Qwen2AudioEncoder):
    encoder_inputs = EncoderInputTraits("input_features", ("input_features_mask",))

    config_class = AudioFlamingo3EncoderConfig

    def forward(self, input_features, input_features_mask=None, **kwargs):
        if input_features.ndim != 3:
            raise ValueError("Audio Flamingo 3 mel features require three axes")
        expected_mask_shape = (input_features.shape[0], input_features.shape[-1])
        if input_features_mask is None or input_features_mask.shape != expected_mask_shape:
            raise ValueError("Audio Flamingo 3 requires one mel frame mask per audio window")
        conv_steps = (input_features.shape[-1] + 1) // 2
        lengths = (input_features_mask.sum(-1).to(self.conv1.weight.device) + 1) // 2
        visible = torch.arange(conv_steps, device=lengths.device) < lengths[:, None]
        acoustic_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=self.conv1.weight.new_empty((visible.shape[0], conv_steps, 0)),
            attention_mask=visible,
        )
        return super().forward(input_features, attention_mask=acoustic_mask, **kwargs)


class AudioFlamingo3Projector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.input_projection = nn.Linear(config.audio_config.hidden_size, width, bias=config.projector_bias)
        self.activation = ACT2FN[config.projector_hidden_act]
        self.output_projection = nn.Linear(width, width, bias=config.projector_bias)

    def forward(self, frames):
        return self.output_projection(self.activation(self.input_projection(frames.to(self.input_projection.weight))))


class AudioFlamingo3Model(VoxtralModel):
    config_class = AudioFlamingo3Config
    encoder_class = AudioFlamingo3Encoder
    projector_class = AudioFlamingo3Projector
    attn_features = VoxtralModel.attn_features - FLASH

    def _get_audio_features_for_prompt(self, input_features, input_ids, inputs_embeds, **kwargs):
        features = self.get_audio_features(input_features, **kwargs)
        markers = self._audio_placeholder_mask(input_ids, inputs_embeds)
        if markers.size(0) > 1:
            # Multiple complete windows can belong to one prompt, never the reverse.
            lengths = audio_token_lengths(kwargs["input_features_mask"].sum(-1))
            window_ends = lengths.to(markers.device).cumsum(0)
            prompt_ends = markers.sum(1).cumsum(0)[:-1]
            if not ((prompt_ends == 0) | torch.isin(prompt_ends, window_ends)).all():
                raise ValueError("Audio Flamingo 3 cannot split one window across prompts")
        return features

    def _prepare_audio_frames(self, frames, lengths, audio_token_mask):
        return frames

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask, *, audio_token_mask=None, **kwargs):
        acoustic = self.audio_tower(input_features, input_features_mask=input_features_mask, return_dict=True, **kwargs)
        frames = acoustic.last_hidden_state
        lengths = audio_token_lengths(input_features_mask.sum(-1)).to(frames.device)
        projected = self.multi_modal_projector(self._prepare_audio_frames(frames, lengths, audio_token_mask))
        lengths = lengths.to(projected.device)
        visible = torch.arange(projected.size(1), device=projected.device) < lengths[:, None]
        return BaseModelOutputWithPooling(
            last_hidden_state=acoustic.last_hidden_state,
            pooler_output=projected[visible],
            hidden_states=acoustic.hidden_states,
            attentions=acoustic.attentions,
        )


@dataclass
class AudioFlamingo3Output(CausalLMOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


class AudioFlamingo3ForConditionalGeneration(VoxtralForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = AudioFlamingo3Config
    model_class = AudioFlamingo3Model
    output_class = AudioFlamingo3Output
    attn_features = VoxtralForConditionalGeneration.attn_features - FLASH

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, *,
                input_features_mask=None, audio_prompt_embeds=None, audio_prompt_mask=None, **kwargs):
        if audio_prompt_embeds is not None:
            if input_ids is None or inputs_embeds is not None or input_features is not None:
                raise ValueError("Audio Flamingo 3 prompt embeddings require text IDs and one audio representation")
            inputs_embeds = self.get_input_embeddings()(input_ids)
            prompt_length = audio_prompt_mask.shape[1]
            if inputs_embeds.shape[1] < prompt_length:
                raise ValueError("Audio Flamingo 3 audio prompt exceeds the supplied sequence")
            prefix, suffix = inputs_embeds[:, :prompt_length], inputs_embeds[:, prompt_length:]
            prefix = torch.where(audio_prompt_mask.to(prefix.device)[..., None], audio_prompt_embeds.to(prefix), prefix)
            inputs_embeds = torch.cat((prefix, suffix), dim=1)
            input_ids = None
        return super().forward(
            input_ids=input_ids, input_features=input_features, input_features_mask=input_features_mask,
            attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
            logits_to_keep=logits_to_keep, **kwargs,
        )

    @torch.no_grad()
    def generate(self, inputs=None, *, input_features=None, input_features_mask=None, **kwargs):
        if input_features is not None:
            ids = inputs if inputs is not None else kwargs.get("input_ids")
            if ids is None or kwargs.get("inputs_embeds") is not None:
                raise ValueError("Supply text IDs for Audio Flamingo 3 audio generation")
            features = self.model._get_audio_features_for_prompt(
                input_features, ids, None, input_features_mask=input_features_mask,
            ).pooler_output
            markers = ids.eq(self.config.audio_token_id).to(features.device)
            if markers.sum() != features.size(0):
                raise ValueError("Audio Flamingo 3 placeholders do not match the projected audio")
            # Beam expansion repeats text rows. Keep projected speech on the same row
            # instead of repeating the encoder's flattened 30-second windows.
            aligned = features.new_zeros((*markers.shape, features.shape[-1]))
            aligned[markers] = features
            kwargs.update(audio_prompt_embeds=aligned, audio_prompt_mask=markers)
        return super().generate(inputs, **kwargs)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = prepared.get("cache")
        if cache is not None and cache.get_seq_length():
            prepared.pop("audio_prompt_embeds", None)
            prepared.pop("audio_prompt_mask", None)
        return prepared


__all__ = ["AudioFlamingo3Encoder", "AudioFlamingo3ForConditionalGeneration", "AudioFlamingo3Model"]
