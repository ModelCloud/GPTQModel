# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech-conditioned generation over the local Granite decoder."""

from contextvars import ContextVar

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.granite.modeling_granite import GraniteAttn, GraniteDecoderLayer, GraniteModel
from ..runtime import BaseModelOutputWithPooling, CausalLMOutputWithPast, GenerationMixin, slice_logits_to_keep
from .audio import GraniteSpeechEncoder, GraniteSpeechProjector
from .configuration import GraniteSpeechConfig


_speech_adapter = ContextVar("granite_speech_adapter", default=False)


class SpeechProjection(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base_layer = base
        self.lora_a = nn.Linear(base.in_features, rank, bias=False) if rank else None
        self.lora_b = nn.Linear(rank, base.out_features, bias=False) if rank else None
        self.scale = alpha / rank if rank else 0

    def forward(self, values):
        result = self.base_layer(values)
        if self.lora_a is not None and _speech_adapter.get():
            result = result + self.lora_b(self.lora_a(values.to(self.lora_a.weight))).to(result) * self.scale
        return result


class SpeechTextAttn(GraniteAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.q = SpeechProjection(self.q, config.speech_adapter_rank, config.speech_adapter_alpha)
        self.v = SpeechProjection(self.v, config.speech_adapter_rank, config.speech_adapter_alpha)


class SpeechTextLayer(GraniteDecoderLayer):
    attn_class = SpeechTextAttn

    def forward(self, *args, speech_adapter=False, **kwargs):
        scope = _speech_adapter.set(speech_adapter)
        try:
            return super().forward(*args, **kwargs)
        finally:
            _speech_adapter.reset(scope)


class SpeechTextModel(GraniteModel):
    decoder_class = SpeechTextLayer


class GraniteSpeechModel(nn.Module):
    encoder_type = GraniteSpeechEncoder

    def __init__(self, config):
        super().__init__()
        self.audio_tower = self.encoder_type(config.audio_config)
        self.projector = GraniteSpeechProjector(config)
        self.language_model = SpeechTextModel(config.text_config)

    def get_audio_features(self, input_features):
        acoustic = self.audio_tower(input_features)
        embedding = self.projector(acoustic)
        return BaseModelOutputWithPooling(last_hidden_state=acoustic, pooler_output=embedding)


class GraniteSpeechForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = GraniteSpeechConfig
    model_class = GraniteSpeechModel
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def get_audio_features(self, input_features):
        return self.model.get_audio_features(input_features)

    def forward(self, input_ids=None, input_features=None, input_features_mask=None, attention_mask=None,
                inputs_embeds=None, position_ids=None, cache=None, labels=None, use_cache=None, logits_to_keep=0,
                speech_adapter=False, mm_encoder_outputs=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        audio = (mm_encoder_outputs or {}).get("audio")
        if input_features is not None:
            if audio is not None:
                raise ValueError("Supply one Granite Speech audio representation")
            audio = self.get_audio_features(input_features)
        if audio is not None:
            if input_ids is None:
                raise ValueError("Supply the audio placeholder token ids with Granite Speech features")
            projected = audio.pooler_output
            clip_lengths = None
            if input_features_mask is not None:
                mask = input_features_mask.to(device=projected.device, dtype=torch.bool)
                if mask.ndim != 2 or mask.shape != projected.shape[:2]:
                    raise ValueError("Granite Speech needs one frame mask per clip")
                clip_lengths = mask.sum(1)
                projected = projected[mask]
            elif projected.ndim == 3:
                clip_lengths = projected.new_full((projected.size(0),), projected.size(1), dtype=torch.long)
            markers = input_ids.eq(self.config.audio_token_id)
            if markers.sum() != projected.numel() // projected.shape[-1]:
                raise ValueError("Granite Speech audio tokens do not match the projected frames")
            if clip_lengths is not None and markers.size(0) > 1:
                # A prompt can contain several complete clips or none.
                prompt_ends = markers.sum(1).cumsum(0)[:-1]
                clip_ends = clip_lengths.to(markers.device).cumsum(0)
                if not ((prompt_ends == 0) | torch.isin(prompt_ends, clip_ends)).all():
                    raise ValueError("Granite Speech cannot split one clip across prompts")
            inputs_embeds = inputs_embeds.masked_scatter(markers[..., None], projected.to(inputs_embeds))
            speech_adapter = True
        text = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, speech_adapter=speech_adapter, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(text.last_hidden_state, logits_to_keep))
        logits = logits / self.config.text_config.logits_scaling
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs,
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=text.cache,
                                      hidden_states=text.hidden_states, attentions=text.attentions)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        audio = (kwargs.get("mm_encoder_outputs") or {}).get("audio")
        if kwargs.get("input_features") is not None or audio is not None:
            inputs["speech_adapter"] = True
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            for key in ("input_features", "input_features_mask", "mm_encoder_outputs"):
                inputs.pop(key, None)
        return inputs
