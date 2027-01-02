# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 ASR speech conditioning over the native Qwen3 decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.log_mel_encoder import spatial_audio_token_count
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..native.qwen3_omni_moe.thinker import Qwen3OmniMoeAudioEncoder
from ..runtime import CausalLMOutputWithPast, GenerationMixin, slice_logits_to_keep
from .configuration import Qwen3ASRConfig


class Qwen3ASRAudioEncoder(Qwen3OmniMoeAudioEncoder):
    def _encode_chunks(self, inputs, lengths):
        # The released frontend runs convolutions over complete windows,
        # including zero padding when every clip in the batch is short.
        padded = F.pad(inputs, (0, self.audio_window.chunk_frames - inputs.shape[-1]))
        return super()._encode_chunks(padded, lengths)


class Qwen3ASRModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.audio_tower = Qwen3ASRAudioEncoder(config.audio_config)
        self.language_model = Qwen3Model(config.text_config)


class Qwen3ASRForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = Qwen3ASRConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3ASRModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def get_audio_features(self, input_features, input_features_mask=None):
        tower = self.model.audio_tower
        features = input_features.to(tower.conv2d1.weight)
        if input_features_mask is None:
            input_features_mask = torch.ones(features.shape[::2], dtype=torch.bool, device=features.device)
        valid = input_features_mask.to(device=features.device, dtype=torch.bool)
        lengths = valid.sum(-1)
        if not lengths.gt(0).all():
            raise ValueError("Every audio clip must contain at least one feature frame")
        return tower(features.transpose(1, 2)[valid].T, feature_lens=lengths)

    def forward(self, input_ids=None, input_features=None, attention_mask=None, input_features_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                mm_encoder_outputs=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if input_features is not None and mm_encoder_outputs is not None:
            raise ValueError("Supply one audio representation")
        audio = (mm_encoder_outputs or {}).get("audio")
        if input_features is not None:
            audio = self.get_audio_features(input_features, input_features_mask)
        if audio is not None:
            if input_ids is None:
                raise ValueError("Supply audio placeholder token ids with the encoded audio")
            markers = input_ids.eq(self.config.audio_token_id)
            states = audio.last_hidden_state
            if markers.sum() != states.shape[0]:
                raise ValueError("Audio token count does not match the encoded frames")
            if markers.size(0) > 1 and (input_features is not None or input_features_mask is not None):
                if input_features_mask is None:
                    lengths = [input_features.size(-1)] * input_features.size(0)
                else:
                    lengths = input_features_mask.bool().sum(-1).tolist()
                window = self.model.audio_tower.audio_window.chunk_frames
                counts = [spatial_audio_token_count(length, window) for length in lengths]
                # Prompts may group whole clips but cannot split a clip across rows.
                boundaries = torch.tensor([0, *counts], device=markers.device).cumsum(0)
                ends = markers.sum(-1).cumsum(0)
                if ends[-1] != boundaries[-1] or not torch.isin(ends, boundaries).all():
                    raise ValueError("Audio token counts must respect clip boundaries in each prompt")
            inputs_embeds = inputs_embeds.masked_scatter(markers[..., None], states.to(inputs_embeds))
        text = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(text.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=text.cache, hidden_states=text.hidden_states,
                                      attentions=text.attentions)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            for key in ("input_features", "input_features_mask", "mm_encoder_outputs"):
                inputs.pop(key, None)
        return inputs


def checkpoint_key(key):
    if key == "thinker.lm_head.weight":
        return "lm_head.weight"
    if key.startswith("thinker.model."):
        key = "model.language_model." + key.removeprefix("thinker.model.")
    elif key.startswith("thinker.audio_tower."):
        key = "model.audio_tower." + key.removeprefix("thinker.audio_tower.")
    elif key.startswith("model.multi_modal_projector."):
        key = key.replace("multi_modal_projector.linear_", "audio_tower.proj")
    aliases = {
        "embed_tokens": "token_embedding", "q_proj": "q", "k_proj": "k", "v_proj": "v",
        "o_proj": "out", "out_proj": "out", "fc1": "up", "fc2": "down", "final_layer_norm": "final_layernorm",
        "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
    }
    return ".".join(aliases.get(part, part) for part in key.split("."))
