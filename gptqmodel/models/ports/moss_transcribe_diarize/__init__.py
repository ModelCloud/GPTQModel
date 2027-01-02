# SPDX-License-Identifier: Apache-2.0
"""MOSS speech-to-text and speaker diarization with a Whisper encoder and Qwen3 decoder."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..native.qwen3.configuration_qwen3 import Qwen3Config
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..native.whisper.configuration_whisper import WhisperConfig
from ..native.whisper.modeling_whisper import WhisperEncoder
from ..runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
)


class MossTranscribeDiarizeAudioConfig(WhisperConfig):
    model_type = "moss_transcribe_diarize_audio"
    attribute_map = {**WhisperConfig._checkpoint_aliases, "intermediate_size": "encoder_ffn_dim", "initializer_range": "init_std"}
    d_model: int = 1024
    encoder_layers: int = 24
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096


class MossTranscribeDiarizeConfig(ModelingConfig):
    model_type = "moss_transcribe_diarize"
    sub_configs = {"audio_config": MossTranscribeDiarizeAudioConfig, "text_config": Qwen3Config}

    def __init__(self, text_config=None, audio_config=None, audio_token_id=151671, audio_merge_size=4,
                 audio_chunk_size=480000, projector_hidden_act="silu", projector_bias=True,
                 tie_word_embeddings=True, **kwargs):
        if text_config is None:
            text_config = {"hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
                           "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
                           "vocab_size": 151936, "max_position_embeddings": 131072, "max_window_layers": 28,
                           "rope_parameters": {"rope_theta": 1_000_000.0, "rope_type": "default"}}
        self.text_config = text_config if isinstance(text_config, Qwen3Config) else Qwen3Config(**text_config)
        self.audio_config = (audio_config if isinstance(audio_config, MossTranscribeDiarizeAudioConfig)
                             else MossTranscribeDiarizeAudioConfig(**(audio_config or {})))
        self.audio_token_id = audio_token_id
        self.audio_merge_size = audio_merge_size
        self.audio_chunk_size = audio_chunk_size
        self.projector_hidden_act = projector_hidden_act
        self.projector_bias = projector_bias
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


class MossTranscribeDiarizeAudioModel(WhisperEncoder):
    config_class = MossTranscribeDiarizeAudioConfig


class _Projector(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.text_config.hidden_size
        self.linear_1 = nn.Linear(config.audio_merge_size * config.audio_config.hidden_size, hidden,
                                  bias=config.projector_bias)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(hidden, hidden, bias=config.projector_bias)
        self.norm = nn.LayerNorm(hidden, eps=config.text_config.rms_norm_eps)

    def forward(self, x):
        return self.norm(self.linear_2(self.act(self.linear_1(x))))


@dataclass
class MossTranscribeDiarizeModelOutput(BaseModelOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


@dataclass
class MossTranscribeDiarizeLMOutput(CausalLMOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


_RELEASE_PREFIXES = (
    ("whisper_encoder", "audio_tower"),
    ("vq_adaptor.layers.0", "multi_modal_projector.linear_1"),
    ("vq_adaptor.layers.2", "multi_modal_projector.linear_2"),
    ("vq_adaptor.layers.3", "multi_modal_projector.norm"),
)


class _MossModelBase(NativeModelBase):
    @classmethod
    def load(cls, src, *args, **kwargs):
        mapping = {
            "^" + (prefix + source + ".").replace(".", r"\."): prefix + target + "."
            for prefix in ("", "model.") for source, target in _RELEASE_PREFIXES
        }
        mapping.update(kwargs.pop("key_mapping", None) or {})
        return super().load(src, *args, key_mapping=mapping, **kwargs)


class MossTranscribeDiarizeModel(_MossModelBase):
    config_class = MossTranscribeDiarizeConfig
    base_model_prefix = "model"
    attn_features = _MossModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["WhisperEncoderLayer", "Qwen3DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = MossTranscribeDiarizeAudioModel(config.audio_config)
        self.language_model = Qwen3Model(config.text_config)
        self.multi_modal_projector = _Projector(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_audio_features(self, input_features, input_features_mask, padding_mask=None, **kwargs):
        audio = self.audio_tower(input_features.to(self.audio_tower.conv1.weight), **kwargs).last_hidden_state
        batch, length, channels = audio.shape
        merge = self.config.audio_merge_size
        aligned = F.pad(audio, (0, 0, 0, -length % merge))
        groups = aligned.reshape(batch, -1, merge * channels)
        lengths = (input_features_mask.sum(-1) + 2 * merge - 1) // (2 * merge)
        valid = torch.arange(groups.shape[1], device=audio.device) < lengths.to(audio.device)[:, None]
        return BaseModelOutputWithPooling(last_hidden_state=audio, pooler_output=self.multi_modal_projector(groups[valid]))

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, input_features=None,
                input_features_mask=None, padding_mask=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        audio = None
        if input_features is not None:
            audio = self.get_audio_features(input_features, input_features_mask, padding_mask).pooler_output
            if input_ids is None:
                token = self.get_input_embeddings().weight[self.config.audio_token_id]
                slots = (inputs_embeds == token).all(-1)
            else:
                slots = input_ids == self.config.audio_token_id
            torch._assert(slots.sum() == audio.shape[0], "MOSS audio token and feature counts must match")
            inputs_embeds = inputs_embeds.masked_scatter(slots.unsqueeze(-1), audio.to(inputs_embeds))
        out = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)
        return MossTranscribeDiarizeModelOutput(**out, audio_hidden_states=audio)


class MossTranscribeDiarizeForConditionalGeneration(_MossModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = MossTranscribeDiarizeConfig
    base_model_prefix = "model"
    attn_features = _MossModelBase.attn_features | {FEATURE.ATTN_SDPA}
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    no_split_modules = MossTranscribeDiarizeModel.no_split_modules

    def __init__(self, config):
        super().__init__(config)
        self.model = MossTranscribeDiarizeModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_audio_features(self, *args, **kwargs):
        return self.model.get_audio_features(*args, **kwargs)

    def prepare_inputs_for_generation(self, *args, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and inputs.get("cache") is not None:
            for field in ("input_features", "input_features_mask", "padding_mask"):
                inputs.pop(field, None)
        return inputs

    @can_return_tuple
    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, input_features=None,
                input_features_mask=None, padding_mask=None, cache=None, position_ids=None, logits_to_keep=0,
                labels=None, **kwargs):
        outputs = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                             input_features=input_features, input_features_mask=input_features_mask,
                             padding_mask=padding_mask, position_ids=position_ids, cache=cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, indices])
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs)
        return MossTranscribeDiarizeLMOutput(loss=loss, logits=logits, cache=outputs.cache,
                                             hidden_states=outputs.hidden_states, attentions=outputs.attentions,
                                             audio_hidden_states=outputs.audio_hidden_states)
