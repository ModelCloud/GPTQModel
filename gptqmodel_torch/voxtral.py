# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Voxtral text decoding conditioned on fixed-length log-Mel segments."""

from torch import nn

from .activations import ACT2FN
from .audio_text import normalize_audio_checkpoint
from .llama import _positive_int
from .llava import _ImageTokenDecoder
from .log_mel_encoder import LogMelEncoder


class _AudioProjector(nn.Module):
    def __init__(self, feature_width, text_width, activation):
        super().__init__()
        self.linear_1 = nn.Linear(feature_width, text_width, bias=False)
        self.linear_2 = nn.Linear(text_width, text_width, bias=False)
        self.activation = ACT2FN[activation]

    def forward(self, frames):
        frames = frames.reshape(-1, self.linear_1.in_features)
        return self.linear_2(self.activation(self.linear_1(frames)))


class StandaloneVoxtral(_ImageTokenDecoder):
    processor_options = frozenset({"input_features"})
    tied_weights = False

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "voxtral" or config.get("architectures") not in (
            None, [], ["VoxtralForConditionalGeneration"],
        ):
            raise ValueError("Expected VoxtralForConditionalGeneration")
        self.config = config.copy()
        audio = {
            "hidden_size": 1280, "intermediate_size": 5120, "num_attention_heads": 20, "num_hidden_layers": 32,
            "num_mel_bins": 128, "max_source_positions": 1500, "activation_function": "gelu",
            "model_type": "voxtral_encoder", **(config.get("audio_config") or {}),
        }
        text = {
            "model_type": "llama", "hidden_size": 3072, "intermediate_size": 8192, "num_attention_heads": 32,
            "num_key_value_heads": 8, "num_hidden_layers": 30, "head_dim": 128, "vocab_size": 131072,
            "rms_norm_eps": 1e-5, "rope_theta": 100000000.0, **(config.get("text_config") or {}),
            "quantization_config": config.get("quantization_config"), "tie_word_embeddings": self.tied_weights,
        }
        if audio["model_type"] != "voxtral_encoder" or text["model_type"] != "llama":
            raise ValueError("Voxtral requires its log-Mel encoder and a Llama text decoder")
        dimensions = {
            "d_model": _positive_int(audio.get("d_model", audio["hidden_size"]), "audio hidden_size"),
            "encoder_ffn_dim": _positive_int(audio.get("encoder_ffn_dim", audio["intermediate_size"]), "audio intermediate_size"),
            "encoder_attention_heads": _positive_int(audio.get("encoder_attention_heads", audio["num_attention_heads"]), "audio heads"),
            "encoder_layers": _positive_int(audio.get("encoder_layers", audio["num_hidden_layers"]), "audio layers"),
        }
        _positive_int(audio["num_mel_bins"], "audio num_mel_bins")
        frames = _positive_int(audio["max_source_positions"], "audio max_source_positions")
        width, feature_width = dimensions["d_model"], dimensions["encoder_ffn_dim"]
        if feature_width % width or frames % (feature_width // width):
            raise ValueError("Voxtral projector groups must each cover whole encoder frames")
        self.audio_token_id = config.get("audio_token_id", 24)
        if type(self.audio_token_id) is not int or not 0 <= self.audio_token_id < text["vocab_size"]:
            raise ValueError("Voxtral audio_token_id must identify a token in the text vocabulary")
        self.model = nn.Module()
        self.model.audio_tower = LogMelEncoder({**audio, **dimensions})
        self.model.multi_modal_projector = _AudioProjector(
            feature_width, text["hidden_size"], config.get("projector_hidden_act", "gelu"),
        )
        self._attach_decoder(text)

    @staticmethod
    def normalize_checkpoint_index(index):
        return normalize_audio_checkpoint(index, "Voxtral")

    def get_audio_features(self, input_features):
        return self.model.multi_modal_projector(self.model.audio_tower(input_features))

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, input_features=None,
    ):
        if input_features is None:
            return self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            )
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features = self.get_audio_features(input_features)
        embeds = self.get_input_embeddings()(input_ids)
        embeds = self.merge_features(embeds, input_ids.eq(self.audio_token_id), features, modality="audio")
        return self._text_forward(
            inputs_embeds=embeds, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
        )
