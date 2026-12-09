# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone MOSS transcription and diarization with a prepared Whisper audio stream."""

import torch
from torch import nn
from torch.nn import functional as F

from .audio_text import _AudioProjector, _AudioTokenDecoder, normalize_audio_checkpoint
from .checkpoint import rename_checkpoint_prefixes
from .llama import StandaloneQwen3, _positive_int
from .log_mel_encoder import LogMelEncoder
from .whisper_audio import WhisperWaveformProcessor, _pcm_batch


class MossTranscribeDiarizeWaveformProcessor(WhisperWaveformProcessor):
    """Chunk recordings and preserve frame validity and original sample padding."""

    @torch.inference_mode()
    def __call__(self, waveform, *, sampling_rate):
        waveforms = _pcm_batch(waveform)
        lengths = [pcm.numel() for pcm in waveforms]
        if not min(lengths):
            raise ValueError("Supply a nonempty mono waveform for each MOSS audio input")
        chunks = [
            pcm[start : start + self.samples] for pcm in waveforms for start in range(0, pcm.numel(), self.samples)
        ]
        prepared = super().__call__(chunks, sampling_rate=sampling_rate)
        device = prepared["input_features"].device
        valid = torch.arange(max(lengths), device=device) < torch.tensor(lengths, device=device)[:, None]
        return {
            "input_features": prepared["input_features"],
            "input_features_mask": prepared["attention_mask"],
            "padding_mask": valid.long(),
        }


class _MossProjector(_AudioProjector):
    def __init__(self, feature_width, text_width, activation, bias, eps):
        super().__init__(feature_width, text_width, activation, bias=bias)
        self.norm = nn.LayerNorm(text_width, eps=eps)

    def forward(self, frames):
        return self.norm(super().forward(frames))


class StandaloneMossTranscribeDiarize(_AudioTokenDecoder):
    audio_options = frozenset({"input_features_mask", "padding_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "moss_transcribe_diarize" or config.get("architectures") not in (
            None, [], ["MossTranscribeDiarizeForConditionalGeneration"],
        ):
            raise ValueError("Expected MossTranscribeDiarizeForConditionalGeneration")
        self.config = config.copy()
        self.merge_size = _positive_int(config.get("audio_merge_size", 4), "audio_merge_size")
        audio = {
            "model_type": "whisper", "d_model": 1024, "encoder_ffn_dim": 4096, "encoder_attention_heads": 16,
            "encoder_layers": 24, "max_source_positions": 1500, "num_mel_bins": 80, "activation_function": "gelu",
            **(config.get("audio_config") or {}),
        }
        text = {
            "model_type": "qwen3", "hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16,
            "num_key_value_heads": 8, "num_hidden_layers": 28, "head_dim": 128, "vocab_size": 151936,
            "rope_theta": 1000000.0, **(config.get("text_config") or {}),
        }
        if audio["model_type"] not in ("whisper", "moss_transcribe_diarize_audio") or text["model_type"] != "qwen3":
            raise ValueError("MOSS transcription requires a Whisper audio tower and a Qwen3 text decoder")
        for key in ("d_model", "encoder_ffn_dim", "encoder_attention_heads", "encoder_layers",
                    "max_source_positions", "num_mel_bins"):
            _positive_int(audio[key], "audio " + key)
        vocab = _positive_int(text["vocab_size"], "text vocab_size")
        self.audio_token_id = config.get("audio_token_id", 151671)
        if type(self.audio_token_id) is not int or not 0 <= self.audio_token_id < vocab:
            raise ValueError("MOSS audio_token_id must identify a token in the text vocabulary")
        self.tied_weights = config.get("tie_word_embeddings", True)
        text.update(tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))
        self.model = nn.Module()
        self.model.audio_tower = LogMelEncoder(audio)
        self.model.multi_modal_projector = _MossProjector(
            self.merge_size * audio["d_model"], _positive_int(text["hidden_size"], "text hidden_size"),
            config.get("projector_hidden_act", "silu"), config.get("projector_bias", True),
            text.get("rms_norm_eps", 1e-6),
        )
        self._attach_decoder(text, StandaloneQwen3)

    @staticmethod
    def normalize_checkpoint_index(index):
        published_modules = (
            ("whisper_encoder.", "audio_tower."),
            ("vq_adaptor.layers.0.", "multi_modal_projector.linear_1."),
            ("vq_adaptor.layers.2.", "multi_modal_projector.linear_2."),
            ("vq_adaptor.layers.3.", "multi_modal_projector.norm."),
        )
        aliases = tuple(
            (prefix + source, "model." + target)
            for prefix in ("", "model.")
            for source, target in published_modules
        )
        return normalize_audio_checkpoint(rename_checkpoint_prefixes(index, aliases, "MOSS"), "MOSS")

    def get_audio_features(self, input_features, input_features_mask=None, padding_mask=None):
        # Prompt preparation uses sample lengths. The encoder uses the per-chunk frame mask.
        if (
            input_features.ndim != 3 or input_features_mask is None
            or input_features_mask.shape != (input_features.size(0), input_features.size(2))
        ):
            raise ValueError("MOSS requires an input_features_mask with one value per audio frame")
        frames = self.model.audio_tower(input_features)
        batch, length, channels = frames.shape
        merge = self.merge_size
        aligned = F.pad(frames, (0, 0, 0, -length % merge))
        groups = aligned.reshape(batch, -1, merge * channels)
        lengths = (input_features_mask.to(frames.device).sum(-1) + 2 * merge - 1) // (2 * merge)
        visible = torch.arange(groups.size(1), device=frames.device)[None] < lengths[:, None]
        return self.model.multi_modal_projector(groups[visible])
