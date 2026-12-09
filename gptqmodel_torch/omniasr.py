# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone generative OmniASR with waveform conditioning."""

import math

import torch
from torch import nn

from .activations import ACT2FN
from .audio_text import _AudioTokenDecoder, normalize_audio_checkpoint
from .checkpoint_metadata import checkpoint_config
from .llama import _positive_float, _positive_int
from .llama_layers import TwoProjectionMLP
from .log_mel_encoder import _AudioAttention
from .whisper_audio import _pcm_batch


_KERNELS = (10, 3, 3, 3, 3, 2, 2)
_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def _conv_geometry(config):
    kernels = config.get("conv_kernel", _KERNELS)
    strides = config.get("conv_stride", _STRIDES)
    if not isinstance(kernels, (list, tuple)) or not isinstance(strides, (list, tuple)) or (
        not kernels or len(kernels) != len(strides)
    ):
        raise ValueError("OmniASR requires equal, nonempty conv_kernel and conv_stride sequences")
    return tuple(
        (_positive_int(kernel, "conv_kernel"), _positive_int(stride, "conv_stride"))
        for kernel, stride in zip(kernels, strides, strict=True)
    )


def _subsampled_lengths(lengths, geometry):
    for kernel, stride in geometry:
        lengths = (lengths - kernel) // stride + 1
    return lengths


class OmniAsrWaveformProcessor:
    """Normalize mono PCM and expose the sample mask and per-waveform token counts."""

    def __init__(self, processor):
        config = processor.get("feature_extractor") or {}
        if config.get("feature_extractor_type") != "OmniASRFeatureExtractor" or config.get("feature_size", 1) != 1:
            raise ValueError("Expected an OmniASR mono feature extractor configuration")
        if config.get("padding_side", "right") != "right":
            raise ValueError("OmniASR waveform features require right padding")
        self.sampling_rate = _positive_int(config.get("sampling_rate", 16000), "sampling_rate")
        self.padding = float(config.get("padding_value", 0.0))
        self.normalize = config.get("do_normalize", True)
        if not math.isfinite(self.padding) or type(self.normalize) is not bool:
            raise ValueError("Invalid OmniASR padding or normalization configuration")
        self.geometry = _conv_geometry(processor)

    @classmethod
    def from_checkpoint(cls, directory):
        return cls(checkpoint_config(directory, "processor_config.json"))

    @torch.inference_mode()
    def __call__(self, waveform, *, sampling_rate):
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected audio sampled at {self.sampling_rate} Hz")
        waveforms = _pcm_batch(waveform)
        lengths = [pcm.numel() for pcm in waveforms]
        if not min(lengths):
            raise ValueError("Supply a nonempty mono waveform for each OmniASR input")
        device = waveforms[0].device
        audio = torch.full((len(waveforms), 1, max(lengths)), self.padding, device=device, dtype=torch.float32)
        for i, (pcm, length) in enumerate(zip(waveforms, lengths, strict=True)):
            values = pcm.float()
            if self.normalize:
                variance, mean = torch.var_mean(values, correction=0)
                values = (values - mean) * torch.rsqrt(variance + 1e-5)
            audio[i, 0, :length] = values
        valid = torch.arange(audio.size(-1), device=device) < torch.tensor(lengths, device=device)[:, None]
        return {"input_values": audio, "padding_mask": valid.int()}

    def audio_token_counts(self, padding_mask):
        return _subsampled_lengths(padding_mask.sum(dim=-1), self.geometry).clamp_min(0)


class _ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, geometry, config):
        super().__init__()
        kernel, stride = geometry
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride=stride, bias=config["conv_bias"])
        self.layer_norm = nn.LayerNorm(out_channels, eps=config["layer_norm_eps"])
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, x):
        return self.activation(self.layer_norm(self.conv(x).transpose(1, 2))).transpose(1, 2)


class _Subsampling(nn.Module):
    def __init__(self, config, geometry):
        super().__init__()
        dims = config["conv_dim"]
        if not isinstance(dims, (list, tuple)) or len(dims) != len(geometry):
            raise ValueError("OmniASR requires one conv_dim per waveform convolution")
        channels = (1, *(_positive_int(dim, "conv_dim") for dim in dims))
        self.conv_layers = nn.ModuleList(
            _ConvBlock(channels[i], channels[i + 1], shape, config) for i, shape in enumerate(geometry)
        )
        self.layer_norm = nn.LayerNorm(channels[-1], eps=config["layer_norm_eps"])
        self.projection = nn.Linear(channels[-1], config["hidden_size"])

    def forward(self, x):
        x = x.to(self.conv_layers[0].conv.weight)
        for block in self.conv_layers:
            x = block(x)
        return self.projection(self.layer_norm(x.transpose(1, 2)))


class _ConvPositions(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, kernel, groups = (config[key] for key in (
            "hidden_size", "num_conv_pos_embeddings", "num_conv_pos_embedding_groups",
        ))
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=groups)
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, x):
        positions = self.conv(x.transpose(1, 2))[..., :x.size(1)]
        return x + self.activation(positions.transpose(1, 2))


class _AudioFeedForward(TwoProjectionMLP):
    up_name = "intermediate_dense"
    down_name = "output_dense"

    def __init__(self, config):
        super().__init__(config["hidden_size"], config["intermediate_size"], bias=True, linear=nn.Linear)
        self.act_fn = ACT2FN[config["hidden_act"]]


class _EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.layer_norm = nn.LayerNorm(width, eps=eps)
        self.attention = _AudioAttention(width, config["num_attention_heads"], key_bias=True)
        self.final_layer_norm = nn.LayerNorm(width, eps=eps)
        self.feed_forward = _AudioFeedForward(config)

    def forward(self, x, mask):
        x = x + self.attention(self.layer_norm(x), mask)
        return x + self.feed_forward(self.final_layer_norm(x))


class _OmniAsrEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.geometry = _conv_geometry(config)
        self.subsampling = _Subsampling(config, self.geometry)
        self.encode_positions = _ConvPositions(config)
        self.layers = nn.ModuleList(_EncoderLayer(config) for _ in range(config["num_hidden_layers"]))
        self.layer_norm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, input_values, padding_mask):
        if input_values.ndim != 3 or input_values.size(1) != 1:
            raise ValueError("OmniASR input_values must have shape [audio, 1, samples]")
        if _subsampled_lengths(input_values.size(-1), self.geometry) < 1:
            raise ValueError("OmniASR input is shorter than the convolutional receptive field")
        if padding_mask is not None and padding_mask.shape != (input_values.size(0), input_values.size(2)):
            raise ValueError("OmniASR padding_mask must have shape [audio, samples]")
        x = self.subsampling(input_values)
        visible = None
        if padding_mask is not None:
            lengths = _subsampled_lengths(padding_mask.to(x.device).sum(-1), self.geometry)
            visible = torch.arange(x.size(1), device=x.device) < lengths[:, None]
            x = x.masked_fill(~visible.unsqueeze(-1), 0)
        x = self.encode_positions(x)
        mask = None if visible is None else visible[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        return self.layer_norm(x), visible


class StandaloneOmniAsr(_AudioTokenDecoder):
    audio_options = frozenset({"padding_mask"})
    processor_options = frozenset({"input_values", "padding_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "omniasr" or config.get("architectures") not in (
            None, [], ["OmniASRForConditionalGeneration"],
        ):
            raise ValueError("Expected OmniASRForConditionalGeneration")
        self.config = config.copy()
        audio = {
            "model_type": "omniasr_audio", "conv_dim": (512,) * 7, "conv_bias": True, "hidden_size": 1024,
            "hidden_act": "gelu", "intermediate_size": 4096, "num_attention_heads": 16, "num_hidden_layers": 24,
            "num_conv_pos_embeddings": 128, "num_conv_pos_embedding_groups": 16, "layer_norm_eps": 1e-5,
            **(config.get("audio_config") or {}),
        }
        text = {
            "model_type": "llama", "vocab_size": 11984, "hidden_size": 4096, "intermediate_size": 2816,
            "num_hidden_layers": 12, "num_attention_heads": 8, "max_position_embeddings": 8192,
            **(config.get("text_config") or {}),
        }
        if audio["model_type"] != "omniasr_audio" or text["model_type"] != "llama":
            raise ValueError("OmniASR requires its waveform encoder and a Llama text decoder")
        for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
                    "num_conv_pos_embeddings", "num_conv_pos_embedding_groups"):
            _positive_int(audio[key], "audio " + key)
        _positive_float(audio["layer_norm_eps"], "audio layer_norm_eps")
        if type(audio["conv_bias"]) is not bool:
            raise ValueError("OmniASR conv_bias must be a boolean")
        vocab = _positive_int(text["vocab_size"], "text vocab_size")
        self.audio_token_id = config.get("audio_token_id", 10289)
        if type(self.audio_token_id) is not int or not 0 <= self.audio_token_id < vocab:
            raise ValueError("OmniASR audio_token_id must identify a token in the text vocabulary")
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        text.update(tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))
        self.model = nn.Module()
        self.model.audio_tower = _OmniAsrEncoder(audio)
        self.model.multi_modal_projector = nn.Linear(audio["hidden_size"], _positive_int(text["hidden_size"], "text hidden_size"))
        self._attach_decoder(text)

    @staticmethod
    def normalize_checkpoint_index(index):
        return normalize_audio_checkpoint(index, "OmniASR")

    def get_audio_features(self, input_values, padding_mask=None):
        states, visible = self.model.audio_tower(input_values, padding_mask)
        features = self.model.multi_modal_projector(states)
        return features.flatten(0, 1) if visible is None else features[visible]

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False,
                *, input_values=None, padding_mask=None):
        return super().forward(
            input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            input_features=input_values, padding_mask=padding_mask,
        )
