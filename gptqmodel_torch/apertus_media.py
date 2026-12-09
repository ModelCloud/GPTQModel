# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Apertus 1.5 text generation with discrete image and audio input codes."""

import re

import torch
import torch.nn.functional as F
from torch import nn

from .apertus import StandaloneApertus1p5Text
from .checkpoint import rename_checkpoint_keys
from .llava import _ImageTokenDecoder
from .model_config import _positive_int
from .wav_tokenizer import WavTokenizerEncoder


_VISION_PREFIX = "model.vision_tokenizer.encoder."
_RELEASE_STAGES = re.compile(r"down\.(\d+)\.(?:(block|attn)\.(\d+)\.|(downsample)\.)")


def _canonical_name(name):
    if not name.startswith(_VISION_PREFIX):
        return name
    field = name.removeprefix(_VISION_PREFIX)
    match = _RELEASE_STAGES.match(field)
    if match is None:
        return name
    stage, kind, block, downsample = match.groups()
    owner = downsample or f"layers.{block}.{'resnet' if kind == 'block' else 'attention'}"
    return f"{_VISION_PREFIX}stages.{stage}.{owner}.{field[match.end():]}"


def _group_norm(width):
    return nn.GroupNorm(32, width, eps=1e-6)


class _SpatialResidual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm1, self.norm2 = _group_norm(inputs), _group_norm(outputs)
        self.conv1, self.conv2 = nn.Conv2d(inputs, outputs, 3, padding=1), nn.Conv2d(outputs, outputs, 3, padding=1)
        self.nin_shortcut = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x):
        hidden = self.conv1(F.silu(self.norm1(x)))
        return self.nin_shortcut(x) + self.conv2(F.silu(self.norm2(hidden)))


class _SpatialAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = _group_norm(width)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(width, width, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        q, k, v = (proj(h).flatten(2).transpose(1, 2).unsqueeze(1) for proj in (self.q, self.k, self.v))
        attended = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj_out(attended.squeeze(1).transpose(1, 2).reshape_as(x))


class _SpatialDownsample(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _SpatialStage(nn.Module):
    def __init__(self, inputs, width, count, attention, downsample):
        super().__init__()
        self.layers = nn.Sequential()
        for i in range(count):
            block = nn.Sequential()
            block.add_module("resnet", _SpatialResidual(inputs if i == 0 else width, width))
            if attention:
                block.add_module("attention", _SpatialAttention(width))
            self.layers.append(block)
        self.downsample = _SpatialDownsample(width) if downsample else nn.Identity()

    def forward(self, x):
        return self.downsample(self.layers(x))


class _ImageTokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        config = {
            "in_channels": 3, "base_channels": 256, "latent_channels": 256, "embed_dim": 256,
            "codebook_size": 131072, "resolution": 256, "channel_multiplier": (1, 1, 2, 2, 4),
            "attn_resolutions": (16,), "num_res_blocks": 4, **config,
        }
        for name in (
            "in_channels", "base_channels", "latent_channels", "embed_dim", "codebook_size", "resolution",
            "num_res_blocks",
        ):
            _positive_int(config[name], f"vision_config.{name}")
        multipliers = config["channel_multiplier"]
        attention = config["attn_resolutions"]
        base, latent = config["base_channels"], config["latent_channels"]
        if (
            config.get("model_type") not in (None, "apertus1p5_vision_tokenizer")
            or base % 32 or not isinstance(multipliers, (tuple, list)) or not multipliers
            or any(type(n) is not int or n < 1 for n in multipliers)
            or not isinstance(attention, (tuple, list))
            or any(type(n) is not int or n < 1 for n in attention)
        ):
            raise ValueError("Expected Apertus image tokenizer channel groups and resolution schedule")
        self.factor = 2 ** (len(multipliers) - 1)
        self.codebook_size = config["codebook_size"]
        self.encoder = nn.Module()
        self.encoder.conv_in = nn.Conv2d(config["in_channels"], base, 3, padding=1)
        widths = [base, *(base * n for n in multipliers)]
        self.encoder.stages = nn.Sequential(*(
            _SpatialStage(
                inputs, width, config["num_res_blocks"], config["resolution"] // 2**i in attention,
                i < len(multipliers) - 1,
            )
            for i, (inputs, width) in enumerate(zip(widths[:-1], widths[1:], strict=True))
        ))
        width = widths[-1]
        self.encoder.mid = nn.Sequential()
        self.encoder.mid.add_module("block_1", _SpatialResidual(width, width))
        self.encoder.mid.add_module("attn_1", _SpatialAttention(width))
        self.encoder.mid.add_module("block_2", _SpatialResidual(width, width))
        self.encoder.norm_out = _group_norm(width)
        self.encoder.conv_out = nn.Conv2d(width, latent, 3, padding=1)
        self.quant_conv = nn.Conv2d(latent, config["embed_dim"], 1)
        self.quantize = nn.Module()
        self.quantize.embedding = nn.Linear(config["embed_dim"], self.codebook_size, bias=False)

    def forward(self, pixels):
        enc = self.encoder
        hidden = enc.mid(enc.stages(enc.conv_in(pixels.to(enc.conv_in.weight))))
        vectors = self.quant_conv(enc.conv_out(F.silu(enc.norm_out(hidden)))).flatten(2).transpose(1, 2)
        scores = (self.quantize.embedding(tile).argmax(dim=-1) for tile in vectors.split(128, dim=1))
        return torch.cat(tuple(scores), dim=1)


def _subconfig(config, name):
    value = config.get(f"{name}_config")
    if value is None:
        value = config.get(f"{name}_tokenizer_config", {})
    if not isinstance(value, dict):
        raise ValueError(f"Apertus {name}_config must be an object")
    return value


class StandaloneApertus1p5(_ImageTokenDecoder):
    vision_options = frozenset({"image_sizes", "input_features", "feature_attention_mask", "input_values", "padding_mask"})
    auxiliary_tensor_prefixes = ("model.audio_tokenizer.backbone.", "model.audio_tokenizer.head.")

    def __init__(self, config):
        super().__init__()
        text = config.get("text_config")
        if (
            config.get("model_type") != "apertus1p5"
            or config.get("architectures") not in (None, [], ["Apertus1p5ForConditionalGeneration"])
            or not isinstance(text, dict) or text.get("model_type", "apertus1p5_text") != "apertus1p5_text"
        ):
            raise ValueError("Expected an Apertus1p5ForConditionalGeneration checkpoint")
        self.config = dict(config)
        self.tied_weights = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        self.model = nn.Module()
        self.model.vision_tokenizer = _ImageTokenizer(_subconfig(config, "vision"))
        self.model.audio_tokenizer = WavTokenizerEncoder(_subconfig(config, "audio"))
        self.keep_in_fp32 = frozenset(f"model.{name}" for name in self.model.state_dict())
        self._attach_decoder({
            **text, "model_type": "apertus1p5_text", "tie_word_embeddings": self.tied_weights,
            "quantization_config": config.get("quantization_config"),
        }, StandaloneApertus1p5Text)
        vocab = self.calibration_decoder.config["vocab_size"]
        self.image_id, self.audio_id = config.get("image_token_id", 131079), config.get("audio_token_id", 131085)
        self.image_offset = config.get("image_token_offset", 131272)
        self.audio_offset = config.get("audio_token_offset", 262344)
        if (
            any(type(n) is not int or not 0 <= n < vocab for n in (
                self.image_id, self.audio_id, self.image_offset, self.audio_offset,
            ))
            or self.image_id == self.audio_id
            or self.image_offset + self.model.vision_tokenizer.codebook_size != self.audio_offset
            or self.audio_offset + self.model.audio_tokenizer.codebook_size > vocab
        ):
            raise ValueError("Apertus media placeholders and adjoining codebook ranges must fit the vocabulary")

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, _canonical_name, "Apertus 1.5")

    def _image_codes(self, pixels, sizes):
        tokenizer = self.model.vision_tokenizer
        if (
            not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or not pixels.size(0)
            or not pixels.is_floating_point() or pixels.size(1) != tokenizer.encoder.conv_in.in_channels
            or not isinstance(sizes, torch.Tensor) or sizes.shape != (pixels.size(0), 2)
            or sizes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected padded Apertus image tensors and an integer [images, 2] size tensor")
        codes = []
        factor = tokenizer.factor
        for image, (height, width) in zip(pixels.split(1), sizes.tolist(), strict=True):
            if not factor <= height <= pixels.size(-2) or not factor <= width <= pixels.size(-1):
                raise ValueError("Apertus image sizes must fit the padded tensor and cover at least one code cell")
            codes.append(tokenizer(image[..., :height, :width]).flatten() + self.image_offset)
        return codes

    def _audio_codes(self, waveforms, mask):
        if isinstance(waveforms, torch.Tensor) and waveforms.ndim == 2:
            waveforms = waveforms.unsqueeze(1)
        if (
            not isinstance(waveforms, torch.Tensor) or waveforms.ndim != 3 or waveforms.size(1) != 1
            or not waveforms.size(0) or not waveforms.is_floating_point()
            or not isinstance(mask, torch.Tensor) or mask.shape != (waveforms.size(0), waveforms.size(-1))
            or not ((mask == 0) | (mask == 1)).all()
        ):
            raise ValueError("Expected padded mono Apertus waveforms and a binary sample mask")
        lengths = mask.long().sum(dim=-1)
        valid = torch.arange(mask.size(-1), device=mask.device) < lengths.unsqueeze(-1)
        if not lengths.all() or not torch.equal(mask.bool(), valid):
            raise ValueError("Apertus audio clips require nonempty, right-padded sample masks")
        tokenizer = self.model.audio_tokenizer
        return [
            tokenizer(clip[..., :length]).flatten() + self.audio_offset
            for clip, length in zip(waveforms.split(1), lengths.tolist(), strict=True)
        ]

    def get_image_tokens(self, pixel_values, image_sizes):
        return torch.cat(self._image_codes(pixel_values, image_sizes))

    def get_audio_tokens(self, input_features, feature_attention_mask):
        return torch.cat(self._audio_codes(input_features, feature_attention_mask))

    def media_embeddings(
        self, input_ids, pixel_values, *, image_sizes=None, input_features=None, feature_attention_mask=None,
        input_values=None, padding_mask=None,
    ):
        if (input_features is not None and input_values is not None) or (
            feature_attention_mask is not None and padding_mask is not None
        ):
            raise ValueError("Provide only one Apertus waveform and sample mask")
        audio = input_features if input_values is None else input_values
        audio_mask = feature_attention_mask if padding_mask is None else padding_mask
        ids = input_ids
        for payload, sizes, placeholder, encode in (
            (pixel_values, image_sizes, self.image_id, self._image_codes),
            (audio, audio_mask, self.audio_id, self._audio_codes),
        ):
            if payload is None and sizes is None:
                continue
            if input_ids.ndim != 2:
                raise ValueError("Apertus media prompts require [batch, sequence] input_ids")
            groups = encode(payload, sizes)
            slots = input_ids == placeholder
            self.validate_media_groups(
                slots, (codes.numel() for codes in groups), "Apertus media placeholder groups must match each prompt",
            )
            ids = ids.masked_scatter(slots, torch.cat(groups).to(ids))
        return self.get_input_embeddings()(ids) if ids is not input_ids else None
