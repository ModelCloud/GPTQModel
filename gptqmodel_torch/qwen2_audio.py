# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2-Audio with frame-masked acoustic attention and a packed Qwen2 decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .llama import StandaloneQwen2
from .llava import _activation, _ImageTokenDecoder, _ModalPrefill
from .outputs import DecoderOutput


@dataclass
class AudioDecoderOutput(DecoderOutput):
    attention_mask: torch.Tensor | None = None

    def __iter__(self):
        yield from super().__iter__()
        if self.attention_mask is not None:
            yield "attention_mask"

    def __len__(self):
        return super().__len__() + int(self.attention_mask is not None)

    def __getitem__(self, key):
        if key == "attention_mask" and self.attention_mask is not None:
            return self.attention_mask
        return super().__getitem__(key)

    def to_tuple(self):
        base = super().to_tuple()
        return base if self.attention_mask is None else (*base, self.attention_mask)


class _AudioAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("Audio encoder attention heads must divide its width")
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x, mask):
        q, k, v = (
            proj(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        return self.out_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape_as(x))


class _AudioLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["d_model"]
        inner = config["encoder_ffn_dim"]
        self.self_attn = _AudioAttention(width, config["encoder_attention_heads"])
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.final_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, inner)
        self.fc2 = nn.Linear(inner, width)
        self.activation = _activation(config["activation_function"])

    def forward(self, x, mask):
        x = x + self.self_attn(self.self_attn_layer_norm(x), mask)
        x = x + self.fc2(self.activation(self.fc1(self.final_layer_norm(x))))
        if x.dtype == torch.float16 and not torch.isfinite(x).all():
            limit = torch.finfo(x.dtype).max - 1000
            x = x.clamp(-limit, limit)
        return x


class _AudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["d_model"]
        self.conv1 = nn.Conv1d(config["num_mel_bins"], width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config["max_source_positions"], width)
        self.layers = nn.ModuleList(_AudioLayer(config) for _ in range(config["encoder_layers"]))
        self.layer_norm = nn.LayerNorm(width)

    def forward(self, features, valid_frames):
        expected = 2 * self.embed_positions.num_embeddings
        if features.ndim != 3 or features.shape[1:] != (self.conv1.in_channels, expected):
            raise ValueError(f"input_features must have shape [audio, {self.conv1.in_channels}, {expected}]")
        frames = F.gelu(self.conv2(F.gelu(self.conv1(features.to(self.conv1.weight))))).transpose(1, 2)
        x = frames + self.embed_positions.weight
        mask = torch.arange(x.size(1), device=x.device)[None, :] < valid_frames[:, None]
        for layer in self.layers:
            x = layer(x, mask[:, None, None, :])
        return self.layer_norm(F.avg_pool1d(x.transpose(1, 2), 2).transpose(1, 2))


def _expand_markers(ids, mask, marker, counts, pad_token):
    markers = ids.eq(marker)
    if int(markers.sum()) != len(counts) or (markers & ~mask.bool()).any():
        raise ValueError("Each unexpanded audio marker must have one recording")
    repeats = torch.ones_like(ids)
    repeats[markers] = counts.to(ids)
    width = int(repeats.sum(-1).max())
    left = True
    if ids.size(0) > 1:
        left_pad = bool((mask[:, 0] == 0).any())
        right_pad = bool((mask[:, -1] == 0).any())
        if left_pad and right_pad:
            raise ValueError("Audio batches must use a consistent padding side")
        left = left_pad or not right_pad
    expanded = ids.new_full((ids.size(0), width), pad_token)
    expanded_mask = mask.new_zeros(expanded.shape)
    for row in range(ids.size(0)):
        valid = mask[row].bool()
        values = torch.repeat_interleave(ids[row, valid], repeats[row, valid])
        start = width - values.numel() if left else 0
        expanded[row, start : start + len(values)] = values
        expanded_mask[row, start : start + len(values)] = 1
    return expanded, expanded_mask


class _AudioPrefill(_ModalPrefill):
    def prepare_prompt(self, tokens, context):
        if context.inputs.get("input_features") is None:
            return tokens
        ids = torch.tensor([tokens], device=self.model.device)
        supplied = context.inputs.get("input_ids")
        if supplied is not None and not torch.equal(torch.as_tensor(supplied, device=ids.device).reshape(1, -1), ids):
            raise ValueError("Processor input_ids differ from the submitted prompt")
        if ids.size(1) > 1 and self.model._is_legacy(ids):
            mask = context.inputs.get("attention_mask", torch.ones_like(ids))
            counts = self.model._lengths(context.inputs["feature_attention_mask"])[1]
            expanded, mask = _expand_markers(ids, mask, self.model.audio_token, counts, self.model.pad_token)
            context.inputs.update(input_ids=expanded, attention_mask=mask)
            return expanded[0].tolist()
        return tokens


class StandaloneQwen2Audio(_ImageTokenDecoder):
    processor_options = frozenset({"input_features", "feature_attention_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "qwen2_audio" or config.get("architectures") not in (
            None,
            [],
            ["Qwen2AudioForConditionalGeneration"],
        ):
            raise ValueError("Expected Qwen2AudioForConditionalGeneration")
        self.config = config.copy()
        audio = {
            "d_model": 1280,
            "encoder_ffn_dim": 5120,
            "encoder_attention_heads": 20,
            "encoder_layers": 32,
            "num_mel_bins": 128,
            "max_source_positions": 1500,
            "activation_function": "gelu",
            **(config.get("audio_config") or {}),
        }
        text = {
            "model_type": "qwen2",
            "hidden_size": 4096,
            "intermediate_size": 22016,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 151936,
            **(config.get("text_config") or {}),
        }
        if text["model_type"] != "qwen2" or audio.get("model_type", "qwen2_audio_encoder") != "qwen2_audio_encoder":
            raise ValueError("Qwen2-Audio requires the Qwen2 text and Qwen2-Audio encoder configurations")
        # Qwen2AudioForConditionalGeneration owns a separate output head,
        # including checkpoints whose nested text config requests tying.
        self.tied_weights = False
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.audio_token = config.get("audio_token_index", config.get("audio_token_id", 151646))
        self.pad_token = config.get("pad_token_id") or text.get("pad_token_id") or 0
        self.model = nn.Module()
        self.model.audio_tower = _AudioEncoder(audio)
        self.model.multi_modal_projector = nn.Module()
        self.model.multi_modal_projector.linear = nn.Linear(audio["d_model"], text["hidden_size"])
        self._attach_decoder(text, StandaloneQwen2)

    @staticmethod
    def normalize_checkpoint_index(index):
        aliases = (
            ("language_model.model.", "model.language_model."),
            ("language_model.lm_head.", "lm_head."),
            ("multi_modal_projector.", "model.multi_modal_projector."),
            ("audio_tower.", "model.audio_tower."),
        )
        refs = {}
        for name, ref in index.refs.items():
            for old, new in aliases:
                if name.startswith(old):
                    name = new + name[len(old) :]
                    break
            if name in refs:
                raise ValueError(f"Duplicate Qwen2-Audio checkpoint tensor {name}")
            refs[name] = ref
        return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index

    @staticmethod
    def _lengths(feature_attention_mask):
        if feature_attention_mask is None or feature_attention_mask.ndim != 2:
            raise ValueError("Audio features require a [recordings, frames] feature_attention_mask")
        encoded = (feature_attention_mask.long().sum(-1) + 1) // 2
        return encoded, encoded // 2

    def _is_legacy(self, ids):
        markers = ids.eq(self.audio_token)
        return not (markers[:, 1:] & markers[:, :-1]).any()

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        input_features=None,
        feature_attention_mask=None,
    ):
        if input_features is None or input_ids.size(1) == 1:
            result = self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache
            )
            return AudioDecoderOutput(result.logits, result.cache, attention_mask)
        encoded, counts = self._lengths(feature_attention_mask)
        if feature_attention_mask.shape != (input_features.size(0), input_features.size(-1)):
            raise ValueError("The feature mask must match the number of recordings and frames")
        legacy = self._is_legacy(input_ids)
        if legacy:
            mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
            input_ids, attention_mask = _expand_markers(input_ids, mask, self.audio_token, counts, self.pad_token)
            position_ids = (attention_mask.long().cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)
        audio = self.model.multi_modal_projector.linear(self.model.audio_tower(input_features, encoded))
        valid = torch.arange(audio.size(1), device=audio.device)[None] < counts[:, None]
        markers = input_ids.eq(self.audio_token)
        if int(valid.sum()) != int(markers.sum()):
            raise ValueError("Audio token count does not match the encoded recordings")
        embeds = self.get_input_embeddings()(input_ids)
        if legacy:
            embeds = embeds.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
        embeds = embeds.masked_scatter(markers.unsqueeze(-1), audio[valid].to(embeds))
        result = self._text_forward(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )
        return AudioDecoderOutput(result.logits, result.cache, attention_mask)

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        dispatcher = self._text_dispatch(**kwargs)
        dispatcher.conditional = _AudioPrefill(self)
        return dispatcher
