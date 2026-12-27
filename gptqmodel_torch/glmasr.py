# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone GLM-ASR with its rotary log-Mel encoder and packed text decoder."""

import torch
from torch import nn

from .audio_text import _AudioProjector, _AudioTokenDecoder, normalize_audio_checkpoint
from .llama import _positive_float, _positive_int
from .llava import _VisionMLP
from .log_mel_encoder import _AudioAttention, log_mel_convolutions, log_mel_frames
from .nn import rotary_cos_sin


class _GlmAsrAttention(_AudioAttention):
    output_projection_name = "out"


class _GlmAsrLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.self_attn = _GlmAsrAttention(
            width, config["attention_heads"], kv_heads=config["key_value_heads"],
        )
        self.input_layernorm = nn.LayerNorm(width)
        self.post_attention_layernorm = nn.LayerNorm(width)
        self.mlp = _VisionMLP(config)

    def forward(self, x, rotary):
        x = x + self.self_attn(self.input_layernorm(x), None, rotary=rotary)
        return x + self.mlp(self.post_attention_layernorm(x))


class _GlmAsrEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config["hidden_size"], config["attention_heads"]
        if width % heads or config.get("head_dim", width // heads) != width // heads:
            raise ValueError("GLM-ASR audio heads must cover hidden_size")
        rope = config.get("rope_parameters") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
            raise ValueError("GLM-ASR audio encoder requires default rotary")
        fraction = _positive_float(rope.get("partial_rotary_factor", config["partial_rotary_factor"]),
                                   "audio partial_rotary_factor")
        self.rotary_width = int(width // heads * fraction)
        if fraction > 1 or self.rotary_width < 2 or self.rotary_width % 2:
            raise ValueError("GLM-ASR audio rotary width must be positive, even, and within each head")
        self.theta = _positive_float(rope.get("rope_theta", 10000.0), "audio rope_theta")
        self.conv1, self.conv2 = log_mel_convolutions(config["mel_bins"], width)
        self.layers = nn.ModuleList(_GlmAsrLayer(config) for _ in range(config["layers_hidden"]))
        self.norm = nn.LayerNorm(width)

    def forward(self, input_features):
        if input_features.ndim != 3 or input_features.size(1) != self.conv1.in_channels:
            raise ValueError("GLM-ASR input_features must have shape [audio, mel_bins, frames]")
        x = log_mel_frames(input_features.to(self.conv1.weight), self.conv1, self.conv2)
        powers = torch.arange(0, self.rotary_width, 2, device=x.device, dtype=torch.float32) / self.rotary_width
        positions = torch.arange(x.size(1), device=x.device)[None]
        cos, sin = rotary_cos_sin(positions, (self.theta**powers).reciprocal(), x.dtype)
        rotary = (cos.unsqueeze(1), sin.unsqueeze(1))
        for layer in self.layers:
            x = layer(x, rotary)
        return self.norm(x)


class StandaloneGlmAsr(_AudioTokenDecoder):
    audio_options = frozenset({"input_features_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "glmasr" or config.get("architectures") not in (
            None, [], ["GlmAsrForConditionalGeneration"],
        ):
            raise ValueError("Expected GlmAsrForConditionalGeneration")
        self.config = config.copy()
        audio = {
            "model_type": "glmasr_encoder", "hidden_size": 1280, "intermediate_size": 5120,
            "attention_heads": 20, "layers_hidden": 32,
            "mel_bins": 128, "hidden_act": "gelu", "partial_rotary_factor": 0.5,
            **(config.get("audio_config") or {}),
        }
        if audio.get("key_value_heads") is None:
            audio["key_value_heads"] = audio["attention_heads"]
        text = {
            "model_type": "llama", "vocab": 59264, "hidden_size": 2048, "intermediate_size": 6144,
            "layers_hidden": 28, "attention_heads": 16, "key_value_heads": 4,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-5, **(config.get("text_config") or {}),
        }
        if audio["model_type"] != "glmasr_encoder" or text["model_type"] != "llama":
            raise ValueError("GLM-ASR requires its rotary audio encoder and a Llama text decoder")
        for key in ("hidden_size", "intermediate_size", "attention_heads", "key_value_heads",
                    "layers_hidden", "mel_bins"):
            _positive_int(audio[key], "audio " + key)
        if audio["intermediate_size"] != 4 * audio["hidden_size"]:
            raise ValueError("GLM-ASR projector requires groups of four encoder frames")
        text_width = _positive_int(text.get("hidden_size"), "text hidden_size")
        vocab = _positive_int(text.get("vocab"), "text vocab_size")
        self.audio_token_id = config.get("audio_token_id", 59260)
        if type(self.audio_token_id) is not int or not 0 <= self.audio_token_id < vocab:
            raise ValueError("GLM-ASR audio_token_id must identify a token in the text vocabulary")
        self.tied_weights = config.get("tie_word_embeddings", True)
        text.update(tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))
        self.model = nn.Module()
        self.model.audio_tower = _GlmAsrEncoder(audio)
        self.model.multi_modal_projector = _AudioProjector(
            audio["intermediate_size"], text_width, config.get("projector_hidden_act", "gelu"),
            inner_width=2 * text_width, bias=True,
        )
        self._attach_decoder(text)

    @staticmethod
    def normalize_checkpoint_index(index):
        index = normalize_audio_checkpoint(index, "GLM-ASR")
        # The released Whisper-style encoder keeps ``fc1``/``fc2``; the
        # vendored port writes the canonical ``up``/``down`` leaves.
        from .checkpoint import rename_checkpoint_keys

        return rename_checkpoint_keys(
            index,
            lambda name: (
                name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
                if name.startswith("model.audio_tower.") else name
            ),
            "GLM-ASR audio",
        )

    def get_audio_features(self, input_features, input_features_mask=None):
        if (
            input_features.ndim != 3 or input_features_mask is None
            or input_features_mask.shape != (input_features.size(0), input_features.size(2))
        ):
            raise ValueError("GLM-ASR requires an input_features_mask with one value per audio frame")
        # The padded mel frames participate in the encoder. The feature mask
        # selects projected rows after the convolution and four-frame merge.
        frame_count = (input_features.size(2) + 1) // 2
        if frame_count < 4 or frame_count % 4:
            raise ValueError("GLM-ASR input must pad to a whole four-frame encoder group")
        frames = self.model.audio_tower(input_features)
        merged = frames.reshape(frames.size(0), frame_count // 4, 4 * frames.size(2))
        projected = self.model.multi_modal_projector(merged)
        lengths = ((input_features_mask.to(projected.device).sum(-1) + 1) // 2) // 4
        visible = torch.arange(projected.size(1), device=projected.device)[None] < lengths[:, None]
        return projected[visible]
