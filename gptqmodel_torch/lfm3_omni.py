# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LFM3-Omni with request-local media embeddings and speech codebooks."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .lfm2 import export_lfm_mlp_key
from .lfm3 import StandaloneLfm3
from .lfm3_vl import _VISION_ALIASES, StandaloneLfm3Vl
from .lfm_audio import LfmAudioEncoder, dense_lfm_backbone
from .llama import _positive_int, _RMSNorm
from .nn import rms_norm
from .outputs import DecoderOutput


_SPECIAL_TOKENS = {
    "audio_token_id": 125031,
    "audio_out_token_id": 125032,
    "audio_start_token_id": 125012,
    "text_end_token_id": 125014,
    "mixed_start_token_id": 125015,
    "image_token_id": 125030,
    "video_token_id": 125029,
}


@dataclass
class OmniDecoderOutput(DecoderOutput):
    last_hidden_state: torch.Tensor | None = None


class _OmniTextDecoder(StandaloneLfm3):
    def __init__(self, config):
        super().__init__(config, omni_rotary=True)

    def decoder_output(self, hidden, cache):
        return OmniDecoderOutput(self.project_logits(hidden), cache, hidden)


class _Codebook(nn.Module):
    def __init__(self, codes, width, eps):
        super().__init__()
        self.embedding = nn.Embedding(codes, width)
        self.embedding_norm = _RMSNorm(width, eps)

    def score(self, hidden):
        # Codebook norms multiply learned scales before returning to the activation dtype.
        norm = self.embedding_norm
        normalized = (rms_norm(hidden.float(), norm.variance_epsilon) * norm.weight).to(hidden.dtype)
        return F.linear(normalized, self.embedding.weight)


class _DepthDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        depth = {"model_type": "lfm3", **config["depth_config"]}
        if depth["model_type"] != "lfm3":
            raise ValueError("LFM3-Omni requires an LFM3 depth decoder")
        width = depth["hidden_size"]
        self.codebooks = config["codebooks"]
        self.depth_linear = nn.Linear(config["text_config"]["hidden_size"], self.codebooks * width)
        self.mask_embedding = nn.Parameter(torch.empty(width))
        self.model = dense_lfm_backbone(depth, bidirectional=True, omni_rotary=True)
        self.depth_embeddings = nn.ModuleList(
            _Codebook(config["codebook_size"], width, depth.get("norm_eps", 1e-5))
            for _ in range(self.codebooks)
        )

    def forward(self, hidden, codes, masked):
        condition = self.depth_linear(hidden).unflatten(-1, (self.codebooks, -1))
        known = torch.stack([book.embedding(codes[..., i]) for i, book in enumerate(self.depth_embeddings)], dim=-2)
        slots = condition + torch.where(masked.unsqueeze(-1), self.mask_embedding, known)
        layers = self.model(inputs_embeds=slots).last_hidden_state
        return torch.stack([book.score(layers[..., i, :]) for i, book in enumerate(self.depth_embeddings)], dim=-2)


class _AudioProjector(nn.Module):
    def __init__(self, audio_width, text_width):
        super().__init__()
        self.layer_norm = nn.LayerNorm(audio_width)
        self.linear_1 = nn.Linear(audio_width, text_width)
        self.linear_2 = nn.Linear(text_width, text_width)

    def forward(self, features):
        return self.linear_2(F.gelu(self.linear_1(self.layer_norm(features))))


class StandaloneLfm3Omni(StandaloneLfm3Vl):
    """Omni inference on expanded text tokens, log-mel features and vision patches."""

    text_decoder_class = _OmniTextDecoder
    vision_rotary_fp32 = True
    vision_options = StandaloneLfm3Vl.vision_options | {"input_features", "feature_attention_mask", "audio_out_codes"}
    auxiliary_files = ("audio_tokenizer/config.json", "audio_tokenizer/model.safetensors")

    def _attach_decoder(self, text, decoder_class):
        decoder = super()._attach_decoder(text, decoder_class)
        self._text_dispatch_settings = decoder._dispatch_settings
        return decoder

    @staticmethod
    def checkpoint_export_key(name):
        # Preserve the published namespace so the integrated loader can read these packs too.
        if name.startswith("model.vision_tower."):
            for checkpoint, runtime in _VISION_ALIASES:
                name = name.replace(runtime, checkpoint)
        return export_lfm_mlp_key(name.replace(".self_attn.g_proj.", ".self_attn.gate."))

    def __init__(self, config):
        config = {
            **_SPECIAL_TOKENS, "codebooks": 12, "codebook_size": 2017, "audio_eos_code": 2016,
            "interleaved_n_text": 6, "interleaved_n_audio": 12, **config,
        }
        books = _positive_int(config["codebooks"], "codebooks")
        codes = _positive_int(config["codebook_size"], "codebook_size")
        for key in ("interleaved_n_text", "interleaved_n_audio"):
            _positive_int(config[key], key)
        schedule = config.get("maskgit_schedule")
        if schedule is None:
            steps = _positive_int(config.get("maskgit_steps", min(books, 3)), "maskgit_steps")
            share, remainder = divmod(books, steps)
            schedule = [share] * (steps - 1) + [share + remainder] if share else []
        if (not isinstance(schedule, (list, tuple)) or not schedule or
                any(type(count) is not int or count < 1 for count in schedule) or sum(schedule) != books):
            raise ValueError("maskgit_schedule must contain positive counts that sum to num_codebooks")
        if type(config["audio_eos_code"]) is not int or not 0 <= config["audio_eos_code"] < codes:
            raise ValueError("audio_eos_code is outside the speech codebook")
        vocab = config["text_config"]["vocab"]
        ids = [config[name] for name in _SPECIAL_TOKENS]
        if any(type(token) is not int or not 0 <= token < vocab for token in ids) or len(set(ids)) != len(ids):
            raise ValueError("LFM3-Omni requires distinct special token IDs within its text vocabulary")
        merge = config["vision_config"].get("spatial_merge_size", 2)
        if config.get("downsample_factor", 2) != merge:
            raise ValueError("downsample_factor must match the vision spatial merge size")
        super().__init__(config)
        self._reveal_groups = tuple(schedule)
        text_width = config["text_config"]["hidden_size"]
        audio = config["audio_encoder_config"]
        self.model.audio_encoder = LfmAudioEncoder(audio)
        self.model.audio_projector = _AudioProjector(audio.get("hidden_size", 768), text_width)
        self.model.codebook_embedding = nn.Embedding(books * codes, text_width)
        self.model.depth_decoder = _DepthDecoder(config)
        self.eval()

    def get_audio_features(self, input_features, feature_attention_mask=None):
        if input_features.ndim != 3 or not input_features.is_floating_point() or not input_features.numel():
            raise ValueError("Expected input_features as nonempty [clips, mel bins, frames]")
        clips, _, frames = input_features.shape
        if feature_attention_mask is None:
            lengths = torch.full((clips,), frames, dtype=torch.long, device=input_features.device)
        else:
            mask = feature_attention_mask.to(device=input_features.device)
            if mask.shape != (clips, frames) or ((mask != 0) & (mask != 1)).any():
                raise ValueError("feature_attention_mask must be binary with shape [clips, frames]")
            lengths = mask.long().sum(-1)
            if not torch.equal(mask.bool(), torch.arange(frames, device=mask.device)[None] < lengths[:, None]):
                raise ValueError("feature_attention_mask must describe right-padded log-mel features")
        encoded, lengths = self.model.audio_encoder(input_features, lengths)
        valid = torch.arange(encoded.size(1), device=encoded.device)[None] < lengths.to(encoded.device)[:, None]
        return self.model.audio_projector(encoded[valid])

    def get_audio_features_stream(self, input_features, cache=None, is_final=False):
        features, cache = self.model.audio_encoder.stream(input_features, cache, is_final)
        return self.model.audio_projector(features), cache

    def get_audio_out_embeds(self, codes):
        books, size = self.config["codebooks"], self.config["codebook_size"]
        if codes.ndim != 2 or codes.size(-1) != books or codes.dtype not in (torch.int32, torch.int64):
            raise ValueError("audio_out_codes must have shape [frames, codebooks] and integer dtype")
        if ((codes < 0) | (codes >= size)).any():
            raise ValueError("audio_out_codes contains a code outside its codebook")
        offsets = torch.arange(books, device=self.device) * size
        return self.model.codebook_embedding(codes.to(self.device) + offsets).sum(-2)

    def media_embeddings(
        self, input_ids, pixel_values, *, input_features=None, feature_attention_mask=None,
        audio_out_codes=None, **vision_options,
    ):
        embeddings = super().media_embeddings(input_ids, pixel_values, **vision_options)
        if feature_attention_mask is not None and input_features is None:
            raise ValueError("feature_attention_mask requires input_features")
        for token, supplied in (("audio_token_id", input_features), ("audio_out_token_id", audio_out_codes)):
            if supplied is None and (input_ids == self.config[token]).any():
                raise ValueError(f"{token} placeholders require speech data")
        if input_features is not None or audio_out_codes is not None:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            if embeddings is None:
                embeddings = self.get_input_embeddings()(input_ids)
        if input_features is not None:
            audio = self.get_audio_features(input_features, feature_attention_mask)
            embeddings = self.merge_features(embeddings, input_ids == self.config["audio_token_id"], audio)
        if audio_out_codes is not None:
            embeddings = self.merge_features(
                embeddings, input_ids == self.config["audio_out_token_id"], self.get_audio_out_embeds(audio_out_codes),
            )
        return embeddings

    @torch.no_grad()
    def sample_audio_frame(
        self, hidden_state, *, generator=None, temperature=0.0, top_k=None, repetition_penalty=1.0, history=None,
    ):
        """Generate one frame per hidden state using masked codebook prediction."""
        single = hidden_state.ndim == 1
        hidden = hidden_state.unsqueeze(0) if single else hidden_state
        books = self.config["codebooks"]
        if hidden.ndim != 2 or hidden.shape[-1] != self.config["text_config"]["hidden_size"]:
            raise ValueError("Expected one language hidden state per speech frame")
        if not math.isfinite(temperature) or temperature < 0 or not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
            raise ValueError("Speech temperature must be nonnegative and repetition penalty positive")
        size = self.config["codebook_size"]
        if top_k is not None:
            _positive_int(top_k, "speech top_k")
        if history is not None:
            history = history.unsqueeze(0) if single and history.ndim == 2 else history
            if (history.ndim != 3 or history.size(0) != hidden.size(0) or history.size(2) != books or
                    history.dtype not in (torch.int32, torch.int64) or ((history < 0) | (history >= size)).any()):
                raise ValueError("Speech history must contain valid code IDs for every row and codebook")
            history = history.to(device=hidden.device, dtype=torch.long).transpose(1, 2)
        codes = torch.zeros((hidden.size(0), books), device=hidden.device, dtype=torch.long)
        order = torch.arange(books, device=codes.device).expand_as(codes)
        if generator is not None or temperature > 0:
            order = torch.stack([torch.randperm(books, device=codes.device, generator=generator) for _ in codes])
        masked = torch.ones_like(codes, dtype=torch.bool)
        for group in order.split(self._reveal_groups, dim=1):
            indices = group.unsqueeze(-1).expand(-1, -1, size)
            scores = self.model.depth_decoder(hidden, codes, masked).gather(1, indices).float()
            if history is not None and repetition_penalty != 1.0:
                seen = history.gather(1, group.unsqueeze(-1).expand(-1, -1, history.size(-1)))
                repeated = scores.gather(2, seen)
                scores.scatter_(2, seen, torch.where(repeated < 0, repeated * repetition_penalty, repeated / repetition_penalty))
            if temperature > 0:
                scores = scores.flatten(0, 1) / temperature
                if top_k is not None and top_k < size:
                    scores, index = scores.sort(dim=-1, descending=True, stable=True)
                    draw = torch.multinomial(scores[:, :top_k].softmax(dim=-1), 1, generator=generator)
                    choices = index.gather(-1, draw).reshape_as(group)
                else:
                    choices = torch.multinomial(scores.softmax(dim=-1), 1, generator=generator).reshape_as(group)
            else:
                choices = scores.argmax(dim=-1)
            codes.scatter_(1, group, choices)
            masked.scatter_(1, group, False)
        return codes[0] if single else codes

    def continuous_dispatch(self, **kwargs):
        from .lfm3_omni_dispatch import Lfm3OmniDispatch

        return Lfm3OmniDispatch(self, **kwargs)
