# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared image, video and mel audio generation for Nemotron 3 Nano Omni."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .dimensions import model_dimensions
from .llama import _positive_int, _RMSNorm
from .llava import _ExpandedPromptPrefill, _ImageTokenDecoder, _Projector
from .nemotron_h import StandaloneNemotronH
from .parakeet import ParakeetEncoder
from .radio_config import c_radio_config
from .tile_encoder import _TileBlock, tile_checkpoint_name
from .vision_patches import compute_retention_mask, patch_windows


_RADIO_ROOT = "vision_model.radio_model.model."
_BLOCKS = "vision_model.blocks."
_AUDIO_SOURCE = "sound_encoder.encoder."
_AUDIO_TOWER = "audio_tower."
_AUDIO_FRONTEND = _AUDIO_TOWER + "feature_extractor."
_ALIASES = (
    (_RADIO_ROOT + "patch_generator.embedder.", "vision_model.patch_projection."),
    (_RADIO_ROOT + "patch_generator.video_embedder.", "vision_model.video_projection."),
    (_RADIO_ROOT + "patch_generator.pos_embed", "vision_model.position_embedding"),
    (_RADIO_ROOT + "patch_generator.cls_token.token", "vision_model.prefix_tokens"),
    (_RADIO_ROOT + "blocks.", _BLOCKS),
    ("mlp1.0.", "projector.layer_norm."),
    ("mlp1.1.", "projector.linear_1."),
    ("mlp1.3.", "projector.linear_2."),
    (_AUDIO_SOURCE, _AUDIO_TOWER),
    ("sound_projection.norm.", "audio_projector.layer_norm."),
    ("sound_projection.linear1.", "audio_projector.linear_1."),
    ("sound_projection.linear2.", "audio_projector.linear_2."),
)
_EXPORT_ALIASES = tuple((new, old) for old, new in _ALIASES) + (
    ("language_model.model.", "language_model.backbone."),
)


def _alias(name, aliases):
    for old, new in aliases:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def _radio_settings(config):
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("Nemotron Omni requires a C-RADIO vision configuration")
    vision = model_dimensions(c_radio_config(vision))
    if vision.get("model_type") not in (None, "radio") or not vision.get("separate_video_embedder", True):
        raise ValueError("Nemotron Omni requires C-RADIO with separate video patches")
    if (vision.get("layerscale_value", 1.0) != 1.0 or vision.get("use_swiglu_ffn", False)
            or not vision.get("qkv_bias", True) or vision.get("channels", 3) != 3):
        raise ValueError("Unsupported Nemotron Omni C-RADIO block configuration")
    return vision


class _RadioEncoder(nn.Module):
    def __init__(self, config, temporal):
        super().__init__()
        width = _positive_int(config.get("hidden_size"), "RADIO hidden_size")
        self.patch = patch = _positive_int(config.get("patch_size", 16), "RADIO patch_size")
        self.side = _positive_int(config.get("max_img_size", 2048), "RADIO max_img_size") // patch
        self.temporal = temporal
        if self.side < 1:
            raise ValueError("C-RADIO position table must include at least one patch")
        prefix = config.get("num_cls_tokens", 3) + config.get("num_registers", 7)
        self.patch_projection = nn.Linear(3 * patch**2, width, bias=False)
        self.video_projection = nn.Linear(self.patch_projection.in_features * temporal, width, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(1, self.side**2, width))
        self.prefix_tokens = nn.Parameter(torch.empty(prefix, width))
        block = {
            "hidden_size": width, "attention_heads": _positive_int(config.get("attention_heads"), "RADIO attention_heads"),
            "intermediate_size": int(width * config.get("mlp_ratio", 4.0)),
            "layer_norm_eps": config.get("layer_norm_eps", 1e-6),
            "hidden_act": config.get("hidden_act", "gelu"),
        }
        depth = _positive_int(config.get("layers_hidden"), "RADIO num_hidden_layers")
        self.blocks = nn.Sequential(*(_TileBlock(block) for _ in range(depth)))

    def _encode(self, patches, grid, projection):
        rows, columns = grid
        table = self.position_embedding.unflatten(1, (self.side, self.side)).movedim(-1, 1)
        size = max(grid)
        table = F.interpolate(table, (size, size), mode="bilinear", align_corners=False)
        positions = table[:, :, :rows, :columns].flatten(2).transpose(1, 2)
        features = projection(patches.to(projection.weight)) + positions
        prefix = self.prefix_tokens.expand(features.size(0), -1, -1)
        return self.blocks(torch.cat((prefix, features), dim=1))[:, prefix.size(1):]

    def encode_image(self, patches, grid):
        return self._encode(patches.unsqueeze(0), grid, self.patch_projection)[0]

    def encode_video(self, frames, grid):
        padding = -frames.size(0) % self.temporal
        if padding:
            frames = torch.cat((frames, frames[-1:].expand(padding, -1, -1, -1)))
        frames = frames.to(self.video_projection.weight).reshape(-1, 3 * self.temporal, *frames.shape[-2:])
        patches = F.unfold(frames, kernel_size=self.patch, stride=self.patch).transpose(1, 2)
        return self._encode(patches, grid, self.video_projection)


class _MediaProjector(_Projector):
    def __init__(self, width, intermediate, output):
        super().__init__(width, intermediate, False, "relu2", out_features=output)
        self.layer_norm = _RMSNorm(width, 1e-5)

    def forward(self, features):
        return super().forward(self.layer_norm(features))


class _NemotronOmniPrefill(_ExpandedPromptPrefill):
    def expand_inputs(self, input_ids, mask, values):
        embeds, retention = self.model._prepare_media(input_ids, **values)
        return embeds, mask if retention is None else mask[:, retention]


class StandaloneNemotronOmni(_ImageTokenDecoder):
    family = "nemotronh_nano_omni_reasoning_v3"
    vision_options = frozenset({
        "image_grid_hw", "pixel_values_videos", "input_features", "input_features_mask",
    })
    prefill_class = _NemotronOmniPrefill
    tied_embedding_key = "language_model.model.embeddings.weight"
    tied_head_key = "language_model.lm_head.weight"
    activation_dtype_key = tied_embedding_key
    keep_in_fp32 = StandaloneNemotronH.keep_in_fp32
    auxiliary_tensor_prefixes = (_AUDIO_FRONTEND, "vision_model.radio_model.input_conditioner.")

    @classmethod
    def from_packed_index(cls, config, index):
        # Earlier standalone checkpoints could omit the optional audio tower.
        has_audio = any(
            name.startswith((_AUDIO_SOURCE, _AUDIO_TOWER))
            and not name.startswith((_AUDIO_SOURCE + "feature_extractor.", _AUDIO_FRONTEND))
            for name in index.keys()
        )
        return cls(config, use_audio=has_audio)

    from_dense_index = from_packed_index

    def __init__(self, config, *, use_audio=True):
        super().__init__()
        if config.get("architectures") not in (None, [], ["NemotronH_Nano_Omni_Reasoning_V3"]):
            raise ValueError("Unsupported standalone Nemotron Omni architecture")
        self.config = config
        text = config.get("text_config", config.get("llm_config"))
        if not isinstance(text, dict) or text.get("model_type") != "nemotron_h":
            raise ValueError("Nemotron Omni requires a Nemotron-H decoder")
        self.language_model = StandaloneNemotronH(dict(text, quantization_config=config.get("quantization_config")))
        self.tied_weights = self.language_model.config.get("tie_word_embeddings", False)
        self._text_forward = self.language_model.forward
        self._text_dispatch = self.language_model.continuous_dispatch

        vision = _radio_settings(config)
        temporal = _positive_int(
            vision.get("video_temporal_patch_size", config.get("video_temporal_patch_size", 2)),
            "RADIO video_temporal_patch_size",
        )
        if temporal < 2 or config.get("video_temporal_patch_size", temporal) != temporal:
            raise ValueError("Nemotron Omni requires matching temporal patch sizes of at least two frames")
        self.vision_model = _RadioEncoder(vision, temporal)
        ratio = config.get("downsample_ratio", 0.5)
        if type(ratio) not in (int, float) or not 0 < ratio <= 1:
            raise ValueError("Nemotron Omni downsample_ratio must be a reciprocal integer")
        reciprocal = 1 / ratio
        if not reciprocal.is_integer() or reciprocal > self.vision_model.side:
            raise ValueError("Nemotron Omni downsample_ratio must be a reciprocal within the patch grid")
        self.merge = int(reciprocal)
        self.ps_version = config.get("ps_version", "v2")
        if self.ps_version not in ("v1", "v2"):
            raise ValueError("Nemotron Omni ps_version must be v1 or v2")
        self.image_token_id = config.get("image_token_id", config.get("img_context_token_id"))
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < text["vocab"]:
            raise ValueError("Nemotron Omni requires an image placeholder token in the text vocabulary")
        self.pruning = config.get("video_pruning_rate", 0.0)
        if type(self.pruning) not in (int, float) or not 0 <= self.pruning <= 1:
            raise ValueError("Nemotron Omni video_pruning_rate must lie between zero and one")
        width = vision["hidden_size"] * self.merge**2
        self.projector = _MediaProjector(width, _positive_int(config.get("projector_hidden_size"), "projector_hidden_size"), text["hidden_size"])

        audio = config.get("audio_config")
        if audio is None:
            audio = config.get("sound_config")
        self.audio_tower = self.audio_projector = None
        if not use_audio or audio is None:
            self.auxiliary_tensor_prefixes += (_AUDIO_TOWER, "audio_projector.", "sound_encoder.", "sound_projection.")
        else:
            if not isinstance(audio, dict) or audio.get("model_type") not in (None, "parakeet", "parakeet_encoder"):
                raise ValueError("Nemotron Omni requires a Parakeet audio encoder")
            self.audio_token_id = config.get("audio_token_id", config.get("sound_context_token_id"))
            if (type(self.audio_token_id) is not int or not 0 <= self.audio_token_id < text["vocab"]
                    or self.audio_token_id == self.image_token_id):
                raise ValueError("Nemotron Omni requires a distinct audio placeholder in the text vocabulary")
            self.audio_tower = ParakeetEncoder(audio)
            self.audio_projector = _MediaProjector(
                self.audio_tower.subsampling.linear.out_features,
                _positive_int(audio.get("projection_hidden_size", 4096), "audio projection_hidden_size"),
                text["hidden_size"],
            )
        self.eval()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: tile_checkpoint_name(_alias(name, _ALIASES), _BLOCKS), "Nemotron Omni",
        )
        return self.language_model.normalize_checkpoint_index(index, prefix="language_model.")

    def checkpoint_export_key(self, name):
        return _alias(tile_checkpoint_name(name, _BLOCKS, export=True), _EXPORT_ALIASES)

    def _project(self, features, grid):
        packed = patch_windows(features, grid, (self.merge, self.merge)).flatten(-2)
        if self.ps_version == "v1":
            groups = tuple(dimension // self.merge for dimension in grid)
            packed = packed.unflatten(-2, groups).transpose(-2, -3).flatten(-3, -2)
        return self.projector(packed)

    def _validate_grid(self, grid):
        if any(value < self.merge or value % self.merge for value in grid):
            raise ValueError("Nemotron Omni patch grids must be positive multiples of the spatial merge size")

    def _images(self, pixels, grids, slots):
        if (grids is None or grids.ndim != 2 or grids.size(1) != 2 or not grids.size(0)
                or grids.is_floating_point() or grids.is_complex() or grids.dtype == torch.bool):
            raise ValueError("image_grid_hw must contain one integer height and width per packed image")
        grids = grids.tolist()
        for grid in grids:
            self._validate_grid(grid)
        counts = [rows * columns for rows, columns in grids]
        width = self.vision_model.patch_projection.in_features
        if pixels.shape != (sum(counts), width) or not pixels.is_floating_point():
            raise ValueError("Packed image patches must match image_grid_hw and the C-RADIO patch width")
        self.validate_media_groups(
            slots, [count // self.merge**2 for count in counts], "Image placeholder counts must match each text row",
        )
        parts = pixels.split(counts)
        return torch.cat([self._project(self.vision_model.encode_image(part, grid), grid)
                          for part, grid in zip(parts, grids, strict=True)])

    def _video(self, frames, slots):
        if slots.size(0) != 1:
            raise ValueError("Nemotron Omni video requires one input_ids row")
        patch = self.vision_model.patch
        if (frames.ndim != 4 or not frames.size(0) or frames.size(1) != 3
                or not frames.is_floating_point() or any(size % patch for size in frames.shape[-2:])):
            raise ValueError("Prepared video must have shape [frames, 3, height, width] with complete patches")
        grid = tuple(size // patch for size in frames.shape[-2:])
        self._validate_grid(grid)
        tubes = math.ceil(frames.size(0) / self.vision_model.temporal)
        if slots.sum().item() != tubes * math.prod(grid) // self.merge**2:
            raise ValueError("Video placeholder count must match the unpruned temporal features")
        features = self._project(self.vision_model.encode_video(frames, grid), grid).flatten(0, 1)
        if not self.pruning:
            return features, None
        keep = compute_retention_mask(features, tubes, self.pruning)
        retention = torch.ones_like(slots, dtype=torch.bool)
        retention[slots] = keep
        return features[keep], retention[0]

    def _audio(self, features, mask, slots):
        patch = self.audio_tower.subsampling
        if (features.ndim != 3 or not features.size(0) or not features.size(1)
                or features.size(2) != patch.mel_bins or not features.is_floating_point()):
            raise ValueError("Audio input_features must have shape [clips, frames, mel_bins]")
        lengths = None
        if mask is not None:
            if mask.shape != features.shape[:2] or not ((mask == 0) | (mask == 1)).all():
                raise ValueError("Audio input_features_mask must be a binary mask covering the mel frames")
            mask = mask.to(device=patch.linear.weight.device, dtype=torch.bool)
            lengths = mask.sum(-1)
            if not lengths.all() or (mask[:, 1:] & ~mask[:, :-1]).any():
                raise ValueError("Audio clips require nonempty, right-padded frame masks")
        size = (features.size(1) + patch.factor - 1) // patch.factor
        if lengths is None:
            counts = [size] * features.size(0)
        else:
            # The Omni processor budgets a terminal frame before subsampling.
            counts = (lengths // patch.factor + 1).clamp_max(size).tolist()
        self.validate_media_groups(slots, counts, "Audio placeholder counts must match each text row")
        projected = self.audio_projector(self.audio_tower(features, lengths))
        if lengths is None:
            return projected.flatten(0, 1)
        return torch.cat([clip[:count] for clip, count in zip(projected, counts, strict=True)])

    def _prepare_media(
        self, input_ids, *, pixel_values=None, image_grid_hw=None, pixel_values_videos=None,
        input_features=None, input_features_mask=None,
    ):
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError("Image and video placeholders must be supplied in separate calls")
        if image_grid_hw is not None and pixel_values is None:
            raise ValueError("image_grid_hw requires packed image patches")
        if input_features_mask is not None and input_features is None:
            raise ValueError("input_features_mask requires prepared log-mel frames")
        if pixel_values is None and pixel_values_videos is None and input_features is None:
            return None, None
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("Nemotron Omni media requires input_ids with shape [batch, sequence]")
        slots = input_ids == self.image_token_id
        features = retention = None
        if pixel_values is not None:
            features = self._images(pixel_values, image_grid_hw, slots)
        elif pixel_values_videos is not None:
            features, retention = self._video(pixel_values_videos, slots)
        if retention is not None:
            input_ids, slots = input_ids[:, retention], slots[:, retention]
        embeds = self.get_input_embeddings()(input_ids)
        if features is not None:
            embeds = self.merge_features(embeds, slots, features)
        if input_features is not None:
            if self.audio_tower is None:
                raise ValueError("This Nemotron Omni checkpoint has no Parakeet audio encoder")
            slots = input_ids == self.audio_token_id
            embeds = self.merge_features(embeds, slots, self._audio(input_features, input_features_mask, slots),
                                         modality="audio")
        return embeds, retention

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, pixel_values=None, image_grid_hw=None, pixel_values_videos=None,
        input_features=None, input_features_mask=None,
    ):
        if pixel_values is not None or pixel_values_videos is not None or input_features is not None:
            if inputs_embeds is not None or (cache is not None and cache.get_seq_length()):
                raise ValueError("Prepared media requires an initial prefill from input_ids")
        embeds, retention = self._prepare_media(
            input_ids, pixel_values=pixel_values, image_grid_hw=image_grid_hw, pixel_values_videos=pixel_values_videos,
            input_features=input_features, input_features_mask=input_features_mask,
        )
        if embeds is not None:
            input_ids, inputs_embeds = None, embeds
        if retention is not None:
            if attention_mask is not None:
                attention_mask = attention_mask[:, retention]
            if position_ids is not None:
                position_ids = position_ids[:, retention]
        return self._text_forward(
            input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            inputs_embeds=inputs_embeds,
        )
