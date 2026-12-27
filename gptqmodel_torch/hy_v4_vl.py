# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HY-V4 visual generation from prepared patches and packed sparse MLA."""

from itertools import groupby

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .hunyuan_vl import _HunyuanPatchVision, _vision_checkpoint_key
from .hunyuan_vl_config import validate_patch_vision_config
from .hy_v4 import StandaloneHYV4
from .llama import _RMSNorm
from .llava import _ImageTokenDecoder
from .qwen2_vl import _cached_media_delta, _MultimodalPositions, _store_media_delta, _VisualPrefill
from .qwen3_vl_ops import interleaved_multimodal_rotary


_TEXT_PREFIX = "model.language_model."
_VISION_PREFIX = "model.vision_tower."
_MEDIA_DELTA = "hy_v4_vl_rope_delta"


def _checkpoint_name(name):
    for prefix in ("vit.", "model.vit.", _VISION_PREFIX):
        if name.startswith(prefix):
            key = name.removeprefix(prefix)
            key = key.replace(".mlp.dense_h_to_4h.", ".mlp.fc1.").replace(".mlp.dense_4h_to_h.", ".mlp.fc2.")
            return _VISION_PREFIX + _vision_checkpoint_key(key)
    return _TEXT_PREFIX + name.removeprefix("model.") if name.startswith(
        ("model.layers.", "model.token_embedding.", "model.norm.", "model.hc_head.")
    ) else name


def _vision_config(config, text_width):
    if not isinstance(config, dict) or config.get("model_type") not in (None, "hy_v4_vl", "hy_v4_vl_vision"):
        raise ValueError("Expected an HY-V4 Vision configuration")
    settings = {
        "hidden_size": 1536, "intermediate_size": 6144, "layers_hidden": 40, "attention_heads": 16,
        "channels": 3,
        "interpolate_mode": "bilinear", "hidden_act": "gelu",
        "layer_norm_eps": config.get("rms_norm_eps", 1e-5), **config,
    }
    if settings.get("projector_type", "rmsnorm_mlp_adapter") != "rmsnorm_mlp_adapter":
        raise ValueError("Unsupported HY-V4 vision projector")
    return validate_patch_vision_config(settings, text_width, "HY-V4")


class _HYV4Text(_MultimodalPositions, StandaloneHYV4):
    select_axes = staticmethod(interleaved_multimodal_rotary)

    def __init__(self, config):
        rope = dict(config.get("rope_parameters") or {"rope_type": "default", "rope_theta": 10000.0})
        sections = rope.pop("mrope_section", (12, 10, 10))
        rope.pop("mrope_interleaved", None)
        if (
            not isinstance(sections, (list, tuple)) or len(sections) != 3
            or any(type(width) is not int or width < 0 for width in sections)
            or 2 * sum(sections) != config.get("qk_rope_head_dim", 64)
        ):
            raise ValueError("HY-V4 mrope_section must span the rotary width across three axes")
        self.sections = tuple(sections)
        super().__init__({**config, "rope_parameters": rope})


class _HYV4PatchMerger(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        width, merge = config["hidden_size"], config["patch_grid"].merge_edge
        inner = width * merge**2
        self.before_rms = _RMSNorm(width, config["layer_norm_eps"])
        self.proj_conv = nn.Conv2d(width, inner, merge, stride=merge)
        self.proj_out = nn.Conv2d(inner, text_width, 1)
        self.image_newline = nn.Parameter(torch.zeros(text_width))

    def forward(self, hidden, height, width):
        grid = self.before_rms(hidden).transpose(1, 2).unflatten(-1, (height, width))
        grid = self.proj_out(F.gelu(self.proj_conv(grid))).movedim(1, -1)
        newline = self.image_newline.expand(grid.size(0), grid.size(1), 1, -1)
        return torch.cat((grid, newline), dim=2).flatten(0, 2)


class _HYV4Vision(_HunyuanPatchVision):
    name = "HY-V4"
    single_frame = False
    position_offset = 0.1
    merger_class = _HYV4PatchMerger


class StandaloneHYV4VL(_ImageTokenDecoder):
    family = "hy_v4_vl"
    prefill_class = _VisualPrefill
    vision_options = frozenset({"image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids"})
    auxiliary_tensor_prefixes = ("model.dfly_layers.",)

    def __init__(self, config):
        super().__init__()
        text = config.get("text_config")
        if (
            config.get("model_type") != self.family
            or config.get("architectures") not in (None, [], ["HYV4VLForConditionalGeneration"])
            or not isinstance(text, dict) or text.get("model_type") not in (None, "hy_v4", "hy_v4_vl_text")
        ):
            raise ValueError("Expected an HYV4VLForConditionalGeneration checkpoint")
        self.config = dict(config)
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        self.image_token_id = config.get("image_token_id", 120120)
        self.video_token_id = config.get("video_token_id", 120124)
        if (
            self.image_token_id == self.video_token_id
            or any(type(n) is not int or not 0 <= n < text["vocab"] for n in (
                self.image_token_id, self.video_token_id,
            ))
        ):
            raise ValueError("HY-V4 media token IDs must be distinct and within the vocabulary")
        self.model = nn.Module()
        width = text["hidden_size"]
        self.model.vision_tower = _HYV4Vision(_vision_config(config.get("vision_config"), width), width)
        decoder = self._attach_decoder({
            **text, "model_type": "hy_v4", "architectures": None,
            "quantization_config": config.get("quantization_config"), "tie_word_embeddings": self.tied_weights,
        }, _HYV4Text)
        self.keep_in_fp32 = frozenset(_checkpoint_name(name) for name in decoder.keep_in_fp32)

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_prefixes(index, ((_TEXT_PREFIX, "model."),), self.family)
        index = self.calibration_decoder.normalize_checkpoint_index(index)
        return rename_checkpoint_keys(index, _checkpoint_name, self.family)

    def get_image_features(self, pixel_values, image_grid_thw):
        tower = self.model.vision_tower
        return torch.cat(tower(pixel_values, tower.image_grids(pixel_values, image_grid_thw)))

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def _positions(self, ids, kinds, valid, grids):
        positions = ids.new_ones((3, *ids.shape))
        offsets = []
        merge = self.model.vision_tower.merge
        for row, mask in enumerate(valid):
            offset = 0
            chunks = []
            for kind, run in groupby(kinds[row, mask].tolist()):
                count = sum(1 for _ in run)
                if kind == 0:
                    chunks.append((torch.arange(count, device=ids.device) + offset).expand(3, -1))
                    offset += count
                    continue
                while count:
                    shape = next(grids[kind], None)
                    if shape is None:
                        raise ValueError("HY-V4 requires a patch grid for every media span")
                    height, width = shape[0] // merge, shape[1] // merge + 1
                    cells = height * width
                    if cells > count:
                        raise ValueError("HY-V4 media spans must include the newline for each merged row")
                    y, x = torch.meshgrid(
                        torch.arange(height, device=ids.device), torch.arange(width, device=ids.device), indexing="ij"
                    )
                    chunks.append(torch.stack((torch.zeros_like(x), y, x)).flatten(1) + offset)
                    offset += max(height, width)
                    count -= cells
            if chunks:
                positions[:, row, mask] = torch.cat(chunks, dim=-1)
            offsets.append(offset - ids.size(1))
        if any(next(grid, None) is not None for grid in grids.values()):
            raise ValueError("HY-V4 patch grids exceed the supplied media spans")
        return positions, ids.new_tensor(offsets)[:, None]

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None, mm_token_type_ids=None,
    ):
        payloads = ((pixel_values, image_grid_thw), (pixel_values_videos, video_grid_thw))
        if any((pixels is None) != (grid is None) for pixels, grid in payloads):
            raise ValueError("HY-V4 requires both prepared pixels and a grid for each modality")
        if any(pixels is not None for pixels, _ in payloads):
            if cache is not None and cache.get_seq_length():
                raise ValueError("HY-V4 media inputs must be supplied during prefill")
            if input_ids.ndim != 2 or not input_ids.numel():
                raise ValueError("HY-V4 input_ids must be a nonempty token matrix")
            tower = self.model.vision_tower
            frames = {
                kind: tower.image_grids(pixels, grid) if pixels is not None else []
                for kind, (pixels, grid) in enumerate(payloads, 1)
            }
            kinds = (input_ids == self.image_token_id).long() + 2 * (input_ids == self.video_token_id).long()
            if mm_token_type_ids is not None and (
                not isinstance(mm_token_type_ids, torch.Tensor) or not torch.equal(mm_token_type_ids, kinds)
            ):
                raise ValueError("HY-V4 mm_token_type_ids must identify the image and video placeholders")
            if attention_mask is not None and attention_mask.shape != input_ids.shape:
                raise ValueError("HY-V4 media prefill requires a 2-D mask matching input_ids")
            active = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
            if (kinds.bool() & ~active).any():
                raise ValueError("HY-V4 media placeholders cannot occur in padding")
            media_positions, delta = self._positions(input_ids, kinds, active, {k: iter(v) for k, v in frames.items()})
            embeds = self.get_input_embeddings()(input_ids)
            for kind, (pixels, _) in enumerate(payloads, 1):
                if pixels is not None:
                    embeds = self.merge_features(embeds, kinds == kind, torch.cat(tower(pixels, frames[kind])))
            result = self._text_forward(
                inputs_embeds=embeds, position_ids=media_positions if position_ids is None else position_ids,
                attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            )
            if position_ids is None and result.cache is not None:
                _store_media_delta(result.cache, delta, _MEDIA_DELTA)
            return result
        if position_ids is None and (delta := _cached_media_delta(cache, _MEDIA_DELTA)) is not None:
            position_ids = cache.get_seq_length() + torch.arange(input_ids.size(1), device=input_ids.device) + delta
        return self._text_forward(
            input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache, use_cache=use_cache,
        )
