# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Unlimited-OCR with prepared views and a reference-prefix mask."""

from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .deepseek import _fp32_router_keys
from .deepseek_ocr2 import _LANGUAGE_LAYERS, _checkpoint_key, _count_local_views, _OcrSamTower, _OcrText
from .got_ocr2 import _vision_config as _sam_config
from .llama import _positive_int
from .llava import _ImageTokenDecoder, _VisionLayer
from .mixtral import normalize_expert_index
from .ocr_config import deepseek_ocr2_text_config


_VISION = "model.vision_tower.vision_encoder"
_LEGACY_VISION = "model.vision_model."
_PATCH_WEIGHT = _LEGACY_VISION + "embeddings.patch_embedding.weight"


def _release_key(name):
    if name != _PATCH_WEIGHT and name.startswith(_LEGACY_VISION):
        field = name[len(_LEGACY_VISION):]
        if field.startswith("transformer."):
            field = "encoder." + field.removeprefix("transformer.")
        return f"{_VISION}.{field}"
    return _checkpoint_key(name)


def _unlimited_text(config):
    raw = config.get("text_config", config.get("language_config"))
    if not isinstance(raw, dict):
        raise ValueError("Unlimited-OCR requires a text configuration")
    text = {key: value for key, value in raw.items() if key not in ("architectures", "auto_map", "model_type")}
    window = text.pop("sliding_window", config.get("sliding_window", text.get("sliding_window_size", 128)))
    window = _positive_int(window, "Unlimited-OCR sliding_window")
    schedule = text.pop("layer_types", None)
    options = deepseek_ocr2_text_config(dict(config, text_config=text), False)
    depth = options["num_hidden_layers"]
    if schedule is None:
        schedule = ["reference_sliding_attention"] * depth
    if not isinstance(schedule, (list, tuple)) or len(schedule) != depth or any(
        kind not in ("full_attention", "reference_sliding_attention") for kind in schedule
    ):
        raise ValueError("Unlimited-OCR requires one supported attention type per text layer")
    options["reference_window"] = window
    options["reference_layers"] = tuple(kind == "reference_sliding_attention" for kind in schedule)
    return options


class _UnlimitedText(_OcrText):
    dispatch_model_masks = True

    def _dispatch_settings(self, **kwargs):
        # A generated token's KV can lack older generated context that a new prompt must retain.
        return super()._dispatch_settings(**kwargs) | {"prompt_only_prefix": True}

    def run_layers(self, x, input_ids, rotations, masks, cache):
        mask = masks[None]
        window = self.config["reference_window"]
        offset = cache.get_seq_length() if cache is not None else 0
        length = x.size(1)
        reference_mask = mask
        if cache is not None and offset:
            if getattr(cache, "is_paged_dispatch_cache", False):
                prefixes = [request.prompt_length for request in cache.requests]
            else:
                prefixes = [cache.prefill_length]
            if offset + length - min(prefixes) > window:
                keys = torch.arange(offset + length, device=x.device)
                queries = keys[offset:]
                keep = (keys < keys.new_tensor(prefixes)[:, None, None, None]) | (keys > queries[:, None] - window)
                if mask is None:
                    reference_mask = keep
                elif mask.dtype == torch.bool:
                    reference_mask = keep & mask
                else:
                    reference_mask = mask.masked_fill(~keep, torch.finfo(mask.dtype).min)
        elif cache is not None and not getattr(cache, "is_paged_dispatch_cache", False):
            cache.prefill_length = length
        for layer, reference in zip(self.model.layers, self.config["reference_layers"], strict=True):
            x = layer(x, rotations, reference_mask if reference else mask, cache)
        return x


class _UnlimitedVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.side = config["image_size"] // config["patch_size"]
        self.embeddings = nn.Module()
        self.embeddings.class_embedding = nn.Parameter(torch.empty(width))
        self.embeddings.position_embedding = nn.Embedding(1 + self.side**2, width)
        self.pre_layrnorm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_VisionLayer(config) for _ in range(config["num_hidden_layers"]))

    def forward(self, patches):
        batch, width, height, columns = patches.shape
        position = self.embeddings.position_embedding.weight
        if (height, columns) != (self.side, self.side):
            grid = position[1:].reshape(self.side, self.side, width).permute(2, 0, 1)[None]
            resized = F.interpolate(grid.float(), size=(height, columns), mode="bicubic", align_corners=False,
                                    antialias=True).to(position.dtype)
            position = torch.cat((position[:1], resized.flatten(2).transpose(1, 2)[0]))
        cls = self.embeddings.class_embedding.expand(batch, 1, -1)
        hidden = self.pre_layrnorm(torch.cat((cls, patches.flatten(2).transpose(1, 2)), dim=1) + position)
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        return torch.cat((hidden[:, 1:], patches.flatten(2).transpose(1, 2)), dim=-1)


def _vision_configs(vision):
    if not isinstance(vision, dict):
        raise ValueError("Unlimited-OCR requires a vision configuration")
    sam_options = vision.get("sam_config")
    clip_options = vision.get("encoder_config")
    if vision.get("model_type") == "vision":
        widths = vision.get("width", {})
        sam_source = widths.get("sam_vit_b", {})
        clip_source = widths.get("clip-l-14-224", {})
        sam_options = {"image_size": vision.get("image_size", 1024), **{
            target: sam_source[source] for source, target in (
                ("width", "hidden_size"), ("heads", "num_attention_heads"), ("layers", "num_hidden_layers"),
                ("downsample_channels", "downsample_channels"), ("global_attn_indexes", "global_attn_indexes"),
            ) if source in sam_source
        }}
        clip_options = {target: clip_source[source] for source, target in (
            ("width", "hidden_size"), ("heads", "num_attention_heads"), ("layers", "num_hidden_layers"),
            ("image_size", "image_size"), ("patch_size", "patch_size"),
        ) if source in clip_source}
    sam = _sam_config(sam_options, "unlimited_ocr_sam_vision_model", "Unlimited-OCR")
    clip = {
        "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16,
        "image_size": 224, "patch_size": 14, "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
        **(clip_options or {}),
    }
    return sam, clip


class StandaloneUnlimitedOcr(_ImageTokenDecoder):
    """Decode tokenized Unlimited-OCR prompts with prepared image views."""

    vision_options = frozenset({"pixel_values_local", "num_local_patches", "patches_grid"})
    auxiliary_tensor_keys = (_PATCH_WEIGHT,)
    tied_weights = False

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") not in ("unlimited_ocr", "unlimited-ocr") or config.get("architectures") not in (
            None, [], ["UnlimitedOCRForCausalLM"], ["UnlimitedOcrForConditionalGeneration"],
        ):
            raise ValueError("Expected an Unlimited-OCR checkpoint")
        self.config = dict(config)
        text = _unlimited_text(config)
        self.image_token_id = config.get("image_token_id", 128815)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < text["vocab_size"]:
            raise ValueError("Unlimited-OCR image token ID must be within the decoder vocabulary")
        sam, clip = _vision_configs(config.get("vision_config"))
        channels = sam.get("downsample_channels", (512, 1024))
        if not isinstance(channels, (tuple, list)) or len(channels) != 2 or channels[-1] != clip["hidden_size"]:
            raise ValueError("Unlimited-OCR SAM and CLIP vision widths must match")
        self.patch_stride = 4 * sam["patch_size"]
        self.image_size = sam["image_size"]
        self.image_channels = sam["num_channels"]
        self.vision_width = clip["hidden_size"]
        if self.image_size % self.patch_stride:
            raise ValueError("Unlimited-OCR global images must contain complete downsampled patches")
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.sam_encoder = _OcrSamTower(sam, channels)
        self.model.vision_tower.vision_encoder = _UnlimitedVisionEncoder(clip)
        self.model.multi_modal_projector = nn.Linear(2 * self.vision_width, text["hidden_size"])
        self.model.image_newline = nn.Parameter(torch.empty(text["hidden_size"]))
        self.model.view_separator = nn.Parameter(torch.empty(text["hidden_size"]))
        self._attach_decoder(text, _UnlimitedText)
        self.keep_in_fp32 = _fp32_router_keys(self, layers=_LANGUAGE_LAYERS)
        self._experts = text["n_routed_experts"], text["hidden_size"], text["moe_intermediate_size"]

    def normalize_checkpoint_index(self, index):
        refs = rename_checkpoint_keys(index, _release_key, "Unlimited-OCR").refs.copy()
        for i in range(len(self.model.vision_tower.vision_encoder.encoder.layers)):
            root = f"{_VISION}.encoder.layers.{i}.self_attn."
            for parameter, tail in (("bias", ()), ("weight", (self.vision_width,))):
                source = root + f"qkv_proj.{parameter}"
                targets = [(root + f"{projection}_proj.{parameter}", self.vision_width) for projection in "qkv"]
                split_checkpoint_rows(refs, source, targets, tail)
        return normalize_expert_index(CheckpointIndexView(refs), *self._experts, "Unlimited-OCR", layers=_LANGUAGE_LAYERS)

    def _view_groups(self, pixels, local, counts, grids):
        if pixels is None:
            raise ValueError("Unlimited-OCR requires global pixel_values")
        for value in (pixels, local):
            if value is None:
                continue
            if (not isinstance(value, torch.Tensor) or value.ndim != 4 or value.size(1) != self.image_channels
                or value.size(-1) != value.size(-2) or not value.size(-1) or value.size(-1) % self.patch_stride):
                raise ValueError("Unlimited-OCR requires square prepared views with complete patches")
        if pixels.size(0) == 0 or pixels.size(-1) != self.image_size:
            raise ValueError("Unlimited-OCR needs at least one global image at the configured resolution")
        counts = _count_local_views(counts, pixels.size(0), 0 if local is None else local.size(0), "Unlimited-OCR")
        if grids is None and not any(counts):
            return counts, [(0, 0)] * len(counts)
        grids = grids.tolist() if isinstance(grids, torch.Tensor) else grids
        if not isinstance(grids, (tuple, list)) or len(grids) != len(counts) or any(
            not isinstance(grid, (tuple, list)) or len(grid) != 2 or any(type(size) is not int or size < 0 for size in grid)
            or (count and grid[0] * grid[1] != count) for count, grid in zip(counts, grids)
        ):
            raise ValueError("Unlimited-OCR patches_grid must describe each image's local view grid")
        return counts, grids

    def _project_views(self, pixels):
        tower = self.model.vision_tower
        return self.model.multi_modal_projector(tower.vision_encoder(tower.sam_encoder.project(pixels)))

    def _row_tokens(self, rows):
        newline = self.model.image_newline.expand(rows.size(0), 1, -1)
        return torch.cat((rows, newline), dim=1).flatten(0, 1)

    def _image_groups(self, pixels, local, counts, grids):
        groups = []
        offset = 0
        global_side = self.image_size // self.patch_stride
        for view, count, (columns, rows) in zip(pixels.split(1), counts, grids, strict=True):
            parts = []
            if count:
                local_side = local.size(-1) // self.patch_stride
                tiles = torch.cat([self._project_views(tile) for tile in local[offset:offset + count].split(1)])
                mosaic = tiles.reshape(rows, columns, local_side, local_side, -1).transpose(1, 2)
                parts.append(self._row_tokens(mosaic.reshape(rows * local_side, columns * local_side, -1)))
            offset += count
            parts.append(self._row_tokens(self._project_views(view)[0].reshape(global_side, global_side, -1)))
            groups.append(torch.cat((*parts, self.model.view_separator[None])))
        return groups

    def get_image_features(self, pixel_values, pixel_values_local=None, num_local_patches=None, patches_grid=None):
        counts, grids = self._view_groups(pixel_values, pixel_values_local, num_local_patches, patches_grid)
        return torch.cat(self._image_groups(pixel_values, pixel_values_local, counts, grids))

    def media_embeddings(self, input_ids, pixel_values, **vision_options):
        if pixel_values is None:
            if any(value is not None for value in vision_options.values()):
                raise ValueError("Unlimited-OCR local views require global pixel_values")
            return None
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("input_ids must have nonempty shape [batch, sequence]")
        local = vision_options.get("pixel_values_local")
        counts, grids = self._view_groups(pixel_values, local, vision_options.get("num_local_patches"),
                                          vision_options.get("patches_grid"))
        slots = input_ids == self.image_token_id
        global_side = self.image_size // self.patch_stride
        global_tokens = global_side * (global_side + 1) + 1
        local_side = 0 if local is None else local.size(-1) // self.patch_stride
        ends = set(accumulate(global_tokens + (rows * local_side * (columns * local_side + 1) if count else 0)
                              for count, (columns, rows) in zip(counts, grids, strict=True)))
        rows = slots.sum(-1).cumsum(0).tolist()
        if rows[-1] != max(ends) or not (ends | {0}).issuperset(rows):
            raise ValueError("Each Unlimited-OCR row must reserve complete image placeholder groups")
        groups = self._image_groups(pixel_values, local, counts, grids)
        return self.merge_features(self.get_input_embeddings()(input_ids), slots, torch.cat(groups))
