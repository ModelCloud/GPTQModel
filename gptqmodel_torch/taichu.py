# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed ZDTaichu-5.0 with processor-normalized image and video tiles."""

from itertools import groupby

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_prefixes
from .internvl import _internvl_merge_size
from .llama import _positive_int
from .llava import _VisionAttention, _VisionMLP
from .nn import rms_norm_with_float32_gain
from .qwen2_vl import StandaloneQwen2VL
from .qwen_hybrid import StandaloneQwenHybrid
from .vision_patches import merge_square_patches


_TEXT_PREFIXES = (("language_model.model.", "model.language_model."), ("language_model.lm_head.", "lm_head."))


class _RadioAttention(_VisionAttention):
    output_projection_name = "proj"


class _RadioBlock(nn.Module):
    def __init__(self, options):
        super().__init__()
        width = options["hidden_size"]
        self.input_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = _RadioAttention(options, fused_qkv=True)
        self.mlp = _VisionMLP(options)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class _RadioVision(nn.Module):
    def __init__(self, options, image_size):
        super().__init__()
        width = _positive_int(options.get("hidden_size", 1280), "C-RADIO hidden_size")
        depth = _positive_int(options.get("layers_hidden", 32), "C-RADIO num_hidden_layers")
        heads = _positive_int(options.get("attention_heads", 16), "C-RADIO num_attention_heads")
        patch = _positive_int(options.get("patch_size", 16), "C-RADIO patch_size")
        args = options.get("args") or {}
        maximum = _positive_int(args.get("cpe_max_size") or options.get("max_resolution", 2048), "C-RADIO maximum size")
        if (
            options.get("model_type") != "radio" or args.get("model", "vit_huge_patch16_224") != "vit_huge_patch16_224"
            or args.get("model_norm") or options.get("feature_normalizer_config") or options.get("vitdet_window_size")
            or image_size > maximum or image_size % patch or maximum % patch
        ):
            raise ValueError("Expected the tiled C-RADIO ViT layout used by ZDTaichu-5.0")
        self.image_size, self.patch_size, self.max_side = image_size, patch, maximum // patch
        teachers = args.get("teachers") or []
        names = {t.get("name") for t in teachers if t.get("name")}
        summaries = len(names) if args.get("cls_token_per_teacher") and names else 1
        registers = args.get("cpe_num_registers")
        multiple = args.get("register_multiple")
        if not registers and multiple:
            registers = multiple - summaries % multiple
        self.radio_model = nn.Module()
        # The checkpoint contains these metadata buffers even though tiles are already normalized.
        self.radio_model.input_conditioner = nn.Module()
        for name in ("norm_mean", "norm_std"):
            self.radio_model.input_conditioner.register_buffer(name, torch.empty(3, 1, 1))
        if args.get("cls_token_per_teacher") and teachers:
            count = sum(bool(t.get("use_summary", True)) for t in teachers)
            self.radio_model.register_buffer("summary_idxs", torch.empty(count, dtype=torch.long))
        vit = self.radio_model.model = nn.Module()
        patcher = vit.patch_generator = nn.Module()
        patcher.embedder = nn.Linear(3 * patch**2, width, bias=False)
        patcher.pos_embed = nn.Parameter(torch.empty(1, self.max_side**2, width))
        patcher.cls_token = nn.Module()
        patcher.cls_token.token = nn.Parameter(torch.empty(summaries + (registers or 0), width))
        config = {"hidden_size": width, "intermediate_size": int(width * options.get("mlp_ratio", 4)),
                  "attention_heads": heads, "hidden_act": "gelu"}
        vit.blocks = nn.ModuleList(_RadioBlock(config) for _ in range(depth))

    def forward(self, pixels):
        if pixels.ndim != 4 or pixels.shape[1:] != (3, self.image_size, self.image_size) or not pixels.size(0):
            raise ValueError("ZDTaichu requires nonempty normalized square image tiles matching force_image_size")
        vit = self.radio_model.model
        patcher = vit.patch_generator
        pixels = pixels.to(patcher.embedder.weight)
        tokens = patcher.embedder(F.unfold(pixels, self.patch_size, stride=self.patch_size).transpose(1, 2))
        side = self.image_size // self.patch_size
        positions = patcher.pos_embed
        if side != self.max_side:
            grid = positions.unflatten(1, (self.max_side, self.max_side)).permute(0, 3, 1, 2)
            resized = F.interpolate(grid.float(), size=(side, side), mode="bilinear", align_corners=False)
            positions = resized.to(tokens.dtype).flatten(2).transpose(1, 2)
        prompt = patcher.cls_token.token.expand(tokens.size(0), -1, -1)
        hidden = torch.cat((prompt, tokens + positions), dim=1)
        for block in vit.blocks:
            hidden = block(hidden)
        return hidden[:, prompt.size(1):]


class _SquaredReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


class _ProjectorNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return rms_norm_with_float32_gain(x, self.weight, 1e-5)


class StandaloneTaichu(StandaloneQwen2VL):
    family = "zdtaichu5_0"
    architecture = "ZDTaichu5_0_ForConditionalGeneration"
    processor_options = frozenset({
        "pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_token_type_ids",
        "image_flags", "num_patches",
    })
    auxiliary_tensor_prefixes = ("mtp.",)

    def _build_modalities(self, config):
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], [self.architecture]):
            raise ValueError("Expected a ZDTaichu-5.0 conditional checkpoint")
        self.config = dict(config)
        text = dict(config.get("llm_config") or {}, quantization_config=config.get("quantization_config"))
        if text.get("model_type") != "qwen3_5_text":
            raise ValueError("ZDTaichu requires a Qwen3.5 text decoder")
        self.tied_weights = text.get("tie_word_embeddings", False)
        self.image_token_id, self.video_token_id = config.get("img_context_token_id"), config.get("video_context_token_id")
        if any(type(token) is not int or not 0 <= token < text["vocab"] for token in (self.image_token_id, self.video_token_id)):
            raise ValueError("ZDTaichu image and video marker IDs must be in the text vocabulary")
        vision = config.get("vision_config") or {}
        tile = _positive_int(config.get("force_image_size", 512), "force_image_size")
        patch = _positive_int(vision.get("patch_size", 16), "vision patch_size")
        self.spatial_merge, _ = _internvl_merge_size(
            {"image_size": (tile, tile), "patch_size": (patch, patch)}, config.get("downsample_ratio", 0.5),
        )
        self.tile_side = tile // (patch * self.spatial_merge)
        self.ps_version = config.get("ps_version", "v2")
        if self.ps_version not in ("v1", "v2"):
            raise ValueError("ZDTaichu ps_version must be v1 or v2")
        vision_width = vision.get("hidden_size", 1280)
        if vision_width != config.get("vit_hidden_size", 1280):
            raise ValueError("ZDTaichu vision and projector feature widths differ")
        self.vision_model = _RadioVision(vision, tile)
        width = vision_width * self.spatial_merge**2
        inner = _positive_int(config.get("projector_hidden_size"), "projector_hidden_size")
        self.mlp1 = nn.Sequential(
            _ProjectorNorm(width), nn.Linear(width, inner, bias=False), _SquaredReLU(),
            nn.Linear(inner, text["hidden_size"], bias=False),
        )
        self.model = nn.Module()
        self._attach_decoder(text, StandaloneQwenHybrid)

    @staticmethod
    def normalize_checkpoint_index(index):
        return rename_checkpoint_prefixes(index, _TEXT_PREFIXES, "ZDTaichu")

    @staticmethod
    def checkpoint_export_key(key):
        for source, target in _TEXT_PREFIXES:
            if key.startswith(target):
                key = source + key[len(target):]
                break
        if key.startswith("vision_model."):
            key = (
                key.replace(".self_attn.fused_qkv.", ".attn.qkv.")
                .replace(".self_attn.", ".attn.")
                .replace(".input_layernorm.", ".norm1.")
                .replace(".post_attention_layernorm.", ".norm2.")
            )
        return key

    def _visual_features(self, pixels, grid):
        features = merge_square_patches(self.vision_model(pixels), self.spatial_merge)
        if self.ps_version == "v1":
            features = features.unflatten(1, (self.tile_side, self.tile_side)).transpose(1, 2).flatten(1, 2)
        return self.mlp1(features.to(self.mlp1[1].weight)).flatten(0, 1), ()

    @property
    def vision_merge_size(self):
        return self.spatial_merge

    @staticmethod
    def _active_image_tiles(pixels, flags):
        if flags is None:
            return pixels
        if pixels is None or flags.numel() != pixels.size(0):
            raise ValueError("ZDTaichu image_flags must identify each supplied image tile")
        return pixels[flags.reshape(-1).bool()]

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, pixel_values=None,
        image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None, mm_token_type_ids=None,
        image_flags=None, num_patches=None,
    ):
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache,
            pixel_values=self._active_image_tiles(pixel_values, image_flags),
            image_grid_thw=image_grid_thw, pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw, mm_token_type_ids=mm_token_type_ids,
        )

    def calibration_media(
        self, input_ids, *, pixel_values=None, image_grid_thw=None, pixel_values_videos=None,
        video_grid_thw=None, mm_token_type_ids=None, image_flags=None, num_patches=None,
    ):
        image = self._active_image_tiles(pixel_values, image_flags), image_grid_thw
        video = pixel_values_videos, video_grid_thw
        if any((pixels is None) != (grid is None) for pixels, grid in (image, video)):
            raise ValueError("ZDTaichu calibration requires prepared tiles and grids together for each modality")
        positions = None
        if image_grid_thw is not None or video_grid_thw is not None:
            positions, _ = self._positions(input_ids, mm_token_type_ids, None, image_grid_thw, video_grid_thw, None)
        hidden, _ = self._visual_embeddings(input_ids, mm_token_type_ids, image, video)
        return hidden, positions

    def _image_coordinates(self, local, rows, columns, tile_count):
        side = self.tile_side
        tiles = torch.arange(rows * columns, device=local.device)
        origins = torch.stack((tiles // columns, tiles % columns)) * side
        spatial = (origins[..., None] + local[:, None]).flatten(1)
        if tile_count == tiles.numel() + 1:
            spatial = torch.cat((spatial, local * local.new_tensor([rows, columns])[:, None]), dim=-1)
        return torch.cat((spatial.new_zeros(1, spatial.size(-1)), spatial))

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        if types is None or types.shape != ids.shape:
            raise ValueError("ZDTaichu grids require mm_token_type_ids matching input_ids")
        images = iter([] if image_grid is None else image_grid.tolist())
        videos = iter([] if video_grid is None else video_grid.tolist())
        side = self.tile_side
        space = torch.arange(side, device=ids.device)
        local = torch.cartesian_prod(space, space).T
        per_tile = side**2
        positions, deltas = ids.new_zeros(3, *ids.shape), []
        for row, row_types in enumerate(types):
            valid = torch.arange(ids.size(1), device=ids.device)
            if mask is not None:
                valid = valid[mask[row].bool()]
            if not valid.numel():
                raise ValueError("ZDTaichu media requires a nonempty prompt")
            base = cursor = frames_pending = origin = frame_index = 0
            for kind, run in groupby(row_types[valid].tolist()):
                length = sum(1 for _ in run)
                if kind == 0:
                    coords = torch.arange(length, device=ids.device).expand(3, -1) + base
                    advance = length
                elif kind == 1:
                    grid = next(images, None)
                    tiles, rem = divmod(length, per_tile)
                    if grid is None or rem or min(grid) < 1 or tiles not in (grid[1] * grid[2], grid[1] * grid[2] + 1):
                        raise ValueError("ZDTaichu image grid and placeholders disagree")
                    _, height, width = grid
                    coords = self._image_coordinates(local, height, width, tiles) + base
                    advance = max(height, width) * side
                elif kind == 2:
                    frames, rem = divmod(length, per_tile)
                    if not frames_pending:
                        grid = next(videos, None)
                        if grid is None or min(grid) < 1:
                            raise ValueError("Missing ZDTaichu video grid")
                        frames_pending, origin, frame_index = grid[0], base, 0
                    if rem or frames > frames_pending:
                        raise ValueError("ZDTaichu video grid and placeholders disagree")
                    time = torch.arange(origin + frame_index, origin + frame_index + frames, device=ids.device)
                    coords = torch.cat((time.repeat_interleave(per_tile)[None], (local + origin).repeat(1, frames)))
                    frame_index += frames
                    frames_pending -= frames
                    advance = frames * side
                else:
                    raise ValueError("Unknown ZDTaichu media token type")
                positions[:, row, valid[cursor:cursor + length]] = coords
                base += advance
                cursor += length
            if frames_pending:
                raise ValueError("ZDTaichu video grid contains unused frames")
            deltas.append(int(positions[:, row, valid].max()) + 1 - valid.numel())
        if next(images, None) is not None or next(videos, None) is not None:
            raise ValueError("ZDTaichu media grids exceed the prompt placeholders")
        return positions, ids.new_tensor(deltas)[:, None]
