# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 generation from token IDs and prepared image or video patches."""

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .grouped_expert_config import minimax_m3_language_config
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_index, _Projector
from .minimax_m3 import StandaloneMiniMaxM3Text
from .model_config import _positive_float, _positive_int
from .qwen2_vl import _Block, _vision_grid


_VISION = "model.vision_tower."
_LANGUAGE = "model.language_model."
_PROJECTOR = "model.multi_modal_projector."
_MERGER = "model.patch_merge_mlp."


def _vision_config(config):
    if not isinstance(config, dict):
        raise ValueError("MiniMax M3 VL requires a vision configuration")
    options = {
        "patch_size": 14, "num_channels": 3, "hidden_size": 1280, "num_attention_heads": 16,
        "num_hidden_layers": 32, "intermediate_size": 5120, "hidden_act": "gelu", "layer_norm_eps": 1e-5,
        **config,
    }
    compression = options.get("img_token_compression_config") or {}
    if not isinstance(compression, dict) or compression.get("image_token_compression_method", "patch_merge") != "patch_merge":
        raise ValueError("MiniMax M3 VL requires spatial patch merging")
    for key in ("temporal_patch_size", "spatial_merge_size"):
        value = options.setdefault(key, compression.get(key, 2))
        if compression.get(key, value) != value:
            raise ValueError(f"Conflicting MiniMax M3 VL {key}")
    for key in (
        "patch_size", "temporal_patch_size", "spatial_merge_size", "num_channels", "hidden_size",
        "num_attention_heads", "num_hidden_layers", "intermediate_size",
    ):
        _positive_int(options[key], f"vision_config.{key}")
    _positive_float(options["layer_norm_eps"], "vision_config.layer_norm_eps")
    options["num_heads"] = options["num_attention_heads"]
    rope = options.get("rope_parameters") or {}
    if (
        not isinstance(rope, dict) or rope.get("rope_type", "axial") != "axial"
        or options.get("position_embedding_type", "rope") != "rope" or options.get("rope_mode", "3d") != "3d"
    ):
        raise ValueError("MiniMax M3 VL vision requires three-axis rotary embeddings")
    options["rope_theta"] = _positive_float(
        rope.get("rope_theta", options.get("rope_theta", 10000.0)), "vision_config.rope_theta",
    )
    return options


class _VisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config["hidden_size"], config["num_heads"]
        self.merge = config["spatial_merge_size"]
        self.pairs_per_axis = width // heads // 6
        if width % heads or self.pairs_per_axis < 1:
            raise ValueError("MiniMax M3 VL needs whole vision attention heads with three rotary axes")
        self.theta = config["rope_theta"]
        patch = config["patch_size"]
        kernel = (config["temporal_patch_size"], patch, patch)
        self.patch_embed = nn.Conv3d(config["num_channels"], width, kernel, stride=kernel, bias=False)
        eps = config["layer_norm_eps"]
        self.pre_layrnorm = nn.LayerNorm(width, eps=eps)
        self.layers = nn.ModuleList(
            _Block(config, width, False, norm_eps=eps, split_qkv=True, rotary_fp32=False)
            for _ in range(config["num_hidden_layers"])
        )

    def forward(self, pixels, grid):
        patch = self.patch_embed
        if (
            not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point()
            or pixels.ndim != 2 or pixels.size(1) != patch.weight[0].numel()
        ):
            raise ValueError("MiniMax M3 VL needs flattened floating-point patches")
        if not isinstance(grid, torch.Tensor) or grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("MiniMax M3 VL needs an integer [media, 3] grid")
        lengths, coords = [], []
        for t, h, w, spatial in _vision_grid(grid, self.merge, patch.weight.device, patch_count=pixels.size(0)):
            length = t * h * w
            times = torch.arange(t, device=spatial.device).repeat_interleave(h * w)
            coords.append(torch.cat((times[:, None], spatial.repeat(t, 1)), dim=1))
            lengths.append(length)

        # The release keeps the patch convolution in FP32. Its activations then
        # enter the vision blocks in the model's activation dtype.
        patches = pixels.to(patch.weight).reshape(-1, patch.in_channels, *patch.kernel_size)
        with torch.autocast(patches.device.type, enabled=False):
            hidden = patch(patches).flatten(1).to(self.pre_layrnorm.weight.dtype)
        exponents = torch.arange(
            self.pairs_per_axis, dtype=torch.float32, device=hidden.device,
        ) / self.pairs_per_axis
        inverse_frequencies = 1.0 / self.theta**exponents
        phase = torch.cat(coords).float().unsqueeze(-1) * inverse_frequencies
        angles = phase.flatten(1).repeat(1, 2).unsqueeze(1)
        tables = tuple(table.to(hidden.dtype) for table in (angles.cos(), angles.sin()))
        hidden = self.pre_layrnorm(hidden)
        for layer in self.layers:
            hidden = layer(hidden, tables, lengths)
        return hidden, lengths


def _text_owner(name):
    if name.startswith("model."):
        return _LANGUAGE + name.removeprefix("model.")
    return name


def _vision_keys(name):
    if not name.startswith(_VISION + "layers."):
        return name
    for original, runtime in (
        ("layer_norm1", "norm1"), ("layer_norm2", "norm2"), ("self_attn.q_proj", "attn.q"),
        ("self_attn.k_proj", "attn.k"), ("self_attn.v_proj", "attn.v"), ("self_attn.out_proj", "attn.proj"),
    ):
        name = name.replace(f".{original}.", f".{runtime}.")
    return name


class StandaloneMiniMaxM3VL(_ImageTokenDecoder):
    """Packed MiniMax M3 text with the checkpoint's floating-point vision modules."""

    family = "minimax_m3_vl"
    vision_options = frozenset({"image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids"})

    def __init__(self, config):
        super().__init__()
        if (
            config.get("model_type") != self.family
            or config.get("architectures") not in (None, [], ["MiniMaxM3SparseForConditionalGeneration"])
        ):
            raise ValueError("Expected a MiniMaxM3SparseForConditionalGeneration checkpoint")
        if (
            config.get("vision_feature_layer", -1) != -1 or config.get("vision_feature_select_strategy", "full") != "full"
            or config.get("projector_hidden_act", "gelu") != "gelu"
        ):
            raise ValueError("MiniMax M3 VL requires all patches from the final vision layer and GELU projection")
        text = minimax_m3_language_config(config)
        self.config = dict(config)
        self.image_token_id = config.get("image_token_index", config.get("image_token_id", 200025))
        self.video_token_id = config.get("video_token_index", config.get("video_token_id", 200026))
        if (
            self.image_token_id == self.video_token_id
            or any(type(i) is not int or not 0 <= i < text["vocab_size"] for i in (self.image_token_id, self.video_token_id))
        ):
            raise ValueError("MiniMax M3 VL requires distinct media token IDs inside the vocabulary")
        self.tied_weights = config.get("tie_word_embeddings", False) or text.get("tie_word_embeddings", False)
        self.model = nn.Module()
        vision = _vision_config(config.get("vision_config"))
        self.model.vision_tower = _VisionTower(vision)
        width = text["hidden_size"]
        inner = _positive_int(config.get("projector_hidden_size", 6144), "projector_hidden_size")
        bias = config.get("multimodal_projector_bias", True)
        self.model.multi_modal_projector = _Projector(vision["hidden_size"], inner, bias, "gelu", out_features=width)
        self.model.patch_merge_mlp = _Projector(
            width * self.model.vision_tower.merge**2, inner, bias, "gelu", out_features=width,
        )
        decoder = self._attach_decoder({
            **text, "tie_word_embeddings": self.tied_weights, "quantization_config": config.get("quantization_config"),
        }, StandaloneMiniMaxM3Text)
        self.keep_in_fp32 = {_text_owner(key) for key in decoder.keep_in_fp32} | {_VISION + "patch_embed.weight"}

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_prefixes(_normalize_image_checkpoint_index(index), (
            (_VISION + "encoder.layers.", _VISION + "layers."),
            (_VISION + "embeddings.patch_embedding.", _VISION + "patch_embed."),
            (_VISION + "embeddings.proj.", _VISION + "patch_embed."),
            ("patch_merge_mlp.", _MERGER),
            (_PROJECTOR + "merge_linear_", _MERGER + "linear_"),
            (_LANGUAGE, "model."),
        ), self.family)
        index = self.calibration_decoder.normalize_checkpoint_index(index)
        index = rename_checkpoint_keys(index, _vision_keys, self.family)
        return rename_checkpoint_prefixes(index, (
            ("model.layers.", _LANGUAGE + "layers."),
            ("model.embed_tokens.", _LANGUAGE + "embed_tokens."),
            ("model.norm.", _LANGUAGE + "norm."),
        ), self.family)

    def _project_media(self, pixels, grid):
        vision = self.model.vision_tower
        patches, lengths = vision(pixels, grid)
        projected = self.model.multi_modal_projector(patches)
        merge = self.model.patch_merge_mlp
        groups = [length // vision.merge**2 for length in lengths]
        return merge(projected.reshape(-1, merge.linear_1.in_features)), groups

    def get_image_features(self, pixel_values, image_grid_thw):
        return self._project_media(pixel_values, image_grid_thw)[0]

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def media_embeddings(
        self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_token_type_ids=None,
    ):
        media = (
            (self.image_token_id, pixel_values, image_grid_thw, "image"),
            (self.video_token_id, pixel_values_videos, video_grid_thw, "video"),
        )
        if any((pixels is None) != (grid is None) for _, pixels, grid, _ in media):
            raise ValueError("MiniMax M3 VL requires both patch values and the corresponding grid")
        if mm_token_type_ids is not None:
            kinds = (input_ids == self.image_token_id).long() + 2 * (input_ids == self.video_token_id).long()
            if not isinstance(mm_token_type_ids, torch.Tensor) or not torch.equal(mm_token_type_ids, kinds):
                raise ValueError("MiniMax M3 VL mm_token_type_ids must match the media token IDs")
        if all(pixels is None for _, pixels, _, _ in media):
            return None
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("MiniMax M3 VL requires a nonempty token matrix")
        embeds = self.get_input_embeddings()(input_ids)
        for token, pixels, grid, modality in media:
            if pixels is not None:
                features, sizes = self._project_media(pixels, grid)
                slots = input_ids == token
                self.validate_media_groups(slots, sizes, f"MiniMax M3 VL {modality} grids must match each prompt")
                embeds = self.merge_features(embeds, slots, features, modality=modality)
        return embeds
