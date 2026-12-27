# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MoonViT media prefill with the standalone Kimi K2 language decoder."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, rename_checkpoint_prefixes, split_checkpoint_rows
from .deepseek import StandaloneKimiK2, _fp32_router_keys
from .llava import _ImageTokenDecoder, _ModalPrefill, _Projector
from .model_config import _positive_float, _positive_int
from .moonvit import moonvit_grids, moonvit_merge, moonvit_position_tables
from .qwen2_vl import _Block


_LANGUAGE = "model.language_model."
_VISION = "model.vision_tower."
_PROJECTOR = "model.mm_projector."
_RELEASE_VISION_LAYERS = {
    "norm0": "input_layernorm", "norm1": "post_attention_layernorm",
    "attn.q_proj": "self_attn.q", "attn.k_proj": "self_attn.k", "attn.v_proj": "self_attn.v",
    # The MoonViT runtime registers the canonical split projections and a
    # ``proj`` output, and its vision MLP keeps the canonical ``up``/``down``.
    "attn.proj": "self_attn.proj", "wo": "self_attn.proj",
    "mlp.fc0": "mlp.up", "mlp.fc1": "mlp.down",
}


def _moonvit_config(vision):
    if not isinstance(vision, dict):
        raise ValueError("Kimi K2.5 requires a vision configuration")
    config = dict(vision)
    config["layers_hidden"] = _positive_int(config.get("layers_hidden", 27), "vision_config.layers_hidden")
    config["attention_heads"] = _positive_int(config.get("attention_heads", 16), "vision_config.attention_heads")
    for native, publisher, default in (
        ("hidden_size", "vt_hidden_size", 1152), ("intermediate_size", "vt_intermediate_size", 4304),
        ("pos_emb_height", "init_pos_emb_height", 64), ("pos_emb_width", "init_pos_emb_width", 64),
        ("pos_emb_time", "init_pos_emb_time", 4), ("patch_size", "patch_size", 14),
    ):
        value = config.get(native)
        fallback = config.get(publisher, value if value is not None else default)
        if value is not None and value != fallback:
            raise ValueError(f"Conflicting Kimi K2.5 vision dimensions for {native}")
        config[native] = _positive_int(fallback, f"vision_config.{native}")
    kernel = config.get("merge_kernel_size", (2, 2))
    if (
        not isinstance(kernel, (tuple, list)) or len(kernel) != 2
        or any(type(value) is not int or value < 1 for value in kernel)
        or config.get("merge_type", "sd2_tpool") != "sd2_tpool"
        or config.get("video_attn_type", "spatial_temporal") != "spatial_temporal"
        or config.get("pos_emb_type", "divided_fixed") != "divided_fixed"
        or config.get("mm_projector_type", "patchmerger") != "patchmerger"
        or config.get("projector_hidden_act", "gelu") != "gelu"
    ):
        raise ValueError("Kimi K2.5 requires spatial patch merging and temporal pooling")
    config["merge_kernel_size"] = tuple(kernel)
    config.setdefault("hidden_act", "gelu_pytorch_tanh")
    rotary = config.get("rope_parameters") or {}
    if not isinstance(rotary, dict) or rotary.get("rope_type", "axial") != "axial":
        raise ValueError("Kimi K2.5 vision requires axial rotary embeddings")
    config["rope_theta"] = _positive_float(rotary.get("rope_theta", 10000.0), "vision_config.rope_theta")
    return config


class _MoonViT(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config["hidden_size"], config["attention_heads"]
        if width % (4 * heads):
            raise ValueError("Kimi K2.5 needs whole vision attention heads with two rotary axes")
        self.head_dim = width // heads
        self.heads = heads
        self.theta = config["rope_theta"]
        self.max_frames = config["pos_emb_time"]
        self.kernel = config["merge_kernel_size"]
        patch = config["patch_size"]
        self.patch_embed = nn.Conv2d(3, width, patch, stride=patch)
        self.position_embedding = nn.Parameter(torch.empty(config["pos_emb_height"], config["pos_emb_width"], width))
        self.layers = nn.ModuleList(
            _Block(config, width, False, norm_eps=1e-5, split_qkv=True, rotary_fp32=False)
            for _ in range(config["layers_hidden"])
        )
        self.final_norm = nn.LayerNorm(width)

    def forward(self, pixels, grid):
        patch = self.patch_embed
        grids = moonvit_grids(pixels, grid, patch, self.kernel, self.max_frames, "Kimi K2.5")
        lengths = [t * h * w for t, h, w, _ in grids]
        positions, phase = moonvit_position_tables(
            self.position_embedding, grids, self.head_dim, self.theta, self.max_frames, "bicubic",
        )
        tokens = patch(pixels.to(patch.weight)).flatten(1)
        tokens = tokens + positions.to(tokens)
        phase = phase.repeat(1, 2).unsqueeze(1)
        tables = phase.cos().to(tokens), phase.sin().to(tokens)
        for layer in self.layers:
            tokens = layer(tokens, tables, lengths)
        return moonvit_merge(self.final_norm(tokens), grids, lengths, self.kernel)


@dataclass(frozen=True)
class _SplitHeadRows:
    """Reorder complex-pair rows from the publisher into split-half rotary layout."""

    name: str
    source: object
    heads: int

    @property
    def shape(self):
        return self.source.shape

    @property
    def dtype(self):
        return self.source.dtype

    def load(self):
        rows = self.source.load()
        return rows.unflatten(0, (self.heads, -1, 2)).transpose(1, 2).reshape_as(rows)


def _vision_checkpoint_key(name):
    if not name.startswith(_VISION):
        return name
    name = name.removeprefix(_VISION)
    if name.startswith("encoder.blocks."):
        name = name.removeprefix("encoder.blocks.")
        layer, _, parameter = name.partition(".")
        owner, _, leaf = parameter.rpartition(".")
        return f"{_VISION}layers.{layer}.{_RELEASE_VISION_LAYERS.get(owner, owner)}.{leaf}"
    if name.startswith("layers."):
        for alias, canonical in (("q", "q"), ("k", "k"), ("v", "v")):
            name = name.replace(f".attn.{alias}.", f".self_attn.{canonical}.")
    if name in ("patch_embed.pos_emb.weight", "patch_embed.pos_emb.position_embeddings"):
        return _VISION + "position_embedding"
    return (_VISION + name.removeprefix("encoder.").replace("final_layernorm.", "final_norm.")
            .replace("patch_embed.proj.", "patch_embed."))


class _KimiMediaText(StandaloneKimiK2):
    def embed(self, input_ids):
        reserved = (input_ids == self.config["image_token_id"]) | (input_ids == self.config["video_token_id"])
        return super().embed(input_ids.masked_fill(reserved, 0))


class _KimiMediaPrefill(_ModalPrefill):
    def valid_prompt_token(self, token, vocab_size):
        return token == self.model.video_token_id


class StandaloneKimiK25(_ImageTokenDecoder):
    """Kimi K2.5 with floating MoonViT and prepared image and video patches."""

    family = "kimi_k25"
    vision_options = frozenset({"image_grid_thw", "pixel_values_videos", "video_grid_thw", "grid_thws"})
    prefill_class = _KimiMediaPrefill

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["KimiK25ForConditionalGeneration"], ["Kimi_K25ForConditionalGeneration"],
        ):
            raise ValueError("Expected a Kimi K2.5 vision-language checkpoint")
        text = config.get("text_config")
        if not isinstance(text, dict) or text.get("model_type") not in ("deepseek_v3", "kimi_k2"):
            raise ValueError("Kimi K2.5 requires its Kimi K2 language configuration")
        if text.get("quantization_config") is not None:
            raise ValueError("Convert Kimi K2.5 publisher INT4 before loading the standalone model")
        self.config = dict(config)
        self.tied_weights = config.get("tie_word_embeddings", True)
        vocab = text["vocab"]
        self.image_token_id = config.get("image_token_id", config.get("media_placeholder_token_id", 163605))
        self.video_token_id = config.get("video_token_id", 163840)
        if (
            type(self.image_token_id) is not int or not 0 <= self.image_token_id < vocab
            or type(self.video_token_id) is not int or not 0 <= self.video_token_id <= vocab
            or self.image_token_id == self.video_token_id
        ):
            raise ValueError("Kimi K2.5 requires valid and distinct image and video placeholder IDs")
        settings = _moonvit_config(config.get("vision_config"))
        width = settings["hidden_size"]
        hidden = config.get("projection_hidden_size", settings.get("mm_hidden_size", width))
        hidden = _positive_int(hidden, "projection_hidden_size")
        epsilon = _positive_float(
            config.get("projection_layer_norm_eps", settings.get("projector_ln_eps", 1e-5)), "projection_layer_norm_eps",
        )
        self.model = nn.Module()
        self.model.vision_tower = _MoonViT(settings)
        merged = math.prod(settings["merge_kernel_size"])
        self.model.mm_projector = _Projector(width * merged, hidden * merged, True, "gelu", out_features=text["hidden_size"])
        self.model.mm_projector.pre_norm = nn.LayerNorm(width, eps=epsilon)
        decoder = self._attach_decoder({
            **text, "model_type": "kimi_k2", "tie_word_embeddings": self.tied_weights,
            "quantization_config": config.get("quantization_config"),
            "image_token_id": self.image_token_id, "video_token_id": self.video_token_id,
        }, _KimiMediaText)
        decoder.media_sentinels = (self.video_token_id,)
        self.keep_in_fp32 = _fp32_router_keys(self, layers=_LANGUAGE + "layers")

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_prefixes(index, (
            ("language_model.model.", "model."),
            ("language_model.lm_head.", "lm_head."),
            (_LANGUAGE, "model."),
            ("vision_tower.", _VISION),
            ("mm_projector.", _PROJECTOR),
        ), self.family)
        index = self.calibration_decoder.normalize_checkpoint_index(index)
        index = rename_checkpoint_prefixes(index, (
            ("model.layers.", _LANGUAGE + "layers."),
            ("model.token_embedding.", _LANGUAGE + "token_embedding."),
            ("model.norm.", _LANGUAGE + "norm."),
            (_PROJECTOR + "proj.0.", _PROJECTOR + "linear_1."),
            (_PROJECTOR + "proj.2.", _PROJECTOR + "linear_2."),
            (_PROJECTOR + "in_proj.", _PROJECTOR + "linear_1."),
            (_PROJECTOR + "out_proj.", _PROJECTOR + "linear_2."),
        ), self.family)
        refs = dict(rename_checkpoint_keys(index, _vision_checkpoint_key, self.family).refs)
        vision = self.model.vision_tower
        width = vision.head_dim * vision.heads
        for i in range(len(vision.layers)):
            prefix = f"{_VISION}layers.{i}."
            for suffix, tail in (("weight", (width,)), ("bias", ())):
                fused = f"{prefix}wqkv.{suffix}"
                if fused not in refs:
                    continue
                targets = tuple((f"{prefix}self_attn.{qkv}.{suffix}", width) for qkv in ("q", "k", "v"))
                split_checkpoint_rows(refs, fused, targets, tail)
                for name, _ in targets[:2]:
                    refs[name] = _SplitHeadRows(name, refs[name], vision.heads)
        return CheckpointIndexView(refs)

    def _project_media(self, pixels, grid):
        patches, sizes = self.model.vision_tower(pixels, grid)
        project = self.model.mm_projector
        patches = project.pre_norm(patches).flatten(1)
        return project(patches), sizes

    def get_image_features(self, pixel_values, image_grid_thw):
        return self._project_media(pixel_values, image_grid_thw)[0]

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def media_embeddings(
        self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        grid_thws=None,
    ):
        if grid_thws is not None:
            if image_grid_thw is not None:
                raise ValueError("Supply either image_grid_thw or grid_thws")
            image_grid_thw = grid_thws
        media = (
            (self.image_token_id, pixel_values, image_grid_thw, "image"),
            (self.video_token_id, pixel_values_videos, video_grid_thw, "video"),
        )
        if any((pixels is None) != (grid is None) for _, pixels, grid, _ in media):
            raise ValueError("Kimi K2.5 requires patches and their corresponding grid")
        if all(pixels is None for _, pixels, _, _ in media):
            return None
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Kimi K2.5 requires a nonempty token matrix")
        embeddings = self.calibration_decoder.embed(input_ids)
        for token, pixels, grid, kind in media:
            if pixels is not None:
                features, sizes = self._project_media(pixels, grid)
                slots = input_ids == token
                self.validate_media_groups(slots, sizes, f"Kimi K2.5 {kind} grids must match each prompt")
                embeddings = self.merge_features(embeddings, slots, features, modality=kind)
        return embeddings
