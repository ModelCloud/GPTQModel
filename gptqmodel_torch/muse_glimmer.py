# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Muse Glimmer decoding with prepared image and video patches."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .checkpoint import rename_checkpoint_keys
from .gemma import _Gemma2Layer
from .llama import _Attention, _rotary, _StandaloneDecoder, packed_linear
from .llava import _ImageTokenDecoder, _Projector
from .model_config import _positive_float, _positive_int
from .nn import rms_norm, softcap_logits
from .qwen2_vl import _Block, _vision_grid_sizes, _vision_rotary, _window_groups


_VISION_PROJECTIONS = (
    *((f".attn.{name}_proj.", f".self_attn.{name}.") for name in ("q", "k", "v")),
    (".mlp.fc1.", ".mlp.up."),
    (".mlp.fc2.", ".mlp.down."),
)
# The vendored port writes the adapter with canonical ``up``/``down`` leaves;
# the released checkpoint (and this runtime's ``_MuseAdapter``) keeps
# ``fc1``/``fc2``.
_ADAPTER_PROJECTIONS = (
    (".vision_adapter.up.", ".vision_adapter.fc1."),
    (".vision_adapter.down.", ".vision_adapter.fc2."),
)


def _vision_key(name, aliases):
    if name.startswith("model.vision_tower.layers."):
        for old, new in aliases:
            name = name.replace(old, new)
    return name


class _MuseAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.eps = config["rms_norm_eps"]
        self.query_scale = config["qk_scale_factor"]
        self.theta = config["layer_rope_theta"][index]
        self.gate = packed_linear(
            config, config["hidden_size"], heads * head_dim, group, config.get("attention_bias", False),
        )

    def reshape_qkv_heads(self, q, k, v):
        q, k, v = super().reshape_qkv_heads(q, k, v)
        return rms_norm(q, self.eps) * self.query_scale, rms_norm(k, self.eps), v

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations.get(self.theta))

    def attention_context(self, x, q, k, v, mask):
        gate = split_heads(self.gate(x), self.head_dim).sigmoid().transpose(1, 2)
        return super().attention_context(x, q, k, v, mask) * gate


class _MuseLayer(_Gemma2Layer):
    attention_class = _MuseAttention

    @staticmethod
    def post_norm_eps(config, eps):
        return config["post_norm_eps"]


class _MuseText(_StandaloneDecoder):
    family = "muse_glimmer_text"
    layer_class = _MuseLayer

    def __init__(self, config, media_tokens):
        config = {"rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
                  "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
                  "sliding_window": 2048, "hidden_activation": "silu", **config}
        count = _positive_int(config.get("layers_hidden"), "layers_hidden")
        rope = config.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Muse Glimmer requires unscaled rotary frequencies")
        schedule = config.get("layer_types")
        if schedule is None:
            schedule = ["full_attention" if (count - 1 - i) % 4 == 0 else "sliding_attention" for i in range(count)]
        thetas = config.get("layer_rope_theta")
        if thetas is None:
            thetas = [rope.get("rope_theta", 10000.0) if kind == "sliding_attention" else 0 for kind in schedule]
        if not isinstance(thetas, (list, tuple)) or len(thetas) != count:
            raise ValueError("Muse Glimmer requires a rotary base or zero for every decoder layer")
        config["layer_types"] = schedule
        config["layer_rope_theta"] = [0 if value == 0 else _positive_float(value, "layer_rope_theta") for value in thetas]
        for name in ("post_norm_eps", "qk_scale_factor", "output_multiplier"):
            _positive_float(config[name], name)
        if config["final_logit_softcapping"]:
            _positive_float(config["final_logit_softcapping"], "final_logit_softcapping")
        super().__init__(config)
        self.rotary_bases = tuple(theta for theta in dict.fromkeys(config["layer_rope_theta"]) if theta)
        self.media_tokens = media_tokens

    def embed(self, input_ids):
        images, videos = self.media_tokens
        ids = input_ids.masked_fill((input_ids == images) | (input_ids == videos), 0)
        return rms_norm(super().embed(ids), self.config["rms_norm_eps"])

    def rotary_embeddings(self, position_ids, dtype):
        return {
            theta: _rotary(position_ids, self.head_dim, {"type": "default", "theta": theta}, dtype)
            for theta in self.rotary_bases
        }

    def project_logits(self, hidden):
        logits = super().project_logits(hidden)
        cap = self.config["final_logit_softcapping"]
        return softcap_logits(logits * self.config["output_multiplier"], cap) if cap else logits


class _MusePatches(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        temporal = _positive_int(config.get("patch_temporal", 2), "patch_temporal")
        patch = _positive_int(config.get("patch_size", 14), "patch_size")
        self.table_shape = (
            _positive_int(config.get("pos_emb_height", 32), "pos_emb_height"),
            _positive_int(config.get("pos_emb_width", 32), "pos_emb_width"),
        )
        self.patch_embedding = nn.Linear(3 * temporal * patch**2, width, bias=False)
        self.position_embedding_table = nn.Embedding(self.table_shape[0] * self.table_shape[1], width)

    def forward(self, pixels, grids):
        x = self.patch_embedding(pixels.to(self.patch_embedding.weight))
        table = self.position_embedding_table.weight.T.reshape(1, x.size(-1), *self.table_shape).float()
        positions = []
        for frames, rows, cols in grids:
            # The checkpoint's interpolation orders the width axis first.
            y = (torch.arange(cols, device=x.device).float() + 0.5) * (2 / cols) - 1
            z = (torch.arange(rows, device=x.device).float() + 0.5) * (2 / rows) - 1
            yy, zz = torch.meshgrid(y, z, indexing="ij")
            grid = torch.stack((zz, yy), dim=-1).unsqueeze(0)
            position = F.grid_sample(table, grid, align_corners=False)
            positions.append(position.flatten(2).squeeze(0).T.repeat(frames, 1).to(x.dtype))
        return x + torch.cat(positions)


class _MuseVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        count = _positive_int(config.get("layers_hidden"), "vision num_hidden_layers")
        config = {"hidden_act": "gelu", "layer_norm_eps": 1e-5, **config}
        width = _positive_int(config["hidden_size"], "vision hidden_size")
        heads = _positive_int(config["attention_heads"], "vision num_attention_heads")
        self.merge = _positive_int(config.get("merge_size", 2), "merge_size")
        self.width = width
        self.head_dim = width // heads
        if width % (4 * heads):
            raise ValueError("Muse Glimmer vision head width must be divisible by four")
        self.theta = _positive_float((config.get("rope_parameters") or {}).get("rope_theta", 10000.0), "vision rope_theta")
        self.layer_types = config.get("layer_types")
        if self.layer_types is None:
            self.layer_types = ["full_attention" if i == count or i % 4 == 0 else "window_attention"
                                for i in range(1, count + 1)]
        if len(self.layer_types) != count or set(self.layer_types) - {"full_attention", "window_attention"}:
            raise ValueError("Muse Glimmer vision requires one attention type per layer")
        self.patch_embedder = _MusePatches(width, config)
        eps = config["layer_norm_eps"]
        self.ln_pre = nn.LayerNorm(width, eps=eps)
        self.ln_post = nn.LayerNorm(width, eps=eps)
        self.layers = nn.ModuleList(
            _Block({**config, "attention_heads": heads}, width, gated=False, norm_eps=eps,
                   split_qkv=True, rotary_fp32=False)
            for _ in range(count)
        )

    def forward(self, pixels, media_grid):
        if (pixels.ndim != 2 or pixels.shape[-1] != self.patch_embedder.patch_embedding.in_features
                or media_grid.dtype not in (torch.int16, torch.int32, torch.int64)):
            raise ValueError("Muse Glimmer needs flattened patches with integral frame/height/width grids")
        grids = _vision_grid_sizes(media_grid, self.merge, patch_count=len(pixels))
        x = self.ln_pre(self.patch_embedder(pixels, grids))
        coordinates, groups, frame_sizes = [], [], []
        offset = 0
        for frames, rows, cols in grids:
            row, col = torch.meshgrid(
                torch.arange(1, rows + 1, device=x.device), torch.arange(1, cols + 1, device=x.device), indexing="ij",
            )
            coordinates.append(torch.stack((col, row), dim=-1).flatten(0, 1).repeat(frames, 1))
            groups.extend(_window_groups(frames, rows, cols, self.patch_embedder.table_shape[0], offset, x.device))
            frame_sizes.extend([rows * cols] * frames)
            offset += frames * rows * cols
        order = torch.cat(groups)
        window_sizes = [part.numel() for part in groups]
        rotations = tuple(table.to(x.dtype) for table in _vision_rotary(
            torch.cat(coordinates)[order], self.head_dim, self.theta,
        ))
        x = x[order]
        for kind, block in zip(self.layer_types, self.layers, strict=True):
            x = block(x, rotations, frame_sizes if kind == "full_attention" else window_sizes)
        x = self.ln_post(x[order.argsort()])
        merged = []
        for patches, (frames, rows, cols) in zip(x.split([t * h * w for t, h, w in grids]), grids, strict=True):
            size = self.merge
            tiles = patches.reshape(frames, rows // size, size, cols // size, size, self.width)
            merged.append(tiles.permute(0, 1, 3, 5, 2, 4).reshape(-1, self.width * size**2))
        return torch.cat(merged)


class _MuseAdapter(_Projector):
    input_projection = "fc1"
    output_projection = "fc2"

    def forward(self, x):
        return self.activate(super().forward(x))


class StandaloneMuseGlimmer(_ImageTokenDecoder):
    vision_options = frozenset({"image_grid_thw", "pixel_values_videos", "video_grid_thw"})

    def __init__(self, config):
        super().__init__()
        if config.get("architectures") not in (None, [], ["MuseGlimmerForConditionalGeneration"]):
            raise ValueError("Expected a Muse Glimmer conditional generation checkpoint")
        self.config = config
        text = dict(config["text_config"], quantization_config=config["quantization_config"])
        self.tied_weights = text.get("tie_word_embeddings", False)
        self.image_token_id = config.get("image_token_id", 200092)
        self.video_token_id = config.get("video_token_id", 200091)
        tokens = (self.image_token_id, self.video_token_id)
        if tokens[0] == tokens[1] or any(type(i) is not int or not 0 <= i < text["vocab"] for i in tokens):
            raise ValueError("Muse Glimmer requires distinct media token IDs in the text vocabulary")
        self.model = nn.Module()
        vision = self.model.vision_tower = _MuseVision(config["vision_config"])
        out_width = vision.width * vision.merge**2
        if config.get("out_hidden_size", out_width) != out_width:
            raise ValueError("Muse Glimmer adapter width must match the merged vision patches")
        hidden = config.get("projector_hidden_size", 4096)
        self.model.vision_adapter = _MuseAdapter(out_width, hidden, False, config.get("projector_hidden_act", "gelu"))
        self.model.vision_projection = nn.Linear(hidden, text["hidden_size"], bias=False)
        self._attach_decoder(text, lambda options: _MuseText(options, tokens))

    def media_embeddings(self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None):
        groups = ((self.image_token_id, pixel_values, image_grid_thw, "image"),
                  (self.video_token_id, pixel_values_videos, video_grid_thw, "video"))
        if any((pixels is None) != (grid is None) for _, pixels, grid, _ in groups):
            raise ValueError("Supply Muse Glimmer patch values with their corresponding media grid")
        if all(pixels is None for _, pixels, _, _ in groups):
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        text = self.calibration_decoder
        embeds = text.embed(input_ids)
        for token, pixels, grid, kind in groups:
            if pixels is None:
                continue
            slots = input_ids == token
            features = self.model.vision_tower(pixels, grid)
            sizes = (grid.prod(-1) // self.model.vision_tower.merge**2).tolist()
            self.validate_media_groups(slots, sizes, f"Muse Glimmer {kind} grids must match each prompt row")
            features = self.model.vision_adapter(features)
            features = rms_norm(self.model.vision_projection(features), text.config["rms_norm_eps"])
            embeds = self.merge_features(embeds, slots, features, modality=kind)
        return embeds

    @staticmethod
    def normalize_checkpoint_index(index):
        index = rename_checkpoint_keys(index, lambda name: _vision_key(name, _VISION_PROJECTIONS), "Muse Glimmer")
        return rename_checkpoint_keys(
            index,
            lambda name: name.replace(*_ADAPTER_PROJECTIONS[0]).replace(*_ADAPTER_PROJECTIONS[1])
            if name.startswith("model.vision_adapter.")
            else name,
            "Muse Glimmer adapter",
        )

    @staticmethod
    def checkpoint_export_key(name):
        return _vision_key(name, ((runtime, source) for source, runtime in _VISION_PROJECTIONS))
