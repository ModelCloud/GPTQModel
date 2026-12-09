# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2-VL image/video generation with packed spatial patches and three-axis text RoPE."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_prefixes
from .llama import StandaloneQwen2, _RMSNorm
from .llava import _activation, _ImageTokenDecoder, _ModalPrefill
from .model_config import rotary_parameters
from .nn import apply_rotary, select_multimodal_rotary
from .qwen3_vl_ops import merge_deepstack


_WINDOWED_VISION_DEFAULTS = {
    "hidden_size": 3584,
    "out_hidden_size": 3584,
    "intermediate_size": 3420,
    "num_heads": 16,
    "depth": 32,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
    "hidden_act": "silu",
    "window_size": 112,
    "fullatt_block_indexes": (7, 15, 23, 31),
}


def _text_config(config, family):
    text = {
        "hidden_size": 8192,
        "intermediate_size": 29568,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "vocab_size": 152064,
    }
    # Original Qwen2-VL configs stored text fields on the composite.
    text.update(
        {k: v for k, v in config.items() if k not in {"model_type", "vision_config", "architectures", "text_config"}}
    )
    text.update(config.get("text_config") or {})
    if text.get("model_type") not in (None, family, family + "_text", "qwen2"):
        raise ValueError(f"Unexpected text backbone in {family}")
    text["model_type"] = "qwen2"
    text["quantization_config"] = config.get("quantization_config")
    text.pop("architectures", None)
    rotary = dict(rotary_parameters(text))
    rotary.setdefault("rope_theta", text.get("rope_theta", 1000000.0))
    rotary.setdefault("mrope_section", [16, 24, 24])
    if rotary.get("type") == "mrope" or rotary.get("rope_type") == "mrope":
        rotary.pop("type", None)
        rotary["rope_type"] = "default"
    text["rope_parameters"] = rotary
    return text


class _MultimodalPositions:
    select_axes = staticmethod(select_multimodal_rotary)

    def validate_position_ids(self, position_ids, batch, length):
        if (
            position_ids.ndim == 3
            and position_ids.size(0) == 3
            and position_ids.size(1) in (1, batch)
            and position_ids.size(2) == length
        ):
            return
        super().validate_position_ids(position_ids, batch, length)

    def rotary_embeddings(self, position_ids, dtype):
        if position_ids.ndim == 2:
            return super().rotary_embeddings(position_ids, dtype)
        axes, batch, length = position_ids.shape
        tables = super().rotary_embeddings(position_ids.reshape(-1, length), dtype)

        return tuple(
            self.select_axes(table.reshape(axes, batch, length, -1), self.sections)[:, None] for table in tables
        )


class _Text(_MultimodalPositions, StandaloneQwen2):
    def __init__(self, config):
        config = dict(config)
        rotary = dict(config["rope_parameters"])
        self.sections = tuple(rotary.pop("mrope_section"))
        config["rope_parameters"] = rotary
        super().__init__(config)
        if (
            len(self.sections) != 3
            or any(type(s) is not int or s < 0 for s in self.sections)
            or sum(self.sections) * 2 != self.head_dim
        ):
            raise ValueError("mrope_section must partition half of the text attention head into three axes")


def _packed_positions(position_ids, attention_mask, cache, use_cache, layer_windows):
    if position_ids is not None and position_ids.ndim == 3 and position_ids.size(0) == 4:
        text_positions = position_ids[0]
        position_ids = position_ids[1:]
        if attention_mask is None and cache is None and not use_cache:
            # The optional text axis defines packed sequence boundaries. The
            # remaining axes describe temporal, height and width coordinates.
            boundaries = torch.diff(text_positions, dim=-1, prepend=text_positions[:, :1] - 1) != 1
            documents = boundaries.cumsum(-1)
            mask = (documents[:, None, :] == documents[:, :, None]).tril()
            attention_mask = {"full_attention": mask[:, None]}
            if any(width is not None for width in layer_windows):
                window = next(width for width in layer_windows if width is not None)
                attention_mask["sliding_attention"] = mask.triu(1 - window)[:, None]
    return position_ids, attention_mask


class StandaloneQwenVLText(_Text):
    """Headless Qwen2-VL text tower with checkpoint-root layers and embeddings."""

    backbone_only = True
    tied_weights = False
    tied_embedding_key = "embed_tokens.weight"

    def __init__(self, config):
        families = {"qwen2_vl_text": "Qwen2VLTextModel", "qwen2_5_vl_text": "Qwen2_5_VLTextModel"}
        family = config["model_type"]
        if family not in families or config.get("architectures") not in (None, [], [families[family]]):
            raise ValueError("Expected a headless Qwen2-VL text checkpoint")
        if "vision_config" in config or "text_config" in config:
            raise ValueError("Expected a flat Qwen2-VL text config")
        super().__init__(_text_config(config, family.removesuffix("_text")))
        self.config["model_type"] = family

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=None, *, inputs_embeds=None
    ):
        use_cache = self.config.get("use_cache", True) if use_cache is None else use_cache
        position_ids, attention_mask = _packed_positions(
            position_ids, attention_mask, cache, use_cache, self.layer_windows
        )
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)

    def continuous_dispatch(self, **kwargs):
        raise NotImplementedError("Headless Qwen2-VL returns features. Token generation requires a trained LM head.")


def _vision_grid(grid, merge, device, *, patch_count=None):
    if grid is None or grid.ndim != 2 or grid.size(1) != 3 or not grid.size(0):
        raise ValueError("Vision grid must have shape [media, 3]")
    sizes = grid.tolist()
    if any(min(t, h, w) < 1 or h % merge or w % merge for t, h, w in sizes):
        raise ValueError("Vision grids must contain complete spatial merge blocks")
    if patch_count is not None and sum(t * h * w for t, h, w in sizes) != patch_count:
        raise ValueError("Vision grid volume must match the number of patches")
    for t, h, w in sizes:
        yield t, h, w, _patch_coordinates(h, w, merge, device)


def _vision_rotary(coords, head_dim, theta):
    half = head_dim // 2
    inv = theta ** (-torch.arange(0, half, 2, device=coords.device, dtype=torch.float32) / half)
    phase = (coords.float().unsqueeze(-1) * inv).flatten(1).repeat(1, 2).unsqueeze(1)
    return phase.cos(), phase.sin()


def _patch_coordinates(height, width, merge, device):
    return (
        torch.stack(
            torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"),
            dim=-1,
        )
        .reshape(height // merge, merge, width // merge, merge, 2)
        .transpose(1, 2)
        .reshape(-1, 2)
    )


def _merged_coordinates(ticks, height, width, merge):
    return torch.stack(torch.meshgrid(
        ticks, torch.arange(height // merge, device=ticks.device),
        torch.arange(width // merge, device=ticks.device), indexing="ij",
    )).flatten(1)


class _Attention(nn.Module):
    def __init__(self, width, heads, kv_heads=None, *, qk_norm_eps=None, bias=True, split_qkv=False):
        super().__init__()
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        if type(self.kv_heads) is not int or self.kv_heads < 1 or heads % self.kv_heads:
            raise ValueError("Vision attention heads must divide evenly into key/value groups")
        self.head_dim = width // heads
        self.split_qkv = split_qkv
        if split_qkv:
            self.q = nn.Linear(width, heads * self.head_dim, bias=bias)
            self.k = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
            self.v = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
        else:
            self.qkv = nn.Linear(width, self.head_dim * (heads + 2 * self.kv_heads), bias=bias)
        self.proj = nn.Linear(width, width, bias=bias)
        self.q_norm = _RMSNorm(self.head_dim, qk_norm_eps) if qk_norm_eps is not None else nn.Identity()
        self.k_norm = _RMSNorm(self.head_dim, qk_norm_eps) if qk_norm_eps is not None else nn.Identity()

    def forward(self, x, tables, lengths):
        if self.split_qkv:
            q, k, v = (projection(x).reshape(x.size(0), -1, self.head_dim) for projection in (self.q, self.k, self.v))
        else:
            q, k, v = self.qkv(x).reshape(x.size(0), -1, self.head_dim).split(
                (self.heads, self.kv_heads, self.kv_heads), dim=1,
            )
        q, k = (apply_rotary(z.float(), *tables).to(z.dtype) for z in (self.q_norm(q), self.k_norm(k)))
        partitions = [z.transpose(0, 1).split(lengths, dim=1) for z in (q, k, v)]
        attended = torch.cat(
            [F.scaled_dot_product_attention(*group, enable_gqa=self.heads != self.kv_heads) for group in zip(*partitions)],
            dim=1,
        )
        return self.proj(attended.transpose(0, 1).reshape_as(x))


class _VisionMLP(nn.Module):
    def __init__(self, config, width, windowed, *, bias=True):
        super().__init__()
        self.gated = windowed
        self.act = _activation(config["hidden_act"])
        if windowed:
            inner = config["intermediate_size"]
            self.gate_proj = nn.Linear(width, inner, bias=bias)
            self.up_proj = nn.Linear(width, inner, bias=bias)
            self.down_proj = nn.Linear(inner, width, bias=bias)
        else:
            inner = int(config["mlp_ratio"] * width)
            self.fc1 = nn.Linear(width, inner, bias=bias)
            self.fc2 = nn.Linear(inner, width, bias=bias)

    def forward(self, x):
        if self.gated:
            return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(
        self, config, width, gated, kv_heads=None, *, norm_eps=1e-6, qk_norm=False,
        attention_bias=True, mlp_bias=True, split_qkv=False,
    ):
        super().__init__()
        norm = _RMSNorm if gated else nn.LayerNorm
        self.norm1 = norm(width, eps=norm_eps)
        self.norm2 = norm(width, eps=norm_eps)
        self.attn = _Attention(
            width, config["num_heads"], kv_heads, qk_norm_eps=norm_eps if qk_norm else None,
            bias=attention_bias, split_qkv=split_qkv,
        )
        self.mlp = _VisionMLP(config, width, gated, bias=mlp_bias)

    def forward(self, x, tables, lengths):
        x = x + self.attn(self.norm1(x), tables, lengths)
        return x + self.mlp(self.norm2(x))


class _Vision(nn.Module):
    def __init__(self, config, windowed, *, kv_heads=None, split_qkv=False):
        super().__init__()
        width = config["hidden_size"] if windowed else config["embed_dim"]
        self.merge = config["spatial_merge_size"]
        patch = config["patch_size"]
        kernel = (config["temporal_patch_size"], patch, patch)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(config["in_channels"], width, kernel, stride=kernel, bias=False)
        self.head_dim = width // config["num_heads"]
        if width % config["num_heads"] or self.head_dim % 4:
            raise ValueError("Vision rotary attention requires head width divisible by four")
        self.theta = (config.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self.window = config["window_size"] // (patch * self.merge) if windowed else None
        if windowed and self.window < 1:
            raise ValueError("Vision window must cover at least one merge block")
        self.full = config.get("fullatt_block_indexes", ())
        self.blocks = nn.ModuleList(
            _Block(config, width, windowed, kv_heads, split_qkv=split_qkv) for _ in range(config["depth"])
        )
        self.merger = nn.Module()
        self.merger.ln_q = (_RMSNorm if windowed else nn.LayerNorm)(width, eps=1e-6)
        merged = width * self.merge**2
        out = config["out_hidden_size"] if windowed else config["hidden_size"]
        self.merger.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, out))

    def forward(self, pixels, grid):
        proj = self.patch_embed.proj
        expected = proj.weight[0].numel()
        if pixels.ndim != 2 or pixels.shape[-1] != expected:
            raise ValueError("pixel_values must contain flattened temporal/spatial patches")
        x = proj(pixels.to(dtype=proj.weight.dtype).reshape(-1, proj.in_channels, *proj.kernel_size)).flatten(1)
        coords = []
        lengths = []
        windows = []
        order = []
        offset = 0
        group = self.merge**2
        for t, h, w, spatial in _vision_grid(grid, self.merge, x.device):
            coords.append(spatial.repeat(t, 1))
            lengths.extend([h * w] * t)
            if self.window:
                mh, mw = h // self.merge, w // self.merge
                blocks = torch.arange(t * mh * mw, device=x.device).reshape(t, mh, mw) + offset
                offset += blocks.numel()
                for frame in blocks:
                    for row in range(0, mh, self.window):
                        for col in range(0, mw, self.window):
                            chunk = frame[row : row + self.window, col : col + self.window].flatten()
                            order.append(chunk)
                            windows.append(len(chunk) * group)
        if sum(lengths) != x.size(0):
            raise ValueError("Vision grid volume must match the number of processor patches")
        coords = torch.cat(coords)
        if order:
            order = torch.cat(order)

            def reorder(tensor):
                return tensor.reshape(-1, group, tensor.size(-1))[order].flatten(0, 1)

            x = reorder(x)
            coords = reorder(coords)
        tables = _vision_rotary(coords, self.head_dim, self.theta)
        for idx, block in enumerate(self.blocks):
            x = block(x, tables, windows if self.window and idx not in self.full else lengths)
        pooled = self.merger.mlp(self.merger.ln_q(x).reshape(-1, self.merger.mlp[0].in_features))
        return pooled[torch.argsort(order, stable=True)] if self.window else pooled


class _VisualPrefill(_ModalPrefill):
    def position_ids(self, mask, length):
        # The composite computes image-aware coordinates and keeps rotary deltas with the cache.
        return None


def _cached_media_delta(cache):
    if getattr(cache, "is_paged_dispatch_cache", False):
        return cache.requests[0].model_state.get("qwen_vl_rope_delta")
    return getattr(cache, "qwen_vl_rope_delta", None)


def _store_media_delta(cache, delta):
    if getattr(cache, "is_paged_dispatch_cache", False):
        cache.requests[0].model_state["qwen_vl_rope_delta"] = delta
    else:
        cache.qwen_vl_rope_delta = delta


class StandaloneQwen2VL(_ImageTokenDecoder):
    family = "qwen2_vl"
    architecture = "Qwen2VLForConditionalGeneration"
    prefill_class = _VisualPrefill
    processor_options = frozenset(
        {
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "mm_token_type_ids",
            "second_per_grid_ts",
        }
    )

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        self.config = config.copy()
        windowed = self.family == "qwen2_5_vl"
        text = _text_config(config, self.family)
        self.tied_weights = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        text["tie_word_embeddings"] = self.tied_weights
        self.image_token_id = config.get("image_token_id", 151655)
        self.video_token_id = config.get("video_token_id", 151656)
        vision = {
            **_WINDOWED_VISION_DEFAULTS,
            "embed_dim": 1280,
            "mlp_ratio": 4,
            "hidden_act": "silu" if windowed else "quick_gelu",
            **(config.get("vision_config") or {}),
        }
        if vision.get("model_type") not in (None, self.family, self.family + "_vision"):
            raise ValueError(f"Unexpected vision backbone in {self.family}")
        self.tokens_per_second = vision.get("tokens_per_second", 4) if windowed else None
        self.model = nn.Module()
        self.model.visual = _Vision(vision, windowed)
        self._attach_decoder(text, _Text)

    @staticmethod
    def normalize_checkpoint_index(index):
        aliases = (
            ("visual.", "model.visual."),
            ("model.layers.", "model.language_model.layers."),
            ("model.embed_tokens.", "model.language_model.embed_tokens."),
            ("model.norm.", "model.language_model.norm."),
        )
        return rename_checkpoint_prefixes(index, aliases, "Qwen2-VL")

    def _visual_features(self, pixels, grid):
        return self.model.visual(pixels, grid), ()

    def get_image_features(self, pixel_values, image_grid_thw):
        return self._visual_features(pixel_values, image_grid_thw)[0]

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self._visual_features(pixel_values_videos, video_grid_thw)[0]

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        if types is None or types.shape != ids.shape:
            raise ValueError("Multimodal rotary positions require processor mm_token_type_ids matching input_ids")
        grids = {
            1: iter([] if image_grid is None else image_grid.tolist()),
            2: iter([] if video_grid is None else video_grid.tolist()),
        }
        intervals = iter([] if seconds is None else seconds)
        positions = ids.new_zeros(3, *ids.shape)
        deltas = []
        for row in range(ids.size(0)):
            valid = torch.arange(ids.size(1), device=ids.device)
            if mask is not None:
                valid = valid[mask[row].bool()]
            kinds = types[row, valid].tolist()
            cursor = base = 0
            while cursor < len(kinds):
                kind = kinds[cursor]
                if kind == 0:
                    end = cursor + 1
                    while end < len(kinds) and kinds[end] == 0:
                        end += 1
                    coords = torch.arange(end - cursor, device=ids.device).expand(3, -1)
                else:
                    grid = next(grids.get(kind, iter(())), None)
                    if grid is None:
                        raise ValueError("Missing grid for multimodal token segment")
                    t, h, w = grid
                    m = self.model.visual.merge
                    coords = _merged_coordinates(torch.arange(t, device=ids.device), h, w, m)
                    if kind == 2 and self.tokens_per_second:
                        coords[0] = (coords[0] * float(next(intervals, 1.0)) * self.tokens_per_second).long()
                    end = cursor + coords.size(1)
                    if end > len(kinds) or any(k != kind for k in kinds[cursor:end]):
                        raise ValueError("Grid and media token segment lengths differ")
                positions[:, row, valid[cursor:end]] = coords + base
                base += int(coords.max()) + 1
                cursor = end
            deltas.append(base - len(valid))
        if any(next(it, None) is not None for it in grids.values()):
            raise ValueError("Media grids exceed prompt segments")
        return positions, ids.new_tensor(deltas)[:, None]

    def _token_inputs(self, input_ids):
        return {}

    def _visual_slots(self, ids, types, token, modality):
        return ids == token

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
    ):
        x = self.get_input_embeddings()(input_ids)
        deepstack = {}
        for modality, (pixels, grid, token) in enumerate((
            (pixel_values, image_grid_thw, self.image_token_id),
            (pixel_values_videos, video_grid_thw, self.video_token_id),
        ), start=1):
            if pixels is not None:
                features, levels = self._visual_features(pixels, grid)
                mask = self._visual_slots(input_ids, mm_token_type_ids, token, modality)
                if int(mask.sum()) != features.size(0):
                    raise ValueError("Visual placeholder count must match merged patches")
                x = x.masked_scatter(mask.unsqueeze(-1), features.to(x))
                if levels:
                    deepstack[modality] = (mask, levels)
        delta = None
        if position_ids is None:
            if image_grid_thw is not None or video_grid_thw is not None:
                position_ids, delta = self._positions(
                    input_ids, mm_token_type_ids, attention_mask, image_grid_thw, video_grid_thw, second_per_grid_ts
                )
            elif (delta := _cached_media_delta(cache)) is not None:
                start = cache.get_seq_length()
                position_ids = start + torch.arange(input_ids.size(1), device=x.device) + delta
        layer_inputs = self._token_inputs(input_ids)
        if deepstack:
            active, levels = merge_deepstack(x, deepstack)
            layer_inputs.update(visual_pos_masks=active, deepstack_visual_embeds=levels)
        result = self._text_forward(
            **layer_inputs,
            inputs_embeds=x,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )
        if result.cache is not None and delta is not None:
            _store_media_delta(result.cache, delta)
        return result

class StandaloneQwen25VL(StandaloneQwen2VL):
    family = "qwen2_5_vl"
    architecture = "Qwen2_5_VLForConditionalGeneration"
