# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2-VL image/video generation with packed spatial patches and three-axis text RoPE."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_prefixes
from .llama import StandaloneQwen2, _RMSNorm
from .llama_layers import gate_up_product
from .llava import _activation, _ImageTokenDecoder, _ModalPrefill
from .nn import apply_rotary_prefix, select_multimodal_rotary
from .qwen3_vl_ops import merge_deepstack
from .qwen_config import qwen2_vl_config, qwen2_vl_headless_config
from .vision_patches import SpatiotemporalPatchEmbedding


class _MultimodalPositions:
    select_axes = staticmethod(select_multimodal_rotary)
    rotary_axes = 3

    def validate_position_ids(self, position_ids, batch, length):
        if (
            position_ids.ndim == 3
            and position_ids.size(0) == self.rotary_axes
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
    tied_embedding_key = "token_embedding.weight"

    def __init__(self, config):
        text = qwen2_vl_headless_config(config)
        super().__init__(text)
        self.config["rope_parameters"] = text["rope_parameters"]
        self.config["model_type"] = config["model_type"]

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=None, *, inputs_embeds=None
    ):
        use_cache = self.config["use_cache"] if use_cache is None else use_cache
        position_ids, attention_mask = _packed_positions(
            position_ids, attention_mask, cache, use_cache, self.layer_windows
        )
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)

    def continuous_dispatch(self, **kwargs):
        raise NotImplementedError("Headless Qwen2-VL returns features. Token generation requires a trained LM head.")


def _vision_grid_sizes(grid, merge, *, patch_count=None):
    if grid is None or grid.ndim != 2 or grid.size(1) != 3 or not grid.size(0):
        raise ValueError("Vision grid must have shape [media, 3]")
    sizes = grid.tolist()
    if any(min(t, h, w) < 1 or h % merge or w % merge for t, h, w in sizes):
        raise ValueError("Vision grids must contain complete spatial merge blocks")
    if patch_count is not None and sum(t * h * w for t, h, w in sizes) != patch_count:
        raise ValueError("Vision grid volume must match the number of patches")
    return sizes


def _vision_grid(grid, merge, device, *, patch_count=None):
    for t, h, w in _vision_grid_sizes(grid, merge, patch_count=patch_count):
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
        ticks, torch.arange(height // merge, device=ticks.device, dtype=ticks.dtype),
        torch.arange(width // merge, device=ticks.device, dtype=ticks.dtype), indexing="ij",
    )).flatten(1)


def _window_groups(frames, height, width, window, offset, device):
    blocks = torch.arange(frames * height * width, device=device).reshape(frames, height, width) + offset
    return [
        frame[row : row + window, col : col + window].flatten()
        for frame in blocks for row in range(0, height, window) for col in range(0, width, window)
    ]


def _segmented_vision_attn(q, k, v, lengths, *, enable_gqa=False):
    partitions = [value.transpose(0, 1).split(lengths, dim=1) for value in (q, k, v)]
    return torch.cat(
        [F.scaled_dot_product_attention(*group, enable_gqa=enable_gqa) for group in zip(*partitions, strict=True)],
        dim=1,
    ).transpose(0, 1)


class _Attn(nn.Module):
    def __init__(self, width, heads, kv_heads=None, *, qk_norm_eps=None, bias=True, split_qkv=False, rotary_fp32=True):
        super().__init__()
        self.attn_heads = heads
        self.key_value_heads = heads if kv_heads is None else kv_heads
        if type(self.key_value_heads) is not int or self.key_value_heads < 1 or heads % self.key_value_heads:
            raise ValueError("Vision attention heads must divide evenly into key/value groups")
        self.head_dim = width // heads
        self.split_qkv = split_qkv
        self.rotary_fp32 = rotary_fp32
        if split_qkv:
            self.q = nn.Linear(width, heads * self.head_dim, bias=bias)
            self.k = nn.Linear(width, self.key_value_heads * self.head_dim, bias=bias)
            self.v = nn.Linear(width, self.key_value_heads * self.head_dim, bias=bias)
        else:
            self.fused_qkv = nn.Linear(width, self.head_dim * (heads + 2 * self.key_value_heads), bias=bias)
        self.proj = nn.Linear(width, width, bias=bias)
        self.q_norm = _RMSNorm(self.head_dim, qk_norm_eps) if qk_norm_eps is not None else nn.Identity()
        self.k_norm = _RMSNorm(self.head_dim, qk_norm_eps) if qk_norm_eps is not None else nn.Identity()

    def forward(self, x, tables, lengths):
        if self.split_qkv:
            q, k, v = (projection(x).reshape(x.size(0), -1, self.head_dim) for projection in (self.q, self.k, self.v))
        else:
            q, k, v = self.fused_qkv(x).reshape(x.size(0), -1, self.head_dim).split(
                (self.attn_heads, self.key_value_heads, self.key_value_heads), dim=1,
            )
        q, k = (
            apply_rotary_prefix(z.float() if self.rotary_fp32 else z, *tables).to(z.dtype)
            for z in (self.q_norm(q), self.k_norm(k))
        )
        attended = _segmented_vision_attn(q, k, v, lengths, enable_gqa=self.attn_heads != self.key_value_heads)
        return self.proj(attended.reshape_as(x))


class _VisionMLP(nn.Module):
    def __init__(self, config, width, windowed, *, bias=True, post_activation_limit=None):
        super().__init__()
        self.gated = windowed
        self.limit = post_activation_limit
        self.act = _activation(config["hidden_act"])
        inner = config["intermediate_size"]
        if windowed:
            self.gate = nn.Linear(width, inner, bias=bias)
            self.up = nn.Linear(width, inner, bias=bias)
            self.down = nn.Linear(inner, width, bias=bias)
        else:
            self.up = nn.Linear(width, inner, bias=bias)
            self.down = nn.Linear(inner, width, bias=bias)

    def forward(self, x):
        if not self.gated:
            return self.down(self.act(self.up(x)))
        gate, up = self.act(self.gate(x)), self.up(x)
        return self.down(gate_up_product(gate, up, post_activation_limit=self.limit))


class _Block(nn.Module):
    def __init__(
        self, config, width, gated, kv_heads=None, *, norm_eps=1e-6, qk_norm=False,
        attention_bias=True, mlp_bias=True, split_qkv=False, rotary_fp32=True, post_activation_limit=None,
    ):
        super().__init__()
        norm = _RMSNorm if gated else nn.LayerNorm
        self.input_layernorm = norm(width, eps=norm_eps)
        self.post_attn_layernorm = norm(width, eps=norm_eps)
        self.self_attn = _Attn(
            width, config["attn_heads"], kv_heads, qk_norm_eps=norm_eps if qk_norm else None,
            bias=attention_bias, split_qkv=split_qkv, rotary_fp32=rotary_fp32,
        )
        self.mlp = _VisionMLP(config, width, gated, bias=mlp_bias, post_activation_limit=post_activation_limit)

    def forward(self, x, tables, lengths):
        x = x + self.self_attn(self.input_layernorm(x), tables, lengths)
        return x + self.mlp(self.post_attn_layernorm(x))


class _VisionPatchMerger(nn.Module):
    def __init__(self, norm, merged_width, out_width):
        super().__init__()
        self.ln_q = norm
        self.mlp = nn.Sequential(nn.Linear(merged_width, merged_width), nn.GELU(), nn.Linear(merged_width, out_width))

    def forward(self, x):
        x = self.ln_q(x).reshape(-1, self.mlp[0].in_features)
        return self.mlp(x)


class _Vision(nn.Module):
    def __init__(self, config, windowed, *, kv_heads=None, split_qkv=False):
        super().__init__()
        width = config["hidden_size"] if windowed else config["embed_dim"]
        self.merge = config["spatial_merge_size"]
        patch = config["patch_size"]
        self.patch_embed = SpatiotemporalPatchEmbedding(
            config["in_channels"], width, config["temporal_patch_size"], patch, bias=False
        )
        self.head_dim = width // config["attn_heads"]
        if width % config["attn_heads"] or self.head_dim % 4:
            raise ValueError("Vision rotary attention requires head width divisible by four")
        self.theta = config["rope_parameters"]["rope_theta"]
        self.window = config["attention_window"].pixels // (patch * self.merge) if windowed else None
        if windowed and self.window < 1:
            raise ValueError("Vision window must cover at least one merge block")
        self.full = config["attention_window"].full_attention_layers if windowed else ()
        if not windowed:
            config = {**config, "intermediate_size": int(config["mlp_ratio"] * width)}
        self.blocks = nn.ModuleList(
            _Block(config, width, windowed, kv_heads, split_qkv=split_qkv) for _ in range(config["layers_hidden"])
        )
        norm = (_RMSNorm if windowed else nn.LayerNorm)(width, eps=1e-6)
        out = config["out_hidden_size"] if windowed else config["hidden_size"]
        self.merger = _VisionPatchMerger(norm, width * self.merge**2, out)

    def forward(self, pixels, grid):
        proj = self.patch_embed.proj
        expected = proj.weight[0].numel()
        if pixels.ndim != 2 or pixels.shape[-1] != expected:
            raise ValueError("pixel_values must contain flattened temporal/spatial patches")
        x = self.patch_embed(pixels)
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
                blocks = _window_groups(t, mh, mw, self.window, offset, x.device)
                offset += t * mh * mw
                order.extend(blocks)
                windows.extend(len(chunk) * group for chunk in blocks)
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
        pooled = self.merger(x)
        return pooled[torch.argsort(order, stable=True)] if self.window else pooled


class _VisualPrefill(_ModalPrefill):
    def position_ids(self, mask, length):
        # The composite computes image-aware coordinates and keeps rotary deltas with the cache.
        return None


def _cached_media_delta(cache, key="qwen_vl_rope_delta"):
    if getattr(cache, "is_paged_dispatch_cache", False):
        return cache.requests[0].model_state.get(key)
    return getattr(cache, key, None)


def _store_media_delta(cache, delta, key="qwen_vl_rope_delta"):
    if getattr(cache, "is_paged_dispatch_cache", False):
        cache.requests[0].model_state[key] = delta
    else:
        setattr(cache, key, delta)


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
        self._build_modalities(config)

    def _build_modalities(self, config):
        self.config = qwen2_vl_config(config, self.family, self.architecture)
        text = self.config["text_config"]
        vision = self.config["vision_config"]
        windowed = self.family == "qwen2_5_vl"
        self.tied_weights = text["tie_word_embeddings"]
        self.image_token_id = self.config["image_token_id"]
        self.video_token_id = self.config["video_token_id"]
        self.tokens_per_second = vision["tokens_per_second"] if windowed else None
        self.model = nn.Module()
        self.model.visual = _Vision(vision, windowed)
        self._attach_decoder(text, _Text)

    @staticmethod
    def normalize_checkpoint_index(index):
        aliases = (
            ("visual.", "model.visual."),
            ("model.layers.", "model.language_model.layers."),
            # Released checkpoints keep the text embedding on the outer model.
            ("model.embed_tokens.", "model.language_model.token_embedding."),
            ("model.token_embedding.", "model.language_model.token_embedding."),
            ("model.norm.", "model.language_model.norm."),
        )
        return rename_checkpoint_prefixes(index, aliases, "Qwen2-VL")

    def _visual_features(self, pixels, grid):
        return self.model.visual(pixels, grid), ()

    def get_image_features(self, pixel_values, image_grid_thw):
        return self._visual_features(pixel_values, image_grid_thw)[0]

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self._visual_features(pixel_values_videos, video_grid_thw)[0]

    @property
    def vision_merge_size(self):
        return self.model.visual.merge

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
                    m = self.vision_merge_size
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

    def _visual_embeddings(self, input_ids, mm_token_type_ids, image, video):
        x = self.get_input_embeddings()(input_ids)
        deepstack = {}
        for modality, ((pixels, grid), token) in enumerate((
            (image, self.image_token_id),
            (video, self.video_token_id),
        ), start=1):
            if pixels is not None:
                features, levels = self._visual_features(pixels, grid)
                mask = self._visual_slots(input_ids, mm_token_type_ids, token, modality)
                if int(mask.sum()) != features.size(0):
                    raise ValueError("Visual placeholder count must match merged patches")
                x = x.masked_scatter(mask.unsqueeze(-1), features.to(x))
                if levels:
                    deepstack[modality] = (mask, levels)
        return x, deepstack

    def calibration_media(
        self, input_ids, *, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_token_type_ids=None, second_per_grid_ts=None,
    ):
        image = pixel_values, image_grid_thw
        video = pixel_values_videos, video_grid_thw
        if any((pixels is None) != (grid is None) for pixels, grid in (image, video)):
            raise ValueError(f"{self.family} calibration requires pixels and grid metadata together for each modality")
        positions = None
        if image_grid_thw is not None or video_grid_thw is not None:
            positions, _ = self._positions(
                input_ids, mm_token_type_ids, None, image_grid_thw, video_grid_thw, second_per_grid_ts,
            )
        hidden, _ = self._visual_embeddings(input_ids, mm_token_type_ids, image, video)
        return hidden, positions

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
        **decoder_inputs,
    ):
        x, deepstack = self._visual_embeddings(
            input_ids, mm_token_type_ids, (pixel_values, image_grid_thw), (pixel_values_videos, video_grid_thw),
        )
        delta = None
        if position_ids is None:
            if image_grid_thw is not None or video_grid_thw is not None:
                position_ids, delta = self._positions(
                    input_ids, mm_token_type_ids, attention_mask, image_grid_thw, video_grid_thw, second_per_grid_ts
                )
                if delta is not None and attention_mask is not None:
                    # Translate the logical rotary delta to the physical cache offset once.
                    delta = delta - (~attention_mask.bool()).sum(-1, keepdim=True)
            elif (cached_delta := _cached_media_delta(cache)) is not None:
                start = cache.get_seq_length()
                position_ids = start + torch.arange(input_ids.size(1), device=x.device) + cached_delta
        layer_inputs = {**self._token_inputs(input_ids), **decoder_inputs}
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
