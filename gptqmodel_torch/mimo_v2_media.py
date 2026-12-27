# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared image, video, and audio-code generation for MiMo V2.5."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv, split_heads
from .checkpoint import rename_checkpoint_keys
from .llama import _Layer, _positive_float, _positive_int, _RMSNorm, _rotary, _rotary_inv_freq
from .llama_layers import GatedMLP
from .llava import _ImageTokenDecoder, _ModalPrefill
from .mimo_v2 import _MiMoV2FusedDecoder
from .nn import apply_rotary
from .qwen2_vl import _vision_grid
from .vision_patches import SpatiotemporalPatchEmbedding


_VISION_QUERY_TILE = 256
_MEDIA_INPUTS = (
    ("image", "image_embeds", ("pixel_values", "image_grid_thw")),
    ("video", "video_embeds", ("video_pixel_values", "video_grid_thw")),
    ("audio", "audio_embeds", ("audio_codes",)),
)


class _VisionAttention(nn.Module):
    def __init__(self, config, window):
        super().__init__()
        width = config["hidden_size"]
        heads = _positive_int(config["attention_heads"], "attention_heads")
        kv_heads = _positive_int(config["key_value_heads"], "key_value_heads")
        self.head_dim = _positive_int(config.get("qk_channels", 64), "qk_channels")
        if heads % kv_heads or self.head_dim % 4:
            raise ValueError("MiMo vision requires whole query groups and head widths divisible by four")
        self.repeats = heads // kv_heads
        self.sections = (heads * self.head_dim, kv_heads * self.head_dim, kv_heads * self.head_dim)
        self.window = window
        self.fused_qkv = nn.Linear(width, sum(self.sections))
        self.proj = nn.Linear(self.sections[0], width)
        self.sinks = nn.Parameter(torch.zeros(heads)) if window is not None and config.get("use_sink") else None

    def _attend_frame(self, q, k, v):
        if self.window is None:
            return F.scaled_dot_product_attention(q, repeat_kv(k, self.repeats), repeat_kv(v, self.repeats))
        size = q.size(-2)
        positions = torch.arange(size, device=q.device)
        tiles = []
        for start in range(0, size, _VISION_QUERY_TILE):
            stop = min(size, start + _VISION_QUERY_TILE)
            lo, hi = max(0, start - self.window), min(size, stop + self.window)
            mask = q.new_zeros((1, q.size(1) if self.sinks is not None else 1, stop - start, hi - lo))
            # A local vision sink biases the first actual patch key.
            if self.sinks is not None and lo == 0:
                mask[..., 0] = self.sinks[:, None]
            distance = positions[start:stop, None] - positions[None, lo:hi]
            mask.masked_fill_(distance.abs() > self.window, -torch.inf)
            tiles.append(F.scaled_dot_product_attention(
                q[..., start:stop, :], repeat_kv(k[..., lo:hi, :], self.repeats),
                repeat_kv(v[..., lo:hi, :], self.repeats), attn_mask=mask,
            ))
        return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=-2)

    def forward(self, hidden, rotary, lengths):
        q, k, v = (split_heads(part, self.head_dim) for part in self.fused_qkv(hidden).split(self.sections, dim=-1))
        q, k = (apply_rotary(tensor.float(), *rotary).to(tensor.dtype) for tensor in (q, k))
        partitions = (tensor.transpose(0, 1).unsqueeze(0).split(lengths, dim=-2) for tensor in (q, k, v))
        context = torch.cat([self._attend_frame(*frame) for frame in zip(*partitions, strict=True)], dim=-2)
        return self.proj(context[0].transpose(0, 1).flatten(1))


class _VisionBlock(nn.Module):
    def __init__(self, config, window):
        super().__init__()
        width = config["hidden_size"]
        eps = config.get("rms_norm_eps", 1e-6)
        self.input_layernorm = nn.RMSNorm(width, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(width, eps=eps)
        self.self_attn = _VisionAttention(config, window)
        self.mlp = GatedMLP(width, config["intermediate_size"], bias=True, linear=nn.Linear)

    def forward(self, hidden, rotary, lengths):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rotary, lengths)
        return hidden + self.mlp(self.post_attention_layernorm(hidden), F.silu)


class _VisionTower(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        width = _positive_int(config["hidden_size"], "vision hidden_size")
        depth = _positive_int(config["layers_hidden"], "vision depth")
        modes = config.get("vit_window_attn_types")
        if not isinstance(modes, list) or len(modes) != depth or any(type(mode) is not int or mode not in (-1, 0, 1) for mode in modes):
            raise ValueError("MiMo vision requires one full, row, or column attention mode per block")
        full = config.get("fullatt_block_indexes", ())
        if not isinstance(full, (list, tuple)) or any(type(index) is not int or not 0 <= index < depth for index in full):
            raise ValueError("MiMo vision full attention indexes must identify valid blocks")
        if config["out_hidden_size"] != text_width or config.get("hidden_act", "silu") != "silu":
            raise ValueError("MiMo vision requires SiLU and the text decoder's output width")
        self.column_blocks = tuple(mode == 1 for mode in modes)
        self.merge = _positive_int(config["spatial_merge_size"], "spatial_merge_size")
        patch = _positive_int(config["patch_size"], "patch_size")
        temporal = _positive_int(config["temporal_patch_size"], "temporal_patch_size")
        channels = _positive_int(config.get("in_channels", config.get("in_chans", 3)), "in_chans")
        self.patch_embed = SpatiotemporalPatchEmbedding(channels, width, temporal, patch, bias=False)
        window = _positive_int(config["visual_token_window_size"], "visual_token_window_size")
        self.blocks = nn.ModuleList(_VisionBlock(config, None if index in full else window) for index in range(depth))
        self.merger = nn.Module()
        self.merger.ln_q = nn.LayerNorm(width, eps=1e-6, bias=False)
        merged = width * self.merge**2
        self.merger.mlp = nn.Sequential(nn.Linear(merged, merged, bias=False), nn.GELU(), nn.Linear(merged, text_width, bias=False))

    def forward(self, pixels, grid):
        project = self.patch_embed.proj
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != 2 or pixels.size(-1) != project.weight[0].numel():
            raise ValueError("MiMo pixel values must contain flattened temporal/spatial patches")
        if not isinstance(grid, torch.Tensor) or grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("MiMo vision requires an integer grid_thw tensor")
        lengths, coordinates, column_order = [], [], []
        offset = 0
        group = self.merge**2
        for frames, height, width, coords in _vision_grid(grid, self.merge, project.weight.device, patch_count=pixels.size(0)):
            count = frames * height * width
            columns = torch.arange(offset, offset + count, device=project.weight.device)
            columns = columns.reshape(frames, height // self.merge, width // self.merge, group)
            column_order.append(columns.transpose(1, 2).flatten())
            coordinates.append(coords.repeat(frames, 1))
            lengths.extend([height * width] * frames)
            offset += count
        inverse = _rotary_inv_freq(
            self.blocks[0].self_attn.head_dim // 2, {"type": "default", "theta": 10_000}, project.weight.device
        )
        phase = (torch.cat(coordinates).unsqueeze(-1) * inverse).flatten(1).repeat(1, 2).unsqueeze(1)
        columns = torch.cat(column_order)
        restore = columns.argsort(stable=True)
        row_rotary = phase.cos(), phase.sin()
        col_rotary = tuple(table.index_select(0, columns) for table in row_rotary)
        hidden = self.patch_embed(pixels.to(project.weight))
        in_columns = False
        for columns_next, block in zip(self.column_blocks, self.blocks, strict=True):
            if columns_next != in_columns:
                hidden = hidden.index_select(0, columns if columns_next else restore)
                in_columns = columns_next
            hidden = block(hidden, col_rotary if in_columns else row_rotary, lengths)
        merged = self.merger.ln_q(hidden).reshape(-1, self.merger.mlp[0].in_features)
        return self.merger.mlp(merged)


def _channel_values(value, count, name):
    parts = tuple(map(int, value.split("-"))) if isinstance(value, str) else (value,)
    if len(parts) == 1:
        parts *= count
    if len(parts) != count or any(type(part) is not int or part < 0 for part in parts):
        raise ValueError(f"MiMo audio requires a valid {name} for each speech channel")
    return parts


class _AudioEncoder(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        if config["out_hidden_size"] != text_width or config.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("MiMo audio requires full rotary embeddings and the text decoder's output width")
        self.width = _positive_int(config["input_local_dim"], "input_local_dim")
        self.channels = _positive_int(config["audio_channels"], "audio_channels")
        self.group_size = _positive_int(config["group_size"], "audio group_size")
        self.vocabularies = _channel_values(config["speech_vocab_size"], self.channels, "speech_vocab_size")
        self.padding_ids = _channel_values(config["speech_zeroemb_idx"], self.channels, "speech_zeroemb_idx")
        if any(padding >= vocab for padding, vocab in zip(self.padding_ids, self.vocabularies, strict=True)):
            raise ValueError("MiMo speech padding IDs must belong to their channel vocabularies")
        heads = _positive_int(config["input_local_attn_heads"], "input_local_attn_heads")
        self.head_dim = self.width // heads
        if self.width % heads or self.head_dim % 2 or config.get("input_local_head_dim", self.head_dim) != self.head_dim:
            raise ValueError("MiMo audio requires evenly divided rotary attention heads")
        self.theta = _positive_float(config.get("rope_theta", 640_000), "audio rope_theta")
        self.full_attention = config.get("input_full_attention", True)
        if type(self.full_attention) is not bool:
            raise ValueError("MiMo audio input_full_attention must be boolean")
        inner = _positive_int(config["input_local_intermediate_size"], "input_local_intermediate_size")
        layers = _positive_int(config["input_local_layers"], "input_local_layers")
        local = {"model_type": "qwen2", "hidden_size": self.width, "intermediate_size": inner, "hidden_act": "silu"}
        self.input_local_transformer = nn.Module()
        self.input_local_transformer.layers = nn.ModuleList(
            _Layer(local, index, heads, heads, self.head_dim, None) for index in range(layers)
        )
        self.input_local_transformer.norm = _RMSNorm(self.width, 1e-6) if config.get("add_post_norm", True) else nn.Identity()
        projected = self.width * self.group_size
        depth = config.get("projection_layers", 2)
        if depth == 1:
            self.projection = nn.Linear(projected, text_width, bias=False)
        elif depth == 2:
            self.projection = nn.Sequential()
            self.projection.add_module("mlp", nn.Sequential(
                nn.Linear(projected, projected * 4, bias=False), nn.GELU(), nn.Linear(projected * 4, text_width, bias=False),
            ))
        else:
            raise ValueError("MiMo audio requires one or two projection layers")

    def forward(self, speech_embeddings, codes):
        if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or not codes.size(0) or codes.size(1) < self.channels or codes.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("MiMo audio codes must be a nonempty integer [frames, channels] tensor")
        codes = codes[:, :self.channels].to(device=speech_embeddings[0].weight.device, dtype=torch.long)
        if (codes < 0).any() or (codes >= codes.new_tensor(self.vocabularies)).any():
            raise ValueError("MiMo audio codes must belong to their channel vocabularies")
        extra = -codes.size(0) % self.group_size
        if extra:
            codes = torch.cat((codes, codes[-1:].expand(extra, -1)))
        grouped = codes.view(-1, self.group_size, self.channels)
        hidden = speech_embeddings[0](grouped[..., 0])
        for channel in range(1, self.channels):
            hidden.add_(speech_embeddings[channel](grouped[..., channel]))
        positions = torch.arange(self.group_size, device=hidden.device)[None]
        rotary = _rotary(positions, self.head_dim, {"type": "default", "theta": self.theta}, hidden.dtype)
        mask = torch.ones(self.group_size, self.group_size, dtype=torch.bool, device=hidden.device) if self.full_attention else None
        for layer in self.input_local_transformer.layers:
            hidden = layer(hidden, rotary, mask, None)
        return self.projection(self.input_local_transformer.norm(hidden).flatten(1))


class StandaloneMiMoV2Media(_MiMoV2FusedDecoder):
    """Decode expanded prompt IDs with prepared patches, audio codes, or features."""

    processor_options = frozenset(key for _, embeds, raw in _MEDIA_INPUTS for key in (embeds, *raw))

    def normalize_checkpoint_index(self, index):
        index = super().normalize_checkpoint_index(index)
        return rename_checkpoint_keys(
            index,
            lambda name: name.removesuffix("attention_sink_bias") + "sinks"
            if name.startswith("visual.") and name.endswith(".self_attn.attention_sink_bias") else name,
            self.family,
        )

    def __init__(self, config):
        vision, audio = config.get("vision_config"), config.get("audio_config")
        if config.get("vision_model_type", "mimovl") != "mimovl" or not isinstance(vision, dict) or not isinstance(audio, dict):
            raise ValueError("MiMo V2 prepared media requires its vision and audio encoder configurations")
        super().__init__({"attention_heads": 64, "key_value_heads": 4, "n_routed_experts": 256, **config})
        processor = config.get("processor_config")
        if processor is None:
            processor = {}
        if not isinstance(processor, dict):
            raise ValueError("MiMo V2 processor_config must be a dictionary")
        markers = {}
        for kind, _, _ in _MEDIA_INPUTS:
            key = f"{kind}_token_id"
            primary, fallback = (processor, config) if kind == "audio" else (config, processor)
            marker = primary.get(key)
            if marker is None:
                marker = fallback.get(key)
            if type(marker) is not int or not 0 <= marker < self.config["vocab"]:
                raise ValueError(f"MiMo {key} must be within the text vocabulary")
            markers[kind] = marker
        if len(set(markers.values())) != len(markers):
            raise ValueError("MiMo media placeholder IDs must be distinct")
        self.media_tokens = markers
        width = self.config["hidden_size"]
        self.visual = _VisionTower(vision, width)
        self.audio_encoder = _AudioEncoder(audio, width)
        self.speech_embeddings = nn.ModuleList(
            nn.Embedding(vocab, self.audio_encoder.width, padding_idx=padding)
            for vocab, padding in zip(self.audio_encoder.vocabularies, self.audio_encoder.padding_ids, strict=True)
        )
        self.eval()

    def _media_embeddings(self, input_ids, media):
        hidden = self.embed(input_ids)
        for kind, feature_key, raw_keys in _MEDIA_INPUTS:
            features = media.get(feature_key)
            if features is None:
                supplied = tuple(media.get(key) for key in raw_keys)
                if all(value is None for value in supplied):
                    continue
                if any(value is None for value in supplied):
                    raise ValueError(f"MiMo {kind} requires {', '.join(raw_keys)}")
                features = self.audio_encoder(self.speech_embeddings, *supplied) if kind == "audio" else self.visual(*supplied)
            if not isinstance(features, torch.Tensor) or features.ndim != 2 or not features.is_floating_point():
                raise ValueError(f"MiMo {feature_key} must be a floating-point [tokens, hidden] tensor")
            hidden = _ImageTokenDecoder.merge_features(hidden, input_ids == self.media_tokens[kind], features, modality=kind)
        return hidden

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, inputs_embeds=None, **media,
    ):
        unknown = media.keys() - self.processor_options
        if unknown:
            raise TypeError(f"Unsupported MiMo processor inputs {sorted(unknown)}")
        if any(value is not None for value in media.values()):
            if input_ids is None or input_ids.ndim != 2 or inputs_embeds is not None:
                raise ValueError("MiMo media requires expanded input_ids")
            if cache is not None and cache.get_seq_length():
                raise ValueError("MiMo media may only be supplied during prefill")
            inputs_embeds = self._media_embeddings(input_ids, media)
            input_ids = None
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.conditional = _ModalPrefill(self)
        return dispatcher
