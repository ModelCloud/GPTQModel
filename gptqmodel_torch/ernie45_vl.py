# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 VL packed decoding with modality-specific expert banks."""

import pcre
import torch
from torch import nn

from .checkpoint import (
    CheckpointIndexView,
    TransposedCheckpointWeight,
    rename_checkpoint_prefixes,
    split_checkpoint_rows,
)
from .ernie45 import StandaloneErnie45, _ErnieExperts, _ErnieLayer
from .ernie_config import ernie45_vl_config
from .llama import _MLP, _RMSNorm, _rotary_inv_freq
from .mixtral import normalize_expert_index
from .qwen2_vl import StandaloneQwen2VL, _Block, _MultimodalPositions, _vision_grid, _vision_rotary


_BANKS = ("text_moe", "vision_moe")
_LAYERS = "model.language_model.layers"
_EXPERT = pcre.compile(r"(model\.language_model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(.+)")


class _ModalityExperts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        widths = config["moe_intermediate_size"]
        for name, width in zip(_BANKS, widths, strict=True):
            bank = dict(config, moe_intermediate_size=width, moe_num_shared_experts=0)
            self.add_module(name, _ErnieExperts(bank, group))
        shared = widths[0] * config["moe_num_shared_experts"]
        self.shared_experts = _MLP(dict(config, intermediate_size=shared), group) if shared else None

    def forward(self, hidden, vision_tokens):
        flat = hidden.flatten(0, 1)
        if vision_tokens is None:
            output = self.text_moe(flat)
        else:
            output = torch.empty_like(flat)
            visual = vision_tokens.flatten()
            for selected, bank in ((~visual, self.text_moe), (visual, self.vision_moe)):
                rows = selected.nonzero().flatten()
                if rows.numel():
                    output[rows] = bank(flat[rows])
        output = output.reshape_as(hidden)
        return output if self.shared_experts is None else output + self.shared_experts(hidden)


class _ErnieVLLayer(_ErnieLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.sparse = index in config["moe_layers"]
        super().__init__(config, index, heads, kv_heads, head_dim, group,
                         mlp_class=_ModalityExperts if self.sparse else None)

    def forward(self, x, rotations, mask, cache, *, vision_tokens=None):
        if not self.sparse:
            return super().forward(x, rotations, mask, cache)
        x = x + self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x), vision_tokens)


class _Text(_MultimodalPositions, StandaloneErnie45):
    layer_class = _ErnieVLLayer

    def __init__(self, config):
        rope = dict(config["rope_parameters"])
        sections = rope.pop("mrope_section")
        super().__init__(dict(config, rope_parameters=rope))
        if (not isinstance(sections, (list, tuple)) or len(sections) != 3
                or any(type(value) is not int or value < 0 for value in sections)
                or sections[0] != sections[1] or sum(sections) * 2 != self.head_dim):
            raise ValueError("ERNIE VL mrope_section must partition rotary pairs into equal spatial axes and time")
        self.spatial_width = sections[0] + sections[1]

    def rotary_embeddings(self, position_ids, dtype):
        if position_ids.ndim == 2:
            return super().rotary_embeddings(position_ids, dtype)
        inv = _rotary_inv_freq(self.head_dim, self.rope, position_ids.device)
        pair = torch.arange(inv.numel(), device=inv.device)
        axes = torch.where(pair < self.spatial_width, pair % 2 + 1, 0)
        positions = position_ids.movedim(0, -1).index_select(-1, axes)
        phase = positions.float() * inv
        phase = torch.cat((phase, phase), dim=-1).unsqueeze(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def run_layers(self, x, input_ids, rotations, masks, cache, *, moe_mm_token_type_ids=None):
        visual = None if moe_mm_token_type_ids is None else moe_mm_token_type_ids.bool()
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, rotations, masks[window], cache, vision_tokens=visual)
        return x


class _Vision(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config["hidden_size"], config["attention_heads"]
        self.head_dim = width // heads
        if width % heads or self.head_dim % 4:
            raise ValueError("ERNIE VL vision attention requires a head width divisible by four")
        self.merge = config["spatial_merge_size"]
        self.theta = (config.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Linear(config["in_channels"] * config["patch_size"] ** 2, width, bias=False)
        self.blocks = nn.ModuleList(_Block(config, width, False) for _ in range(config["layers_hidden"]))
        self.ln = nn.LayerNorm(width, eps=config["rms_norm_eps"])

    def forward(self, pixels, grid):
        projection = self.patch_embed.proj
        if pixels.ndim != 2 or pixels.size(1) != projection.in_features:
            raise ValueError("ERNIE VL pixel values must contain flattened spatial patches")
        if grid is None or grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("ERNIE VL grids must be integer patch counts")
        parts = tuple(_vision_grid(grid, self.merge, pixels.device, patch_count=pixels.size(0)))
        tables = _vision_rotary(torch.cat([coords.repeat(t, 1) for t, _, _, coords in parts]), self.head_dim, self.theta)
        lengths = [h * w for t, h, w, _ in parts for _ in range(t)]
        hidden = projection(pixels.to(projection.weight.dtype))
        for block in self.blocks:
            hidden = block(hidden, tables, lengths)
        return self.ln(hidden), [(t, h * w // self.merge**2) for t, h, w, _ in parts]


class _ResampleMLP(nn.Module):
    def __init__(self, inputs, width, eps):
        super().__init__()
        self.fc1 = nn.Linear(inputs, width)
        self.fc2 = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width, eps=eps)

    def forward(self, x):
        return self.ln(self.fc2(nn.functional.gelu(self.fc1(x))))


class _Resampler(nn.Module):
    def __init__(self, vision, text):
        super().__init__()
        self.stride = vision["temporal_merge_size"]
        self.width = vision["hidden_size"] * vision["spatial_merge_size"] ** 2
        eps = vision["rms_norm_eps"]
        self.spatial_linear = _ResampleMLP(self.width, self.width, eps)
        self.temporal_linear = _ResampleMLP(self.stride * self.width, self.width, eps)
        self.mlp = nn.Linear(self.width, text["hidden_size"])
        self.after_norm = _RMSNorm(text["hidden_size"], text["rms_norm_eps"])

    def forward(self, hidden, sizes):
        groups = self.spatial_linear(hidden.reshape(-1, self.width)).split([t * n for t, n in sizes])
        chunks = []
        for part, (frames, spatial) in zip(groups, sizes, strict=True):
            # The final group repeats the final frame within this item only.
            steps = torch.arange(frames + (-frames % self.stride), device=part.device).clamp_max(frames - 1)
            grouped = part.reshape(frames, spatial, self.width)[steps]
            grouped = grouped.reshape(-1, self.stride, spatial, self.width).transpose(1, 2)
            chunks.append(grouped.reshape(-1, self.stride * self.width))
        return self.after_norm(self.mlp(self.temporal_linear(torch.cat(chunks))))


class StandaloneErnie45VL(StandaloneQwen2VL):
    processor_options = StandaloneQwen2VL.processor_options | {"moe_mm_token_type_ids"}

    def __init__(self, config):
        nn.Module.__init__(self)
        text, vision = ernie45_vl_config(config)
        self.config = config
        self.family = config["model_type"]
        self.tied_weights = text["tie_word_embeddings"]
        self.image_token_id = config.get("image_token_id", config.get("im_patch_id", 100295))
        self.video_token_id = config.get("video_token_id", 103367)
        if self.image_token_id == self.video_token_id or any(
            type(token) is not int or not 0 <= token < text["vocab"]
            for token in (self.image_token_id, self.video_token_id)
        ):
            raise ValueError("ERNIE VL requires distinct image and video IDs inside the vocabulary")
        self.tokens_per_second = None
        self.model = nn.Module()
        self.model.vision_tower = _Vision(vision)
        self.model.resampler_model = _Resampler(vision, text)
        self._attach_decoder(text, _Text)
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"{_LAYERS}.{i}.mlp.{bank}.router.weight" for i in text["moe_layers"] for bank in _BANKS
        }

    @property
    def vision_merge_size(self):
        return self.model.vision_tower.merge

    def _visual_features(self, pixels, grid):
        features, sizes = self.model.vision_tower(pixels, grid)
        return self.model.resampler_model(features, sizes), ()

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        if video_grid is not None:
            stride = self.model.resampler_model.stride
            video_grid = video_grid.clone()
            video_grid[:, 0] = (video_grid[:, 0] + stride - 1) // stride
        return super()._positions(ids, types, mask, image_grid, video_grid, seconds)

    def forward(self, input_ids, *args, moe_mm_token_type_ids=None, **kwargs):
        if moe_mm_token_type_ids is not None and (
            moe_mm_token_type_ids.shape != input_ids.shape
            or not moe_mm_token_type_ids.numel()
            or moe_mm_token_type_ids.is_floating_point() or moe_mm_token_type_ids.is_complex()
            or moe_mm_token_type_ids.min() < 0 or moe_mm_token_type_ids.max() > 2
        ):
            raise ValueError("ERNIE VL MoE token types must match the current tokens and be in [0, 2]")
        return super().forward(input_ids, *args, moe_mm_token_type_ids=moe_mm_token_type_ids, **kwargs)

    def normalize_checkpoint_index(self, index):
        aliases = [("vision_model.", "model.vision_tower."), ("model.vision_model.", "model.vision_tower."),
                   ("model.layers.", _LAYERS + "."),
                   ("model.token_embedding.", "model.language_model.token_embedding."),
                   ("model.norm.", "model.language_model.norm.")]
        for block in ("spatial_linear", "temporal_linear"):
            root = f"model.resampler_model.{block}."
            aliases.extend((f"{root}{part}.", f"{root}{name}.") for part, name in ((0, "fc1"), (2, "fc2"), (3, "ln")))
        index = rename_checkpoint_prefixes(index, aliases, "ERNIE VL")
        text = self.calibration_decoder.config
        count, width = text["moe_num_experts"], text["hidden_size"]
        refs = {}

        def insert(key, ref):
            if key in refs:
                raise ValueError(f"Conflicting ERNIE VL checkpoint keys for {key}")
            refs[key] = ref

        for name, ref in index.refs.items():
            if match := _EXPERT.fullmatch(name):
                prefix, number, tail = match.groups()
                bank, expert = divmod(int(number), count)
                if bank >= len(_BANKS):
                    raise ValueError(f"Unexpected ERNIE VL expert index for {name}")
                name = f"{prefix}.{_BANKS[bank]}.experts.{expert}.{tail}"
            insert(name, ref)
        for layer in text["moe_layers"]:
            prefix = f"{_LAYERS}.{layer}.mlp."
            for bank, suffix in zip(_BANKS, ("weight", "weight_1"), strict=True):
                if (source := refs.pop(prefix + "gate." + suffix, None)) is not None:
                    target = f"{prefix}{bank}.router.weight"
                    if source.shape != (width, count) or not source.dtype.is_floating_point:
                        raise ValueError(f"Invalid ERNIE VL router shape or dtype for {source.name}")
                    insert(target, TransposedCheckpointWeight(target, source))
            correction = "moe_statics.e_score_correction_bias"
            split_checkpoint_rows(refs, prefix + correction, [(f"{prefix}{bank}.router.{correction}", 1) for bank in _BANKS], (count,))
        if refs.keys() != index.refs.keys():
            index = CheckpointIndexView(refs)
        for bank, inner in zip(_BANKS, text["moe_intermediate_size"], strict=True):
            index = normalize_expert_index(index, count, width, inner, "ERNIE VL", module=f"mlp.{bank}", layers=_LAYERS)
        return index
