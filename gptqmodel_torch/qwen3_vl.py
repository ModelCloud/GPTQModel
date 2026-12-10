# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL with learned spatial embeddings, DeepStack and interleaved M-RoPE."""

from functools import partial
from math import isqrt
from types import SimpleNamespace

import torch
from torch import nn

from .checkpoint import rename_checkpoint_prefixes
from .llama import _MLP, StandaloneQwen3
from .mixtral import SparseExpertMLP, normalize_expert_index
from .model_config import rotary_parameters
from .qwen2_vl import (
    StandaloneQwen2VL,
    _Attention,
    _MultimodalPositions,
    _packed_positions,
    _vision_grid,
    _vision_rotary,
)
from .qwen2_vl import _Block as _VisionBlock
from .qwen3_moe import StandaloneQwen3Moe, _Qwen3MoeLayer
from .qwen3_vl_ops import (
    Qwen3VLVisionMLP,
    Qwen3VLVisionPatchEmbed,
    Qwen3VLVisionPatchMerger,
    add_deepstack,
    interleaved_multimodal_rotary,
    timestamped_video_grids,
)
from .qwen4 import StandaloneQwen4
from .qwen4_metadata import QWEN4_TEXT_TYPES, qwen4_text_only
from .qwen4_ple import normalize_ple_index
from .qwen_config import qwen3_vision_config
from .qwen_hybrid import StandaloneQwenHybrid


class _Block(_VisionBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = _Attention(config.hidden_size, config.num_heads)
        self.mlp = Qwen3VLVisionMLP(config)


class Qwen3VisionTower(nn.Module):
    """Encode processor-ordered patches and return pooled and per-depth language features."""

    merger_class = Qwen3VLVisionPatchMerger
    deepstack_name = "deepstack_merger_list"

    def __init__(self, options):
        super().__init__()
        config = SimpleNamespace(**options)
        self.merge = config.spatial_merge_size
        self.head_dim = config.hidden_size // config.num_heads
        if config.hidden_size % config.num_heads or self.head_dim % 4:
            raise ValueError("Qwen3-VL needs whole heads with two rotary axes")
        self.theta = (options.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.side = isqrt(config.num_position_embeddings)
        if self.side**2 != config.num_position_embeddings:
            raise ValueError("Expected a square Qwen3-VL position table")
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.depth))
        self.merger = self.merger_class(config)
        self.deepstack_visual_indexes = tuple(config.deepstack_visual_indexes)
        mergers = nn.ModuleList(self.merger_class(config, True) for _ in self.deepstack_visual_indexes)
        self.add_module(self.deepstack_name, mergers)

    def forward(self, pixels, grid):
        if pixels.ndim != 2 or pixels.size(-1) != self.patch_embed.proj.weight[0].numel():
            raise ValueError("Expected flattened Qwen3-VL patches")
        x = self.patch_embed(pixels)
        coords, positions, lengths = [], [], []
        for frames, height, width, ij in _vision_grid(grid, self.merge, x.device):
            coords.append(ij.repeat(frames, 1))
            # Interpolate the learned square table in unmerged patch coordinates.
            rows = torch.linspace(0, self.side - 1, height, device=x.device, dtype=torch.float32)[ij[:, 0]]
            cols = torch.linspace(0, self.side - 1, width, device=x.device, dtype=torch.float32)[ij[:, 1]]
            r, c = rows.long(), cols.long()
            r1, c1 = (r + 1).clamp_max(self.side - 1), (c + 1).clamp_max(self.side - 1)
            dr, dc = rows - r, cols - c
            ids = torch.stack((r * self.side + c, r * self.side + c1, r1 * self.side + c, r1 * self.side + c1), -1)
            weights = torch.stack(((1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc), -1)
            positions.append((self.pos_embed(ids) * weights[..., None]).sum(1).to(x.dtype).repeat(frames, 1))
            lengths.extend([height * width] * frames)
        if sum(lengths) != x.size(0):
            raise ValueError("Qwen3-VL grid volume must match the patch count")
        x = x + torch.cat(positions)
        tables = _vision_rotary(torch.cat(coords), self.head_dim, self.theta)
        deep = []
        for i, block in enumerate(self.blocks):
            x = block(x, tables, lengths)
            if i in self.deepstack_visual_indexes:
                merger = self.get_submodule(self.deepstack_name)[self.deepstack_visual_indexes.index(i)]
                deep.append(merger(x))
        return self.merger(x), deep


class DeepStackDecoder:
    """Add merged patch residuals to their matching initial language layers."""

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, **kwargs):
        position_ids, attention_mask = _packed_positions(
            position_ids, attention_mask, cache, use_cache, self.layer_windows
        )
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, **kwargs)

    def run_layers(self, x, input_ids, rotations, masks, cache, *, visual_pos_masks=None, deepstack_visual_embeds=()):
        for index, (layer, window) in enumerate(zip(self.text_backbone.layers, self.layer_windows)):
            x = layer(x, rotations, masks[window], cache)
            x = add_deepstack(x, index, visual_pos_masks, deepstack_visual_embeds)
        return x


class _DeepStackText(DeepStackDecoder, _MultimodalPositions):
    select_axes = staticmethod(interleaved_multimodal_rotary)

    def __init__(self, config):
        config = dict(config)
        rope = dict(config["rope_parameters"])
        self.sections = tuple(rope.pop("mrope_section", [24, 20, 20]))
        rope.pop("mrope_interleaved", None)
        if len(self.sections) != 3 or any(type(v) is not int or v < 0 for v in self.sections):
            raise ValueError("Expected three nonnegative Qwen3-VL rotary sections")
        config["rope_parameters"] = rope
        super().__init__(config)


class _Text(_DeepStackText, StandaloneQwen3):
    run_layers = _DeepStackText.run_layers


class _MoeLayer(_Qwen3MoeLayer):
    # The multimodal production plan packs routed experts and keeps dense-only MLPs floating.
    dense_mlp_class = staticmethod(partial(_MLP, linear=nn.Linear))
    sparse_mlp_class = staticmethod(partial(SparseExpertMLP, stable_routing=False))


class _MoeText(_DeepStackText, StandaloneQwen3Moe):
    layer_class = _MoeLayer
    run_layers = _DeepStackText.run_layers

    def __init__(self, config):
        config = dict(config)
        config.setdefault("num_experts", config.get("num_local_experts", 60))
        super().__init__(config)


class StandaloneQwen3VL(StandaloneQwen2VL):
    family = "qwen3_vl"
    family_aliases = ()
    text_type_aliases = ()
    vision_type_aliases = ()
    architecture_aliases = ()
    architecture = "Qwen3VLForConditionalGeneration"
    text_class = _Text
    text_type = "qwen3"
    text_defaults = {}
    vision_defaults = {}
    default_theta = 500000.0
    media_token_ids = (151655, 151656)
    vision_uses_family_type = False
    has_deepstack = True
    expert_count_key = None

    def __init__(self, config):
        nn.Module.__init__(self)
        architectures = ([name] for name in (self.architecture, *self.architecture_aliases))
        if config.get("model_type") not in (self.family, *self.family_aliases) or config.get("architectures") not in (
            None, [], *architectures,
        ):
            raise ValueError(f"Expected {self.architecture}")
        self.config = dict(config)
        text = {
            "hidden_size": 4096,
            "intermediate_size": 22016,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            **self.text_defaults,
            **(config.get("text_config") or {}),
        }
        vision = dict(config.get("vision_config") or {})
        text_types = (None, self.family + "_text", *self.text_type_aliases)
        vision_types = (None, self.family + "_vision", *self.vision_type_aliases)
        if self.vision_uses_family_type:
            vision_types += (self.family,)
        if text.get("model_type") not in text_types or vision.get("model_type") not in vision_types:
            raise ValueError("Unexpected Qwen3-VL text or vision architecture")
        text.pop("architectures", None)
        if text["num_key_value_heads"] is None:
            text["num_key_value_heads"] = text["num_attention_heads"]
        self.tied_weights = bool(config.get("tie_word_embeddings", False))
        text.update(
            model_type=self.text_type,
            tie_word_embeddings=self.tied_weights,
            quantization_config=config.get("quantization_config"),
        )
        if self.default_theta is not None:
            rope = dict(rotary_parameters(text))
            rope.setdefault("rope_theta", text.get("rope_theta", self.default_theta))
            text["rope_parameters"] = rope
        self.image_token_id = config.get("image_token_id", self.media_token_ids[0])
        self.video_token_id = config.get("video_token_id", self.media_token_ids[1])
        self.tokens_per_second = None
        vision = qwen3_vision_config(vision, **self.vision_defaults)
        if not self.has_deepstack:
            vision["deepstack_visual_indexes"] = ()
        if vision["out_hidden_size"] != text["hidden_size"]:
            raise ValueError("Qwen3-VL merged patch width must match the decoder width")
        self.model = nn.Module()
        self.model.visual = Qwen3VisionTower(vision)
        if text["head_dim"] is None:
            text["head_dim"] = text["hidden_size"] // text["num_attention_heads"]
        decoder = self._attach_decoder(text, self.text_class)
        self.text_config = decoder.config

    def normalize_checkpoint_index(self, index, *, expert_fp8_block=None):
        index = super().normalize_checkpoint_index(index)
        if self.expert_count_key is None:
            return index
        config = self.text_config
        return normalize_expert_index(
            index,
            config[self.expert_count_key],
            config["hidden_size"],
            config["moe_intermediate_size"],
            self.family,
            layers="model.language_model.layers", fp8_block=expert_fp8_block,
        )

    def _visual_features(self, pixels, grid):
        return self.model.visual(pixels, grid)

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        video_grid = timestamped_video_grids(video_grid)
        return super()._positions(ids, types, mask, image_grid, video_grid, seconds)


class StandaloneQwen3VLMoe(StandaloneQwen3VL):
    family = "qwen3_vl_moe"
    architecture = "Qwen3VLMoeForConditionalGeneration"
    text_class = _MoeText
    text_type = "qwen3_moe"
    text_defaults = {
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": None,
        "moe_intermediate_size": 1408,
        "num_experts_per_tok": 4,
        "norm_topk_prob": True,
    }

    expert_count_key = "num_local_experts"


class StandaloneQwen35VL(StandaloneQwen3VL):
    family = "qwen3_5"
    architecture = "Qwen3_5ForConditionalGeneration"
    text_class = StandaloneQwenHybrid
    text_type = "qwen3_5_text"
    default_theta = 10000.0
    media_token_ids = (248056, 248057)
    auxiliary_tensor_prefixes = ("mtp.",)
    vision_uses_family_type = True
    has_deepstack = False
    text_defaults = {
        "vocab_size": 248320,
        "intermediate_size": 12288,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
    }

    def calibration_media(
        self, input_ids, *, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_token_type_ids=None, second_per_grid_ts=None,
    ):
        image = pixel_values, image_grid_thw
        video = pixel_values_videos, video_grid_thw
        if any((pixels is None) != (grid is None) for pixels, grid in (image, video)):
            raise ValueError("Qwen3.5 calibration requires pixels and grid metadata together for each modality")
        positions = None
        if image_grid_thw is not None or video_grid_thw is not None:
            positions, _ = self._positions(
                input_ids, mm_token_type_ids, None, image_grid_thw, video_grid_thw, second_per_grid_ts,
            )
        hidden, _ = self._visual_embeddings(input_ids, mm_token_type_ids, image, video)
        return hidden, positions


class StandaloneQwenDrive(StandaloneQwen35VL):
    """Qwen3.5 VLM stored under the publisher's Qwen-Drive root."""

    def __init__(self, config):
        if config.get("model_type") != "qwen_drive" or config.get("architectures") not in (
            None, [], ["QwenDriveForPlanning"], ["QwenDriveForConditionalGeneration"],
        ):
            raise ValueError("Expected the Qwen-Drive VLM checkpoint")
        vlm = config.get("vlm_config")
        if not isinstance(vlm, dict) or vlm.get("model_type", "qwen3_5") != "qwen3_5":
            raise ValueError("Qwen-Drive requires its nested Qwen3.5 VLM configuration")
        super().__init__(dict(vlm, model_type="qwen3_5", quantization_config=config.get("quantization_config")))
        self.config = dict(config)

    def normalize_checkpoint_index(self, index):
        vlm = rename_checkpoint_prefixes(index, (("vlm.", ""),), "Qwen-Drive")
        return super().normalize_checkpoint_index(vlm)

    @staticmethod
    def checkpoint_export_key(key):
        return "vlm." + key


class StandaloneQwen35VLMoe(StandaloneQwen35VL):
    family = "qwen3_5_moe"
    architecture = "Qwen3_5MoeForConditionalGeneration"
    text_type = "qwen3_5_moe_text"
    expert_count_key = "num_experts"
    text_defaults = dict(
        StandaloneQwen35VL.text_defaults,
        hidden_size=2048,
        num_hidden_layers=40,
        num_key_value_heads=2,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
    )


class StandaloneInternS2Preview(StandaloneQwen35VLMoe):
    """Causal Intern-S2 Preview decoding with timestamped Qwen3.5 vision inputs."""

    family = "intern_s2_preview"
    architecture = "InternS2PreviewForConditionalGeneration"
    text_type_aliases = ("qwen3_5_moe_text",)
    auxiliary_tensor_prefixes = (
        *StandaloneQwen35VLMoe.auxiliary_tensor_prefixes, "model.time_series.", "time_series_forecaster.",
    )

    def normalize_block_fp8_checkpoint_index(self, index, block):
        return self.normalize_checkpoint_index(index, expert_fp8_block=block)

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        # The released processor's optional token types identify image slots only.
        types = (ids == self.image_token_id).long() + 2 * (ids == self.video_token_id).long()
        return super()._positions(ids, types, mask, image_grid, video_grid, seconds)


class StandaloneQwen4VL(StandaloneQwen35VL):
    family = "qwen4"
    family_aliases = ("qwen4_dense", "qwen4dense")
    architecture = "Qwen4ForConditionalGeneration"
    text_type = "qwen4_text"
    text_type_aliases = ("qwen4_dense_text",)
    vision_uses_family_type = False
    text_class = StandaloneQwen4
    text_defaults = dict(StandaloneQwen35VL.text_defaults, hidden_size=2048, num_hidden_layers=40, num_key_value_heads=2)
    vision_defaults = {"out_hidden_size": 2048}
    auxiliary_files = tuple(
        "tokenizer-compat/" + name
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json")
    )


class StandaloneQwen4VLMoe(StandaloneQwen4VL):
    family = "qwen4_moe"
    family_aliases = ("qwen4moe",)
    architecture = "Qwen4MoeForConditionalGeneration"
    text_type = "qwen4_moe_text"
    text_type_aliases = ()
    expert_count_key = "num_experts"
    text_defaults = dict(
        StandaloneQwen4VL.text_defaults,
        num_experts=256,
        num_experts_per_tok=8,
        indexer_n_heads=4,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
    )

    def _token_inputs(self, input_ids):
        return {"ple_input_ids": input_ids}

    def normalize_checkpoint_index(self, index):
        return normalize_ple_index(
            super().normalize_checkpoint_index(index),
            self.text_config.get("ple_layer_ids") or [],
            self,
            backbone="model.language_model",
            split_parts=self.text_config.get("split_ngram_parts"),
        )


class StandaloneQwen4VLExp(StandaloneQwen4VLMoe):
    family = "qwen4_exp"
    family_aliases = ()
    architecture = "Qwen4ExpForConditionalGeneration"
    text_type = "qwen4_exp_text"
    vision_uses_family_type = True
    vision_defaults = {}
    text_defaults = dict(StandaloneQwen4VLMoe.text_defaults, num_experts=512, num_experts_per_tok=10, indexer_n_heads=None)


_QWEN4_MULTIMODAL = {
    cls.text_type: cls for cls in (StandaloneQwen4VL, StandaloneQwen4VLMoe, StandaloneQwen4VLExp)
}


def qwen4_decoder_class(config):
    """Select a Qwen4 head from trusted model types and explicit checkpoint metadata."""
    if qwen4_text_only(config):
        return StandaloneQwen4
    return _QWEN4_MULTIMODAL[QWEN4_TEXT_TYPES[config["model_type"]]]
