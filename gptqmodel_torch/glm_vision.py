# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-4V and GLM-OCR with packed patches and three-axis GLM-4 rotary positions."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .checkpoint import split_gate_up_index
from .deepseek import _fp32_router_keys
from .glm import StandaloneGlm4
from .glm4_moe import StandaloneGlm4Moe
from .glm_config import glm4v_headless_config, glm4v_moe_text_config, glm_multimodal_text_config, glm_vision_config
from .llama import _RMSNorm
from .llama_layers import GatedMLP
from .mixtral import normalize_expert_index
from .qwen2_vl import StandaloneQwen2VL, _Block, _MultimodalPositions, _packed_positions, _vision_grid, _vision_rotary
from .qwen3_vl_ops import Qwen3VLVisionPatchEmbed, timestamped_video_grids


class _GlmPatchPositions(nn.Module):
    def __init__(self, side, width):
        super().__init__()
        self.side = side
        self.position_embedding = nn.Embedding(side * side, width)

    def forward(self, patches, centers):
        learned = self.position_embedding.weight.unflatten(0, (self.side, self.side)).permute(2, 0, 1)
        sampled = F.grid_sample(
            learned.float()[None], centers.reshape(1, -1, 1, 2),
            mode="bicubic", align_corners=False, padding_mode="border",
        )
        return patches + sampled[0, :, :, 0].T.to(patches.dtype)


class _GlmVisionMerger(GatedMLP):
    def __init__(self, width, inner, activation):
        super().__init__(width, inner, bias=False, linear=nn.Linear)
        self.proj = nn.Linear(width, width, bias=False)
        self.post_projection_norm = nn.LayerNorm(width)
        self.activate = ACT2FN[activation]

    def forward(self, patches):
        return super().forward(F.gelu(self.post_projection_norm(self.proj(patches))), self.activate)


class _GlmVision(nn.Module):
    def __init__(self, options, *, learned_positions=False, merger_width=None, post_activation_limit=None):
        super().__init__()
        config = SimpleNamespace(**options)
        width, output = config.hidden_size, config.out_hidden_size
        self.merge = config.spatial_merge_size
        self.head_dim = width // config.attention_heads
        if width % config.attention_heads or self.head_dim % 4:
            raise ValueError("GLM vision needs whole attention heads with two rotary axes")
        self.theta = config.rope_parameters["rope_theta"]
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.embeddings = _GlmPatchPositions(config.image_size // config.patch_size, width) if learned_positions else None
        self.post_conv_layernorm = _RMSNorm(width, config.rms_norm_eps) if learned_positions else nn.Identity()
        block_options = {**options, "intermediate_size": output} if learned_positions else options
        self.blocks = nn.ModuleList(
            _Block(
                block_options, width, True, norm_eps=config.rms_norm_eps, qk_norm=not learned_positions,
                attention_bias=not learned_positions or config.attention_bias,
                mlp_bias=not learned_positions, post_activation_limit=post_activation_limit,
            )
            for _ in range(config.layers_hidden)
        )
        self.post_attention_layernorm = _RMSNorm(width, config.rms_norm_eps)
        self.downsample = nn.Conv2d(width, output, self.merge, stride=self.merge)
        inner = merger_width if merger_width is not None else config.intermediate_size if learned_positions else 3 * output
        self.merger = _GlmVisionMerger(output, inner, config.hidden_act)

    def forward(self, pixels, grid):
        if pixels.ndim != 2 or pixels.size(-1) != self.patch_embed.proj.weight[0].numel():
            raise ValueError("Expected flattened GLM vision patches")
        patches = self.post_conv_layernorm(self.patch_embed(pixels))
        coords, centers, lengths = [], [], []
        for frames, height, width, positions in _vision_grid(grid, self.merge, patches.device):
            coords.append(positions.repeat(frames, 1))
            lengths.extend([height * width] * frames)
            if self.embeddings is not None:
                scale = positions.new_tensor((width, height))
                points = (positions.flip(-1) + 0.5) * 2 / scale - 1
                centers.append(points.repeat(frames, 1))
        if sum(lengths) != patches.size(0):
            raise ValueError("GLM vision grid volume must match the patch count")
        if self.embeddings is not None:
            patches = self.embeddings(patches, torch.cat(centers))
        tables = _vision_rotary(torch.cat(coords), self.head_dim, self.theta)
        for block in self.blocks:
            patches = block(patches, tables, lengths)
        patches = self.post_attention_layernorm(patches).reshape(-1, self.merge, self.merge, patches.size(-1))
        return self.merger(self.downsample(patches.permute(0, 3, 1, 2)).flatten(1))


class _GlmMultimodalText(_MultimodalPositions):
    sections = (8, 12, 12)
    default_rotary_factor = 0.5

    def __init__(self, config):
        settings, self.sections = glm_multimodal_text_config(config, self.sections, self.default_rotary_factor)
        super().__init__(settings)
        if len(self.sections) != 3 or any(type(n) is not int or n < 0 for n in self.sections) or (
            sum(self.sections) * 2 != self.rotary_width
        ):
            raise ValueError("GLM vision text needs three rotary sections covering the rotary width")

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=None, *,
        inputs_embeds=None, **layer_inputs,
    ):
        use_cache = self.config["use_cache"] if use_cache is None else use_cache
        position_ids, attention_mask = _packed_positions(
            position_ids, attention_mask, cache, use_cache, self.layer_windows
        )
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds, **layer_inputs,
        )


class _GlmVisionText(_GlmMultimodalText, StandaloneGlm4):
    pass


class _GlmOcrText(_GlmVisionText):
    sections = (16, 24, 24)
    default_rotary_factor = 1.0


class _GlmVisionDecoder(StandaloneQwen2VL):
    text_backbone_family = "glm4"

    learned_positions = True

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = glm_vision_config(config, self.family, self.architecture)
        text = self.config["text_config"]
        vision = self.config["vision_config"]
        self.tied_weights = self.config["tie_word_embeddings"]
        self.image_token_id = self.config["image_token_id"]
        self.video_token_id = self.config["video_token_id"]
        self.tokens_per_second = None if self.learned_positions else vision["tokens_per_second"]
        self.model = nn.Module()
        self.model.visual = _GlmVision(vision, learned_positions=self.learned_positions)
        self.text_config = self._attach_decoder({**text, "model_type": self.text_backbone_family}, self.text_decoder).config

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(super().normalize_checkpoint_index(index), self.text_config, layers="model.language_model.layers")


class StandaloneGlmOcr(_GlmVisionDecoder):
    family = "glm_ocr"
    architecture = "GlmOcrForConditionalGeneration"

    text_decoder = _GlmOcrText
    learned_positions = False

    def __init__(self, config):
        super().__init__(config)
        text = self.config["text_config"]
        if text["nextn_predict_layers"]:
            self.auxiliary_tensor_prefixes = (f"model.language_model.layers.{text['layers_hidden']}.",)
        else:
            self.auxiliary_tensor_prefixes = ()


class StandaloneGlm4V(_GlmVisionDecoder):
    family = "glm4v"
    architecture = "Glm4vForConditionalGeneration"
    text_decoder = _GlmVisionText

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        return super()._positions(ids, types, mask, image_grid, timestamped_video_grids(video_grid), None)

    def _visual_slots(self, ids, types, token, modality):
        if types is None or types.shape != ids.shape:
            raise ValueError("GLM-4V media requires processor mm_token_type_ids matching input_ids")
        slots = types == modality
        if (slots & (ids != self.image_token_id) & (ids != token)).any():
            raise ValueError("GLM-4V modality IDs must select visual placeholder tokens")
        return slots


class _Glm4VMoeText(_GlmMultimodalText, StandaloneGlm4Moe):
    def __init__(self, config):
        super().__init__(glm4v_moe_text_config(config))


def _normalize_glm4v_moe(index, config, layers):
    return normalize_expert_index(
        index, config["n_routed_experts"], config["hidden_size"], config["moe_intermediate_size"], "GLM-4V MoE",
        layers=layers,
    )


class StandaloneGlm4VMoe(StandaloneGlm4V):
    family = "glm4v_moe"
    architecture = "Glm4vMoeForConditionalGeneration"
    text_decoder = _Glm4VMoeText
    text_backbone_family = "glm4_moe"

    def __init__(self, config):
        super().__init__(config)
        self.keep_in_fp32 = _fp32_router_keys(self, layers="model.language_model.layers")

    def normalize_checkpoint_index(self, index):
        return _normalize_glm4v_moe(super().normalize_checkpoint_index(index), self.text_config, "model.language_model.layers")


class StandaloneGlm4VMoeText(_Glm4VMoeText):
    """Headless GLM-4V MoE text tower with checkpoint-root layers and embeddings."""

    backbone_only = True
    tied_weights = False
    tied_embedding_key = "token_embedding.weight"

    def __init__(self, config):
        super().__init__(glm4v_headless_config(config))
        self.config["rope_parameters"] = {**self.config["rope_parameters"], "mrope_section": list(self.sections)}
        self.config.update(model_type="glm4v_moe_text", architectures=config.get("architectures"))

    def normalize_checkpoint_index(self, index):
        index = split_gate_up_index(index, self.config, layers="layers")
        return _normalize_glm4v_moe(index, self.config, "layers")

    def continuous_dispatch(self, **kwargs):
        raise NotImplementedError("Headless GLM-4V MoE returns features. Token generation requires a trained LM head.")
