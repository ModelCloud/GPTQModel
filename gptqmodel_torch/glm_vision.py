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
from .glm4_moe import _GLM4_MOE_DEFAULTS, StandaloneGlm4Moe
from .llama import _positive_int, _RMSNorm
from .llama_layers import GatedMLP
from .mixtral import normalize_expert_index
from .model_config import rotary_parameters
from .qwen2_vl import StandaloneQwen2VL, _Block, _MultimodalPositions, _packed_positions, _vision_grid, _vision_rotary
from .qwen3_vl_ops import Qwen3VLVisionPatchEmbed, timestamped_video_grids


_VISION_DEFAULTS = {
    "depth": 24, "num_heads": 12, "hidden_size": 1536, "out_hidden_size": 4096,
    "intermediate_size": 13696, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
    "in_channels": 3, "hidden_act": "silu", "rms_norm_eps": 1e-5, "image_size": 336,
}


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
    def __init__(self, options, *, learned_positions=False):
        super().__init__()
        config = SimpleNamespace(**options)
        width, output = config.hidden_size, config.out_hidden_size
        self.merge = config.spatial_merge_size
        self.head_dim = width // config.num_heads
        if width % config.num_heads or self.head_dim % 4:
            raise ValueError("GLM vision needs whole attention heads with two rotary axes")
        self.theta = (options.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.embeddings = _GlmPatchPositions(config.image_size // config.patch_size, width) if learned_positions else None
        self.post_conv_layernorm = _RMSNorm(width, config.rms_norm_eps) if learned_positions else nn.Identity()
        block_options = {**options, "intermediate_size": output} if learned_positions else options
        self.blocks = nn.ModuleList(
            _Block(
                block_options, width, True, norm_eps=config.rms_norm_eps, qk_norm=not learned_positions,
                attention_bias=not learned_positions or options.get("attention_bias", False),
                mlp_bias=not learned_positions,
            )
            for _ in range(config.depth)
        )
        self.post_layernorm = _RMSNorm(width, config.rms_norm_eps)
        self.downsample = nn.Conv2d(width, output, self.merge, stride=self.merge)
        self.merger = _GlmVisionMerger(output, config.intermediate_size if learned_positions else 3 * output, config.hidden_act)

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
        patches = self.post_layernorm(patches).reshape(-1, self.merge, self.merge, patches.size(-1))
        return self.merger(self.downsample(patches.permute(0, 3, 1, 2)).flatten(1))


class _GlmMultimodalText(_MultimodalPositions):
    sections = (8, 12, 12)
    default_rotary_factor = 0.5

    def __init__(self, config):
        rope = dict(rotary_parameters(config))
        self.sections = tuple(rope.pop("mrope_section", self.sections))
        factor = config.get("partial_rotary_factor", self.default_rotary_factor)
        rope.setdefault("partial_rotary_factor", factor)
        super().__init__({**config, "rope_parameters": rope})
        if len(self.sections) != 3 or any(type(n) is not int or n < 0 for n in self.sections) or (
            sum(self.sections) * 2 != self.rotary_width
        ):
            raise ValueError("GLM vision text needs three rotary sections covering the rotary width")

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=None, *,
        inputs_embeds=None, **layer_inputs,
    ):
        use_cache = self.config.get("use_cache", True) if use_cache is None else use_cache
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

    def _attach_glm_text(self, text, decoder, *, attention_bias):
        self.tied_weights = bool(self.config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        text = {
            **text, "model_type": self.text_backbone_family, "attention_bias": attention_bias,
            "tie_word_embeddings": self.tied_weights,
            "quantization_config": self.config.get("quantization_config"),
        }
        self.text_config = self._attach_decoder(text, decoder).config

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(super().normalize_checkpoint_index(index), self.text_config, layers="model.language_model.layers")


class StandaloneGlmOcr(_GlmVisionDecoder):
    family = "glm_ocr"
    architecture = "GlmOcrForConditionalGeneration"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], [self.architecture]):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        text, vision = config.get("text_config"), config.get("vision_config")
        if not isinstance(text, dict) or not isinstance(vision, dict):
            raise ValueError("GLM-OCR requires text and vision checkpoint configs")
        if text.get("model_type") not in (None, "glm_ocr_text") or vision.get("model_type") not in (None, "glm_ocr_vision"):
            raise ValueError("Unexpected GLM-OCR text or vision architecture")
        if text.get("attention_bias") or text.get("sliding_window"):
            raise ValueError("GLM-OCR uses full text attention with bias-free projections")
        vision = {
            **_VISION_DEFAULTS, "hidden_size": 1024, "out_hidden_size": 1536, "intermediate_size": 4096,
            "num_heads": 16, **vision,
        }
        if text.get("hidden_size") != vision["out_hidden_size"]:
            raise ValueError("GLM-OCR merged patch width must match the decoder width")
        draft_layers = text.get("num_nextn_predict_layers", 0)
        if type(draft_layers) is not int or draft_layers not in (0, 1):
            raise ValueError("Expected zero or one GLM-OCR draft layer")
        self.config = config.copy()
        self.image_token_id = config.get("image_token_id", 59280)
        self.video_token_id = config.get("video_token_id", 59281)
        self.tokens_per_second = vision.get("tokens_per_second")
        self.model = nn.Module()
        self.model.visual = _GlmVision(vision)
        self._attach_glm_text(text, _GlmOcrText, attention_bias=False)
        self.auxiliary_tensor_prefixes = (f"model.language_model.layers.{text['num_hidden_layers']}.",) if draft_layers else ()


class StandaloneGlm4V(_GlmVisionDecoder):
    family = "glm4v"
    architecture = "Glm4vForConditionalGeneration"
    text_decoder = _GlmVisionText
    default_image_token_id = 151343
    default_video_token_id = 151344
    vision_defaults = _VISION_DEFAULTS
    text_defaults = {
        "hidden_size": 4096, "intermediate_size": 13696, "num_hidden_layers": 40,
        "num_attention_heads": 32, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 151552,
    }

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], [self.architecture]):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        text, vision = config.get("text_config"), config.get("vision_config")
        if not isinstance(text, dict) or not isinstance(vision, dict):
            raise ValueError("GLM-4V requires text and vision checkpoint configs")
        if text.get("model_type") not in (None, self.family + "_text") or vision.get("model_type") not in (
            None, self.family, self.family + "_vision",
        ):
            raise ValueError("Unexpected GLM-4V text or vision architecture")
        vision = {**self.vision_defaults, **vision}
        text = {**self.text_defaults, **text}
        width = _positive_int(text["hidden_size"], "hidden_size")
        heads = _positive_int(text["num_attention_heads"], "num_attention_heads")
        if width != vision["out_hidden_size"] or (text.get("head_dim") is None and width % heads):
            raise ValueError("GLM-4V requires matching text and merged patch widths and whole attention heads")
        if text.get("head_dim") is None:
            text["head_dim"] = width // heads
        self.config = config.copy()
        self.image_token_id = config.get("image_token_id", self.default_image_token_id)
        self.video_token_id = config.get("video_token_id", self.default_video_token_id)
        self.tokens_per_second = None
        self.model = nn.Module()
        self.model.visual = _GlmVision(vision, learned_positions=True)
        self._attach_glm_text(text, self.text_decoder, attention_bias=text.get("attention_bias", True))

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
        if config.get("num_nextn_predict_layers") or config.get("num_mtp_layers"):
            raise ValueError("GLM-4V MoE checkpoints use the main decoder without draft layers")
        if config.get("use_qk_norm") or config.get("qk_layernorm"):
            raise ValueError("GLM-4V MoE uses grouped attention without query or key normalization")
        configured = config.get("num_local_experts")
        if configured is not None:
            if config.get("n_routed_experts", configured) != configured:
                raise ValueError("Conflicting GLM-4V MoE expert counts")
            config = {**config, "n_routed_experts": configured}
        super().__init__({"head_dim": 128, "num_nextn_predict_layers": 0, **config})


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
    default_image_token_id = 151363
    default_video_token_id = 151364
    vision_defaults = {**_VISION_DEFAULTS, "intermediate_size": 10944}
    text_defaults = {
        "hidden_size": _GLM4_MOE_DEFAULTS["hidden_size"],
        "num_attention_heads": _GLM4_MOE_DEFAULTS["num_attention_heads"],
        "head_dim": 128,
    }

    def __init__(self, config):
        super().__init__(config)
        self.keep_in_fp32 = _fp32_router_keys(self, layers="model.language_model.layers")

    def normalize_checkpoint_index(self, index):
        return _normalize_glm4v_moe(super().normalize_checkpoint_index(index), self.text_config, "model.language_model.layers")


class StandaloneGlm4VMoeText(_Glm4VMoeText):
    """Headless GLM-4V MoE text tower with checkpoint-root layers and embeddings."""

    backbone_only = True
    tied_weights = False
    tied_embedding_key = "embed_tokens.weight"

    def __init__(self, config):
        if config.get("model_type") != "glm4v_moe_text" or config.get("architectures") not in (
            None, [], ["Glm4vMoeTextModel"],
        ):
            raise ValueError("Expected a headless GLM-4V MoE text checkpoint")
        if "vision_config" in config or "text_config" in config:
            raise ValueError("Expected a flat GLM-4V MoE text config")
        super().__init__({"attention_bias": True, **config, "model_type": "glm4_moe", "architectures": None})
        self.config.update(model_type="glm4v_moe_text", architectures=config.get("architectures"))

    def normalize_checkpoint_index(self, index):
        index = split_gate_up_index(index, self.config, layers="layers")
        return _normalize_glm4v_moe(index, self.config, "layers")

    def continuous_dispatch(self, **kwargs):
        raise NotImplementedError("Headless GLM-4V MoE returns features. Token generation requires a trained LM head.")
