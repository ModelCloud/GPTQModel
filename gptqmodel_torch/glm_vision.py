# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-OCR with packed vision patches, spatial positions, and GLM-4 text layers."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .checkpoint import split_gate_up_index
from .glm import StandaloneGlm4
from .llama import _RMSNorm
from .llama_layers import GatedMLP
from .qwen2_vl import StandaloneQwen2VL, _Block, _MultimodalPositions, _vision_grid, _vision_rotary
from .qwen3_vl_ops import Qwen3VLVisionPatchEmbed


class _GlmVisionMerger(GatedMLP):
    def __init__(self, width, inner, activation):
        super().__init__(width, inner, bias=False, linear=nn.Linear)
        self.proj = nn.Linear(width, width, bias=False)
        self.post_projection_norm = nn.LayerNorm(width)
        self.activate = ACT2FN[activation]

    def forward(self, patches):
        return super().forward(F.gelu(self.post_projection_norm(self.proj(patches))), self.activate)


class _GlmOcrVision(nn.Module):
    def __init__(self, options):
        super().__init__()
        config = SimpleNamespace(**options)
        width, output = config.hidden_size, config.out_hidden_size
        self.merge = config.spatial_merge_size
        self.head_dim = width // config.num_heads
        if width % config.num_heads or self.head_dim % 4:
            raise ValueError("GLM-OCR needs whole vision attention heads with two rotary axes")
        self.theta = (options.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.blocks = nn.ModuleList(
            _Block(options, width, True, norm_eps=config.rms_norm_eps, qk_norm=True) for _ in range(config.depth)
        )
        self.post_layernorm = _RMSNorm(width, config.rms_norm_eps)
        self.downsample = nn.Conv2d(width, output, self.merge, stride=self.merge)
        self.merger = _GlmVisionMerger(output, 3 * output, config.hidden_act)

    def forward(self, pixels, grid):
        if pixels.ndim != 2 or pixels.size(-1) != self.patch_embed.proj.weight[0].numel():
            raise ValueError("Expected flattened GLM-OCR patches")
        patches = self.patch_embed(pixels)
        coords, lengths = [], []
        for frames, height, width, positions in _vision_grid(grid, self.merge, patches.device):
            coords.append(positions.repeat(frames, 1))
            lengths.extend([height * width] * frames)
        if sum(lengths) != patches.size(0):
            raise ValueError("GLM-OCR grid volume must match the patch count")
        tables = _vision_rotary(torch.cat(coords), self.head_dim, self.theta)
        for block in self.blocks:
            patches = block(patches, tables, lengths)
        patches = self.post_layernorm(patches).reshape(-1, self.merge, self.merge, patches.size(-1))
        return self.merger(self.downsample(patches.permute(0, 3, 1, 2)).flatten(1))


class _GlmOcrText(_MultimodalPositions, StandaloneGlm4):
    def __init__(self, config):
        rope = dict(config.get("rope_parameters") or {})
        self.sections = tuple(rope.pop("mrope_section", (16, 24, 24)))
        rope.setdefault("partial_rotary_factor", 1.0)
        super().__init__({**config, "rope_parameters": rope})
        if len(self.sections) != 3 or any(type(n) is not int or n < 0 for n in self.sections) or (
            sum(self.sections) * 2 != self.rotary_width
        ):
            raise ValueError("GLM-OCR needs three rotary sections covering the rotary width")


class StandaloneGlmOcr(StandaloneQwen2VL):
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
            "depth": 24, "hidden_size": 1024, "out_hidden_size": 1536, "intermediate_size": 4096,
            "num_heads": 16, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
            "in_channels": 3, "hidden_act": "silu", "rms_norm_eps": 1e-5, **vision,
        }
        if text.get("hidden_size") != vision["out_hidden_size"]:
            raise ValueError("GLM-OCR merged patch width must match the decoder width")
        draft_layers = text.get("num_nextn_predict_layers", 0)
        if type(draft_layers) is not int or draft_layers not in (0, 1):
            raise ValueError("Expected zero or one GLM-OCR draft layer")
        self.config = config.copy()
        self.tied_weights = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
        self.image_token_id = config.get("image_token_id", 59280)
        self.video_token_id = config.get("video_token_id", 59281)
        self.tokens_per_second = vision.get("tokens_per_second")
        self.model = nn.Module()
        self.model.visual = _GlmOcrVision(vision)
        text = {**text, "model_type": "glm4", "attention_bias": False, "tie_word_embeddings": self.tied_weights,
                "quantization_config": config.get("quantization_config")}
        self.text_config = self._attach_decoder(text, _GlmOcrText).config
        self.auxiliary_tensor_prefixes = (f"model.language_model.layers.{text['num_hidden_layers']}.",) if draft_layers else ()

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(super().normalize_checkpoint_index(index), self.text_config, layers="model.language_model.layers")
