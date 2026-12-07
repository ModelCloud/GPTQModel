# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-4V packed vision encoder and multimodal decoder."""

import copy
import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import get_vision_position_ids, get_vision_attention_seqlens

from .. import _qwen2_vision as vision
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel, MultimodalRotaryEmbedding
from ..glm4.modeling_glm4 import Glm4DecoderLayer, Glm4RMSNorm, Glm4Attention, Glm4MLP, Glm4PreTrainedModel
from ..glm5_next.modeling_glm5_next import Glm5NextVisionPatchMerger, Glm5NextVisionBlock
from .configuration_glm4v import Glm4vConfig, Glm4vTextConfig, Glm4vVisionConfig


class Glm4vPreTrainedModel(Glm4PreTrainedModel):
    config_class = Glm4vConfig


class Glm4vVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.side = config.image_size // config.patch_size
        self.position_embedding = nn.Embedding(self.side**2, config.hidden_size)

    def forward(self, x, lengths, grid, rows, cols):
        table = self.position_embedding.weight.T.reshape(1, -1, self.side, self.side)
        heights, widths = grid[:, 1:].repeat_interleave(lengths, dim=0).T
        points = torch.stack(((cols + 0.5) / widths, (rows + 0.5) / heights), dim=-1) * 2 - 1
        positions = F.grid_sample(
            table.float(), points.view(1, 1, -1, 2), mode="bicubic", padding_mode="border", align_corners=False
        )
        return x + positions[0, :, 0].T.to(x.dtype)


class Glm4vVisionBlock(Glm5NextVisionBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        width = config.hidden_size
        self.norm1 = Glm4RMSNorm(width, config.rms_norm_eps)
        self.norm2 = Glm4RMSNorm(width, config.rms_norm_eps)
        self.attn = vision.VisionAttention(config, width)
        if not config.attention_bias:
            self.attn.qkv.register_parameter("bias", None)
            self.attn.proj.register_parameter("bias", None)
        mlp_config = copy.copy(config)
        mlp_config.intermediate_size = config.out_hidden_size
        self.mlp = vision.VisionMLP(mlp_config, width, True)
        for layer in (self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj):
            layer.register_parameter("bias", None)


class Glm4vVisionModel(Glm4vPreTrainedModel):
    config_class = Glm4vVisionConfig
    _can_record_outputs = {"hidden_states": Glm4vVisionBlock, "attentions": vision.VisionAttention}

    def __init__(self, config):
        super().__init__(config)
        width, merge = config.hidden_size, config.spatial_merge_size
        self.embeddings = Glm4vVisionEmbeddings(config)
        self.patch_embed = vision.PatchEmbedding(config, width, bias=True)
        self.rotary_emb = vision.AxialRotaryEmbedding(config)
        self.blocks = nn.ModuleList(Glm4vVisionBlock(config) for _ in range(config.depth))
        merger_config = copy.copy(config)
        merger_config.projection_intermediate_size = config.intermediate_size
        self.merger = Glm5NextVisionPatchMerger(merger_config)
        self.post_conv_layernorm = Glm4RMSNorm(width, config.rms_norm_eps)
        self.downsample = nn.Conv2d(width, config.out_hidden_size, merge, stride=merge)
        self.post_layernorm = Glm4RMSNorm(width, config.rms_norm_eps)
        self.spatial_merge_size = merge
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.post_conv_layernorm(self.patch_embed(hidden_states))
        merge = self.spatial_merge_size
        pos = get_vision_position_ids(grid_thw, merge, kwargs=kwargs)
        rope = self.rotary_emb(x, pos)
        x = self.embeddings(x, grid_thw.prod(-1), grid_thw, *pos.T)
        cu, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        for block in self.blocks:
            x = block(x, cu_seqlens=cu, position_embeddings=rope, max_seqlen=maximum)
        x = self.post_layernorm(x)
        x = self.downsample(x.reshape(-1, merge, merge, x.size(-1)).permute(0, 3, 1, 2)).flatten(1)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.merger(x))


class Glm4vTextMLP(Glm4MLP):
    pass


class Glm4vTextDecoderLayer(Glm4DecoderLayer):
    mlp_class = Glm4vTextMLP

    def __init__(self, config, layer_idx):
        attention_config = copy.copy(config)
        attention_config.attention_bias = getattr(config, "attention_bias", True)
        super().__init__(attention_config, layer_idx)
        self.self_attn.config = config
        self.self_attn.layer_type = "full_attention"


class Glm4vTextModel(MultimodalTextModel):
    config_class = Glm4vTextConfig
    layer_class = Glm4vTextDecoderLayer
    rotary_class = MultimodalRotaryEmbedding
    _can_record_outputs = {"hidden_states": Glm4vTextDecoderLayer, "attentions": Glm4Attention}


class Glm4vModel(CompositeModel, Glm4vPreTrainedModel):
    config_class = Glm4vConfig
    vision_class = Glm4vVisionModel
    text_class = Glm4vTextModel


class Glm4vForConditionalGeneration(ConditionalGeneration, Glm4vPreTrainedModel):
    config_class = Glm4vConfig
    composite_class = Glm4vModel


__all__ = ["Glm4vModel", "Glm4vForConditionalGeneration", "Glm4vPreTrainedModel", "Glm4vTextModel", "Glm4vVisionModel"]
