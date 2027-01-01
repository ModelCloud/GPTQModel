# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RF-DETR Nano inference with a windowed DINOv2 backbone and one proposal level."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import encoder_eager_attn

from ..d_fine.decoder import RegressionHead
from ..d_fine.encoder import DFineFeedForward
from ..d_fine.modeling import DFineDetectionOutput
from ..dab_detr.modeling import anchor_embedding
from ..depth_anything.modeling import DinoV2Embeddings, DinoV2Layer, DinoV2ModelBase
from ..runtime import ALL_ATTN_FUNCTIONS, ModelOutput
from ..runtime.deformable import DeformableAttn, feature_centers
from .checkpoint import normalize
from .configuration import RfDetrConfig


class WindowLayer(DinoV2Layer):
    def __init__(self, c, *, local, windows):
        super().__init__(c)
        self.local = local
        self.count = windows

    def forward(self, hidden_states, attention_mask=None, use_cache=False):
        if self.local:
            return super().forward(hidden_states)
        # Keep the window axis folded into batch between blocks for calibration replay.
        joined = hidden_states.unflatten(0, (-1, self.count)).flatten(1, 2)
        return super().forward(joined).reshape_as(hidden_states)


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embedder = DinoV2Embeddings(c)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            WindowLayer(c, local=i in c.window_block_indexes, windows=c.num_windows**2) for i in range(c.layers_hidden)
        )
        self.final_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.n = c.num_windows
        self.size = c.image_size // c.patch_size
        self.stages = c.out_indices

    def forward(self, x):
        b = x.size(0)
        t = self.embedder(x)
        n = self.n
        s = self.size // n
        patches = t[:, 1:].reshape(b, n, s, n, s, -1).transpose(2, 3).reshape(b * n * n, s * s, -1)
        t = torch.cat([t[:, :1].repeat_interleave(n * n, 0), patches], 1)
        maps = []
        for i, block in enumerate(self.encoder.layers, 1):
            t = block(t)
            if i in self.stages:
                z = self.final_layernorm(t)[:, 1:]
                maps.append(z.reshape(b, n, n, s, s, -1).transpose(2, 3).reshape(b, n * s, n * s, -1))
        return torch.cat(maps, -1).movedim(-1, 1)


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Conv(nn.Module):
    def __init__(self, a, b, k=1):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, padding=k // 2, bias=False)
        self.norm = ChannelNorm(b)

    def forward(self, x):
        return F.silu(self.norm(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.conv1 = Conv(h, h, 3)
        self.conv2 = Conv(h, h, 3)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class Projector(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.conv1 = Conv(c.backbone_config.hidden_size * len(c.backbone_config.out_indices), d)
        self.blocks = nn.ModuleList(Bottleneck(d // 2) for _ in range(c.c2f_num_blocks))
        self.conv2 = Conv((2 + c.c2f_num_blocks) * d // 2, d)

    def forward(self, x):
        parts = list(self.conv1(x).chunk(2, 1))
        for block in self.blocks:
            parts.append(block(parts[-1]))
        return self.conv2(torch.cat(parts, 1))


class QueryAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        d = c.hidden_size
        self.attn_heads = c.decoder_self_attention_heads
        self.head_dim = d // self.attn_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = c.attention_dropout
        self.is_causal = False
        self.kv_groups = 1
        self.fused_qkv = nn.Linear(d, 3 * d, bias=c.attention_bias)
        self.out = nn.Linear(d, d, bias=c.attention_bias)

    def forward(self, x, p):
        # Only Q and K include the anchor position. Keep the released fused tensor owner.
        width = x.shape[-1]
        w_qk, w_v = self.fused_qkv.weight.split((2 * width, width))
        bias = self.fused_qkv.bias
        b_qk, b_v = bias.split((2 * width, width)) if bias is not None else (None, None)
        q, k = F.linear(x + p, w_qk, b_qk).chunk(2, -1)
        v = F.linear(x, w_v, b_v)
        q, k, v = (a.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2) for a in (q, k, v))
        attend = ALL_ATTN_FUNCTIONS.get_interface(self.config._attn_implementation, encoder_eager_attn)
        attended, _ = attend(
            self,
            q,
            k,
            v,
            None,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.out(attended.reshape(x.shape[0], x.shape[1], -1))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.self_attn = QueryAttn(c)
        self.cross_attn = DeformableAttn(c, c.decoder_cross_attention_heads, c.decoder_n_points)
        self.mlp = DFineFeedForward(d, c.decoder_ffn_dim, "relu")
        self.input_layernorm = nn.LayerNorm(d)
        self.cross_layernorm = nn.LayerNorm(d)
        self.pre_mlp_layernorm = nn.LayerNorm(d)

    def forward(self, x, pos, memory, boxes, shape):
        x = self.input_layernorm(x + self.self_attn(x, pos))
        visible = torch.ones(memory.shape[:2], dtype=torch.bool, device=x.device)
        x = self.cross_layernorm(x + self.cross_attn(x + pos, memory, visible, boxes.unsqueeze(2), [shape]))
        return self.pre_mlp_layernorm(x + self.mlp(x))


def refine(base, delta):
    center, size = base.chunk(2, -1)
    shift, scale = delta.chunk(2, -1)
    return torch.cat([center + size * shift, size * scale.exp()], -1)


@dataclass
class RfDetrOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    init_reference_points: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_reference_points: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None
    backbone_features: torch.Tensor | None = None


class RfDetrModel(DinoV2ModelBase):
    _return_features = True
    config_class = RfDetrConfig
    main_input_name = "pixel_values"
    _supports_sdpa = True
    _supports_attention_backend = True
    _normalize_checkpoint_state_dict = staticmethod(normalize)

    def __init__(self, config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        self.backbone = Backbone(c.backbone_config)
        self.projector = nn.Sequential(Projector(c), ChannelNorm(d, eps=1e-6))
        self.query_feat = nn.Embedding(c.group_detr * c.num_queries, d)
        self.refpoint_embed = nn.Embedding(c.group_detr * c.num_queries, 4)
        self.enc_output = nn.ModuleList(nn.Linear(d, d) for _ in range(c.group_detr))
        self.enc_output_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(c.group_detr))
        self.enc_out_class_embed = nn.ModuleList(nn.Linear(d, c.num_labels) for _ in range(c.group_detr))
        self.enc_out_bbox_embed = nn.ModuleList(RegressionHead(d, d, 4, 3) for _ in range(c.group_detr))
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(Layer(c) for _ in range(c.decoder_layers))
        self.decoder.ref_point_head = RegressionHead(2 * d, d, d, 2)
        self.decoder.final_layernorm = nn.LayerNorm(d)
        self.post_init()

    def get_input_embeddings(self):
        return self.backbone.embedder.patch_embedding

    def forward(self, pixel_values, pixel_mask=None, labels=None, **kwargs):
        if labels is not None:
            raise ValueError("RF-DETR supports inference only")
        if (
            pixel_values.ndim != 4
            or pixel_values.shape[1] != self.config.backbone_config.channels
            or not pixel_values.numel()
        ):
            raise ValueError("RF-DETR requires a non-empty image batch")
        if pixel_values.shape[-2:] != (self.config.backbone_config.image_size,) * 2 or (
            pixel_mask is not None and (pixel_mask.shape != pixel_values[:, 0].shape or not pixel_mask.all())
        ):
            raise ValueError("RF-DETR expects fixed unpadded input")
        # All training groups own checkpoint tensors. Inference uses the first bank.
        f = self.projector(self.backbone(pixel_values))
        memory = f.flatten(2).transpose(1, 2)
        shape = f.shape[-2:]
        p = self.enc_output_norm[0](self.enc_output[0](memory))
        n = self.config.num_queries
        idx = self.enc_out_class_embed[0](p).amax(-1).topk(n).indices
        xy = feature_centers(shape, f) / shape[0]
        anchors = torch.cat([xy, torch.full_like(xy, 0.05)], -1)
        proposals = refine(anchors, self.enc_out_bbox_embed[0](p))
        base = proposals.gather(1, idx[..., None].expand(-1, -1, 4))
        boxes = refine(base, self.refpoint_embed.weight[:n])
        pos = self.decoder.ref_point_head(anchor_embedding(boxes, self.config.hidden_size))
        x = self.query_feat.weight[:n].expand(f.size(0), -1, -1)
        states = []
        for block in self.decoder.layers:
            x = block(x, pos, memory, boxes, shape)
            if self._return_features:
                states.append(self.decoder.final_layernorm(x))
        if self._return_features:
            return RfDetrOutput(
                last_hidden_state=states[-1],
                init_reference_points=boxes,
                intermediate_hidden_states=torch.stack(states),
                intermediate_reference_points=boxes.unsqueeze(0),
                enc_outputs_class=p.gather(1, idx[..., None].expand(-1, -1, p.shape[-1])),
                enc_outputs_coord_logits=base,
                backbone_features=f,
            )
        return self._prediction(self.decoder.final_layernorm(x), boxes, f)


class RfDetrForObjectDetection(RfDetrModel):
    _return_features = False

    def __init__(self, config):
        super().__init__(config)
        self.class_embed = nn.Linear(config.hidden_size, config.num_labels)
        self.bbox_embed = RegressionHead(config.hidden_size, config.hidden_size, 4, 3)
        self.post_init()

    def _prediction(self, x, boxes, features):
        return DFineDetectionOutput(
            logits=self.class_embed(x), pred_boxes=refine(boxes, self.bbox_embed(x)), last_hidden_state=x
        )
