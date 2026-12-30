# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-scale LW-DETR with a windowed ViT and relative box refinement."""

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ..conditional_detr.modeling import ConditionalDetrForObjectDetection
from ..d_fine.decoder import RegressionHead
from ..d_fine.encoder import DFineConv
from ..dab_detr.modeling import anchor_embedding
from ..deformable_detr.modeling import DeformableDetrLayer
from ..depth_anything.modeling import DinoV2Attn, DinoV2LayerScale
from ..detr.modeling import DetrOutput
from ..rf_detr.modeling import WindowLayer, refine
from ..runtime import initialization as init
from ..runtime.deformable import feature_centers, valid_sizes
from .configuration import LwDetrConfig


class WindowAttn(DinoV2Attn):
    def __init__(self, config, *, qkv_bias):
        super().__init__(config, qkv_bias=qkv_bias)
        self.k.register_parameter("bias", None)
        self.dropout = config.dropout_prob


class LwDetrMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation_fn = ACT2FN[config.hidden_act]
        self.drop = nn.Dropout(config.dropout_prob)

    def forward(self, hidden_states):
        hidden_states = self.activation_fn(self.up(hidden_states))
        hidden_states = self.drop(hidden_states)
        hidden_states = self.down(hidden_states)
        return self.drop(hidden_states)


class LwDetrLayer(WindowLayer):
    attn_class = WindowAttn
    mlp_class = LwDetrMLP


class PatchGrid(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            config.channels, config.hidden_size, config.patch_size, stride=config.patch_size
        )
        self.side = config.pretrain_image_size // config.patch_size
        self.position_embedding = nn.Parameter(torch.empty(1, 1 + self.side**2, config.hidden_size))

    def forward(self, pixels):
        patches = self.patch_embedding(pixels)
        grid = self.position_embedding[:, 1:].transpose(1, 2).unflatten(2, (self.side, self.side))
        return patches + F.interpolate(grid, size=patches.shape[-2:], mode="bicubic", align_corners=False)


class WindowBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = PatchGrid(config)
        self.layers = nn.ModuleList(
            LwDetrLayer(config, local=i in config.window_block_indices, windows=config.windows)
            for i in range(config.layers_hidden)
        )
        self.side = config.windows_side
        self.out_indices = frozenset(config.out_indices)
        self.stride = self.side * config.patch_size

    def forward(self, pixels):
        if any(n % self.stride for n in pixels.shape[-2:]):
            raise ValueError("Both LW-DETR image dimensions must divide into complete windows")
        x = self.embedder(pixels)
        batch, channels, h, w = x.shape
        rows, cols = h // self.side, w // self.side
        state = (
            x.view(batch, channels, self.side, rows, self.side, cols)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(-1, rows * cols, channels)
        )
        features = []
        for i, layer in enumerate(self.layers, 1):
            state = layer(state)
            if i in self.out_indices:
                tiles = state.reshape(batch, self.side, self.side, rows, cols, channels)
                features.append(tiles.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, h, w))
        return torch.cat(features, 1)


class Projector(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config.backbone_config
        width = config.hidden_size
        inner = int(width * config.hidden_expansion)
        self.conv1 = DFineConv(config, vision.hidden_size * len(vision.out_indices), 2 * inner, 1, activate=True)
        self.bottlenecks = nn.ModuleList(
            nn.Sequential(*[DFineConv(config, inner, inner, 3, activate=True) for _ in range(2)])
            for _ in range(config.c2f_num_blocks)
        )
        self.conv2 = DFineConv(config, inner * (2 + config.c2f_num_blocks), width, 1, activate=True)
        self.layer_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, features):
        parts = list(self.conv1(features).chunk(2, 1))
        for block in self.bottlenecks:
            parts.append(block(parts[-1]))
        return self.layer_norm(self.conv2(torch.cat(parts, 1)).flatten(2).transpose(1, 2))


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = copy(config)
        cfg.activation_function = config.decoder_activation_function
        self.layers = nn.ModuleList(DeformableDetrLayer(cfg, True) for _ in range(config.decoder_layers))
        self.layernorm = nn.LayerNorm(config.hidden_size)
        self.ref_point_head = RegressionHead(2 * config.hidden_size, config.hidden_size, config.hidden_size, 2)

    def forward(self, state, memory, visible, anchors, shape):
        positions = self.ref_point_head(anchor_embedding(anchors, state.shape[-1]))
        for layer in self.layers:
            state = layer(
                state,
                position_embeddings=positions,
                visible=visible,
                anchors=anchors[:, :, None],
                shapes=[shape],
                memory=memory,
            )
        return self.layernorm(state)


class LwDetrModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.backbone = WindowBackbone(config.backbone_config)
        self.projector = Projector(config)
        self.count = config.num_queries
        self.patch = config.backbone_config.patch_size
        self.query_feat = nn.Embedding(self.count * config.group_detr, width)
        self.reference_point_embed = nn.Embedding(self.count * config.group_detr, 4)
        # The released checkpoint retains all training groups. Inference uses group zero.
        self.enc_output = nn.ModuleList(nn.Linear(width, width) for _ in range(config.group_detr))
        self.enc_output_norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(config.group_detr))
        self.enc_out_class_embed = nn.ModuleList(nn.Linear(width, config.num_labels) for _ in range(config.group_detr))
        self.enc_out_bbox_embed = nn.ModuleList(RegressionHead(width, width, 4, 3) for _ in range(config.group_detr))
        self.decoder = Decoder(config)

    def forward(self, pixels, pixel_mask):
        memory = self.projector(self.backbone(pixels))
        shape = tuple(n // self.patch for n in pixels.shape[-2:])
        if memory.shape[1] < self.count:
            raise ValueError("LW-DETR needs at least one patch per query")
        if pixel_mask is None:
            pixel_mask = torch.ones_like(pixels[:, 0])
        valid = F.interpolate(pixel_mask[:, None].float(), size=shape)[:, 0].bool()
        visible = valid.flatten(1)
        extent = valid_sizes(valid)
        centers = feature_centers(shape, memory) / extent[:, None].clamp_min(1)
        boxes = torch.cat((centers, torch.full_like(centers, 0.05)), -1).to(memory.dtype)
        active = visible & ((boxes > 0.01) & (boxes < 0.99)).all(-1)
        features = self.enc_output_norm[0](self.enc_output[0](memory.masked_fill(~active[..., None], 0)))
        proposals = refine(boxes, self.enc_out_bbox_embed[0](features))
        scores = self.enc_out_class_embed[0](features).amax(-1)
        indices = scores.masked_fill(~visible, -torch.inf).topk(self.count).indices
        chosen = proposals.gather(1, indices[..., None].expand(-1, -1, 4))
        anchors = refine(chosen, self.reference_point_embed.weight[: self.count])
        scale = extent / extent.new_tensor(shape[::-1])
        state = self.query_feat.weight[: self.count].expand(pixels.shape[0], -1, -1)
        output = self.decoder(state, memory, visible, anchors * scale.repeat(1, 2)[:, None].to(anchors), shape)
        return (output, anchors), memory


class LwDetrForObjectDetection(ConditionalDetrForObjectDetection):
    config_class = LwDetrConfig
    model_class = LwDetrModel

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, PatchGrid):
            init.trunc_normal_(module.position_embedding, std=0.02)
        elif isinstance(module, DinoV2LayerScale):
            init.constant_(module.weight, module.initial_scale)

    def get_input_embeddings(self):
        return None

    def predict(self, state, memory):
        features, anchors = state
        return DetrOutput(
            logits=self.class_labels_classifier(features),
            pred_boxes=refine(anchors, self.bbox_predictor(features)),
            last_hidden_state=features,
            encoder_last_hidden_state=memory,
        )
