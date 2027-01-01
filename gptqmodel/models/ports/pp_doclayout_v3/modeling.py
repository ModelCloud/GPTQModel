# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Joint page masks, boxes and reading order from mask-guided region queries."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..d_fine.decoder import RegressionHead
from ..d_fine.encoder import DFineConv
from ..pp_doclayout_v2.modeling import LayoutDetector
from ..rt_detr_v2.modeling import BoxRefinement, RTDetrV2DetectionOutput, RTDetrV2ForObjectDetection, inverse_sigmoid
from ..runtime import ModelOutput
from .configuration import PPDocLayoutV3Config


@dataclass
class PPDocLayoutV3DetectionOutput(RTDetrV2DetectionOutput):
    order_logits: torch.Tensor | None = None
    out_masks: torch.Tensor | None = None
    init_reference_points: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None


class MaskPyramid(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, outputs = config.mask_feature_channels
        self.scale_heads = nn.ModuleList()
        for level in range(config.feature_levels):
            layers = []
            for index in range(max(1, level)):
                channels = width if index else config.encoder_hidden_dim
                layers.append(DFineConv(config, channels, width, 3, activate=True))
                if level:
                    layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.scale_heads.append(nn.Sequential(*layers))
        self.output_conv = DFineConv(config, width, outputs, 3, activate=True)

    def forward(self, features):
        aligned = sum(layer(x) for layer, x in zip(self.scale_heads, features, strict=True))
        return F.interpolate(self.output_conv(aligned), scale_factor=2, mode="bilinear", align_corners=False)


class MaskOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.mask_feature_channels[1]
        self.base_conv = DFineConv(config, width, width, 3, activate=True)
        self.conv = nn.Conv2d(width, 32, 1)

    def forward(self, features):
        return self.conv(self.base_conv(features))


def mask_boxes(mask, dtype=torch.float32):
    """Return normalized centers and extents using exclusive upper pixel bounds."""
    mask = mask.bool()
    height, width = mask.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(height, device=mask.device),
        torch.arange(width, device=mask.device),
        indexing="ij",
    )
    x = x.to(dtype)
    y = y.to(dtype)
    finfo_max = torch.full((), torch.finfo(dtype).max, dtype=dtype, device=mask.device)
    x_masked = x * mask
    x_max = x_masked.flatten(-2).amax(-1) + 1
    x_min = torch.where(mask, x_masked, finfo_max).flatten(-2).amin(-1)
    y_masked = y * mask
    y_max = y_masked.flatten(-2).amax(-1) + 1
    y_min = torch.where(mask, y_masked, finfo_max).flatten(-2).amin(-1)
    boxes = torch.stack((x_min, y_min, x_max, y_max), dim=-1)
    boxes = boxes * mask.any(dim=(-2, -1)).unsqueeze(-1)
    boxes = boxes / torch.tensor((width, height, width, height), device=mask.device, dtype=dtype)
    x_min, y_min, x_max, y_max = boxes.unbind(-1)
    return torch.stack(
        ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min),
        dim=-1,
    )


class PageDetector(LayoutDetector):
    all_stages = False
    decoder_class = BoxRefinement

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.encoder.mask_feature_head = MaskPyramid(config)
        self.encoder.encoder_mask_lateral = DFineConv(config, config.x4_feat_dim, config.mask_feature_channels[1], 3, activate=True)
        self.encoder.encoder_mask_output = MaskOutput(config)
        self.mask_query_head = RegressionHead(width, width, 32, 3)
        self.decoder_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.decoder_order_head = nn.ModuleList(nn.Linear(width, width) for _ in self.decoder.layers)
        self.fused_qk = nn.Linear(width, 2 * config.global_pointer_head_size)

    def masks(self, queries, features):
        return (self.mask_query_head(queries) @ features.flatten(-2)).unflatten(-1, features.shape[-2:])

    def order(self, features):
        q, k = self.fused_qk(features).chunk(2, dim=-1)
        order = (q @ k.transpose(1, 2)) * self.config.global_pointer_head_size ** -0.5
        return order.masked_fill(torch.ones_like(order, dtype=torch.bool).tril(), -10000.0)

    def forward(self, pixels):
        detail, *features = self.backbone(pixels)
        encoded = self.encoder([proj(x) for proj, x in zip(self.encoder_input_proj, features, strict=True)])
        masks = self.encoder.encoder_mask_output(
            self.encoder.mask_feature_head(encoded) + self.encoder.encoder_mask_lateral(detail)
        )
        memory, shapes, queries, boxes, scores, classes, coordinates = self.proposals(encoded)
        initial = self.masks(self.decoder_norm(queries), masks)
        references = inverse_sigmoid(mask_boxes(initial > 0, dtype=queries.dtype))
        # Box and class predictors are shared with encoder proposals in every decoder layer.
        regressors = [self.enc_bbox_head] * len(self.decoder.layers)
        steps = self.decoder.refine(queries, references.sigmoid(), memory, shapes, regressors)
        states, predicted = zip(*steps)
        hidden = torch.stack(states, dim=1)
        normalized = self.decoder_norm(hidden)
        logits = self.enc_score_head(normalized)
        outputs = {
            "last_hidden_state": states[-1], "intermediate_hidden_states": hidden,
            "intermediate_logits": logits, "intermediate_reference_points": torch.stack(predicted, dim=1),
            "encoder_last_hidden_state": tuple(encoded), "init_reference_points": references, "enc_topk_logits": scores,
            "enc_topk_bboxes": boxes, "enc_outputs_class": classes, "enc_outputs_coord_logits": coordinates,
        }
        if self.all_stages:
            orders = torch.stack([
                self.order(head(state)) for head, state in zip(self.decoder_order_head, normalized.unbind(1), strict=True)
            ], dim=1)
            return PageFeatures(out_order_logits=orders, out_masks=self.masks(normalized, masks[:, None]), **outputs)
        last = normalized[:, -1]
        order = self.order(self.decoder_order_head[-1](last))
        return PPDocLayoutV3DetectionOutput(
            logits=logits[:, -1], pred_boxes=predicted[-1], out_masks=self.masks(last, masks), order_logits=order,
            **outputs,
        )


class PPDocLayoutV3ForObjectDetection(RTDetrV2ForObjectDetection):
    config_class = PPDocLayoutV3Config

    def _build_model(self, config):
        self.model = PageDetector(config)


@dataclass
class PageFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_logits: torch.Tensor | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: tuple[torch.Tensor, ...] | None = None
    init_reference_points: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None
    out_order_logits: torch.Tensor | None = None
    out_masks: torch.Tensor | None = None


class PPDocLayoutV3Model(PPDocLayoutV3ForObjectDetection):
    def _build_model(self, config):
        super()._build_model(config)
        self.model.all_stages = True
