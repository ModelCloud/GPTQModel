# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""D-FINE and DEIMv2 query features without decoder prediction heads."""

from dataclasses import dataclass

import torch

from gptqmodel.capabilities import SDPA

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from .configuration import DFineConfig
from .modeling import DFineDetector


@dataclass
class DFineFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_logits: tuple | None = None
    intermediate_reference_points: tuple | None = None
    intermediate_predicted_corners: tuple | None = None
    initial_reference_points: tuple | None = None
    encoder_last_hidden_state: list | None = None
    init_reference_points: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None


class DFineModel(TypedModelBase):
    config_class = DFineConfig
    detector_class = DFineDetector
    output_class = DFineFeatures
    main_input_name = "pixel_values"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = self.detector_class(config)
        del self.model.decoder.bbox_embed, self.model.decoder.class_embed
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        if pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.shape[1] != 3:
            raise ValueError(f"{self.config.model_type} requires nonempty RGB batches")
        state, boxes, memory, shapes, scores, encoded, rankings, proposals, initial = self.model.prepare_queries(pixel_values)
        decoder = self.model.decoder
        positions = decoder.query_pos_head(boxes).clamp(-10, 10)
        states = []
        for layer in decoder.layers:
            state = layer(state, positions, boxes, memory, shapes)
            states.append(state)
        return self.output_class(
            last_hidden_state=state, intermediate_hidden_states=torch.stack(states),
            intermediate_logits=(), intermediate_reference_points=(), intermediate_predicted_corners=(),
            initial_reference_points=(), encoder_last_hidden_state=encoded, init_reference_points=initial,
            enc_topk_logits=scores, enc_topk_bboxes=boxes, enc_outputs_class=rankings,
            enc_outputs_coord_logits=proposals,
        )
