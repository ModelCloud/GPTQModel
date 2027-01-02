# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multiscale segmentation from four BEiT token grids."""

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..runtime import can_return_tuple
from ..segformer.modeling import SegformerOutput
from ..upernet.modeling import AuxiliaryHead, PyramidHead
from .modeling import BeitModelBase, BeitTokenEncoder


class BeitForSemanticSegmentation(BeitModelBase):
    objective = Objective.SEMANTIC_SEGMENTATION
    def __init__(self, config):
        super().__init__(config)
        self.beit = BeitTokenEncoder(config)
        width = config.hidden_size
        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(width, width, 2, stride=2),
            nn.BatchNorm2d(width),
            nn.GELU(),
            nn.ConvTranspose2d(width, width, 2, stride=2),
        )
        self.fpn2 = nn.Sequential(nn.ConvTranspose2d(width, width, 2, stride=2))
        self.fpn4 = nn.MaxPool2d(2, stride=2)
        self.decode_head = PyramidHead(config, [width] * 4)
        self.auxiliary_head = AuxiliaryHead(config, width) if config.use_auxiliary_head else None
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("BEiT supports segmentation inference only")
        size = self.config.image_size
        if (
            pixel_values.ndim != 4
            or not pixel_values.numel()
            or pixel_values.shape[1:] != (self.config.channels, size, size)
        ):
            raise ValueError("BEiT segmentation requires a nonempty batch at the configured size")
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        side = size // self.config.patch_size
        tokens = self.beit.embedder(pixel_values)
        states = [tokens] if trace else None
        features = []
        indices = self.config.segmentation_indices
        # The release counts patch embeddings as hidden state one.
        for index, layer in enumerate(self.beit.encoder.layers, 1):
            if index in indices:
                features.append(tokens)
            tokens = layer(tokens)
            if trace:
                states.append(tokens)
        if len(self.beit.encoder.layers) + 1 in indices:
            features.append(tokens)
        a, b, c, d = (state[:, 1:].transpose(1, 2).unflatten(-1, (side, side)) for state in features)
        logits = self.decode_head([self.fpn1(a), self.fpn2(b), c, self.fpn4(d)])
        return SegformerOutput(logits=logits, hidden_states=tuple(states) if trace else None)
