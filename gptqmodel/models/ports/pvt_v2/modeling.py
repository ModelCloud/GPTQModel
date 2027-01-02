# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..backbone import BackboneOutput, backbone_indices
from ..runtime import can_return_tuple
from ..segformer.modeling import SegformerForImageClassification, SegformerModel
from .checkpoint import normalize_checkpoint_state
from .configuration import PvtV2Config


class PvtV2ForImageClassification(SegformerForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = PvtV2Config
    attn_features = SegformerForImageClassification.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)


class PvtV2Model(SegformerModel):
    config_class = PvtV2Config
    attn_features = SegformerModel.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)


class PvtV2Backbone(PvtV2Model):
    def __init__(self, config):
        super().__init__(config)
        names = tuple(f"stage{i + 1}" for i in range(len(config.depths)))
        self.out_indices = backbone_indices(names, config.out_features, config.out_indices)

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features = self.encode(pixel_values, labels)
        return BackboneOutput(
            feature_maps=tuple(features[i] for i in self.out_indices),
            hidden_states=features if trace else None,
        )
