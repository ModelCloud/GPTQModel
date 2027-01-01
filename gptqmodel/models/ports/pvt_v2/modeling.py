# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.capabilities import FEATURE

from ..segformer.modeling import SegformerForImageClassification, SegformerModel
from .checkpoint import normalize_checkpoint_state
from .configuration import PvtV2Config


class PvtV2ForImageClassification(SegformerForImageClassification):
    config_class = PvtV2Config
    attn_features = SegformerForImageClassification.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)


class PvtV2Model(SegformerModel):
    config_class = PvtV2Config
    attn_features = SegformerModel.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
