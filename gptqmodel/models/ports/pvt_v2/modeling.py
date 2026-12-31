# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..segformer.modeling import SegformerForImageClassification, SegformerModel
from .checkpoint import normalize_checkpoint_state
from .configuration import PvtV2Config


class PvtV2ForImageClassification(SegformerForImageClassification):
    config_class = PvtV2Config
    _supports_sdpa = False
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)


class PvtV2Model(SegformerModel):
    config_class = PvtV2Config
    _supports_sdpa = False
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
