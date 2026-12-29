# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.modeling import BeitForImageClassification
from .checkpoint import normalize_checkpoint_state
from .configuration import Data2VecVisionConfig


class Data2VecVisionForImageClassification(BeitForImageClassification):
    config_class = Data2VecVisionConfig
    base_model_prefix = "data2vec_vision"
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
