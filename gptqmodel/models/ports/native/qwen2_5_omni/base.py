# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public base classes for the Qwen2_5Omni models."""

from .._qwen_omni_thinker import OmniRotaryPositions
from ..qwen2.modeling_qwen2 import Qwen2ModelBase
from .configuration_qwen2_5_omni import Qwen2_5OmniConfig


class Qwen2_5OmniModelBase(Qwen2ModelBase):
    config_class = Qwen2_5OmniConfig


class Qwen2_5OmniModelBaseForConditionalGeneration(OmniRotaryPositions, Qwen2_5OmniModelBase):
    newer = False
