# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DEIMv2 query features without decoder prediction heads."""

from dataclasses import dataclass

from ..d_fine.features import DFineFeatures, DFineModel
from .configuration import Deimv2Config
from .modeling import Deimv2Detector


@dataclass
class Deimv2Features(DFineFeatures):
    """DEIMv2 decoder states and encoder proposals."""


class Deimv2Model(DFineModel):
    config_class = Deimv2Config
    detector_class = Deimv2Detector
    output_class = Deimv2Features
