# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..convnext.configuration import ConvNextConfig


class DINOv3ConvNextConfig(ConvNextConfig):
    model_type = "dinov3_convnext"
    _architecture = "DINOv3ConvNextModel"
    layer_norm_eps: float = 1e-6
