# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class ViTMSNConfig(ViTConfig):
    model_type = "vit_msn"
    layer_norm_eps: float = 1e-6
