# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.configuration import DetrConfig


class ConditionalDetrConfig(DetrConfig):
    model_type = "conditional_detr"
    num_queries: int = 300
