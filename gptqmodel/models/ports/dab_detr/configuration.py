# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.configuration import DetrConfig


class DabDetrConfig(DetrConfig):
    scale_queries = True
    model_type = "dab-detr"
    num_queries: int = 300
    query_dim: int = 4
    activation_function: str = "prelu"
    num_patterns: int = 0
    temperature_height: int = 20
    temperature_width: int = 20
    keep_query_pos: bool = False
    normalize_before: bool = False
    sine_position_embedding_scale: float | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.num_patterns or self.query_dim != 4 or self.keep_query_pos or self.normalize_before:
            raise ValueError(
                "DAB-DETR requires four-coordinate anchors without pattern expansion or pre-normalization"
            )
        if (
            self.temperature_height != self.temperature_width
            or self.temperature_width <= 0
            or self.sine_position_embedding_scale is not None
        ):
            raise ValueError("DAB-DETR requires equal positive spatial temperatures and default sine scale")
