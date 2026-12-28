# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for PaddlePaddle PP-Chart2Table."""

from ..native.got_ocr2.configuration_got_ocr2 import GotOcr2Config


class PPChart2TableConfig(GotOcr2Config):
    model_type = "pp_chart2table"
    image_seq_length: int = 256
