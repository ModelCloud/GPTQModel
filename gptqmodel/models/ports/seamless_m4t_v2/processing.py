# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SeamlessM4T v2 speech features and Tokenicer routing."""

from ..seamless_m4t.processing import SeamlessM4TProcessor
from .configuration import SeamlessM4Tv2Config


class SeamlessM4Tv2Processor(SeamlessM4TProcessor):
    config_class = SeamlessM4Tv2Config
