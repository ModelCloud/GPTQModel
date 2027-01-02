# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Headless UMT5 encoder and decoder with per-layer relative biases."""

from .configuration import UMT5Config
from .modeling import T5Model


class UMT5Model(T5Model):
    config_class = UMT5Config
