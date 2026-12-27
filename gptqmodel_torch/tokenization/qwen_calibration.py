# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for Tokenicer's qwen_calibration provider."""

import sys
from importlib import import_module


sys.modules[__name__] = import_module("tokenicer.compat.tokenization.qwen_calibration")
