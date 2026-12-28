# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for Tokenicer's _tokenizer_classes module."""

import sys
from importlib import import_module

from . import _tokenicer_host as _tokenicer_host


sys.modules[__name__] = import_module("tokenicer.compat.tokenization._tokenizer_classes")
