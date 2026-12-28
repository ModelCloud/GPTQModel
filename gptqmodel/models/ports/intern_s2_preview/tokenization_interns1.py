# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for the tokenizer provider in Tokenicer."""

import sys
from importlib import import_module


sys.modules[__name__] = import_module("tokenicer.compat.models.intern_s2_preview_tokenization_interns1")
