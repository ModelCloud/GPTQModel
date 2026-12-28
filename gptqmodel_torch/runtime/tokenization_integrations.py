# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Import the Tokenicer implementation under the existing package path."""

import sys
from importlib import import_module

from ..tokenization import _tokenicer_host as _tokenicer_host


sys.modules[__name__] = import_module("tokenicer.compat.runtime.tokenization_integrations")
