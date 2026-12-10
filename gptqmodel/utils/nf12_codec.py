# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim: the NF12 codec now lives in :mod:`gptqmodel_nfx.nf12`."""

from gptqmodel_nfx.nf12.codec import *  # noqa: F401,F403
from gptqmodel_nfx.nf12.codec import __all__  # noqa: F401
