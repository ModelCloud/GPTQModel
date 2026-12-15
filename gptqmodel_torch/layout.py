# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Weight-layout checks shared by quantizers and checkpoint packers."""
from .conv1d import is_conv1d


def is_transformers_conv1d(module: object) -> bool:
    """Recognize a GPT-2 ``Conv1D``, including framework instances, without importing HF."""
    return is_conv1d(module)
