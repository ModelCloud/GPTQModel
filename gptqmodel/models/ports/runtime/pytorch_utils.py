# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Seam for the framework PyTorch utilities used by GPT-QModel.

``Conv1D`` is still the released GPT-2 projection class and
``id_tensor_storage`` is used by checkpoint layout code; both are re-exported
here so the rest of the package has one place to own them.
"""

from transformers.pytorch_utils import Conv1D, id_tensor_storage


__all__ = ["Conv1D", "id_tensor_storage"]
