# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal range readers used by GPT-QModel's placement and loading plans."""

from datashoal.hf_compat import safe_open
from datashoal.torch_ranges import (
    DEFAULT_WINDOW_BYTES,
    CheckpointIndex,
    TensorRef,
    mapped_bytes,
)


__all__ = ["DEFAULT_WINDOW_BYTES", "CheckpointIndex", "TensorRef", "mapped_bytes", "safe_open"]
