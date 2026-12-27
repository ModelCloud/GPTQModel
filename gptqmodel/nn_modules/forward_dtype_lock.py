# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inference forward contracts shared with the standalone runtime."""

from gptqmodel_torch.forward_dtype_lock import (
    FORWARD_DTYPE_CONTRACT,
    ForwardDtypeLockMixin,
    _check_forward_dtype,
    require_no_forward,
)


__all__ = ["FORWARD_DTYPE_CONTRACT", "ForwardDtypeLockMixin", "_check_forward_dtype", "require_no_forward"]
