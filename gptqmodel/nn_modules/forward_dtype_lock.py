# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inference forward contracts shared with the standalone runtime."""

from gptqmodel_torch.forward_dtype_lock import (
    FORWARD_DTYPE_CONTRACT as FORWARD_DTYPE_CONTRACT,
)
from gptqmodel_torch.forward_dtype_lock import (
    ForwardDtypeLockMixin as ForwardDtypeLockMixin,
)
from gptqmodel_torch.forward_dtype_lock import (
    _check_forward_dtype as _check_forward_dtype,
)
from gptqmodel_torch.forward_dtype_lock import (
    require_no_forward as require_no_forward,
)
