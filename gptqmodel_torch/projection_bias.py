# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The source projection owns bias presence, independently of kernel selection."""

from enum import Enum


class ProjectionBias(Enum):
    FORBIDDEN = "forbidden"
    REQUIRED = "required"

    @classmethod
    def resolve(cls, source):
        # A replacement kernel may be an unallocated shell during packing.
        policy = getattr(source, "projection_bias", None)
        if isinstance(policy, cls):
            return policy
        return cls.REQUIRED if getattr(source, "bias", None) is not None else cls.FORBIDDEN
