# SPDX-License-Identifier: Apache-2.0
"""Shared AWQ packed weight layout constraints."""

# Single-group weights may also span the full input width.
SUPPORTED_GROUP_SIZES = (32, 64, 128)
