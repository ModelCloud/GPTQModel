# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared runtime helpers for the leaf package.

These modules mirror the package-owned modeling and tokenization primitives
used by the ports. They live in ``gptqmodel_torch`` so the leaf wheel never
imports the integrated package.
"""
