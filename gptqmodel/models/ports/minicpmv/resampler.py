# Copyright (c) Alibaba Cloud.
# Copyright 2024 OpenBMB.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared MiniCPM-V spatial and temporal resampling."""

from gptqmodel_torch.minicpmv_resampler import Resampler, spatial_positions, temporal_position


__all__ = ["Resampler", "spatial_positions", "temporal_position"]
