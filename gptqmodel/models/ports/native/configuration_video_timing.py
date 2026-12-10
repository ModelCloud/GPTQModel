# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def normalize_video_timing(vision):
    """Accept framework configs at construction with the same timing default as native configs."""
    if not hasattr(vision, "tokens_per_second"):
        vision.tokens_per_second = None
