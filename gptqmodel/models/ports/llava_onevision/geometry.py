# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OneVision spatial patch layout shared by the model and processor."""

import math

from ..llava_next.geometry import content_slices


def image_layout(size, grid, patches, max_tiles):
    rows, cols = grid
    y, x = content_slices(size, rows * patches, cols * patches)
    height, width = y.stop - y.start, x.stop - x.start
    if max_tiles:
        scale = math.sqrt(height * width / (max_tiles * patches ** 2))
        if scale > 1.1:
            height, width = int(height / scale), int(width / scale)
    return y, x, (height, width)
