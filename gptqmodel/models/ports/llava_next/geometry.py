# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tile geometry shared by the LLaVA-NeXT processor and model."""

from gptqmodel_torch.fastvlm.multimodal import select_best_resolution


def tile_grid(size, pinpoints, tile_size):
    height, width = size
    canvas_width, canvas_height = select_best_resolution((width, height), [(w, h) for h, w in pinpoints])
    if canvas_height % tile_size or canvas_width % tile_size:
        raise ValueError("LLaVA-NeXT resolutions must contain whole vision tiles")
    return canvas_height // tile_size, canvas_width // tile_size


def content_slices(size, height, width):
    original_height, original_width = size
    if original_width * height > original_height * width:
        offset = (height - int(original_height * width / original_width)) // 2
        return slice(offset, height - offset), slice(0, width)
    offset = (width - int(original_width * height / original_height)) // 2
    return slice(0, height), slice(offset, width - offset)


def feature_count(size, grid, patches, keep_cls, newline):
    rows, columns = grid
    y, x = content_slices(size, rows * patches, columns * patches)
    return patches ** 2 + int(keep_cls) + (y.stop - y.start) * (x.stop - x.start + int(newline))
