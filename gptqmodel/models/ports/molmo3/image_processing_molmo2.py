# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from itertools import product

import torch
from torch.nn import functional as F
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_processing_utils import BatchFeature
from transformers.image_utils import SizeDict
from transformers.processing_utils import ImagesKwargs

from ..runtime import PILImageResampling


class TilingOptions(ImagesKwargs, total=False):
    max_crops: int
    patch_size: int
    pooling_size: list[int]
    overlap_margins: list[int]


def patch_vectors(crops, patch):
    # C,H,W -> raster order of patches, with RGB interleaved within a patch.
    rows = crops.unfold(-2, patch, patch).unfold(-2, patch, patch)
    return rows.permute(0, 2, 3, 4, 5, 1).flatten(1, 2).flatten(2)


def pool_windows(grid, size):
    height, width = grid.shape
    extra_rows, extra_cols = (-height) % size[0], (-width) % size[1]
    top, left = extra_rows // 2, extra_cols // 2
    grid = F.pad(grid, (left, extra_cols - left, top, extra_rows - top), value=-1)
    groups = grid.unfold(0, size[0], size[0]).unfold(1, size[1], size[1])
    return groups.flatten(0, 1).flatten(1), list(groups.shape[:2])


def resize_pixels(processor, pixels, dimensions, resample, do_rescale, rescale_factor, do_normalize, image_mean, image_std):
    integral = not pixels.is_floating_point()
    scaled = processor.resize(
        pixels.float() if integral else pixels, SizeDict(height=dimensions[0], width=dimensions[1]),
        resample=resample, antialias=False,
    )
    if integral:
        scaled = scaled.round().clamp(0, 255).to(pixels.dtype)
    return processor.rescale_and_normalize(scaled, do_rescale, rescale_factor, do_normalize, image_mean, image_std)


def grid_positions(indices, time, destination):
    rows, cols = torch.nonzero(indices >= 0, as_tuple=True)
    destination[indices[rows, cols].long()] = torch.stack((torch.full_like(rows, time), rows, cols), dim=-1)


def tile_counts(height, width, maximum, stride, margins):
    choices = sorted(
        (rows * cols, rows, cols)
        for rows, cols in product(range(1, maximum + 1), repeat=2) if rows * cols <= maximum
    )
    ranked = []
    for area, rows, cols in choices:
        scale = min(rows * stride / max(height - margins, 1), cols * stride / max(width - margins, 1))
        ranked.append(((0, scale, area, rows) if scale >= 1 else (1, -scale, area, rows), (rows, cols)))
    return min(ranked)[1]


class Molmo2ImageProcessor(TorchvisionBackend):
    valid_kwargs = TilingOptions
    size = {"height": 378, "width": 378}
    resample = PILImageResampling.BILINEAR
    patch_size = 14
    max_crops = 8
    pooling_size = [2, 2]
    overlap_margins = [4, 4]
    do_convert_rgb = True
    do_resize = True
    do_rescale = True
    do_normalize = True
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    model_input_names = ["pixel_values", "image_token_pooling", "image_grids", "image_num_crops", "image_position_ids"]

    def _preprocess(
        self, images, size, resample, do_rescale, rescale_factor, do_normalize, image_mean, image_std,
        patch_size, max_crops, pooling_size, overlap_margins, return_tensors=None, **kwargs,
    ):
        if size.height != size.width or size.height % patch_size:
            raise ValueError("Molmo3 expects square, patch-aligned image crops")
        side = size.height
        grid_side = side // patch_size
        before, after = overlap_margins
        border = before + after
        stride = grid_side - border
        if stride < 1 or max_crops < 1:
            raise ValueError("Molmo3 crop overlap must leave a positive tile stride")
        all_pixels, all_groups, all_grids, all_coords = [], [], [], []
        for image in images:
            rows, cols = tile_counts(*image.shape[-2:], max_crops, stride * patch_size, border * patch_size)
            height, width = rows * stride + border, cols * stride + border
            options = (resample, do_rescale, rescale_factor, do_normalize, image_mean, image_std)
            overview = resize_pixels(self, image, (side, side), *options)
            canvas = resize_pixels(self, image, (height * patch_size, width * patch_size), *options)
            crops = [overview]
            stitched = torch.empty((height, width), dtype=torch.long, device=image.device)
            grid = torch.arange(grid_side**2, device=image.device).view(grid_side, grid_side)
            for row, col in product(range(rows), range(cols)):
                y, x = row * stride, col * stride
                ry, rx = y * patch_size, x * patch_size
                top, left = before * (row > 0), before * (col > 0)
                bottom = grid_side - after * (row + 1 < rows)
                right = grid_side - after * (col + 1 < cols)
                stitched[y + top:y + bottom, x + left:x + right] = grid[top:bottom, left:right] + len(crops) * grid.numel()
                crops.append(canvas[:, ry:ry + side, rx:rx + side])
            coordinates = torch.zeros((len(crops) * grid.numel(), 3), dtype=torch.long, device=image.device)
            grid_positions(grid, 0, coordinates)
            grid_positions(stitched, 1, coordinates)
            low, low_shape = pool_windows(grid, pooling_size)
            high, high_shape = pool_windows(stitched, pooling_size)
            all_pixels.append(patch_vectors(torch.stack(crops), patch_size))
            all_groups.append(torch.cat((low, high)))
            all_grids.append(low_shape + high_shape)
            all_coords.append(coordinates.view(len(crops), grid.numel(), 3))
        return BatchFeature({
            "pixel_values": torch.cat(all_pixels),
            "image_token_pooling": torch.cat(all_groups),
            "image_grids": torch.tensor(all_grids, device=all_pixels[0].device),
            "image_num_crops": torch.tensor([len(item) for item in all_pixels], device=all_pixels[0].device),
            "image_position_ids": torch.cat(all_coords),
        }, tensor_type=return_tensors)
