# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OCR resize policies for the shared MiniCPM image packing and prompt pipeline."""

import numpy as np
import torch
from PIL import Image

from ..native.minicpmv4_6.image_processing_minicpmv4_6 import (
    MiniCPMV4_6ImageProcessor,
    MiniCPMV4_6ImageProcessorKwargs,
)
from ..native.minicpmv4_6.processing_minicpmv4_6 import MiniCPMV4_6Processor
from ..native.minicpmv4_6.video_processing_minicpmv4_6 import MiniCPMV4_6VideoProcessor
from ..runtime import PILImageResampling, SizeDict


class MiniCPMOcrImageProcessorKwargs(MiniCPMV4_6ImageProcessorKwargs, total=False):
    small_image_upsize: str


def _glyph_resolution(pixels, scale):
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("MiniCPM-OCR adaptive resizing requires OpenCV through gptqmodel[video].") from exc

    image = np.moveaxis(pixels.to(device="cpu", dtype=torch.uint8).numpy(), 0, -1)
    height, width = image.shape[:2]
    # The source policy uses Pillow's integer RGB luma conversion. Applying
    # that conversion directly also keeps foreground decisions at rounding ties.
    if image.shape[-1] == 1:
        gray = image[..., 0]
    else:
        gray = np.asarray(Image.fromarray(image[..., :3]).convert("L"))
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    foreground = gray <= level
    if np.count_nonzero(foreground) * 2 > foreground.size:
        foreground = ~foreground
    _, _, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    widths, heights, areas = stats[1:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA]].T
    glyphs = heights[(areas >= 3) & (heights >= 2) & (heights < 0.9 * height) & (widths < 0.9 * width)]
    if glyphs.size * 1000 >= 2 * height * width and np.median(glyphs) <= 12:
        return scale
    return 84 if height * width < 6272 else None


class MiniCPMOcrImageProcessor(MiniCPMV4_6ImageProcessor):
    downsample_mode = "4x"
    small_image_upsize = "always"
    valid_kwargs = MiniCPMOcrImageProcessorKwargs

    def _validate_preprocess_kwargs(self, **kwargs):
        if not kwargs.get("do_resize", True):
            raise ValueError("MiniCPM-OCR requires image resizing to align the patch grid")
        if kwargs.get("small_image_upsize", self.small_image_upsize) not in ("always", "never", "adaptive"):
            raise ValueError("small_image_upsize must be always, never, or adaptive")
        super()._validate_preprocess_kwargs(**kwargs)

    def _overview_size(self, image, grid, scale_resolution, patch_size, downsample_mode, **options):
        policy = options.get("small_image_upsize", self.small_image_upsize)
        upscale = None
        if grid is None:
            if policy == "always":
                upscale = scale_resolution
            elif policy == "adaptive":
                upscale = _glyph_resolution(image, scale_resolution)
        return self.find_best_resize(
            image.shape[-2:], upscale or scale_resolution, patch_size, downsample_mode, allow_upscale=upscale is not None,
        )

    def _refine_slices(self, image, grid, slices, scale_resolution, patch_size, downsample_mode, **options):
        if options.get("small_image_upsize", self.small_image_upsize) != "adaptive":
            return slices
        rows, cols = grid
        height, width = image.shape[-2:]
        row_edges = [round(height * row / rows) for row in range(rows + 1)]
        col_edges = [round(width * col / cols) for col in range(cols + 1)]
        for index, baseline in enumerate(slices):
            row, col = divmod(index, cols)
            crop = image[..., row_edges[row]:row_edges[row + 1], col_edges[col]:col_edges[col + 1]]
            crop_h, crop_w = crop.shape[-2:]
            if not crop_h or not crop_w or crop_h * crop_w > scale_resolution**2:
                continue
            upscale = _glyph_resolution(crop, scale_resolution)
            if upscale == scale_resolution:
                continue
            new_h, new_w = self.find_best_resize(
                (crop_h, crop_w), upscale or scale_resolution, patch_size, downsample_mode,
                allow_upscale=upscale is not None,
            )
            if new_h * new_w < baseline.shape[-2] * baseline.shape[-1]:
                if (new_h, new_w) != (crop_h, crop_w):
                    crop = self.resize(crop, SizeDict(height=new_h, width=new_w), resample=PILImageResampling.BICUBIC)
                slices[index] = crop
        return slices


class MiniCPMOcrVideoProcessor(MiniCPMV4_6VideoProcessor):
    downsample_mode = "4x"


class MiniCPMOcrProcessor(MiniCPMV4_6Processor):
    pass
