# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from transformers.image_processing_utils import BatchFeature
from transformers.image_utils import PILImageResampling
from transformers.processing_utils import VideosKwargs
from transformers.video_processing_utils import BaseVideoProcessor

from .image_processing_molmo2 import grid_positions, patch_vectors, pool_windows, resize_pixels


class VideoOptions(VideosKwargs, total=False):
    patch_size: int
    pooling_size: list[int]
    max_fps: float


class Molmo3VideoProcessor(BaseVideoProcessor):
    valid_kwargs = VideoOptions
    size = {"height": 378, "width": 378}
    resample = PILImageResampling.BILINEAR
    do_convert_rgb = True
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_sample_frames = True
    num_frames = 128
    max_fps = 2.0
    patch_size = 14
    pooling_size = [3, 3]
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    model_input_names = ["pixel_values_videos", "video_grids", "video_token_pooling", "video_position_ids"]

    def sample_frames(self, metadata, num_frames=None, fps=None, max_fps=None, **kwargs):
        if fps is not None and num_frames is not None:
            raise ValueError("Set either fps or num_frames")
        cap = self.max_fps if max_fps is None else max_fps
        metadata.fps = metadata.fps or fps or cap
        metadata.duration = metadata.duration or metadata.total_num_frames / metadata.fps
        if fps is None:
            count = num_frames or self.num_frames
            if metadata.fps > cap:
                count = min(count, int(metadata.duration * cap))
        else:
            count = int(metadata.duration * fps)
        count = max(1, min(count, metadata.total_num_frames))
        return torch.arange(count) * metadata.total_num_frames // count

    def _preprocess(
        self, videos, size, resample, do_rescale, rescale_factor, do_normalize, image_mean, image_std,
        patch_size, pooling_size, return_tensors=None, **kwargs,
    ):
        crops, groups, grids, coordinates = [], [], [], []
        for video in videos:
            frames = resize_pixels(
                self, video, (size.height, size.width), resample, do_rescale, rescale_factor,
                do_normalize, image_mean, image_std,
            )
            patches = patch_vectors(frames, patch_size)
            grid = torch.arange(patches.shape[1], device=video.device).reshape(size.height // patch_size, -1)
            windows, pooled_shape = pool_windows(grid, pooling_size)
            offsets = torch.arange(len(patches), device=video.device)[:, None, None] * grid.numel()
            groups.append(torch.where(windows >= 0, windows + offsets, -1).flatten(0, 1))
            coords = torch.zeros((*patches.shape[:2], 3), dtype=torch.long, device=video.device)
            for time, destination in enumerate(coords):
                grid_positions(grid, time, destination)
            crops.append(patches)
            coordinates.append(coords)
            grids.append([len(patches), *pooled_shape])
        return BatchFeature({
            "pixel_values_videos": torch.cat(crops),
            "video_grids": torch.tensor(grids, device=crops[0].device),
            "video_token_pooling": torch.cat(groups),
            "video_position_ids": torch.cat(coordinates),
        }, tensor_type=return_tensors)
