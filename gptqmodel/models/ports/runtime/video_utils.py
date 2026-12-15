# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Video batching, grouping, and metadata helpers used by the ports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import NewType, Union

import numpy as np
import torch

from .generic import is_numpy_array, is_torch_tensor
from .image_utils import ChannelDimension, infer_channel_dimension_format, is_pil_image, is_valid_image
from .import_utils import is_vision_available


if is_vision_available():
    import PIL.Image


URL = NewType("URL", str)
Path = NewType("Path", str)

VideoInput = Union[
    list["PIL.Image.Image"],
    np.ndarray,
    "torch.Tensor",
    list[np.ndarray],
    list["torch.Tensor"],
    list[list["PIL.Image.Image"]],
    list[list[np.ndarray]],
    list[list["torch.Tensor"]],
    URL,
    list[URL],
    list[list[URL]],
    Path,
    list[Path],
    list[list[Path]],
]


@dataclass
class VideoMetadata(Mapping):
    total_num_frames: int
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    video_backend: str | None = None
    frames_indices: list[int] | None = None

    def __iter__(self):
        return (field.name for field in fields(self))

    def __len__(self):
        return len(fields(self))

    def __getitem__(self, item):
        return getattr(self, item)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    @property
    def timestamps(self) -> list[float]:
        if self.fps is None or self.frames_indices is None:
            raise ValueError("Cannot infer video `timestamps` when `fps` or `frames_indices` is None.")
        return [frame_idx / self.fps for frame_idx in self.frames_indices]

    @property
    def sampled_fps(self) -> float:
        if self.frames_indices is None or self.total_num_frames is None or self.fps is None:
            return self.fps or 24
        return len(self.frames_indices) / self.total_num_frames * self.fps

    def update(self, dictionary):
        for key, value in dictionary.items():
            if hasattr(self, key):
                setattr(self, key, value)


VideoMetadataType = VideoMetadata | dict | list[dict | VideoMetadata] | list[list[dict | VideoMetadata]]


def is_valid_video_frame(frame) -> bool:
    return is_pil_image(frame) or ((is_numpy_array(frame) or is_torch_tensor(frame)) and frame.ndim == 3)


def is_valid_video(video) -> bool:
    if not isinstance(video, (list, tuple)):
        return (is_numpy_array(video) or is_torch_tensor(video)) and video.ndim == 4
    return bool(video) and all(is_valid_video_frame(frame) for frame in video)


def is_batched_video(videos) -> bool:
    if isinstance(videos, (list, tuple)):
        return is_valid_video(videos[0])
    if (is_numpy_array(videos) or is_torch_tensor(videos)) and videos.ndim == 5:
        return True
    return False


def convert_pil_frames_to_video(videos):
    if not (isinstance(videos[0], (list, tuple)) and is_valid_image(videos[0][0])):
        return videos

    converted = []
    for video in videos:
        converted.append(np.stack([np.array(frame) for frame in video]))
    return converted


def get_video_size(video: np.ndarray, channel_dim: ChannelDimension | None = None) -> tuple[int, int]:
    if channel_dim is None:
        channel_dim = infer_channel_dimension_format(video, num_channels=(1, 3, 4))
    if channel_dim == ChannelDimension.FIRST:
        return video.shape[-2], video.shape[-1]
    if channel_dim == ChannelDimension.LAST:
        return video.shape[-3], video.shape[-2]
    raise ValueError(f"Unsupported data format: {channel_dim}")


def make_batched_videos(videos):
    try:
        if isinstance(videos[0][0], (list, tuple)) and isinstance(videos[0][0][0], str):
            return [image_paths for sublist in videos for image_paths in sublist]
    except (IndexError, TypeError):
        pass

    if is_batched_video(videos):
        return convert_pil_frames_to_video(list(videos))
    if isinstance(videos, str) or is_valid_video(videos):
        return convert_pil_frames_to_video([videos])
    if is_valid_image(videos):
        if is_pil_image(videos):
            videos = np.array(videos)
        return [videos[None, ...]]
    if not isinstance(videos, (list, tuple)):
        raise ValueError(
            "Invalid video input. Expected either a list of video frames or an input of 4 or 5 dimensions, "
            f"but got type {type(videos)}."
        )

    flat_videos_list = []
    for item in videos:
        if isinstance(item, str) or is_valid_video(item):
            flat_videos_list.append(item)
        elif isinstance(item, (list, tuple)) and item:
            flat_videos_list.extend(make_batched_videos(item))
    return convert_pil_frames_to_video(flat_videos_list)


def make_batched_metadata(videos: VideoInput, video_metadata: VideoMetadataType) -> list[VideoMetadata]:
    if video_metadata is None:
        video_metadata = [
            {
                "total_num_frames": len(video),
                "fps": None,
                "duration": None,
                "frames_indices": list(range(len(video))),
                "height": get_video_size(video)[0] if is_valid_video(video) else None,
                "width": get_video_size(video)[1] if is_valid_video(video) else None,
            }
            for video in videos
        ]

    if isinstance(video_metadata, list):
        if isinstance(video_metadata[0], list):
            video_metadata = [
                VideoMetadata(**metadata) for metadata_list in video_metadata for metadata in metadata_list
            ]
        elif isinstance(video_metadata[0], dict):
            video_metadata = [VideoMetadata(**metadata) for metadata in video_metadata]
    else:
        video_metadata = [VideoMetadata(**video_metadata)]
    if len(video_metadata) != len(videos):
        raise ValueError(
            f"Received {len(videos)} videos but {len(video_metadata)} `video_metadata` entries; "
            "pass one entry per video"
        )
    return video_metadata


def group_videos_by_shape(videos: list[torch.Tensor]):
    grouped_videos = {}
    grouped_videos_index = {}
    for index, video in enumerate(videos):
        shape = (video.shape[-4], *video.shape[-2::])
        grouped_videos.setdefault(shape, []).append(video)
        grouped_videos_index[index] = (shape, len(grouped_videos[shape]) - 1)
    grouped_videos = {
        shape: videos[0].unsqueeze(0) if len(videos) == 1 else torch.stack(videos, dim=0)
        for shape, videos in grouped_videos.items()
    }
    return grouped_videos, grouped_videos_index


def reorder_videos(processed_videos, grouped_videos_index) -> list[torch.Tensor]:
    return [
        processed_videos[grouped_videos_index[index][0]][grouped_videos_index[index][1]]
        for index in range(len(grouped_videos_index))
    ]


__all__ = [
    "ChannelDimension",
    "VideoInput",
    "VideoMetadata",
    "VideoMetadataType",
    "convert_pil_frames_to_video",
    "get_video_size",
    "group_videos_by_shape",
    "infer_channel_dimension_format",
    "is_batched_video",
    "is_valid_video",
    "is_valid_video_frame",
    "make_batched_metadata",
    "make_batched_videos",
    "reorder_videos",
]
