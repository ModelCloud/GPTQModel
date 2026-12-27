# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Video batching, grouping, and metadata helpers used by the ports."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass, fields
from io import BytesIO
from typing import NewType, Union
from urllib.parse import urlparse

import numpy as np
import torch
from huggingface_hub.utils import httpx

from .generic import is_numpy_array, is_torch_tensor
from .image_transforms import to_channel_dimension_format
from .image_utils import ChannelDimension, infer_channel_dimension_format, is_pil_image, is_valid_image
from .import_utils import (
    is_av_available,
    is_cv2_available,
    is_decord_available,
    is_torchcodec_available,
    is_torchvision_available,
    is_torchvision_greater_or_equal,
    is_vision_available,
    is_yt_dlp_available,
    requires_backends,
)


if is_vision_available():
    import PIL.Image

    if is_torchvision_available():
        from torchvision import io as torchvision_io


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



def default_sample_indices_fn(metadata: VideoMetadata, num_frames=None, fps=None, **kwargs) -> np.ndarray:
    """Default uniform frame sampling function."""
    total_num_frames = metadata.total_num_frames
    video_fps = metadata.fps

    if num_frames is None and fps is not None:
        if metadata.fps is None:
            raise ValueError(
                "Asked to sample `fps` frames per second but no original FPS was provided in video metadata "
                f"which is required when sampling with `{fps}`. "
                "Please pass in `VideoMetadata` object or use a fixed `num_frames` per input video"
            )
        num_frames = max(1, int(total_num_frames / video_fps * fps))

    if num_frames is not None:
        if num_frames > total_num_frames:
            raise ValueError(
                f"When loading the video with num_frames={num_frames}, the requested number of frames "
                f"exceeds total_num_frames={total_num_frames}. Please set num_frames or fps to a smaller value."
            )
        indices = np.arange(num_frames, dtype=int) * total_num_frames // num_frames
    else:
        indices = np.arange(0, total_num_frames, dtype=int)
    return indices


def read_video_opencv(
    video_path: Union["URL", "Path"],
    sample_indices_fn: Callable,
    **kwargs,
) -> tuple[np.ndarray, VideoMetadata]:
    requires_backends(read_video_opencv, ["cv2"])
    import cv2

    video = cv2.VideoCapture(video_path)
    total_num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = video.get(cv2.CAP_PROP_FPS)
    duration = total_num_frames / video_fps if video_fps else 0
    metadata = VideoMetadata(
        total_num_frames=int(total_num_frames),
        fps=float(video_fps),
        duration=float(duration),
        video_backend="opencv",
        height=int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        width=int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    index = 0
    frames = []
    while video.isOpened():
        success, frame = video.read()
        if not success:
            break
        if index in indices:
            height, width, channel = frame.shape
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame[0:height, 0:width, 0:channel])
        if success:
            index += 1
        if index >= total_num_frames:
            break

    video.release()
    metadata.frames_indices = indices
    return np.stack(frames), metadata


def read_video_decord(
    video_path: Union["URL", "Path"],
    sample_indices_fn: Callable,
    **kwargs,
):
    requires_backends(read_video_decord, ["decord"])
    from decord import VideoReader, cpu

    vr = VideoReader(uri=video_path, ctx=cpu(0))
    video_fps = vr.get_avg_fps()
    total_num_frames = len(vr)
    duration = total_num_frames / video_fps if video_fps else 0
    metadata = VideoMetadata(
        total_num_frames=int(total_num_frames),
        fps=float(video_fps),
        duration=float(duration),
        video_backend="decord",
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    video = vr.get_batch(indices).asnumpy()

    metadata.update(
        {
            "frames_indices": indices,
            "height": video.shape[1],
            "width": video.shape[2],
        }
    )
    return video, metadata


def read_video_pyav(
    video_path: Union["URL", "Path"],
    sample_indices_fn: Callable,
    **kwargs,
):
    requires_backends(read_video_pyav, ["av"])
    import av

    container = av.open(video_path)
    total_num_frames = container.streams.video[0].frames
    video_fps = container.streams.video[0].average_rate
    duration = total_num_frames / video_fps if video_fps else 0
    metadata = VideoMetadata(
        total_num_frames=int(total_num_frames),
        fps=float(video_fps),
        duration=float(duration),
        video_backend="pyav",
        height=container.streams.video[0].height,
        width=container.streams.video[0].width,
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    frames = []
    container.seek(0)
    end_index = indices[-1]
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= 0 and i in indices:
            frames.append(frame)

    video = np.stack([x.to_ndarray(format="rgb24") for x in frames])
    metadata.frames_indices = indices
    return video, metadata


TORCHVISION_VIDEO_DECODING_REMOVED_VERSION = "0.26.0"

TORCHVISION_VIDEO_DECODING_ERROR = (
    "Video decoding with `torchvision` is not available: `torchvision.io.read_video` was deprecated in "
    f"`torchvision==0.22` and removed in `torchvision=={TORCHVISION_VIDEO_DECODING_REMOVED_VERSION}`. "
    "Please install `torchcodec` (`pip install torchcodec`) and use `backend='torchcodec'` to decode videos."
)


def is_torchvision_video_decoding_available() -> bool:
    """Whether the installed `torchvision` still exposes the (removed) video decoding API."""
    return is_torchvision_available() and not is_torchvision_greater_or_equal(
        TORCHVISION_VIDEO_DECODING_REMOVED_VERSION
    )


def read_video_torchvision(
    video_path: Union["URL", "Path"],
    sample_indices_fn: Callable,
    **kwargs,
):
    if not is_torchvision_video_decoding_available():
        raise ImportError(TORCHVISION_VIDEO_DECODING_ERROR)

    warnings.warn(
        "Using `torchvision` for video decoding is deprecated and will be removed in future versions. "
        "Please use `torchcodec` instead."
    )
    video, _, info = torchvision_io.read_video(
        video_path,
        start_pts=0.0,
        end_pts=None,
        pts_unit="sec",
        output_format="TCHW",
    )
    video_fps = info["video_fps"]
    total_num_frames = video.size(0)
    duration = total_num_frames / video_fps if video_fps else 0
    metadata = VideoMetadata(
        total_num_frames=int(total_num_frames),
        fps=float(video_fps),
        duration=float(duration),
        video_backend="torchvision",
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    video = video[indices].contiguous()
    metadata.update(
        {
            "frames_indices": indices,
            "height": video.shape[2],
            "width": video.shape[3],
        }
    )
    return video, metadata


def read_video_torchcodec(
    video_path: Union["URL", "Path"],
    sample_indices_fn: Callable,
    **kwargs,
):
    requires_backends(read_video_torchcodec, ["torchcodec"])
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(
        video_path,
        seek_mode="exact",
        num_ffmpeg_threads=0,
        device=kwargs.get("device", "cpu"),
    )
    total_num_frames = decoder.metadata.num_frames
    video_fps = decoder.metadata.average_fps
    metadata = VideoMetadata(
        total_num_frames=total_num_frames,
        fps=video_fps,
        duration=decoder.metadata.duration_seconds,
        video_backend="torchcodec",
        height=decoder.metadata.height,
        width=decoder.metadata.width,
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    video = decoder.get_frames_at(indices=indices).data.contiguous()
    metadata.frames_indices = indices
    return video, metadata


VIDEO_DECODERS = {
    "decord": read_video_decord,
    "opencv": read_video_opencv,
    "pyav": read_video_pyav,
    "torchvision": read_video_torchvision,
    "torchcodec": read_video_torchcodec,
}


def load_video(
    video: VideoInput,
    num_frames: int | None = None,
    fps: int | float | None = None,
    backend: str = "pyav",
    sample_indices_fn: Callable | None = None,
    **kwargs,
):
    if fps is not None and num_frames is not None and sample_indices_fn is None:
        raise ValueError(
            "`num_frames`, `fps`, and `sample_indices_fn` are mutually exclusive arguments, please use only one!"
        )

    if sample_indices_fn is None:

        def sample_indices_fn_func(metadata, **fn_kwargs):
            return default_sample_indices_fn(metadata, num_frames=num_frames, fps=fps, **fn_kwargs)

        sample_indices_fn = sample_indices_fn_func

    if not isinstance(video, str):
        metadata = [None] * len(video)
        return video, metadata

    if urlparse(video).netloc in ["www.youtube.com", "youtube.com"]:
        if not is_yt_dlp_available():
            raise ImportError("To load a video from YouTube url you have to install `yt_dlp` first.")
        requires_backends(load_video, ["yt_dlp"])
        from yt_dlp import YoutubeDL

        buffer = BytesIO()
        with redirect_stdout(buffer), YoutubeDL() as f:
            f.download([video])
        bytes_obj = buffer.getvalue()
        file_obj = BytesIO(bytes_obj)
    elif video.startswith("http://") or video.startswith("https://"):
        file_obj = BytesIO(httpx.get(video, follow_redirects=True).content)
    elif os.path.isfile(video):
        file_obj = video
    else:
        raise TypeError("Incorrect format used for video. Should be an url linking to an video or a local path.")

    video_is_url = video.startswith("http://") or video.startswith("https://")
    if video_is_url and backend == "opencv":
        raise ValueError("If you are trying to load a video from URL, you cannot use 'opencv' as backend")

    if (
        (not is_decord_available() and backend == "decord")
        or (not is_av_available() and backend == "pyav")
        or (not is_cv2_available() and backend == "opencv")
        or (not is_torchvision_available() and backend == "torchvision")
        or (not is_torchcodec_available() and backend == "torchcodec")
    ):
        raise ImportError(
            f"You chose backend={backend} for loading the video but the required library is not found in your environment "
            f"Make sure to install {backend} before loading the video."
        )

    video_decoder = VIDEO_DECODERS[backend]
    video, metadata = video_decoder(file_obj, sample_indices_fn, **kwargs)
    return video, metadata


def convert_to_rgb(
    video: Union[np.ndarray, "torch.Tensor"],
    input_data_format: str | ChannelDimension | None = None,
) -> np.ndarray:
    if input_data_format is None:
        input_data_format = infer_channel_dimension_format(video, num_channels=(1, 3, 4))
    video = to_channel_dimension_format(video, ChannelDimension.FIRST, input_channel_dim=input_data_format)

    if video.shape[-3] == 3:
        return video

    if video.shape[-3] == 1:
        return video.repeat(3, -3)

    if not (video[..., 3, :, :] < 255).any():
        return video[..., :3, :, :]

    alpha = video[..., 3, :, :] / 255.0
    video = (1 - alpha[..., None, :, :]) * 255 + alpha[..., None, :, :] * video[..., :3, :, :]
    return video

__all__ = [
    "ChannelDimension",
    "TORCHVISION_VIDEO_DECODING_ERROR",
    "TORCHVISION_VIDEO_DECODING_REMOVED_VERSION",
    "VIDEO_DECODERS",
    "VideoInput",
    "VideoMetadata",
    "VideoMetadataType",
    "convert_pil_frames_to_video",
    "convert_to_rgb",
    "default_sample_indices_fn",
    "get_video_size",
    "group_videos_by_shape",
    "infer_channel_dimension_format",
    "is_batched_video",
    "is_torchvision_video_decoding_available",
    "is_valid_video",
    "is_valid_video_frame",
    "load_video",
    "make_batched_metadata",
    "make_batched_videos",
    "reorder_videos",
]
