# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime.image_utils import PILImageResampling
from ..runtime.video_utils import make_batched_videos


class VideoBatchMixin:
    size = {"shortest_edge": 224}
    resample = PILImageResampling.BILINEAR

    def __call__(self, videos, *, return_tensors="pt", **kwargs):
        clips = make_batched_videos(videos)
        if not clips or not len(clips[0]) or any(len(clip) != len(clips[0]) for clip in clips):
            raise ValueError("Video processing needs nonempty clips of equal length")
        frames = [frame for clip in clips for frame in clip]
        batch = super().__call__(frames, return_tensors="pt", **kwargs)
        batch["pixel_values"] = batch.pixel_values.unflatten(0, (len(clips), len(clips[0])))
        return batch.convert_to_tensors(return_tensors)


class VideoMAEImageProcessor(VideoBatchMixin, Dinov2ImageProcessor):
    pass


class VideoMAEProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VideoMAEImageProcessor.load(src, **kwargs))

    def __call__(self, videos, **kwargs):
        return self.image_processor(videos, **kwargs)
