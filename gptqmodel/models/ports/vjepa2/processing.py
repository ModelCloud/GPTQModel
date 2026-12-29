# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..runtime import ProcessorMixin
from ..runtime.image_utils import PILImageResampling
from ..runtime.video_processing_utils import BaseVideoProcessor


class VJEPA2VideoProcessor(BaseVideoProcessor):
    do_resize = True
    size = {"shortest_edge": 292}
    resample = PILImageResampling.BILINEAR
    do_center_crop = True
    crop_size = {"height": 256, "width": 256}
    do_rescale = True
    do_normalize = True
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]


class VJEPA2Processor(ProcessorMixin):
    model_input_names = ["pixel_values_videos"]

    def __init__(self, video_processor):
        super().__init__(video_processor=video_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VJEPA2VideoProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.video_processor.save(dst, **kwargs)

    def __call__(self, videos, *, return_tensors="pt", **kwargs):
        return self.video_processor(videos, return_tensors=return_tensors, **kwargs)
