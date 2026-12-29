# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2Processor
from ..swin.processing import SwinImageProcessor


class DeiTImageProcessor(SwinImageProcessor):
    do_center_crop = True
    crop_size = {"height": 224, "width": 224}
    size = {"height": 256, "width": 256}


class DeiTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(DeiTImageProcessor.load(src, **kwargs))
