# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2Processor
from ..runtime import TorchvisionBackend
from ..runtime.image_utils import SizeDict


class SamImageProcessor(TorchvisionBackend):
    default_to_square = False

    def resize(self, image, size, **kwargs):
        h, w = image.shape[-2:]
        scale = size.longest_edge / max(h, w)
        target = SizeDict(height=int(h * scale + 0.5), width=int(w * scale + 0.5))
        return super().resize(image, target, **kwargs)


class SamProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(SamImageProcessor.load(src, **kwargs))
