# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image preparation for chart extraction with the released Tokenicer assets."""

from ..runtime import ProcessorMixin
from ..runtime.image_processing_backends import TorchvisionBackend
from ..runtime.image_utils import PILImageResampling


class PPChart2TableImageProcessor(TorchvisionBackend):
    size = {"height": 1024, "width": 1024}
    resample = PILImageResampling.BICUBIC
    image_mean = [0.48145466, 0.4578275, 0.40821073]
    image_std = [0.26862954, 0.26130258, 0.27577711]
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True


class PPChart2TableProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, chat_template=None):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)

    def validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        super().validate_inputs(images=images, text=text, videos=videos, audio=audio, **kwargs)
        if images is None or text is None:
            raise ValueError("PP-Chart2Table requires chart images and a rendered chart prompt")
