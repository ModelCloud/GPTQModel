# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


class Qwen4VLProcessor(Qwen3VLProcessor):
    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        if chat_template is None:
            # The release places its Jinja template in the serialized tokenizer bundle.
            chat_template = getattr(tokenizer, "chat_template", None)
        super().__init__(
            image_processor=image_processor, tokenizer=tokenizer, video_processor=video_processor,
            chat_template=chat_template, **kwargs,
        )
