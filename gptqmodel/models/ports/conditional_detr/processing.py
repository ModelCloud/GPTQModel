# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..d_fine.processing import DFineImageProcessor
from ..detr.processing import DetrImageProcessor, DetrProcessor


class ConditionalDetrImageProcessor(DetrImageProcessor):
    detection_limit = 100
    post_process_object_detection = DFineImageProcessor.post_process_object_detection


class ConditionalDetrProcessor(DetrProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ConditionalDetrImageProcessor.load(src, **kwargs))
