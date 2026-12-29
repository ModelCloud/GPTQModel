# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare BGR text-line crops and delegate CTC decoding through Tokenicer."""

from ..pp_ocrv5_mobile_rec.processing import PPOCRV5MobileRecImageProcessor, PPOCRV5MobileRecProcessor


class PPOCRV6SmallRecImageProcessor(PPOCRV5MobileRecImageProcessor):
    def _prepare_recognition_batch(self, batch, *, do_resize, target, resample):
        if do_resize:
            batch = self.resize(batch, target, resample=resample, antialias=False)
        return batch[:, [2, 1, 0]]


class PPOCRV6TinyRecImageProcessor(PPOCRV6SmallRecImageProcessor):
    pass


class PPOCRV6SmallRecProcessor(PPOCRV5MobileRecProcessor):
    image_processor_class = PPOCRV6SmallRecImageProcessor

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(cls.image_processor_class.load(src, **kwargs))


class PPOCRV6TinyRecProcessor(PPOCRV6SmallRecProcessor):
    image_processor_class = PPOCRV6TinyRecImageProcessor
