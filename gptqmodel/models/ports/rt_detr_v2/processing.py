# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RT-DETRv2 uses the shared fixed-shape detector processor."""

from ..d_fine.processing import DFineImageProcessor, DFineProcessor


class RTDetrV2ImageProcessor(DFineImageProcessor):
    pass


class RTDetrV2Processor(DFineProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(RTDetrV2ImageProcessor.load(src, **kwargs))
