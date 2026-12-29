# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.minicpmv4_6.processing_minicpmv4_6 import MiniCPMV4_6Processor


class MiniCPMV4_7Processor(MiniCPMV4_6Processor):
    return_mm_token_type_ids = True

    def _prepend_local_ids(self, text, replacements, token):
        if token == self.video_token:
            return replacements
        return super()._prepend_local_ids(text, replacements, token)

    @property
    def model_input_names(self):
        return [*super().model_input_names, "mm_token_type_ids"]
