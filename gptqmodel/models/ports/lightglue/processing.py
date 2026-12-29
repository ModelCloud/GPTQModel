# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..superglue.processing import SuperGlueImageProcessor, SuperGlueProcessor


class LightGlueImageProcessor(SuperGlueImageProcessor):
    pass


class LightGlueProcessor(SuperGlueProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(LightGlueImageProcessor.load(src, **kwargs))
