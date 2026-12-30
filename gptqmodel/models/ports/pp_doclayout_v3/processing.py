# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Use the same page normalization and pairwise ordering as PP-DocLayoutV2."""

from ..d_fine.processing import DFineProcessor
from ..pp_doclayout_v2.processing import PPDocLayoutV2ImageProcessor


class PPDocLayoutV3ImageProcessor(PPDocLayoutV2ImageProcessor):
    """Return boxes in reading order. Raw masks are available on the detector output."""


class PPDocLayoutV3Processor(DFineProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(PPDocLayoutV3ImageProcessor.load(src, **kwargs))
