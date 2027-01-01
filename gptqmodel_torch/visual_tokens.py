# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Visual prompt token sentinels and media boundary checks."""

from itertools import accumulate


LLAVA_IMAGE_TOKEN_INDEX = -200

OVIS_IMAGE_TOKEN_ID = -200
OVIS_IMAGE_ATOM_ID = -300
OVIS_IMAGE_INDICATOR_IDS = [-301, -302, -303, -304, -305]

OVIS2_VISUAL_ATOM_ID = -300
OVIS2_INDICATOR_IDS = [-301, -302, -303, -304]

OVIS2_PROMPT_SENTINELS = (OVIS2_VISUAL_ATOM_ID, *OVIS2_INDICATOR_IDS)


def validate_media_groups(slots, sizes, message):
    """Require each prompt to end at a media boundary, including empty text-only rows."""
    ends = [0, *accumulate(sizes)]
    rows = slots.sum(-1).cumsum(0).tolist()
    if not rows or rows[-1] != ends[-1] or not set(ends).issuperset(rows):
        raise ValueError(message)
