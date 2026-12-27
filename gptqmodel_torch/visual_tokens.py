# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint token sentinels used by visual prompt preparation and the native model ports."""

LLAVA_IMAGE_TOKEN_INDEX = -200

OVIS_IMAGE_TOKEN_ID = -200
OVIS_IMAGE_ATOM_ID = -300
OVIS_IMAGE_INDICATOR_IDS = [-301, -302, -303, -304, -305]

OVIS2_VISUAL_ATOM_ID = -300
OVIS2_INDICATOR_IDS = [-301, -302, -303, -304]

OVIS2_PROMPT_SENTINELS = (OVIS2_VISUAL_ATOM_ID, *OVIS2_INDICATOR_IDS)
