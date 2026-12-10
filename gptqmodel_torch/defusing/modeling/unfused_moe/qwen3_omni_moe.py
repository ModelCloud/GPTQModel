# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

from .common import DefusedQwenMoe


class LinearQwen3OmniMoeThinkerTextSparseMoeBlock(DefusedQwenMoe):
    pass


class LinearQwen3OmniMoeTalkerTextSparseMoeBlock(DefusedQwenMoe):
    has_shared_expert = True
