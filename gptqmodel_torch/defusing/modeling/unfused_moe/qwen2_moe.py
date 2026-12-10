# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from .common import DefusedQwenMoe


class LinearQwen2MoeSparseMoeBlock(DefusedQwenMoe):
    has_shared_expert = True
