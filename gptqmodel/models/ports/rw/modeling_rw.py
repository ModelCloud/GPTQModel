# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Historical RW entry points backed by the native Falcon ALiBi implementation."""

from ..native.falcon.modeling_falcon import FalconAttn, FalconForCausalLM


RWAlibiAttention = FalconAttn
RWAlibiForCausalLM = FalconForCausalLM
RWModelLoader = FalconForCausalLM
