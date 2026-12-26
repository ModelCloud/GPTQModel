# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GigaChat 3.5 modeling; imported lazily by LocalModelLoader."""

from .configuration_gigachat35 import GigaChat35Config
from .modeling_gigachat35 import GigaChat35ForCausalLM, GigaChat35Model


__all__ = ["GigaChat35Config", "GigaChat35ForCausalLM", "GigaChat35Model"]
