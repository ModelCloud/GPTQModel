# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .llama import LlamaQModel


class Qwen2QModel(LlamaQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # Qwen2 keeps the Llama decoder layout (an `x * w` RMSNorm and a
    # post-attention norm that feeds the MLP), so model-wide rotation is
    # exact. The declaration is per model type and is never inherited; see
    # `gptqmodel.models.base.rotation_supported`.
    supports_rotation = frozenset({"qwen2"})

    # OSTQuant uses the same per-model-type opt-in as rotation; Qwen2 keeps
    # the plain Llama decoder layout this stage requires.
    supports_ost = frozenset({"qwen2"})

    # OmniQuant uses the same non-inheriting model-type opt-in.
    supports_omni = frozenset({"qwen2"})

    fusable = FusableConfig("qwen2").merge(LlamaFusableConfig())

    shared_input_verified_model_types = frozenset({"qwen2"})
