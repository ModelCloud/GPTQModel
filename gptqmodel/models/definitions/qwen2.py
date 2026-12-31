# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .llama import LlamaQModel


class Qwen2QModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.DENSE, caps.TRAIT.CAUSAL, caps.TRAIT.ROPE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH | caps.TRANSFORMS

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # Qwen2 keeps the Llama decoder layout (an `x * w` RMSNorm and a
    # post-attention norm that feeds the MLP), so model-wide rotation is
    # exact. The declaration is per model type and is never inherited; see
    # `gptqmodel.models.base.rotation_supported`.
    supports_rotation = caps.transform_types(caps.FEATURE.ROTATION, {"qwen2": SUPPORTS})

    # OSTQuant uses the same per-model-type opt-in as rotation; Qwen2 keeps
    # the plain Llama decoder layout this stage requires.
    supports_ost = caps.transform_types(caps.FEATURE.OST, {"qwen2": SUPPORTS})

    # OmniQuant uses the same non-inheriting model-type opt-in.
    supports_omni = caps.transform_types(caps.FEATURE.OMNI, {"qwen2": SUPPORTS})

    fusable = FusableConfig("qwen2").merge(LlamaFusableConfig())

    shared_input_verified_model_types = frozenset({"qwen2"})
