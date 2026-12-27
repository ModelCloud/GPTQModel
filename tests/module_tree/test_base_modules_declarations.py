# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pin the declarative ``get_base_modules`` sources for the multimodal definitions.

The base list is built from the module tree plus, when declared, the root's
non-``language_model`` children (``base_modules_include_root_siblings``) or the
multimodal core's non-``language_model`` children
(``multimodal_core_required``). These are the exact lists the per-model
overrides returned, rebuilt on the fixture configs.
"""

import pytest
from module_tree.awq_fold_inventory import build_wrapper


CASES = {
    "qwen2_vl": ["model.visual"],
    "qwen2_5_vl": ["model.visual"],
    "qwen3_vl": ["model.visual"],
    "ernie4_5_vl_moe": ["model.vision_tower", "model.resampler_model"],
    "kimi_k25": [
        "model.vision_tower",
        "model.mm_projector",
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
    ],
    "internvl_chat": [
        "language_model.lm_head",
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "language_model.model.rotary_emb",
        "vision_model",
        "mlp1",
    ],
    "nemotronh_nano_omni_reasoning_v3": [
        "language_model.lm_head",
        "language_model.model.embeddings",
        "language_model.model.final_layernorm",
        "vision_model",
        "multi_modal_projector",
    ],
    "locateanything": [
        "language_model.lm_head",
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "language_model.model.rotary_emb",
        "vision_model",
        "mlp1",
    ],
    "zdtaichu5_0": [
        "language_model.lm_head",
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "language_model.model.rotary_emb",
        "vision_model",
        "mlp1",
    ],
    "openvla": [
        "language_model.lm_head",
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "language_model.model.rotary_emb",
        "vision_backbone",
        "projector",
    ],
    "step5_vl": [
        "model.token_embedding",
        "model.final_layernorm",
        "model.rotary_emb",
        "vision_model",
        "modality_projector",
        "lm_head",
    ],
}


@pytest.mark.parametrize(("model_type", "expected"), sorted(CASES.items()))
def test_declared_base_modules(model_type, expected):
    wrapper, model = build_wrapper(model_type, {})
    assert type(wrapper).get_base_modules(model) == expected
