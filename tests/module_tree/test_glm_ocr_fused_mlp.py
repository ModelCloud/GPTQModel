# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-OCR's decoder MLP is fused; the definition must quantize gate_up_proj."""

from module_tree.test_registry_leaf_coverage import _build_meta_model

from gptqmodel.models.definitions.glm_ocr import GlmOCRGPTQ
from gptqmodel.models.module_plan import ModulePlan


def test_glm_ocr_declares_the_fused_decoder_mlp(tmp_path):
    definition, _, layers = _build_meta_model("glm_ocr", tmp_path)
    assert definition is GlmOCRGPTQ
    assert layers

    # The native Glm4vTextMLP owns one fused projection and chunks its output.
    for layer in layers:
        mlp = layer.mlp
        assert hasattr(mlp, "gate_up_proj")
        assert not hasattr(mlp, "gate_proj")
        assert not hasattr(mlp, "up_proj")

    # Declaring the fused leaf as quantizable is what keeps the MLP out of the
    # source dtype; a `:!`/`:?` tag would satisfy leaf coverage but not quantize.
    plan = ModulePlan.from_tree(GlmOCRGPTQ.module_tree)
    fused = plan.find("mlp.gate_up_proj")
    assert fused is not None and fused.quantize
    assert plan.find("mlp.gate_proj") is None
    assert plan.find("mlp.up_proj") is None
    down = plan.find("mlp.down_proj")
    assert down is not None and down.quantize
