# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from test_blt_local_port import tiny

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.blt import BltConfig, BltForCausalLM


def test_every_global_decoder_projection_has_a_quantization_plan():
    with torch.device("meta"):
        model = BltForCausalLM(BltConfig(**tiny()))
    wrapper = MODEL_MAP["blt"](model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    for layer in model.model.global_transformer.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            assert plan.find(owner).quantize == isinstance(layer.get_submodule(owner), torch.nn.Linear)
