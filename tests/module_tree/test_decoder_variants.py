# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_decoder_variants_local import CASES

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.decoder_variants import configuration


@pytest.mark.parametrize(("model_type", "prefix", "specific"), CASES)
def test_all_decoder_tensor_owners_have_a_plan(model_type, prefix, specific):
    cfg = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    config = getattr(configuration, prefix + "Config")(**(cfg | specific))
    definition = MODEL_MAP[model_type]
    with torch.device("meta"):
        model = definition.loader.from_config(config)
    if model_type in ("axk1", "kolibri1"):
        assert _convert_model_with_defuser(definition, model, cleanup_original=True)
    wrapper = definition(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    for layer in model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        for tensor in layer.state_dict():
            owner = tensor.rsplit(".", 1)[0]
            entry = plan.find(owner)
            assert entry is not None, owner
            assert entry.quantize == isinstance(layer.get_submodule(owner), torch.nn.Linear), owner
