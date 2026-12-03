# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import ModulePlan


CAUSAL = json.loads((Path(__file__).parent / "fixtures/standalone_decoder_architectures.json").read_text())


@pytest.mark.parametrize("family", [*CAUSAL, "xglm"])
def test_standalone_decoder_plan_exercises_every_content_projection(family, tmp_path):
    payload = {"model_type": family, "architectures": [CAUSAL.get(family, "XGLMForCausalLM")]}
    (tmp_path / "config.json").write_text(json.dumps(payload))
    owner = MODEL_MAP[family]
    config = owner.loader.load_config(tmp_path)
    with torch.device("meta"):
        model = owner.loader.from_config(config)
    plan = ModulePlan.from_tree(owner.module_tree)
    if family == "prophetnet":
        layer = model.prophetnet.decoder.layers[0]
        expected = {"self_attn." + name for name in
                    ("query_proj", "key_proj", "value_proj", "out_proj", "relative_pos_embeddings")}
        expected.update({"feed_forward.intermediate", "feed_forward.output"})
    else:
        layer = model.model.layers[0] if family == "xglm" else model.model.decoder.layers[0]
        expected = {"self_attn." + name for name in ("q_proj", "k_proj", "v_proj", "out_proj")}
        expected.update({"fc1", "fc2"})
    modules = dict(layer.named_modules())
    assert all(isinstance(modules[name], torch.nn.Linear) and plan.find(name).quantize for name in expected)
    declared = {name for block in owner.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block}
    assert declared == expected
    assert owner.awq_fold_declarations(None, layer) == []
