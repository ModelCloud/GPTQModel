# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP, select_model_definition
from gptqmodel.models.definitions.seq_decoders import WhisperConditionalQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan


CAUSAL = json.loads((Path(__file__).parent / "fixtures/standalone_decoder_architectures.json").read_text())


@pytest.mark.parametrize("family", [*CAUSAL, "xglm", "whisper_conditional"])
def test_standalone_decoder_plan_exercises_every_content_projection(family, tmp_path):
    architecture = CAUSAL.get(family, "XGLMForCausalLM")
    if family == "whisper_conditional":
        family, architecture = "whisper", "WhisperForConditionalGeneration"
    payload = {"model_type": family, "architectures": [architecture]}
    (tmp_path / "config.json").write_text(json.dumps(payload))
    owner = WhisperConditionalQModel if architecture == "WhisperForConditionalGeneration" else MODEL_MAP[family]
    assert local_model_loader_for_config(payload) is owner.loader
    config = owner.loader.load_config(tmp_path)
    assert select_model_definition(family, config) is owner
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
    if owner is WhisperConditionalQModel:
        assert type(model).__name__ == architecture
        assert isinstance(model.model.encoder.conv1, torch.nn.Conv1d)
        for name in layer.state_dict():
            path = name.rsplit(".", 1)[0]
            spec = plan.find(path)
            assert spec is not None
            assert spec.quantize if path in expected else "!" in spec.flags
