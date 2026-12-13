# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from gptqmodel.models.ports.native.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from gptqmodel.models.ports.native.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM


@pytest.mark.parametrize("override", ["num_hidden_layers", "layers_hidden"])
def test_qwen3_next_checkpoint_overrides_rebuild_attention_schedule(tmp_path, override):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen3_next.json"
    config = json.loads(fixture.read_text())["config"]
    config.pop("layer_types")
    config["num_hidden_layers"] = 1
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_config = Qwen3NextConfig.from_pretrained(tmp_path, **{override: 2})
    model = Qwen3NextForCausalLM(model_config)
    assert len(model.model.layers) == len(model_config.layer_types) == 2

