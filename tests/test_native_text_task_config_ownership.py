# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from gptqmodel.models.ports.native.auto import NativeForCausalLM
from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5Config


def test_text_task_selection_keeps_parent_quantization_local_to_its_model():
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen3_5.json"
    raw = json.loads(fixture.read_text())["config"]
    config = Qwen3_5Config.from_dict(raw)
    config.text_config.quantization_config = {"quant_method": "gptq", "bits": 8}
    config.quantization_config = {"quant_method": "gptq", "bits": 4}

    selected = NativeForCausalLM.from_config(config)
    assert selected.config.quantization_config["bits"] == 4
    assert config.to_dict()["text_config"]["quantization_config"]["bits"] == 8
    config.quantization_config["bits"] = 2
    assert selected.config.quantization_config["bits"] == 4

    del config.quantization_config
    selected_again = NativeForCausalLM.from_config(config)
    assert selected_again.config.quantization_config["bits"] == 8

