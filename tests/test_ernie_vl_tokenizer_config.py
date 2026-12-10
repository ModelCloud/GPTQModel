# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

from transformers import PreTrainedConfig

from gptqmodel_torch.tokenization.ernie_vl import ernie_vl_model_config


def test_ernie_vl_tokenizer_config_uses_package_metadata(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "ernie4_5_vl_moe",
        "hidden_size": 32,
        "text_config": {"model_type": "ernie4_5_vl_moe_text", "hidden_size": 32},
    }))

    def reject_framework_config(*_args, **_kwargs):
        raise AssertionError("ERNIE-VL tokenizer config must use the package metadata reader")

    monkeypatch.setattr(PreTrainedConfig, "get_config_dict", reject_framework_config)
    config = ernie_vl_model_config(str(tmp_path))

    assert config.model_type == "ernie4_5_vl_moe"
    assert config.hidden_size == 32
    assert config.text_config.model_type == "ernie4_5_vl_moe_text"
