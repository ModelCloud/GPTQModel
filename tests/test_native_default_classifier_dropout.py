# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.gpt2.configuration_gpt2 import GPT2Config
from gptqmodel.models.ports.native.gpt_bigcode.configuration_gpt_bigcode import GPTBigCodeConfig
from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from gptqmodel.models.ports.native.qwen3_next.configuration_qwen3_next import Qwen3NextConfig


@pytest.mark.parametrize("config_cls", [GPT2Config, GPTBigCodeConfig, Qwen3NextConfig, Qwen3_5TextConfig])
def test_token_classifier_dropout_checkpoint_and_overrides(config_cls, tmp_path):
    assert config_cls().classifier_dropout == 0.1
    for value, expected in [(None, 0.1), (0.0, 0.1), (0.25, 0.25)]:
        checkpoint = {"classifier_dropout": value}
        assert config_cls.from_dict(checkpoint).classifier_dropout == expected
        config, unused = config_cls.from_dict({"classifier_dropout": 0.75}, classifier_dropout=value,
                                              unrelated=True, return_unused_kwargs=True)
        assert unused == {"unrelated": True}
        config.save_pretrained(tmp_path)
        assert config_cls.from_pretrained(tmp_path).classifier_dropout == expected
