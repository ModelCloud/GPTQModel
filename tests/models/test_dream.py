# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import os

import pytest
from model_test import ModelTest


_DREAM_REMOTE_TOKENIZER_ENABLED = os.environ.get("GPTQ_BYPASS_SAFETY_CHECKS") == "1"


@pytest.mark.skipif(
    not _DREAM_REMOTE_TOKENIZER_ENABLED,
    reason=(
        "Dream ships DreamTokenizer only as checkpoint Python; run with "
        "GPTQ_BYPASS_SAFETY_CHECKS=1 and TRUST_REMOTE_CODE=True"
    ),
)
class TestDream(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/Dream-v0-Instruct-7B"
    EVAL_TASKS_SLOW = {
        "arc_challenge": {
            "chat_template": True,
            "acc": {"value": 0.3567, "floor_pct": 0.36},
            "acc_norm": {"value": 0.3805, "floor_pct": 0.36},
        },
    }
    EVAL_TASKS_FAST = ModelTest.derive_fast_eval_tasks(EVAL_TASKS_SLOW)
    TRUST_REMOTE_CODE = True
    USE_FLASH_ATTN = False
    EVAL_BATCH_SIZE = 1
    BITS = 8

    def test_dream(self):
        self.quantize_and_evaluate()
