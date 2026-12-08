# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Coverage of model families introduced in Transformers 5.23 through 5.25.1."""

from importlib import import_module

import pytest

from gptqmodel.models.ports.native.auto import _local_registry


# Difference between the public 5.22.2 and 5.25.1 config registries. The encoder
# has its own AutoModel mapping although it shares the WavTokenizer family.
CONFIG_TYPES = """
apertus1p5 apertus1p5_text apertus1p5_vision_tokenizer dory dots3_note dots3_note_audio_encoder
dots3_note_text dots3_note_vision_encoder ergo exaone granite_docling granite_docling_text
granite_docling_vision hy_v4_vl hy_v4_vl_text hy_v4_vl_vision inkling2 inkling2_loop
inkling2_loop_text inkling2_text inkling2_vision internlm3 iquestcoder jev kolibri1_1 lara_mini
lfm3 lfm3_vl lfm3_vl_vision llava_onevision1_5 llava_onevision1_5_vision minicpm5_moe
omniasr omniasr_audio omniasr_ctc ovis2_5 ovis2_5_vision param2moe pi05 sarvam_mla sarvam_moe
wavtokenizer wavtokenizer_encoder
""".split()

TASKS = {
    "MODEL": sorted(set(CONFIG_TYPES) - {
        "apertus1p5_vision_tokenizer", "dots3_note_audio_encoder", "dots3_note_vision_encoder", "jev",
    }),
    "CAUSAL_LM": """apertus1p5_text dory dots3_note dots3_note_text ergo exaone inkling2_loop_text
        inkling2_text internlm3 iquestcoder kolibri1_1 lara_mini lfm3 minicpm5_moe param2moe sarvam_mla sarvam_moe""".split(),
    "IMAGE_TEXT_TO_TEXT": """apertus1p5 dots3_note granite_docling hy_v4_vl inkling2 inkling2_loop
        lfm3_vl llava_onevision1_5 ovis2_5 pi05""".split(),
    "PRETRAINING": ["inkling2", "inkling2_loop", "omniasr"],
    "AUDIO_TOKENIZATION": ["wavtokenizer"],
    "DECISION": ["jev", "gemma4", "qwen2", "qwen3_5", "qwen3_5_moe", "qwen3_5_text"],
    "TOKEN_CLASSIFICATION": ["beam"],
    "SPEECH_SEQ2SEQ": ["omniasr"],
    "CTC": ["omniasr_ctc"],
}
TASKS["MULTIMODAL_LM"] = [*TASKS["IMAGE_TEXT_TO_TEXT"], "omniasr"]


@pytest.mark.parametrize("model_type", CONFIG_TYPES)
def test_config_resolves_to_package_owned_class(model_type):
    module, name = _local_registry.CONFIG[model_type]
    cls = getattr(import_module(module), name)
    assert cls.model_type == model_type
    assert cls.__module__.startswith("gptqmodel.models.ports.")


@pytest.mark.parametrize(("task", "model_type"), [(task, key) for task, keys in TASKS.items() for key in keys])
def test_registered_task_has_a_local_implementation(task, model_type):
    module, name = getattr(_local_registry, task)[model_type]
    cls = getattr(import_module(module), name)
    assert cls.__module__.startswith("gptqmodel.models.ports.")
    assert callable(cls.from_pretrained)
